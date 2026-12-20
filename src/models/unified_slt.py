from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput

from .encoder import TemporalPerceiverResampler
from .sign_conformer import SignConformerEncoder


class UnifiedSignSLT(nn.Module):
    """Joint Continuous Sign Conformer + Concept-CTC + Visual-Anchored Flan-T5 LoRA Sentence Translator."""

    def __init__(
        self,
        encoder: SignConformerEncoder,
        lm: nn.Module,
        ctc_vocab_size: int,
        num_visual_tokens: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.encoder = encoder
        self.d_model = encoder.d_model
        self.lm = lm
        self.ctc_vocab_size = ctc_vocab_size

        # Head 1: Frame-level Concept CTC classifier (index 0 = <blank>)
        self.ctc_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, ctc_vocab_size),
        )

        # Head 2: Utterance-level Bag-of-Concepts (BoC) multi-label detector (provides dense semantic gradients)
        self.boc_head = nn.Sequential(
            nn.LayerNorm(self.d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * 2, ctc_vocab_size),
        )

        # Head 3: Perceiver Resampler + LM adapter bridging visual sequence to Flan-T5 cross-attention
        self.resampler = TemporalPerceiverResampler(
            d_model=self.d_model,
            num_latents=num_visual_tokens,
            heads=8,
            dropout=dropout,
        )
        lm_dim = lm.config.d_model
        self.to_lm = nn.Sequential(
            nn.Linear(self.d_model, lm_dim),
            nn.LayerNorm(lm_dim),
        )

    def _compute_boc_logits(self, enc_seq: torch.Tensor, enc_mask: torch.Tensor) -> torch.Tensor:
        m = enc_mask.unsqueeze(-1).to(dtype=enc_seq.dtype)
        mean_p = (enc_seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        masked_for_max = enc_seq.masked_fill(~enc_mask.unsqueeze(-1), -1e4)
        max_p = masked_for_max.max(dim=1).values
        return self.boc_head(torch.cat([mean_p, max_p], dim=-1))

    def encode_visual(
        self,
        k_542: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (ctc_logits: (B, T', V), enc_mask: (B, T'), vis_lm: (B, L, d_lm), vis_mask: (B, L))."""
        enc_seq, enc_mask = self.encoder(k_542, mask=mask)
        self._last_boc_logits = self._compute_boc_logits(enc_seq, enc_mask)
        ctc_logits = self.ctc_head(enc_seq)
        latents, vis_mask = self.resampler(enc_seq, mask=enc_mask)
        vis_lm = self.to_lm(latents).to(dtype=next(self.lm.parameters()).dtype)
        return ctc_logits, enc_mask, vis_lm, vis_mask

    def build_hybrid_encoder_outputs(
        self,
        vis_lm: torch.Tensor,
        vis_mask: torch.Tensor,
        concept_input_ids: Optional[torch.Tensor] = None,
        concept_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[BaseModelOutput, torch.Tensor]:
        """Fuse visual Perceiver tokens + encoded CTC concept prompt tokens into Flan-T5 encoder memory."""
        if concept_input_ids is None or concept_input_ids.size(1) == 0:
            return BaseModelOutput(last_hidden_state=vis_lm), vis_mask.long()

        # Run frozen Flan-T5 text encoder over detected concept anchor string
        with torch.no_grad():
            t5_enc = self.lm.get_encoder()
            c_out = t5_enc(input_ids=concept_input_ids, attention_mask=concept_attention_mask)
            c_hidden = c_out.last_hidden_state.to(dtype=vis_lm.dtype)

        fused_hidden = torch.cat([vis_lm, c_hidden], dim=1)
        fused_mask = torch.cat([vis_mask.long(), concept_attention_mask.long()], dim=1)
        return BaseModelOutput(last_hidden_state=fused_hidden), fused_mask

    def forward(
        self,
        k_542: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
        ctc_targets: torch.Tensor,
        ctc_target_lengths: torch.Tensor,
        concept_input_ids: Optional[torch.Tensor] = None,
        concept_attention_mask: Optional[torch.Tensor] = None,
        ctc_weight: float = 0.35,
    ) -> Dict[str, torch.Tensor]:
        ctc_logits, enc_mask, vis_lm, vis_mask = self.encode_visual(k_542, mask=mask)
        boc_logits = self._last_boc_logits

        # CTC loss in fp32 for numerical stability
        log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # (T', B, V)
        input_lengths = enc_mask.long().sum(dim=1).clamp(min=1)
        valid = (ctc_target_lengths > 0) & (input_lengths >= ctc_target_lengths)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=ctc_targets.device), ctc_target_lengths.cumsum(0)[:-1]])
        if valid.any():
            lp_v = log_probs[:, valid, :]
            il_v = input_lengths[valid]
            sel_tgts = torch.cat([ctc_targets[offsets[i]:offsets[i] + ctc_target_lengths[i]] for i in torch.where(valid)[0]])
            tl_v = ctc_target_lengths[valid]
            loss_ctc = F.ctc_loss(lp_v, sel_tgts, il_v, tl_v, blank=0, zero_infinity=True)
        else:
            loss_ctc = ctc_logits.sum() * 0.0

        # Multi-label Bag-of-Concepts BCE loss (excluding <blank>=0 and <unk>=1)
        boc_tgt = torch.zeros_like(boc_logits, dtype=torch.float32)
        for bi in range(ctc_target_lengths.size(0)):
            ln = int(ctc_target_lengths[bi].item())
            if ln > 0:
                ids = ctc_targets[offsets[bi]:offsets[bi] + ln]
                valid_ids = ids[ids >= 2]
                if len(valid_ids) > 0:
                    boc_tgt[bi, valid_ids] = 1.0
        if boc_logits.size(-1) > 2:
            # pos_weight=4 (down from 12) prevents the BoC head from becoming
            # overconfident on out-of-distribution (OOD) dialogue/dual-signer clips.
            pos_w = torch.full((boc_logits.size(-1) - 2,), 4.0, device=boc_logits.device, dtype=torch.float32)
            loss_boc = F.binary_cross_entropy_with_logits(
                boc_logits[:, 2:].float(), boc_tgt[:, 2:], pos_weight=pos_w
            ) * 2.0
        else:
            loss_boc = boc_logits.sum() * 0.0

        enc_outputs, enc_attn_mask = self.build_hybrid_encoder_outputs(
            vis_lm, vis_mask, concept_input_ids, concept_attention_mask
        )
        lm_out = self.lm(encoder_outputs=enc_outputs, attention_mask=enc_attn_mask, labels=labels)
        loss_lm = lm_out.loss
        loss_total = ctc_weight * loss_ctc + 0.30 * loss_boc + (1.0 - ctc_weight) * loss_lm
        return {
            "loss": loss_total,
            "loss_ctc": loss_ctc.detach(),
            "loss_boc": loss_boc.detach(),
            "loss_lm": loss_lm.detach(),
            "ctc_logits": ctc_logits.detach(),
            "boc_logits": boc_logits.detach(),
            "enc_mask": enc_mask.detach(),
        }

    @torch.no_grad()
    def decode_ctc_concepts(self, ctc_logits: torch.Tensor, enc_mask: torch.Tensor, vocab, blank_margin: float = 0.0) -> Tuple[List[List[str]], List[float]]:
        """Greedy CTC concept decode.

        NOTE: BoC supplement is intentionally DISABLED at inference time.
        With pos_weight=4 and OOD dialogue videos, the BoC sigmoid fires false
        positives (e.g. 'rainbow', 'student', 'chilli') at high confidence.
        Only CTC greedy decode is used for prediction; BoC is a training-only
        signal to provide dense gradient flow.
        """
        probs = torch.softmax(ctc_logits.float(), dim=-1)  # (B, T', V)
        if blank_margin > 0.0:
            probs[:, :, 0] = probs[:, :, 0] - blank_margin
        pred_ids = probs.argmax(dim=-1)  # (B, T')
        non_blank_probs = 1.0 - probs[:, :, 0]
        seqs: List[List[str]] = []
        confs: List[float] = []
        for b in range(pred_ids.size(0)):
            t_len = int(enc_mask[b].long().sum().item())
            pids = pred_ids[b, :t_len].tolist()
            toks = vocab.ctc_greedy_decode(pids)
            # Mean posterior probability over emitted non-blank/non-unk concept frames.
            # Unlike top-k over all frames, this does not penalize short 1-3 word utterances
            # surrounded by <blank> frames while still rejecting low-confidence OOD spikes.
            emitted_probs = [float(probs[b, t, pids[t]].item()) for t in range(t_len) if pids[t] >= 2]
            ctc_conf = float(sum(emitted_probs) / len(emitted_probs)) if (toks and emitted_probs) else 0.0
            seqs.append(toks)
            confs.append(ctc_conf)
        return seqs, confs

    @torch.no_grad()
    def translate(
        self,
        k_542: torch.Tensor,
        mask: torch.Tensor,
        tokenizer,
        vocab,
        max_new_tokens: int = 48,
        num_beams: int = 4,
    ) -> Tuple[List[str], List[List[str]], List[float]]:
        ctc_logits, enc_mask, vis_lm, vis_mask = self.encode_visual(k_542, mask=mask)
        concepts_list, confs = self.decode_ctc_concepts(ctc_logits, enc_mask, vocab)

        prompts = [
            f"Detected ISL concepts: {', '.join(cs) if cs else 'none'}. Translate to fluent English:"
            for cs in concepts_list
        ]
        tok = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(k_542.device)
        enc_outputs, enc_attn_mask = self.build_hybrid_encoder_outputs(
            vis_lm, vis_mask, tok["input_ids"], tok["attention_mask"]
        )
        gen_ids = self.lm.generate(
            encoder_outputs=enc_outputs,
            attention_mask=enc_attn_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )
        texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return texts, concepts_list, confs
