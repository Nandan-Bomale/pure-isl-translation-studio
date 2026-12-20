import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer

# Reuse Uni-Sign's exact Graph and ST-GCN building blocks without modifying external/Uni-Sign
_UNISIGN_DIR = str(Path(__file__).resolve().parent.parent.parent / "external" / "Uni-Sign")
if _UNISIGN_DIR not in sys.path:
    sys.path.insert(0, _UNISIGN_DIR)

from stgcn_layers import Graph, get_stgcn_chain  # noqa: E402


class UniSignLoRAModel(nn.Module):
    """Pretrained ZechengLi19/Uni-Sign (ST-GCN + mT5-base) adapted with PEFT LoRA for 4GB-VRAM ISL SLT."""

    _POSE_STATE_PREFIXES = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "part_para", "pose_proj.")

    def __init__(
        self,
        pretrained_ckpt: Optional[str] = "checkpoints/unisign/openasl_pose_only_slt.pth",
        hidden_dim: int = 256,
        label_smoothing: float = 0.15,
        mt5_name: str = "google/mt5-base",
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        enable_grad_ckpt: bool = False,
        lang: str = "English",
        modules_to_save: Optional[List[str]] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.label_smoothing = label_smoothing
        self.lang = lang
        self.modes = ["body", "left", "right", "face_all"]

        self.graph: Dict[str, Graph] = {}
        adj_list: List[torch.Tensor] = []
        self.proj_linear = nn.ModuleDict()
        for mode in self.modes:
            self.graph[mode] = Graph(layout=mode, strategy="distance", max_hop=1)
            adj_list.append(torch.tensor(self.graph[mode].A, dtype=torch.float32, requires_grad=False))
            self.proj_linear[mode] = nn.Linear(3, 64)

        self.gcn_modules = nn.ModuleDict()
        self.fusion_gcn_modules = nn.ModuleDict()
        spatial_kernel_size = adj_list[0].size(0)
        for idx, mode in enumerate(self.modes):
            self.gcn_modules[mode], final_dim = get_stgcn_chain(
                64, "spatial", (1, spatial_kernel_size), adj_list[idx].clone(), True
            )
            self.fusion_gcn_modules[mode], _ = get_stgcn_chain(
                final_dim, "temporal", (5, spatial_kernel_size), adj_list[idx].clone(), True
            )

        # Match Uni-Sign weight sharing between left and right hand branches
        self.gcn_modules["left"] = self.gcn_modules["right"]
        self.fusion_gcn_modules["left"] = self.fusion_gcn_modules["right"]
        self.proj_linear["left"] = self.proj_linear["right"]

        self.part_para = nn.Parameter(torch.zeros(hidden_dim * len(self.modes)))
        self.pose_proj = nn.Linear(hidden_dim * 4, 768)

        # Load pretrained weights from checkpoint when provided; otherwise use pretrained google/mt5-base directly
        try:
            self.mt5_tokenizer = T5Tokenizer.from_pretrained(mt5_name, legacy=False, local_files_only=True)
        except Exception:
            self.mt5_tokenizer = T5Tokenizer.from_pretrained(mt5_name, legacy=False)
        if pretrained_ckpt:
            try:
                mt5_cfg = MT5Config.from_pretrained(mt5_name, local_files_only=True)
            except Exception:
                mt5_cfg = MT5Config.from_pretrained(mt5_name)
            mt5_cfg.tie_word_embeddings = False
            self.mt5_model = MT5ForConditionalGeneration(mt5_cfg)
            self.load_unisign_pretrained(pretrained_ckpt)
        else:
            mt5_cfg = MT5Config.from_pretrained(mt5_name)
            mt5_cfg.tie_word_embeddings = False
            self.mt5_model = MT5ForConditionalGeneration.from_pretrained(
                mt5_name, config=mt5_cfg
            )

        # Cast mT5 backbone to bfloat16 for 4GB VRAM efficiency (keeps ST-GCN in fp32 for BatchNorm stability)
        self.mt5_model.to(dtype=torch.bfloat16)

        if use_lora:
            for p in self.mt5_model.parameters():
                p.requires_grad = False
            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
                modules_to_save=modules_to_save,
            )
            self.mt5_model = get_peft_model(self.mt5_model, lora_cfg)
            if enable_grad_ckpt:
                self.mt5_model.gradient_checkpointing_enable()
                self.mt5_model.enable_input_require_grads()

    def load_unisign_pretrained(self, ckpt_path: str) -> None:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        missing, unexpected = self.load_state_dict(sd, strict=False)
        # Filter expected non-pose keys if any
        non_trivial_missing = [k for k in missing if "shared.weight" not in k]
        if non_trivial_missing:
            print(f"[UniSignLoRA] Note missing keys ({len(non_trivial_missing)}): {non_trivial_missing[:5]}")
        if unexpected:
            print(f"[UniSignLoRA] Note unexpected keys ({len(unexpected)}): {unexpected[:5]}")

    def encode_pose(self, src_input: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode 4-part pose sequences into 768-d embeddings + prompt attention mask."""
        features = []
        body_feat = None
        for part in self.modes:
            proj_feat = self.proj_linear[part](src_input[part].float()).permute(0, 3, 1, 2)  # (B, C, T, V)
            gcn_feat = self.gcn_modules[part](proj_feat)
            if part == "body":
                body_feat = gcn_feat
            else:
                assert body_feat is not None
                if part == "left":
                    gcn_feat = gcn_feat + body_feat[..., -2][..., None].detach()
                elif part == "right":
                    gcn_feat = gcn_feat + body_feat[..., -1][..., None].detach()
                elif part == "face_all":
                    gcn_feat = gcn_feat + body_feat[..., 0][..., None].detach()
            gcn_feat = self.fusion_gcn_modules[part](gcn_feat)
            pool_feat = gcn_feat.mean(-1).transpose(1, 2)  # (B, T, C)
            features.append(pool_feat)

        inputs_embeds = torch.cat(features, dim=-1) + self.part_para
        inputs_embeds = self.pose_proj(inputs_embeds)

        bs = inputs_embeds.size(0)
        prompt_str = getattr(self, "prompt_text", f"Translate sign language video to {self.lang}: ")
        prompt = [prompt_str] * bs
        prefix_tok = self.mt5_tokenizer(
            prompt, padding="longest", truncation=True, return_tensors="pt"
        ).to(inputs_embeds.device)

        t5_encoder = self.mt5_model.get_encoder()
        prefix_embeds = t5_encoder.embed_tokens(prefix_tok["input_ids"])

        lm_dtype = prefix_embeds.dtype
        inputs_embeds = torch.cat([prefix_embeds, inputs_embeds.to(dtype=lm_dtype)], dim=1)
        attention_mask = torch.cat(
            [prefix_tok["attention_mask"], src_input["attention_mask"].to(inputs_embeds.device)], dim=1
        )
        return inputs_embeds, attention_mask

    def forward(self, src_input: Dict[str, Any], tgt_input: Dict[str, List[str]]) -> Dict[str, torch.Tensor]:
        inputs_embeds, attention_mask = self.encode_pose(src_input)

        tgt_tok = self.mt5_tokenizer(
            tgt_input["gt_sentence"],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        labels = tgt_tok["input_ids"].to(inputs_embeds.device)
        labels[labels == self.mt5_tokenizer.pad_token_id] = -100

        out = self.mt5_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )
        logits = out["logits"]
        loss_fct = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing, ignore_index=-100)
        loss = loss_fct(logits.view(-1, logits.size(-1)).float(), labels.view(-1))
        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "loss": loss,
        }

    @torch.no_grad()
    def generate_text(
        self,
        src_input: Dict[str, Any],
        max_new_tokens: int = 64,
        num_beams: int = 4,
    ) -> Tuple[List[str], List[float]]:
        """Decode continuous pose batch into English sentences + length-normalized sequence confidence."""
        inputs_embeds, attention_mask = self.encode_pose(src_input)
        gen_out = self.mt5_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=3,
            return_dict_in_generate=True,
            output_scores=True,
        )
        seqs = gen_out.sequences
        texts = self.mt5_tokenizer.batch_decode(seqs, skip_special_tokens=True)
        texts = [t.strip() for t in texts]

        confs: List[float] = []
        if hasattr(gen_out, "sequences_scores") and gen_out.sequences_scores is not None:
            for sc in gen_out.sequences_scores:
                # sequences_scores is log-prob / length_penalty; exp maps roughly to [0, 1] token probability
                confs.append(float(torch.clamp(torch.exp(sc.float()), 0.0, 1.0).item()))
        else:
            confs = [0.75 if t else 0.0 for t in texts]
        return texts, confs

    def get_pose_state(self) -> Dict[str, torch.Tensor]:
        """Return a CPU snapshot of ST-GCN + pose projection weights (excluding LM backbone)."""
        sd = self.state_dict()
        return {k: v.detach().cpu().clone() for k, v in sd.items() if k.startswith(self._POSE_STATE_PREFIXES)}

    def set_pose_state(self, pose_state: Dict[str, torch.Tensor]) -> None:
        """Load ST-GCN + pose projection weights cleanly without touching the LM backbone."""
        self.load_state_dict(pose_state, strict=False)

    def save_lora_adapter(self, save_path: str, meta: Optional[Dict[str, Any]] = None) -> None:
        sd = self.state_dict()
        pose_state = self.get_pose_state()
        lora_state = {k: v.detach().cpu() for k, v in sd.items() if ("lora_" in k or "lm_head" in k)}
        torch.save(
            {
                "pose_state": pose_state,
                "lora_state": lora_state,
                "meta": meta or {},
            },
            save_path,
        )

    def load_lora_adapter(self, adapter_path: str) -> Dict[str, Any]:
        ck = torch.load(adapter_path, map_location="cpu", weights_only=False)
        merged = {}
        merged.update(ck.get("pose_state", {}))
        merged.update(ck.get("lora_state", {}))
        missing, unexpected = self.load_state_dict(merged, strict=False)
        if unexpected:
            print(f"[UniSignLoRA] Unexpected adapter keys ({len(unexpected)}): {unexpected[:5]}")
        return ck.get("meta", {})
