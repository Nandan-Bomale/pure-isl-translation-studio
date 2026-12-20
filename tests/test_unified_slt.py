import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

from src.data.isl_text import ConceptVocab, sentence_to_isl_concepts
from src.models.sign_conformer import SignConformerEncoder
from src.models.unified_slt import UnifiedSignSLT


def test_concept_vocab_and_encoder_forward():
    concepts = sentence_to_isl_concepts("I was in college yesterday.")
    assert concepts == ["i", "college", "yesterday"], f"Unexpected concepts: {concepts}"

    vocab = ConceptVocab(["i", "college", "yesterday", "mother", "cook", "food"])
    enc_ids = vocab.encode_concepts(concepts)
    assert enc_ids == [2, 3, 4]
    assert vocab.ctc_greedy_decode([0, 2, 2, 0, 3, 0, 4, 4, 0]) == ["i", "college", "yesterday"]

    enc = SignConformerEncoder(in_dim=542, d_model=64, layers=2, nhead=4, ff_dim=128)
    k = torch.randn(2, 24, 542)
    mask = torch.ones(2, 24, dtype=torch.bool)
    out, out_m = enc(k, mask=mask)
    assert out.shape == (2, 12, 64)
    assert out_m.shape == (2, 12)


def test_unified_slt_joint_loss():
    t5_cfg = AutoConfig.from_pretrained("google/flan-t5-small")
    t5_cfg.num_layers = 1
    t5_cfg.num_decoder_layers = 1
    lm = AutoModelForSeq2SeqLM.from_config(t5_cfg)
    enc = SignConformerEncoder(in_dim=542, d_model=64, layers=1, nhead=4, ff_dim=128)
    vocab = ConceptVocab(["i", "college", "yesterday"])
    model = UnifiedSignSLT(encoder=enc, lm=lm, ctc_vocab_size=len(vocab), num_visual_tokens=8)

    k = torch.randn(2, 20, 542)
    mask = torch.ones(2, 20, dtype=torch.bool)
    labels = torch.tensor([[10, 20, 1], [15, 25, 1]], dtype=torch.long)
    ctc_tgts = torch.tensor([2, 3, 4, 2, 3], dtype=torch.long)
    ctc_lens = torch.tensor([3, 2], dtype=torch.long)
    c_ids = torch.tensor([[5, 6, 1], [5, 1, 0]], dtype=torch.long)
    c_mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long)

    out = model(k, mask, labels, ctc_tgts, ctc_lens, c_ids, c_mask)
    assert torch.isfinite(out["loss"]), "Joint loss must be finite"
    out["loss"].backward()


def test_decode_ctc_concepts_ignores_boc_false_positives():
    t5_cfg = AutoConfig.from_pretrained("google/flan-t5-small")
    t5_cfg.num_layers = 1
    t5_cfg.num_decoder_layers = 1
    lm = AutoModelForSeq2SeqLM.from_config(t5_cfg)
    enc = SignConformerEncoder(in_dim=542, d_model=64, layers=1, nhead=4, ff_dim=128)
    vocab = ConceptVocab(["i", "college", "yesterday"])
    model = UnifiedSignSLT(encoder=enc, lm=lm, ctc_vocab_size=len(vocab), num_visual_tokens=8)

    # Simulate overconfident BoC logits while CTC logits predict only <blank> (id 0)
    model._last_boc_logits = torch.tensor([[0.0, 0.0, 10.0, 10.0, 10.0]])
    ctc_logits = torch.zeros(1, 6, len(vocab))
    ctc_logits[:, :, 0] = 8.0
    enc_mask = torch.ones(1, 6, dtype=torch.bool)
    seqs, confs = model.decode_ctc_concepts(ctc_logits, enc_mask, vocab)
    assert seqs == [[]], f"Expected empty CTC sequence when only BoC fires, got {seqs}"
    assert confs == [0.0], f"Expected 0.0 confidence when nothing emitted, got {confs}"

    # Simulate sharp CTC emission on 1 frame out of 6 surrounded by blanks
    ctc_logits[0, 2, :] = -5.0
    ctc_logits[0, 2, 3] = 8.0  # "college"
    seqs2, confs2 = model.decode_ctc_concepts(ctc_logits, enc_mask, vocab)
    assert seqs2 == [["college"]]
    assert confs2[0] > 0.95
