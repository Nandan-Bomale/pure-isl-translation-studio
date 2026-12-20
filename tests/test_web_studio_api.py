import types
from pathlib import Path

from fastapi.testclient import TestClient

import scripts.web_app as web_app


class _DummyClassifier:
    class_names = ["Hello", "How are you", "Thank you"]


class _DummyEngine:
    classifier = _DummyClassifier()
    sentence_classes = []
    unisign_model = object()
    _isl_uses_coco133 = True
    _base_pose_state = {"w": 1}
    unified_model = None

    def process_video_file(self, video_path: str, orig_filename=None, sign_mode: str = "isl"):
        return {
            "ensemble_pred": "Uni-Sign COCO-133 ISL (91.0%): I love black coffee.",
            "seq2seq_en": "I love black coffee.",
            "hi_text": "mujhe black coffee pasand hai",
            "kn_text": "nanage kappu coffee ishta",
            "top3_str": "I love black coffee. (91%)",
            "confidence": 0.91,
            "model_mode": "Uni-Sign COCO-133 ISL",
            "latency_s": 1.25,
            "fps": 42.0,
            "tracked_url": None,
        }


def test_compute_text_match_exact_partial_and_low_conf():
    ex = web_app._compute_text_match("Grandmother is going to the market.", "grandmother is going to the market")
    assert ex == {"match_pct": 100.0, "exact_match": True}

    part = web_app._compute_text_match("Grandmother going market", "Grandmother is going to the market.")
    assert 60.0 <= part["match_pct"] < 100.0
    assert part["exact_match"] is False

    low = web_app._compute_text_match("[Low confidence / unrecognized ISL signing.]", "Hello, how are you?")
    assert low == {"match_pct": 0.0, "exact_match": False}


def test_collect_benchmarks_contains_verified_unseen_isl():
    samples = web_app._collect_benchmarks()
    names = {s["name"] for s in samples}
    assert len(samples) >= 100
    assert "islvt_10_test.mp4" in names
    assert "islvt_21_test.mp4" in names
    assert "islvt_76_test.mp4" in names
    assert "csltrhd__pour_some_more_water_into_the_glass__06.mp4" in names
    assert "bis__are_you_free_today__046.mp4" in names
    assert not any(n.startswith("csltr__") for n in names), "Old 1-second JPEG clips must be removed"
    assert all("Unseen Data" in s["dataset"] for s in samples)
    bm_76 = next(s for s in samples if s["name"] == "islvt_76_test.mp4")
    assert bm_76["gold_text"] == "He will comb his hair."


def test_api_stats_sample_video_and_translate_benchmark():
    app = web_app.create_app(_DummyEngine())
    client = TestClient(app)

    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    payload = r_stats.json()
    assert payload["mode"] == "UniSign_COCO133_LoRA_ISL"
    assert payload["model_display_name"] == "Uni-Sign (ST-GCN + mT5-Base) MT-LoRA"
    assert "single_seed_42" in payload["seq_summary"]
    assert payload["coco133_active"] is True
    assert payload["asl_available"] is False
    assert payload["eval_source"] == "report/journal_v3_results.json"
    assert payload["unified_eval"]["test_overall"]["bleu_4"] == 73.13
    assert len(payload["samples"]) >= 100

    # Security: block directory traversal outside data/
    r_bad = client.get("/api/sample_video", params={"path": "scripts/web_app.py"})
    assert r_bad.status_code == 403

    r_bad_tr = client.post("/api/translate_video", data={"sample_path": "scripts/web_app.py"})
    assert r_bad_tr.status_code == 403

    html = Path("src/web/index.html").read_text(encoding="utf-8")
    assert "Evaluation &amp; Vocabulary" not in html
    assert "tab-metrics" not in html
    assert "Verified Continuous Test Dataset" not in html
    assert "Click to Run Blind Inference" not in html
    assert "25+ FPS" not in html
    assert "Unseen Dataset" in html

    r_ok = client.get("/api/sample_video", params={"path": "data/continuous_eval_clips/islvt_76_test.mp4"})
    assert r_ok.status_code == 200

    # Post-inference benchmark comparison preserves gold_text & match_pct cleanly
    r_tr = client.post(
        "/api/translate_video",
        data={"sample_path": "data/continuous_eval_clips/islvt_76_test.mp4", "sign_mode": "isl"},
    )
    assert r_tr.status_code == 200
    tr = r_tr.json()
    assert tr["gold_text"] == "He will comb his hair."
    assert 0.0 <= tr["match_pct"] <= 100.0
    assert isinstance(tr["exact_match"], bool)


def test_conversation_realizer_strips_prompt_echo():
    import torch
    from src.models.conversation_engine import ConversationRealizer

    class _EchoLM:
        def eval(self):
            return self

        def to(self, *a, **k):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[1, 2]])

    class _EchoTok:
        def __call__(self, *a, **k):
            class _Enc(dict):
                def to(self, *args):
                    return self
            return _Enc({"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])})

        def batch_decode(self, *a, **k):
            return ["Glosses: Hello | Today"]

    cr = ConversationRealizer(shared_lm=_EchoLM(), shared_tokenizer=_EchoTok())
    out = cr.realize(["Hello", "Today"])
    assert out == "Hello! Nice to meet you. Today."
    assert not out.startswith("Glosses:")
    assert Path("src/web/index.html").is_file()


def test_ws_live_control_messages():
    app = web_app.create_app(_DummyEngine())
    client = TestClient(app)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"action": "set_mode", "sign_mode": "continuous"})
        m1 = ws.receive_json()
        assert m1["sign_mode"] == "continuous"
        assert "Continuous ISL" in m1["live_label"]

        ws.send_json({"action": "set_mode", "sign_mode": "fast_signs"})
        m1b = ws.receive_json()
        assert m1b["sign_mode"] == "fast_signs"

        ws.send_json({"action": "clear"})
        m2 = ws.receive_json()
        assert m2["gloss_timeline"] == []
        assert m2["current_sentence"] == ""

        ws.send_json({"action": "new_paragraph"})
        m3 = ws.receive_json()
        assert m3["paragraph"] == ""
