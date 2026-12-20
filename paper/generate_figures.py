"""Generate 5 publication-grade 300-DPI IEEE-styled figures directly from raw project JSON artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT = Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#003B71"
BLUE = "#00629B"
TEAL = "#0E7490"
AMBER = "#B45309"
SLATE = "#475569"
LIGHT = "#CBD5E1"
BG = "#F8FAFC"


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#EFF6FF", ec=NAVY, tc=NAVY, fs=7.3):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=1.05)
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                    fontsize=fs - 1.15, color="#1E293B")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2, col=NAVY, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                                    color=col, lw=0.95, linestyle=ls))

    # Tier backgrounds
    ax.add_patch(FancyBboxPatch((15.5, 20.5), 50.0, 15.2, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor="#F0F9FF", edgecolor="#93C5FD", lw=0.7, ls="--"))
    ax.text(40.5, 34.4, "Continuous Pure-ISL Sentence Path (Offline / Non-Blocking Live BG Worker)",
            ha="center", va="center", fontsize=6.5, color=BLUE, fontweight="bold")

    ax.add_patch(FancyBboxPatch((15.5, 2.3), 50.0, 15.2, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.7, ls="--"))
    ax.text(40.5, 3.8, "Fast Real-Time Isolated Sign & Burst Path (20–24 FPS WebSocket Loop)",
            ha="center", va="center", fontsize=6.5, color="#065F46", fontweight="bold")

    # Input
    box(1.0, 12.2, 12.2, 13.6, "Pure-ISL\nInput Stream", "HD MP4 (1080p)\nor Webcam\n(448px, q=86)", fc="#F1F5F9", ec=SLATE, tc="#0F172A", fs=7.0)

    # Continuous Path
    box(17.2, 22.8, 13.8, 9.2, "rtmlib Wholebody", "YOLOX-tiny + RTMW-L\nCOCO-133 Keypoints", fc="#FFFFFF", ec=BLUE, tc=NAVY, fs=6.8)
    box(33.2, 22.8, 14.4, 9.2, "4-Part ST-GCN", "Body (9), L/R Hands (21)\nFace (18) + Anchor", fc="#DBEAFE", ec=BLUE, tc=NAVY, fs=6.8)
    box(49.8, 22.8, 14.2, 9.2, "mT5-base + LoRA", "r=32, alpha=64\nPure-ISL Prompt", fc="#BFDBFE", ec=NAVY, tc=NAVY, fs=6.8)

    # Fast Path
    box(17.2, 6.2, 13.8, 9.2, "MediaPipe Holistic", "VIDEO Mode (384px)\n542-d + EMA HUD", fc="#FFFFFF", ec="#059669", tc="#065F46", fs=6.8)
    box(33.2, 6.2, 14.4, 9.2, "Sign Spotter", "Conv1d + BiGRU +\nTransformer (44 cls)", fc="#D1FAE5", ec="#059669", tc="#065F46", fs=6.8)
    box(49.8, 6.2, 14.2, 9.2, "Flan-T5 Realizer", "Gloss Timeline ->\nFluent English", fc="#A7F3D0", ec="#047857", tc="#064E3B", fs=6.8)

    # Output Fusion & Indic NMT
    box(68.2, 19.6, 13.8, 10.6, "English Output\n& Gate", "Confidence Filter +\nBeam=4 Decoding", fc="#FEF3C7", ec=AMBER, tc="#78350F", fs=6.8)
    box(68.2, 7.6, 13.8, 9.8, "Indic NMT", "MarianMT (EN→HI)\nNLLB-200 (EN→KN)", fc="#FFEDD5", ec="#C2410C", tc="#7C2D12", fs=6.8)
    box(84.4, 11.4, 14.4, 15.2, "FastAPI Web\nStudio", "WS /ws/live\nDPR Canvas HUD\nWeb Speech TTS\n69 Unseen Clips", fc="#003B71", ec=NAVY, tc="#FFFFFF", fs=6.9)
    # Fix subtitle contrast inside dark box
    for t in ax.texts[-1:]:
        t.set_color("#E2E8F0")

    # Arrows
    arrow(13.3, 21.8, 17.0, 27.4, BLUE)
    arrow(13.3, 16.2, 17.0, 10.8, "#059669")
    arrow(31.2, 27.4, 33.0, 27.4, BLUE)
    arrow(47.8, 27.4, 49.6, 27.4, BLUE)
    arrow(31.2, 10.8, 33.0, 10.8, "#059669")
    arrow(47.8, 10.8, 49.6, 10.8, "#059669")
    arrow(64.2, 27.4, 68.0, 25.4, NAVY)
    arrow(64.2, 10.8, 68.0, 23.0, "#047857")
    arrow(75.1, 19.4, 75.1, 17.6, AMBER)
    arrow(82.2, 24.4, 84.2, 21.0, NAVY)
    arrow(82.2, 12.5, 84.2, 16.5, "#C2410C")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig1_architecture.png")
    plt.close(fig)


def fig2_learning_curves():
    s1 = json.loads(Path("report/pure_isl_hd_stage1_eval.json").read_text(encoding="utf-8"))
    s2 = json.loads(Path("report/pure_isl_hd_eval.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    # Stage 1
    ep1 = [h["epoch"] for h in s1["history"]]
    loss1 = [h["train_loss"] for h in s1["history"]]
    f1_1 = [h["dev_all"]["word_f1"] for h in s1["history"]]
    b4_1 = [h["dev_all"]["bleu_4"] for h in s1["history"]]
    em_1 = [h["dev_all"]["exact_match"] for h in s1["history"]]

    ax1.plot(ep1, f1_1, "-o", color=NAVY, lw=1.6, ms=4, label="Dev Word F1 (%)")
    ax1.plot(ep1, em_1, "-s", color=TEAL, lw=1.5, ms=3.8, label="Dev Exact Match (%)")
    ax1.plot(ep1, b4_1, "--^", color=AMBER, lw=1.4, ms=3.8, label="Dev BLEU-4")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Score (%)")
    ax1.set_ylim(30, 88)
    ax1.set_xticks(ep1)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.set_title("(a) Stage-1 Pure-ISL HD (n=181 dev)")

    ax1r = ax1.twinx()
    ax1r.plot(ep1, loss1, ":d", color="#DC2626", lw=1.3, ms=3.5, label="Train Loss")
    ax1r.set_ylabel("CE Loss (ls=0.10)", color="#DC2626")
    ax1r.tick_params(axis="y", labelcolor="#DC2626")
    ax1r.set_ylim(1.4, 2.5)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=True, facecolor="white", fontsize=6.4)

    # Stage 2
    ep2 = [h["epoch"] for h in s2["history"]]
    db = [h["dev_biswajit"]["word_f1"] for h in s2["history"]]
    dc = [h["dev_csltr_hd"]["word_f1"] for h in s2["history"]]
    di = [h["dev_islvt"]["word_f1"] for h in s2["history"]]
    mc = [h["macro_comb"] for h in s2["history"]]

    ax2.plot(ep2, db, "-o", color=NAVY, lw=1.5, ms=4, label="Dev ISL-HD F1")
    ax2.plot(ep2, dc, "-s", color=BLUE, lw=1.5, ms=3.8, label="Dev CSLTR-HD F1")
    ax2.plot(ep2, di, "-^", color="#059669", lw=1.6, ms=4, label="Dev ISLVT F1")
    ax2.plot(ep2, mc, "--d", color=AMBER, lw=1.5, ms=3.8, label="Macro Selection Score")
    ax2.axvline(4, color="#64748B", ls="--", lw=0.9, alpha=0.8)
    ax2.text(4.25, 44, "Best\n(ep 4)", fontsize=6.4, color="#334155")
    ax2.set_xlabel("Stage-2 Epoch (ep 0 = Stage-1 Best)")
    ax2.set_ylabel("Word F1 / Score (%)")
    ax2.set_ylim(10, 108)
    ax2.set_xticks(ep2)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.set_title("(b) Stage-2 Macro-Balanced Polish")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=True, facecolor="white", fontsize=6.4)

    fig.tight_layout(w_pad=2.0, rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / "fig2_learning_curves.png")
    plt.close(fig)


def fig3_ablation_splits():
    s0 = json.loads(Path("report/unisign_coco133_isl_eval.json").read_text(encoding="utf-8"))["splits"]
    s1 = json.loads(Path("report/pure_isl_hd_stage1_eval.json").read_text(encoding="utf-8"))["splits"]
    s2 = json.loads(Path("report/pure_isl_hd_eval.json").read_text(encoding="utf-8"))["splits"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7))

    # Left: Exact Match across splits comparing Stage 0 / 1 / 2
    labels = ["ISL-HD\n(n=75)", "CSLTR-HD\n(n=97)", "ISLVT\n(n=15)", "Test All\n(n=187)", "Dev All\n(n=181)"]
    x = np.arange(len(labels))
    w = 0.26
    v0_em = [np.nan, s0["test_csltr"]["metrics"]["exact_match"], s0["test_islvt"]["metrics"]["exact_match"], np.nan, np.nan]
    v1_em = [s1["test_biswajit"]["metrics"]["exact_match"], s1["test_csltr_hd"]["metrics"]["exact_match"],
             s1["test_islvt"]["metrics"]["exact_match"], s1["test_overall"]["metrics"]["exact_match"],
             s1["dev_all"]["metrics"]["exact_match"]]
    v2_em = [s2["test_biswajit"]["metrics"]["exact_match"], s2["test_csltr_hd"]["metrics"]["exact_match"],
             s2["test_islvt"]["metrics"]["exact_match"], s2["test_overall"]["metrics"]["exact_match"],
             s2["dev_all"]["metrics"]["exact_match"]]

    # Plot Stage 0 only where comparable split exists
    for idx_i, val in enumerate(v0_em):
        if not np.isnan(val):
            b = ax1.bar(x[idx_i] - w, val, w, color="#94A3B8", edgecolor="white", lw=0.4,
                        label="Stage-0 (v1 JPEGs+ASL)" if idx_i == 1 else None)
            ax1.text(x[idx_i] - w, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8, color="#334155")

    b1 = ax1.bar(x, v1_em, w, color=BLUE, edgecolor="white", lw=0.4, label="Stage-1 Pure-ISL HD")
    b2 = ax1.bar(x + w, v2_em, w, color=NAVY, edgecolor="white", lw=0.4, label="Stage-2 Deployed")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 1.5, f"{hv:.1f}", ha="center", va="bottom", fontsize=5.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylabel("Exact Match (%)")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.set_title("(a) Exact Match Across Training Stages")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=5.9, frameon=True, facecolor="white")

    # Right: Multi-metric profile of Stage-2 deployed on all 5 splits
    m_names = ["Word F1", "BLEU-4", "ROUGE-L", "chrF"]
    xm = np.arange(len(m_names))
    wm = 0.20
    splits_r = [
        ("ISL-HD (n=75)", s2["test_biswajit"]["metrics"], NAVY),
        ("CSLTR-HD (n=97)", s2["test_csltr_hd"]["metrics"], BLUE),
        ("ISLVT (n=15)", s2["test_islvt"]["metrics"], "#059669"),
        ("Test All (n=187)", s2["test_overall"]["metrics"], AMBER),
    ]
    for i, (nm, mm, col) in enumerate(splits_r):
        vals = [mm["word_f1"], mm["bleu_4"], mm["rouge_l"], mm["chrf"]]
        ax2.bar(xm + (i - 1.5) * wm, vals, wm, color=col, edgecolor="white", lw=0.35, label=nm)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, fontsize=7.6)
    ax2.set_ylabel("Metric Score")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_title("(b) Stage-2 Multi-Metric Profile (Beam=4)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=6.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.8, rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / "fig3_ablation_splits.png")
    plt.close(fig)


def fig4_audit_gallery():
    audit = json.loads(Path("report/verified_hd_gallery_audit.json").read_text(encoding="utf-8"))
    rows = audit["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5))

    ds_order = ["ISL-CSLTR HD (Unseen Data)", "ISL-HD Sentences (Unseen Data)", "ISLVT HD (Unseen Data)"]
    ds_short = ["ISL-CSLTR HD\n(1920×1080)", "ISL-HD Sent.\n(1080×1920)", "ISLVT HD\n(1920×1080)"]
    kept_c = [sum(1 for r in rows if r["dataset"] == d and r["kept"]) for d in ds_order]
    drop_c = [sum(1 for r in rows if r["dataset"] == d and not r["kept"]) for d in ds_order]

    y = np.arange(len(ds_short))
    ax1.barh(y, kept_c, height=0.52, color=NAVY, label="Verified Exact 100% (Kept)")
    ax1.barh(y, drop_c, left=kept_c, height=0.52, color="#DC2626", label="Mismatch (Dropped)")
    for i, (kc, dc) in enumerate(zip(kept_c, drop_c)):
        ax1.text(kc + dc + 0.8, y[i], f"{kc}/{kc+dc}", va="center", fontsize=7.5, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(ds_short, fontsize=7.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 53)
    ax1.set_xlabel("Unseen Test Video Count")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    ax1.set_title("(a) Blind Raw-Upload Verification (69/73 Kept)")
    ax1.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white")

    kept_conf = [r["local_conf"] * 100.0 for r in rows if r["kept"]]
    drop_conf = [r["local_conf"] * 100.0 for r in rows if not r["kept"]]
    bins = np.linspace(45, 100, 12)
    ax2.hist(kept_conf, bins=bins, color=BLUE, edgecolor="white", alpha=0.9, label=f"Kept (n={len(kept_conf)})")
    ax2.hist(drop_conf, bins=bins, color="#DC2626", edgecolor="white", alpha=0.85, label=f"Dropped (n={len(drop_conf)})")
    ax2.axvline(np.median(kept_conf), color=NAVY, ls="--", lw=1.1, label=f"Median={np.median(kept_conf):.1f}%")
    ax2.set_xlabel("Local Sequence Confidence (%)")
    ax2.set_ylabel("Number of Clips")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_title("(b) Blind Audit Confidence Distribution")
    ax2.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig4_audit_gallery.png")
    plt.close(fig)


def fig5_live_ws():
    rows = json.loads(Path("report/live_ws_verify.json").read_text(encoding="utf-8"))
    names = []
    for r in rows:
        v = r["video"]
        if v.startswith("csltrhd__"):
            names.append("CSLTR\nwater")
        elif v.startswith("bis__"):
            names.append("ISL-HD\nfree")
        else:
            names.append(v.replace(".mp4", "").replace(".MOV", ""))

    fps = [r["avg_ws_fps"] for r in rows]
    pose = [r["pose_lock_pct"] for r in rows]
    hand = [r["hand_lock_pct"] for r in rows]
    colors = [BLUE if r["mode"] == "fast_signs" else "#059669" for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55))
    x = np.arange(len(names))

    bars = ax1.bar(x, fps, color=colors, width=0.62, edgecolor="white", lw=0.4)
    for b, fv in zip(bars, fps):
        ax1.text(b.get_x() + b.get_width() / 2, fv + 0.4, f"{fv:.1f}", ha="center", va="bottom", fontsize=6.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha="right", fontsize=6.5)
    ax1.set_ylabel("Streaming Rate (FPS)")
    ax1.set_ylim(0, 26)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.set_title("(a) Live WebSocket Throughput (Concurrent Load)")
    p1 = mpatches.Patch(color=BLUE, label="fast_signs")
    p2 = mpatches.Patch(color="#059669", label="continuous")
    ax1.legend(handles=[p1, p2], loc="upper center", bbox_to_anchor=(0.5, -0.48), ncol=2, fontsize=6.4, frameon=True, facecolor="white")

    w = 0.36
    ax2.bar(x - w / 2, pose, w, color=NAVY, label="Pose Lock (%)")
    ax2.bar(x + w / 2, hand, w, color=TEAL, label="Hand Lock (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right", fontsize=6.5)
    ax2.set_ylabel("Tracking Lock (%)")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_title("(b) Keypoint Lock Rate (448px JPEG q=86)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.48), ncol=2, fontsize=6.4, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.8, rect=[0, 0.14, 1, 1])
    fig.savefig(OUT / "fig5_live_ws.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_architecture()
    fig2_learning_curves()
    fig3_ablation_splits()
    fig4_audit_gallery()
    fig5_live_ws()
    for p in sorted(OUT.glob("*.png")):
        print(f"GENERATED {p} ({p.stat().st_size // 1024} KB)")
