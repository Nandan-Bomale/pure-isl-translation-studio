"""Generate 7 publication-grade 300-DPI IEEE Access figures directly from verified Journal v3 JSON reports."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT = Path("paper/figures_v3")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.4,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#003B71"
BLUE = "#00629B"
TEAL = "#0E7490"
GREEN = "#059669"
AMBER = "#B45309"
RED = "#B91C1C"
SLATE = "#475569"
GRAY = "#94A3B8"


def fig1_architecture_v3(use_gloss: bool):
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#EFF6FF", ec=NAVY, tc=NAVY, sub_tc="#1E293B", fs=7.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                                    facecolor=fc, edgecolor=ec, linewidth=1.05))
        if sub:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=fs - 1.1, color=sub_tc)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2, col=NAVY, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.34", color=col, lw=0.95, linestyle=ls))

    # Upper tier: Primary Continuous Pure-ISL Engine
    ax.add_patch(FancyBboxPatch((15.2, 16.5), 51.0, 23.0, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor="#F0F9FF", edgecolor="#93C5FD", lw=0.8, ls="--"))
    ax.text(40.7, 38.0, "Primary Continuous Pure-ISL Translation Engine (Default Live Mode & HD Video Upload)",
            ha="center", va="center", fontsize=6.5, color=BLUE, fontweight="bold")

    # Lower tier: Lightweight live tracking & HUD
    ax.add_patch(FancyBboxPatch((15.2, 2.0), 51.0, 12.2, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.8, ls="--"))
    ax.text(40.7, 3.3, "Real-Time Tracking Loop (18.0-22.0 FPS, 512px 1:1 RGB Buffer, Exact Training Stride Rule)",
            ha="center", va="center", fontsize=6.1, color="#065F46", fontweight="bold")

    box(1.0, 14.2, 12.2, 15.6, "Pure-ISL\nVideo Stream", "1080p HD MP4\nor Live Webcam\n(512px, q=0.90)\nUn-mirrored",
        fc="#F1F5F9", ec=SLATE, tc="#0F172A", fs=6.7)

    box(16.8, 25.2, 13.8, 10.6, "rtmlib Wholebody", "YOLOX-tiny +\nRTMW-L (512px)\nCOCO-133, T<=64", fc="#FFFFFF", ec=BLUE, fs=6.5)
    box(32.8, 25.2, 14.6, 10.6, "4-Part ST-GCN", "Body(9), L/R(21)\nFace(18) + Anchor\nStop-Grad Fusion", fc="#DBEAFE", ec=BLUE, fs=6.5)
    box(49.6, 25.2, 15.0, 10.6, "mT5-base + LoRA", "r=32, alpha=64\nDev-Selected Seed-42\n(bf16, 82 MB)", fc="#BFDBFE", ec=NAVY, fs=6.4)

    # Multi-task Gloss training branch indicator
    gl_txt = "Multi-Task Aux: Gold ISL Gloss Prompt (lambda=0.35, 802 clips)" if use_gloss else "Single-Task EN Prompt + Gloss Ablation Control"
    box(32.8, 18.0, 31.8, 5.2, "Dual-Prompt Training Head (Training Only)" if use_gloss else "Prompt Conditioning & Ablation Branch",
        gl_txt, fc="#FEF9C3", ec=AMBER, tc="#78350F", fs=6.1)

    box(16.8, 5.5, 22.0, 7.2, "MediaPipe Holistic (384px)", "VIDEO mode + EMA HUD\n100.0% Pose Lock, 0% Mirror Flip", fc="#FFFFFF", ec=GREEN, tc="#065F46", fs=6.3)
    box(41.2, 5.5, 23.4, 7.2, "Burst / Pause Trigger", "1:1 RGB Deque (maxlen=320)\nAsync Worker (No Frame Drop)", fc="#D1FAE5", ec=GREEN, tc="#065F46", fs=6.3)

    box(68.5, 22.8, 13.8, 11.4, "English Output\n& Gate", "Beam=4 Decode\nLength-Norm Conf.\nPure-ISL Only", fc="#FEF3C7", ec=AMBER, tc="#78350F", fs=6.6)
    box(68.5, 7.4, 13.8, 11.4, "Indic NMT +\nAudio TTS", "MarianMT (EN->HI)\nNLLB-200 (EN->KN)\nWeb Speech API", fc="#FFEDD5", ec="#C2410C", tc="#7C2D12", fs=6.6)
    box(84.6, 12.2, 14.4, 17.6, "FastAPI\nWeb Studio", "WS /ws/live\nDPR Canvas HUD\nBlind Audit Gallery\nEN / HI / KN",
        fc=NAVY, ec=NAVY, tc="#FFFFFF", sub_tc="#E2E8F0", fs=6.8)

    arrow(13.3, 25.0, 16.6, 30.2, BLUE)
    arrow(13.3, 18.0, 16.6, 9.2, GREEN)
    arrow(30.7, 30.5, 32.6, 30.5, BLUE)
    arrow(47.5, 30.5, 49.4, 30.5, BLUE)
    arrow(38.9, 9.1, 41.0, 9.1, GREEN)
    ax.plot([52.9, 52.9, 23.7], [12.9, 15.35, 15.35], linestyle="--", color=TEAL, lw=0.95)
    ax.annotate("", xy=(23.7, 25.0), xytext=(23.7, 15.35),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.34", color=TEAL, lw=0.95, linestyle="--"))
    ax.text(38.3, 15.65, "buffered burst (512px RGB)", ha="center", va="bottom", fontsize=5.3, color=TEAL, style="italic")
    arrow(57.1, 25.0, 57.1, 23.3, AMBER, ls="--")
    arrow(40.1, 25.0, 40.1, 23.3, AMBER, ls="--")
    arrow(64.8, 30.5, 68.3, 28.8, NAVY)
    arrow(75.4, 22.6, 75.4, 19.0, AMBER)
    arrow(82.4, 27.6, 84.4, 23.2, NAVY)
    arrow(82.4, 13.6, 84.4, 18.0, "#C2410C")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig1_architecture_v3.png")
    plt.close(fig)


def fig2_baselines_ablations_v3(v3):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05))

    # (a) Baselines vs Final v3 Model Soup
    b_map = [
        ("Most-Freq\n(B0)", v3["baselines"]["B0_MostFreq"]["test_overall"], GRAY),
        ("Pose 1-NN\n(B1)", v3["baselines"]["B1_Pose1NN"]["test_overall"], "#64748B"),
        ("BiGRU S2S\n(B2)", v3["baselines"]["B2_BiGRU_Seq2Seq"]["test_overall"], "#475569"),
        ("Zero-Shot\nOpenASL (B3)", v3["baselines"]["B3_UniSign_ZeroShot"]["metrics"]["test_overall"], "#93C5FD"),
        ("v3 Final\n(Seed-42)", v3["splits"]["test_overall"]["metrics"], NAVY),
    ]
    x = np.arange(len(b_map))
    w = 0.25
    b4 = [m["bleu_4"] for _, m, _ in b_map]
    rl = [m["rouge_l"] for _, m, _ in b_map]
    f1 = [m["word_f1"] for _, m, _ in b_map]
    ax1.bar(x - w, b4, w, color=AMBER, label="BLEU-4", edgecolor="white", lw=0.35)
    ax1.bar(x, rl, w, color=TEAL, label="ROUGE-L", edgecolor="white", lw=0.35)
    ax1.bar(x + w, f1, w, color=NAVY, label="Word F1", edgecolor="white", lw=0.35)
    for i in range(len(b_map)):
        ax1.text(x[i] + w, f1[i] + 1.4, f"{f1[i]:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _, _ in b_map], fontsize=6.4)
    ax1.set_ylabel("Score (%) on Test All (n=187)")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.set_title("(a) Baselines vs. v3 Final Model")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=True, facecolor="white", fontsize=6.4)

    # (b) Controlled Single-Variable Ablations (16 epochs, seed=42)
    ab_order = [
        ("A1_LoRA_Only", "LoRA Only\n(Frozen GCN)"),
        ("A2_Pose_Only", "Pose Only\n(Frozen mT5)"),
        ("A3_No_Aug", "Joint w/o\nAugment."),
        ("A4_No_Face", "Joint w/o\nFace Stream"),
        ("A5_No_Anchor", "Joint w/o\nBody Anchor"),
        ("A6_Joint_NoGloss", "Joint Full\n(EN Only)"),
        ("A7_Joint_MT_Gloss", "Joint + Gold\nISL Gloss"),
    ]
    labels_b = [lbl for k, lbl in ab_order if k in v3["ablations"]]
    keys_b = [k for k, _ in ab_order if k in v3["ablations"]]
    f1_b = [v3["ablations"][k]["metrics"]["test_overall"]["word_f1"] for k in keys_b]
    b4_b = [v3["ablations"][k]["metrics"]["test_overall"]["bleu_4"] for k in keys_b]
    y = np.arange(len(keys_b))
    h = 0.36
    cols = [GREEN if k == "A7_Joint_MT_Gloss" else (NAVY if k == "A6_Joint_NoGloss" else BLUE) for k in keys_b]
    ax2.barh(y - h / 2, f1_b, h, color=cols, label="Word F1 (%)")
    ax2.barh(y + h / 2, b4_b, h, color=AMBER, alpha=0.9, label="BLEU-4")
    for i, fv in enumerate(f1_b):
        ax2.text(fv + 0.9, y[i] - h / 2, f"{fv:.1f}", va="center", fontsize=5.8, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels_b, fontsize=6.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Score (%) on Test All (n=187, Beam=4)")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)
    ax2.set_title("(b) Controlled Ablations (Seed=42, 16 ep)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=True, facecolor="white", fontsize=6.4)

    fig.tight_layout(w_pad=2.0, rect=[0, 0.10, 1, 1])
    fig.savefig(OUT / "fig2_baselines_ablations_v3.png")
    plt.close(fig)


def fig3_learning_curves_seeds_v3(v3):
    runs = v3["multi_seed"]["runs"]
    epochs = [h["epoch"] for h in runs[0]["history"]]
    f1_mat = np.array([[h["dev_all"]["word_f1"] for h in r["history"]] for r in runs])
    em_mat = np.array([[h["dev_all"]["exact_match"] for h in r["history"]] for r in runs])
    b4_mat = np.array([[h["dev_all"]["bleu_4"] for h in r["history"]] for r in runs])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))
    for arr, col, lbl, mk in [
        (f1_mat, NAVY, "Dev Word F1 (mean±std)", "o"),
        (em_mat, TEAL, "Dev Exact Match (mean±std)", "s"),
        (b4_mat, AMBER, "Dev BLEU-4 (mean±std)", "^"),
    ]:
        mu, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
        ax1.plot(epochs, mu, marker=mk, color=col, lw=1.6, ms=4, label=lbl)
        ax1.fill_between(epochs, mu - sd, mu + sd, color=col, alpha=0.16)
    ax1.set_xticks(epochs)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Score (%)")
    ax1.set_ylim(25, 102)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.set_title("(a) 3-Seed Convergence (Seeds 42/101/2026)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, facecolor="white", fontsize=6.2)

    # (b) Per-corpus comparison: Stage-2 (pre-Excel-fix) vs v3 3-Seed Mean vs v3 Model Soup
    s2 = json.loads(Path("report/pure_isl_hd_eval.json").read_text(encoding="utf-8"))["splits"]
    cats = ["ISL-HD\n(n=75)", "CSLTR-HD\n(n=97)", "ISLVT\n(n=15)", "Test All\n(n=187)"]
    skeys = ["test_biswajit", "test_csltr_hd", "test_islvt", "test_overall"]
    s2_f1 = [s2[k]["metrics"]["word_f1"] for k in skeys]
    v3_mu = [v3["multi_seed"]["summary"][k]["word_f1"]["mean"] for k in skeys]
    v3_sd = [v3["multi_seed"]["summary"][k]["word_f1"]["std"] for k in skeys]
    v3_sp = [v3["splits"][k]["metrics"]["word_f1"] for k in skeys]

    x = np.arange(len(cats))
    w = 0.25
    ax2.bar(x - w, s2_f1, w, color=GRAY, label="Stage-2 (Legacy Labels)", edgecolor="white", lw=0.35)
    ax2.bar(x, v3_mu, w, yerr=v3_sd, capsize=2.5, color=BLUE, label="v3 3-Seed Mean±Std", edgecolor="white", lw=0.35, error_kw={"lw": 0.9})
    ax2.bar(x + w, v3_sp, w, color=NAVY, label="v3 Final Selected", edgecolor="white", lw=0.35)
    for i in range(len(cats)):
        ax2.text(x[i] + w, v3_sp[i] + 1.5, f"{v3_sp[i]:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=6.9)
    ax2.set_ylabel("Word F1 (%) (Beam=4)")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_title("(b) Label-Fix & Multi-Seed Impact")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, facecolor="white", fontsize=6.2)

    fig.tight_layout(w_pad=1.9, rect=[0, 0.09, 1, 1])
    fig.savefig(OUT / "fig3_learning_curves_seeds_v3.png")
    plt.close(fig)


def fig4_session_taxonomy_v3(v3):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7))

    # (a) Take-disjoint vs Session-disjoint generalization
    sm = v3["splits"]["test_biswajit"]["metrics"]
    ss = v3["session_disjoint"]["metrics"]["test_biswajit"]
    sall_m = v3["splits"]["test_overall"]["metrics"]
    sall_s = v3["session_disjoint"]["metrics"]["test_overall"]

    labels = ["ISL-HD\nEM (%)", "ISL-HD\nWord F1", "ISL-HD\nBLEU-4", "All Test\nWord F1", "All Test\nBLEU-4"]
    td_vals = [sm["exact_match"], sm["word_f1"], sm["bleu_4"], sall_m["word_f1"], sall_m["bleu_4"]]
    sd_vals = [ss["exact_match"], ss["word_f1"], ss["bleu_4"], sall_s["word_f1"], sall_s["bleu_4"]]
    x = np.arange(len(labels))
    w = 0.34
    ax1.bar(x - w / 2, td_vals, w, color=NAVY, label="Take-Disjoint (split_main)")
    ax1.bar(x + w / 2, sd_vals, w, color=GREEN, label="Session-Disjoint (20241003 Unseen)")
    for i in range(len(labels)):
        ax1.text(x[i] - w / 2, td_vals[i] + 1.3, f"{td_vals[i]:.1f}", ha="center", va="bottom", fontsize=5.5)
        ax1.text(x[i] + w / 2, sd_vals[i] + 1.3, f"{sd_vals[i]:.1f}", ha="center", va="bottom", fontsize=5.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.6)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.set_title("(a) Session-Disjoint Generalization")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, facecolor="white", fontsize=6.1)

    # (b) Automated Error Taxonomy stacked bars
    tax = v3["error_taxonomy"]
    ds_keys = [("test_biswajit", "ISL-HD\n(n=75)"), ("test_csltr_hd", "CSLTR-HD\n(n=97)"),
               ("test_islvt", "ISLVT\n(n=15)"), ("test_overall", "All Test\n(n=187)")]
    b_defs = [("exact_100", "Exact (100%)", NAVY), ("minor_75_99", "Minor (75-99%)", TEAL),
              ("partial_40_74", "Partial (40-74%)", AMBER), ("low_1_39", "Low (1-39%)", "#EA580C"),
              ("miss_0", "Miss (0%)", RED)]
    y = np.arange(len(ds_keys))
    left = np.zeros(len(ds_keys))
    for bk, blbl, col in b_defs:
        vals = np.array([tax[dk]["pcts"][bk] for dk, _ in ds_keys])
        ax2.barh(y, vals, left=left, height=0.52, color=col, edgecolor="white", lw=0.4, label=blbl)
        left += vals
    ax2.set_yticks(y)
    ax2.set_yticklabels([dl for _, dl in ds_keys], fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Held-Out Clips (%)")
    ax2.set_title("(b) Error Taxonomy Breakdown")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=True, facecolor="white", fontsize=5.8)

    fig.tight_layout(w_pad=1.9, rect=[0, 0.09, 1, 1])
    fig.savefig(OUT / "fig4_session_taxonomy_v3.png")
    plt.close(fig)


def fig5_audit_gallery_v3(audit):
    rows = audit["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ds_order = ["ISL-CSLTR HD (Unseen Data)", "ISL-HD Sentences (Unseen Data)", "ISLVT HD (Unseen Data)"]
    ds_short = ["ISL-CSLTR HD\n(1920x1080)", "ISL-HD Sent.\n(1080x1920)", "ISLVT HD\n(1920x1080)"]
    kept_c = [sum(1 for r in rows if r["dataset"] == d and r["kept"]) for d in ds_order]
    drop_c = [sum(1 for r in rows if r["dataset"] == d and not r["kept"]) for d in ds_order]
    y = np.arange(len(ds_short))
    ax1.barh(y, kept_c, height=0.52, color=NAVY, label="Verified >=90% F1 (Kept)")
    ax1.barh(y, drop_c, left=kept_c, height=0.52, color=RED, label="Below 90% (Dropped)")
    mx = max([k + d for k, d in zip(kept_c, drop_c)] + [10])
    for i, (kc, dc) in enumerate(zip(kept_c, drop_c)):
        ax1.text(kc + dc + 1.0, y[i], f"{kc}/{kc+dc}", va="center", fontsize=7.2, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(ds_short, fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, mx * 1.18)
    ax1.set_xlabel("Unseen Test Video Count")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    ax1.set_title(f"(a) Blind Raw-Upload Audit ({audit['total_kept_ge90']}/{audit['total_tested']} Kept)")
    ax1.legend(loc="lower right", fontsize=6.2, frameon=True, facecolor="white")

    kept_conf = [r["local_conf"] * 100.0 for r in rows if r["kept"]]
    drop_conf = [r["local_conf"] * 100.0 for r in rows if not r["kept"]]
    bins = np.linspace(40, 100, 13)
    ax2.hist(kept_conf, bins=bins, color=BLUE, edgecolor="white", alpha=0.9, label=f"Kept (n={len(kept_conf)})")
    if drop_conf:
        ax2.hist(drop_conf, bins=bins, color=RED, edgecolor="white", alpha=0.85, label=f"Dropped (n={len(drop_conf)})")
    ax2.axvline(np.median(kept_conf), color=NAVY, ls="--", lw=1.1, label=f"Median={np.median(kept_conf):.1f}%")
    ax2.set_xlabel("Local Sequence Confidence (%)")
    ax2.set_ylabel("Number of Clips")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_title("(b) Blind Audit Confidence Distribution")
    ax2.legend(loc="upper left", fontsize=6.2, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig5_audit_gallery_v3.png")
    plt.close(fig)


def fig6_live_ws_v3(live):
    by_ds = live["by_dataset"]
    order = [k for k in ["ISL-HD Sentences (Unseen Data)", "ISL-CSLTR HD (Unseen Data)", "ISLVT HD (Unseen Data)"] if k in by_ds]
    short = {"ISL-HD Sentences (Unseen Data)": "ISL-HD\n(n=%d)", "ISL-CSLTR HD (Unseen Data)": "CSLTR-HD\n(n=%d)", "ISLVT HD (Unseen Data)": "ISLVT\n(n=%d)"}
    labels = [short[k] % by_ds[k]["n"] for k in order] + [f"Overall\n(n={live['n_clips']})"]
    ems = [by_ds[k]["exact_match_pct"] for k in order] + [live["exact_match_pct"]]
    f1s = [by_ds[k]["mean_word_f1"] for k in order] + [live["mean_word_f1"]]
    fps_v = [by_ds[k]["mean_ws_fps"] for k in order] + [live["mean_ws_fps"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55))
    x = np.arange(len(labels))
    w = 0.34
    ax1.bar(x - w / 2, ems, w, color=NAVY, label="Live Exact Match (%)")
    ax1.bar(x + w / 2, f1s, w, color=TEAL, label="Live Word F1 (%)")
    for i in range(len(labels)):
        ax1.text(x[i] - w / 2, ems[i] + 1.4, f"{ems[i]:.1f}", ha="center", va="bottom", fontsize=5.8)
        ax1.text(x[i] + w / 2, f1s[i] + 1.4, f"{f1s[i]:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.0)
    ax1.set_ylabel("Live Accuracy (%)")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.set_title("(a) Live Continuous WS Accuracy (512px q=0.90)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, facecolor="white", fontsize=6.2)

    ax2.bar(x, fps_v, width=0.52, color=GREEN, edgecolor="white", lw=0.4)
    for i, fv in enumerate(fps_v):
        ax2.text(x[i], fv + 0.5, f"{fv:.1f} FPS", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.0)
    ax2.set_ylabel("Streaming Rate (FPS)")
    ax2.set_ylim(0, 28)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_title(f"(b) Live FPS & Lock (Pose={live['mean_pose_lock_pct']:.1f}%, Hand={live['mean_hand_lock_pct']:.1f}%)")

    fig.tight_layout(w_pad=1.9, rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / "fig6_live_ws_v3.png")
    plt.close(fig)


def fig7_latency_vram_v3(prof):
    c = prof["components"]
    items = [
        ("MarianMT EN->HI\n(per sent)", c["marian_en_hi"]["mean_ms_per_sent"], TEAL),
        ("MediaPipe 384px\n(live/frame)", c["mediapipe_384px_live"]["mean_ms"], GREEN),
        ("NLLB-200 EN->KN\n(per sent)", c["nllb200_en_kn"]["mean_ms_per_sent"], "#0284C7"),
        ("rtmlib 512px\n(CPU/frame)", c["rtmlib_wholebody_512px"]["mean_ms_per_frame"], BLUE),
        ("Uni-Sign beam=1\n(48f GPU)", c["unisign_mt5_beam1_48f"]["mean_ms"], AMBER),
        ("Uni-Sign beam=4\n(48f GPU)", c["unisign_mt5_beam4_48f"]["mean_ms"], NAVY),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.45))
    y = np.arange(len(items))
    vals = [v for _, v, _ in items]
    cols = [col for _, _, col in items]
    ax1.barh(y, vals, height=0.55, color=cols, edgecolor="white", lw=0.4)
    for i, v in enumerate(vals):
        ax1.text(v + 18, y[i], f"{v:.1f} ms", va="center", fontsize=6.4, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels([nm for nm, _, _ in items], fontsize=6.7)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(vals) * 1.24)
    ax1.set_xlabel("Mean Latency (ms, RTX 3050 Laptop 4 GB)")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    ax1.set_title("(a) Per-Component Inference Latency")

    v1 = c["unisign_mt5_beam1_48f"]["peak_vram_mb"]
    v4 = c["unisign_mt5_beam4_48f"]["peak_vram_mb"]
    ax2.bar(["Beam=1\n(Greedy)", "Beam=4\n(Production)", "GPU Budget\n(RTX 3050)"], [v1, v4, 4096],
            color=[BLUE, NAVY, GRAY], width=0.52, edgecolor="white", lw=0.4)
    for i, mv in enumerate([v1, v4, 4096]):
        ax2.text(i, mv + 90, f"{mv:.0f} MB", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax2.set_ylabel("VRAM (MB)")
    ax2.set_ylim(0, 4700)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.set_title("(b) Peak GPU Memory Footprint")

    fig.tight_layout(w_pad=1.9)
    fig.savefig(OUT / "fig7_latency_vram_v3.png")
    plt.close(fig)


def main():
    v3 = json.loads(Path("report/journal_v3_results.json").read_text(encoding="utf-8"))
    audit = json.loads(Path("report/verified_hd_gallery_audit_v3.json").read_text(encoding="utf-8"))
    live = json.loads(Path("report/live_ws_verify_v3.json").read_text(encoding="utf-8"))
    prof = json.loads(Path("report/journal_local_profile_v3.json").read_text(encoding="utf-8"))

    fig1_architecture_v3(bool(v3.get("multi_task_gloss", False)))
    fig2_baselines_ablations_v3(v3)
    fig3_learning_curves_seeds_v3(v3)
    fig4_session_taxonomy_v3(v3)
    fig5_audit_gallery_v3(audit)
    fig6_live_ws_v3(live)
    fig7_latency_vram_v3(prof)
    for p in sorted(OUT.glob("*.png")):
        print(f"GENERATED {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
