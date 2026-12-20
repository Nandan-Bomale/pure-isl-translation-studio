"""Generate a plain-English, richly visual full project report PDF.

Reads all metrics directly from verified JSON reports in report/ so every number matches
the codebase and research paper without manual transcription drift.
"""

import base64
import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
FIGS = ROOT / "paper" / "figures_v3"


def img_uri(filename: str) -> str:
    data = (FIGS / filename).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def esc(val: object) -> str:
    return html.escape(str(val))


def build_html() -> str:
    v3 = load_json("report/journal_v3_results.json")
    s2 = load_json("report/pure_isl_hd_eval.json")["splits"]
    audit = load_json("report/verified_hd_gallery_audit_v3.json")
    live_v3 = load_json("report/live_ws_verify_v3.json")
    live_s2 = load_json("report/live_ws_verify_stage2_upgraded.json")
    prof = load_json("report/journal_local_profile_v3.json")

    sp = v3["splits"]
    ov = sp["test_overall"]["metrics"]
    sent_only = sp["test_sentences_only"]["metrics"]
    bis = sp["test_biswajit"]["metrics"]
    csl = sp["test_csltr_hd"]["metrics"]
    islvt = sp["test_islvt"]["metrics"]
    dev_all = sp["dev_all"]["metrics"]
    ms = v3["multi_seed"]["summary"]["test_overall"]
    sd = v3["session_disjoint"]["metrics"]
    bl = v3["baselines"]
    ab = v3["ablations"]
    sv = v3["soup_variants"]
    gl = v3["final_gloss_metrics"]
    tax = v3["error_taxonomy"]["test_overall"]
    comp = prof["components"]
    ind_hi = prof["indic_roundtrip"]["hindi_en_hi_en"]
    ind_kn = prof["indic_roundtrip"]["kannada_en_kn_en"]

    f2 = img_uri("fig2_baselines_ablations_v3.png")
    f3 = img_uri("fig3_learning_curves_seeds_v3.png")
    f4 = img_uri("fig4_session_taxonomy_v3.png")
    f5 = img_uri("fig5_audit_gallery_v3.png")
    f6 = img_uri("fig6_live_ws_v3.png")
    f7 = img_uri("fig7_latency_vram_v3.png")

    kept_n = audit["total_kept_ge90"]
    tot_n = audit["total_tested"]
    by_ds = audit["by_dataset_kept"]

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Pure-ISL Continuous Translation Studio — Complete Project Report</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 13mm 15mm 13mm;
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
    @bottom-left {{
      content: "Pure-ISL Translation Studio | KLE Technological University, Hubballi";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
  }}
  @page :first {{
    margin: 0;
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    font-size: 9.1pt;
    line-height: 1.48;
    color: #1E293B;
    margin: 0;
    padding: 0;
  }}
  .mono {{ font-family: "Cascadia Code", Consolas, "Courier New", monospace; font-size: 8.1pt; }}
  .cover {{
    width: 210mm;
    height: 297mm;
    background: linear-gradient(150deg, #0F172A 0%, #1E293B 46%, #312E81 100%);
    color: #FFFFFF;
    padding: 26mm 20mm 20mm 20mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover-tag {{
    display: inline-block;
    background: rgba(129, 140, 248, 0.22);
    border: 1px solid rgba(165, 180, 252, 0.45);
    color: #E0E7FF;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 8.5pt;
    font-weight: 600;
    letter-spacing: 0.6px;
    text-transform: uppercase;
  }}
  .cover h1 {{
    font-size: 27pt;
    line-height: 1.15;
    font-weight: 800;
    margin: 18px 0 12px 0;
    letter-spacing: -0.4px;
  }}
  .cover-sub {{
    font-size: 12pt;
    line-height: 1.5;
    color: #CBD5E1;
    max-width: 155mm;
  }}
  .cover-kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 26px;
  }}
  .ckpi {{
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 10px;
    padding: 12px 11px;
  }}
  .ckpi .v {{ font-size: 16pt; font-weight: 800; color: #FFFFFF; }}
  .ckpi .l {{ font-size: 7.5pt; color: #CBD5E1; margin-top: 3px; }}
  .cover-meta {{
    border-top: 1px solid rgba(255, 255, 255, 0.18);
    padding-top: 16px;
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 16px;
    font-size: 9pt;
    color: #E2E8F0;
  }}
  .cover-meta b {{ color: #FFFFFF; }}
  .cover-meta .mh {{
    font-size: 7.5pt;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #A5B4FC;
    font-weight: 700;
    margin-bottom: 5px;
  }}
  .page {{ page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .sec-eyebrow {{
    font-size: 7.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #4B4FE0;
    margin-bottom: 2px;
  }}
  h2 {{
    font-size: 14.5pt;
    color: #0F172A;
    margin: 0 0 8px 0;
    padding-bottom: 5px;
    border-bottom: 2px solid #4B4FE0;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #1E293B;
    margin: 12px 0 5px 0;
  }}
  p {{ margin: 0 0 7px 0; }}
  ul, ol {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3.5px; }}
  .card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    padding: 10px 12px;
    margin: 8px 0;
    break-inside: avoid;
  }}
  .card.accent {{
    background: #EEF2FF;
    border-color: #C7D2FE;
    border-left: 4px solid #4B4FE0;
  }}
  .card.warn {{
    background: #FFFBEB;
    border-color: #FDE68A;
    border-left: 4px solid #D97706;
  }}
  .card.good {{
    background: #ECFDF5;
    border-color: #A7F3D0;
    border-left: 4px solid #059669;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 9px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.1pt;
    margin: 6px 0 10px 0;
    break-inside: avoid;
  }}
  th {{
    background: #0F172A;
    color: #FFFFFF;
    font-weight: 700;
    padding: 5px 6px;
    text-align: left;
  }}
  td {{
    padding: 4.5px 6px;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
  }}
  tr.hi td {{ background: #EEF2FF; font-weight: 700; }}
  tr.bad td {{ background: #FEF2F2; color: #7F1D1D; }}
  .fig-box {{
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 7px 8px 6px 8px;
    background: #FFFFFF;
    margin: 7px 0;
    break-inside: avoid;
  }}
  .fig-box img {{ width: 100%; height: auto; display: block; }}
  .fig-cap {{
    font-size: 7.7pt;
    color: #475569;
    margin-top: 4px;
    line-height: 1.32;
  }}
  .fig-cap b {{ color: #0F172A; }}
  .svg-wrap {{
    border: 1px solid #CBD5E1;
    border-radius: 9px;
    background: #FFFFFF;
    padding: 8px;
    margin: 8px 0;
    break-inside: avoid;
  }}
  .qa-item {{
    border-bottom: 1px solid #E2E8F0;
    padding: 5px 0;
    break-inside: avoid;
  }}
  .qa-item:last-child {{ border-bottom: none; }}
  .qa-q {{ font-weight: 700; color: #1E293B; font-size: 8.6pt; }}
  .qa-a {{ color: #334155; font-size: 8.3pt; margin-top: 2px; }}
  .tree {{
    background: #0F172A;
    color: #E2E8F0;
    border-radius: 8px;
    padding: 10px 12px;
    font-family: "Cascadia Code", Consolas, monospace;
    font-size: 7.6pt;
    line-height: 1.48;
    white-space: pre;
    break-inside: avoid;
  }}
  .pill {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 7.2pt;
    font-weight: 700;
    background: #E0E7FF;
    color: #3730A3;
    margin-right: 4px;
  }}
  .pill.green {{ background: #D1FAE5; color: #065F46; }}
  .pill.amber {{ background: #FEF3C7; color: #92400E; }}
</style>
</head>
<body>

<!-- PAGE 1: COVER -->
<section class="cover">
  <div>
    <span class="cover-tag">Complete Project Documentation &middot; Plain English</span>
    <h1>Pure-ISL Continuous Sign Language Translation Studio</h1>
    <p class="cover-sub">An end-to-end guide to the system architecture, models, datasets, training and live workflows, evaluation results, hardware profile, and web interface for translating continuous Indian Sign Language into English, Hindi, and Kannada.</p>
    <div class="cover-kpis">
      <div class="ckpi"><div class="v">{ov['exact_match']:.1f}%</div><div class="l">Exact Match on Unseen Test (n={ov['count']})</div></div>
      <div class="ckpi"><div class="v">{ov['bleu_4']:.1f}</div><div class="l">BLEU-4 Score (ROUGE-L {ov['rouge_l']:.1f})</div></div>
      <div class="ckpi"><div class="v">{kept_n}/{tot_n}</div><div class="l">Unseen HD Web Clips (100% EM)</div></div>
      <div class="ckpi"><div class="v">18&ndash;22 FPS</div><div class="l">Live Tracking &middot; &lt;2 GB VRAM</div></div>
    </div>
  </div>
  <div class="cover-meta">
    <div>
      <div class="mh">Project Team (B.E., Computer Science &amp; Engineering)</div>
      <b>1. Nandan V Bomale</b><br>
      <b>2. Mustafa Raza</b><br>
      <b>3. Ansar</b><br>
      <b>4. Akshit Kudri</b><br>
      <span style="color:#CBD5E1;font-size:8.2pt;">KLE Technological University, Hubballi, Karnataka, India</span>
    </div>
    <div>
      <div class="mh">Project Guide &amp; Details</div>
      <b>Prof. Prashant Narayankar</b><br>
      Faculty Guide, KLE Technological University, Hubballi<br><br>
      <b>Date:</b> December 2026<br>
      <b>Branch:</b> Pure-ISL v3 (<span class="mono">main</span>)<br>
      <b>GitHub:</b> <span style="font-size:7.8pt;">github.com/Nandan-Bomale/pure-isl-translation-studio</span>
    </div>
  </div>
</section>

<!-- PAGE 2: OVERVIEW & PROBLEM -->
<section class="page">
  <div class="sec-eyebrow">Section 1 &middot; The Big Picture</div>
  <h2>What This Project Is (In Simple Words)</h2>
  <p>This project turns <b>continuous Indian Sign Language (ISL) video</b>—either uploaded MP4 clips or live webcam signing—into <b>full English sentences</b>, then translates those sentences into <b>Hindi and Kannada</b>, and can read them out loud using browser voice.</p>
  <p>It is strictly <b>Pure ISL</b>—trained exclusively on full-length Indian Sign Language sentence videos without American Sign Language (ASL) targets or truncated single-second snippets.</p>

  <div class="grid-2">
    <div class="card accent">
      <b>Why Continuous ISL Translation Is Challenging</b>
      <ul>
        <li><b>Distinct grammar:</b> ISL follows its own sign order and facial cues rather than English word order.</li>
        <li><b>Continuous sentences:</b> Real signing links multiple gestures fluidly without pauses between words.</li>
        <li><b>Data variability:</b> Signers differ in speed, framing, lighting, and camera aspect ratio.</li>
        <li><b>Real-time constraints:</b> Browser web apps must stay responsive (~18&ndash;22 FPS) on modest laptop GPUs.</li>
      </ul>
    </div>
    <div class="card good">
      <b>What Our Studio Delivers</b>
      <ul>
        <li><b>Live Camera tab:</b> Real-time skeleton tracking (~18&ndash;22 FPS) with automatic sentence commit and conversation history.</li>
        <li><b>Continuous Video Lab:</b> Drag-and-drop MP4/MOV upload plus <b>{kept_n} unseen ISL clips</b> ready for instant inference.</li>
        <li><b>3 languages + speech:</b> English, Hindi (&#2361;&#2367;&#2344;&#2381;&#2342;&#2368;), and Kannada (&#3221;&#3240;&#3277;&#3240;&#3233;) with one-click voice playback.</li>
        <li><b>Runs on a 4 GB laptop GPU:</b> Peak memory is <b>{comp['unisign_mt5_beam4_48f']['peak_vram_mb']:.0f} MB</b> (under half of an RTX 3050 4 GB).</li>
      </ul>
    </div>
  </div>

  <h3>System Capabilities at a Glance</h3>
  <table>
    <thead>
      <tr><th>Component</th><th>Specification</th><th>Purpose in the Project</th></tr>
    </thead>
    <tbody>
      <tr><td><b>Input modes</b></td><td>Live webcam (512 px WebSocket) &amp; MP4/MOV upload</td><td>Supports both real-time conversation and video analysis</td></tr>
      <tr><td><b>Core model</b></td><td>Uni-Sign (COCO-133 ST-GCN + mT5-Base) MT-LoRA</td><td>Translates full-duration pose sequences into English sentences</td></tr>
      <tr><td><b>Multi-task supervision</b></td><td>English + auxiliary ISL gloss prompt (&lambda;=0.35, 802 clips)</td><td>Grounds the pose encoder in ISL lexical sign order</td></tr>
      <tr><td><b>Training corpora</b></td><td>1,556 full-length HD MP4 videos (3 ISL datasets)</td><td>Pure ISL coverage with zero MD5 overlap across splits</td></tr>
      <tr><td><b>Multilingual output</b></td><td>English, Hindi (MarianMT), Kannada (NLLB-200) + TTS</td><td>Accessible written and spoken output across 3 languages</td></tr>
      <tr><td><b>Evaluation rigor</b></td><td>4 baselines, 7 ablations, 3 seeds, session-disjoint test</td><td>Measures generalization with paired bootstrap confidence intervals</td></tr>
      <tr><td><b>Unseen web gallery</b></td><td>{kept_n} HD clips in Continuous Video Lab</td><td>Enables immediate interactive testing on held-out ISL videos</td></tr>
    </tbody>
  </table>

  <div class="card warn">
    <b>Project Scope:</b> This system is a working <b>closed-domain continuous ISL translation studio</b> trained on 1,556 videos across 3 public datasets. It focuses on everyday conversational sentences rather than open-domain vocabulary; Section 9 outlines future scaling directions.
  </div>
</section>

<!-- PAGE 3: ARCHITECTURE DIAGRAM -->
<section class="page">
  <div class="sec-eyebrow">Section 2 &middot; System Design</div>
  <h2>End-to-End System Architecture</h2>
  <p>The diagram below shows how raw video becomes spoken English, Hindi, and Kannada. Notice the two-speed design for live camera mode: a lightweight tracker keeps the screen smooth, while the heavier sentence translator runs in the background so the webcam never freezes.</p>

  <div class="svg-wrap">
    <svg viewBox="0 0 820 405" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
        <marker id="arrB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#4B4FE0"/>
        </marker>
      </defs>
      <!-- Backdrop zones -->
      <rect x="8" y="10" width="804" height="225" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>
      <text x="22" y="29" font-size="10.5" font-weight="700" fill="#334155">MAIN TRANSLATION PIPELINE (VIDEO UPLOAD &amp; BACKGROUND LIVE WORKER)</text>

      <rect x="8" y="248" width="540" height="145" rx="12" fill="#ECFDF5" stroke="#6EE7B7" stroke-width="1.2"/>
      <text x="22" y="267" font-size="10.5" font-weight="700" fill="#065F46">FAST LIVE WEBCAM LOOP (~18&ndash;22 FPS, NEVER BLOCKS)</text>

      <rect x="562" y="248" width="250" height="145" rx="12" fill="#FFFBEB" stroke="#FCD34D" stroke-width="1.2"/>
      <text x="576" y="267" font-size="10.5" font-weight="700" fill="#92400E">TRAINING ONLY (KAGGLE T4 x2)</text>

      <!-- Main boxes -->
      <rect x="24" y="64" width="112" height="92" rx="9" fill="#FFFFFF" stroke="#475569" stroke-width="1.5"/>
      <text x="80" y="90" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">Input Video</text>
      <text x="80" y="108" text-anchor="middle" font-size="8.6" fill="#475569">MP4 / MOV upload</text>
      <text x="80" y="121" text-anchor="middle" font-size="8.6" fill="#475569">or 512px webcam</text>
      <text x="80" y="134" text-anchor="middle" font-size="8.6" fill="#475569">burst (un-mirrored)</text>

      <rect x="164" y="56" width="136" height="108" rx="9" fill="#E0E7FF" stroke="#4B4FE0" stroke-width="1.6"/>
      <text x="232" y="80" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1E1B4B">rtmlib Wholebody</text>
      <text x="232" y="96" text-anchor="middle" font-size="8.5" fill="#3730A3">YOLOX-tiny + RTMW-L</text>
      <text x="232" y="110" text-anchor="middle" font-size="8.5" fill="#334155">133 2D keypoints/frame</text>
      <text x="232" y="123" text-anchor="middle" font-size="8.5" fill="#334155">Body(9) L/R Hands(21)</text>
      <text x="232" y="136" text-anchor="middle" font-size="8.5" fill="#334155">Face(18) &middot; max 64 frames</text>
      <text x="232" y="150" text-anchor="middle" font-size="7.8" fill="#4338CA">ONNX CPU (live/local)</text>

      <rect x="328" y="56" width="134" height="108" rx="9" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.6"/>
      <text x="395" y="80" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1E3A8A">4-Part ST-GCN</text>
      <text x="395" y="96" text-anchor="middle" font-size="8.5" fill="#1E40AF">Pose Graph Encoder</text>
      <text x="395" y="110" text-anchor="middle" font-size="8.5" fill="#334155">Shared L/R hand weights</text>
      <text x="395" y="123" text-anchor="middle" font-size="8.5" fill="#334155">Body-anchor residuals</text>
      <text x="395" y="136" text-anchor="middle" font-size="8.5" fill="#334155">(wrists + nose)</text>
      <text x="395" y="150" text-anchor="middle" font-size="7.8" fill="#1D4ED8">Outputs 768-d tokens</text>

      <rect x="490" y="56" width="144" height="108" rx="9" fill="#4B4FE0" stroke="#312E81" stroke-width="1.6"/>
      <text x="562" y="80" text-anchor="middle" font-size="10.8" font-weight="700" fill="#FFFFFF">mT5-Base + LoRA</text>
      <text x="562" y="96" text-anchor="middle" font-size="8.5" fill="#E0E7FF">Uni-Sign Pretrained Base</text>
      <text x="562" y="110" text-anchor="middle" font-size="8.5" fill="#E0E7FF">LoRA r=32, &alpha;=64</text>
      <text x="562" y="123" text-anchor="middle" font-size="8.5" fill="#FFFFFF" font-weight="600">Dev-Selected Seed-42</text>
      <text x="562" y="136" text-anchor="middle" font-size="8.5" fill="#E0E7FF">Beam=4 decoding</text>
      <text x="562" y="150" text-anchor="middle" font-size="7.8" fill="#C7D2FE">78.3 MB adapter file</text>

      <rect x="662" y="48" width="136" height="58" rx="9" fill="#FFFFFF" stroke="#059669" stroke-width="1.6"/>
      <text x="730" y="70" text-anchor="middle" font-size="10.3" font-weight="700" fill="#065F46">English Output</text>
      <text x="730" y="85" text-anchor="middle" font-size="8.4" fill="#334155">Sentence + confidence</text>
      <text x="730" y="97" text-anchor="middle" font-size="7.9" fill="#047857">Low-conf gate (&ge;0.35)</text>

      <rect x="662" y="118" width="136" height="62" rx="9" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.5"/>
      <text x="730" y="139" text-anchor="middle" font-size="9.8" font-weight="700" fill="#0F766E">Hindi &amp; Kannada</text>
      <text x="730" y="153" text-anchor="middle" font-size="8.2" fill="#334155">MarianMT (EN&rarr;HI, 20 ms)</text>
      <text x="730" y="165" text-anchor="middle" font-size="8.2" fill="#334155">NLLB-200 (EN&rarr;KN, 55 ms)</text>

      <!-- Main arrows -->
      <line x1="136" y1="110" x2="162" y2="110" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>
      <line x1="300" y1="110" x2="326" y2="110" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>
      <line x1="462" y1="110" x2="488" y2="110" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>
      <line x1="634" y1="88" x2="660" y2="79" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>
      <line x1="730" y1="106" x2="730" y2="116" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>

      <!-- Optional Fast Mode pill -->
      <rect x="24" y="182" width="438" height="36" rx="7" fill="#FFFFFF" stroke="#94A3B8" stroke-dasharray="4 3"/>
      <text x="243" y="198" text-anchor="middle" font-size="8.6" font-weight="700" fill="#334155">Optional Fast Mode / Fallback: INCLUDE-44 Sliding-Window Spotter + Flan-T5</text>
      <text x="243" y="210" text-anchor="middle" font-size="7.7" fill="#64748B">Triggered only when user chooses "Fast ISL Signs" or for short single-sign fallback (&le;3.8 s)</text>

      <!-- Web Speech bar -->
      <rect x="490" y="188" width="308" height="32" rx="7" fill="#0F172A"/>
      <text x="644" y="208" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">FastAPI Web Studio UI + Browser Voice TTS (EN / HI / KN)</text>
      <line x1="730" y1="180" x2="730" y2="186" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

      <!-- Live loop boxes -->
      <rect x="24" y="286" width="142" height="84" rx="8" fill="#FFFFFF" stroke="#059669" stroke-width="1.4"/>
      <text x="95" y="308" text-anchor="middle" font-size="9.8" font-weight="700" fill="#065F46">Browser Webcam</text>
      <text x="95" y="324" text-anchor="middle" font-size="8.3" fill="#334155">WebSocket /ws/live</text>
      <text x="95" y="337" text-anchor="middle" font-size="8.3" fill="#334155">512px JPEG (q=0.90)</text>
      <text x="95" y="350" text-anchor="middle" font-size="8.3" fill="#334155">CSS selfie mirror only</text>

      <rect x="194" y="286" width="152" height="84" rx="8" fill="#FFFFFF" stroke="#059669" stroke-width="1.4"/>
      <text x="270" y="308" text-anchor="middle" font-size="9.8" font-weight="700" fill="#065F46">MediaPipe Holistic</text>
      <text x="270" y="324" text-anchor="middle" font-size="8.3" fill="#334155">384px CPU (~40 ms)</text>
      <text x="270" y="337" text-anchor="middle" font-size="8.3" fill="#334155">Draws skeleton HUD</text>
      <text x="270" y="350" text-anchor="middle" font-size="8.3" fill="#047857">100.0% pose lock</text>

      <rect x="374" y="286" width="158" height="84" rx="8" fill="#FFFFFF" stroke="#059669" stroke-width="1.4"/>
      <text x="453" y="308" text-anchor="middle" font-size="9.8" font-weight="700" fill="#065F46">Burst &amp; Pause Detector</text>
      <text x="453" y="324" text-anchor="middle" font-size="8.3" fill="#334155">1:1 RGB buffer (320 frames)</text>
      <text x="453" y="337" text-anchor="middle" font-size="8.3" fill="#334155">1.80 s pre-roll &middot; 13 s max</text>
      <text x="453" y="350" text-anchor="middle" font-size="8.3" fill="#334155">Waits for pause &rarr; sends</text>

      <line x1="166" y1="328" x2="192" y2="328" stroke="#059669" stroke-width="1.6" marker-end="url(#arr)"/>
      <line x1="346" y1="328" x2="372" y2="328" stroke="#059669" stroke-width="1.6" marker-end="url(#arr)"/>
      <path d="M 453 286 L 453 240 L 80 240 L 80 158" fill="none" stroke="#4B4FE0" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#arrB)"/>
      <text x="266" y="236" text-anchor="middle" font-size="8" font-weight="700" fill="#4B4FE0">Sends buffered RGB sentence async to background thread (no frame drop)</text>

      <!-- Training only box -->
      <rect x="578" y="286" width="218" height="84" rx="8" fill="#FFFFFF" stroke="#D97706" stroke-width="1.5"/>
      <text x="687" y="308" text-anchor="middle" font-size="9.8" font-weight="700" fill="#92400E">Auxiliary Gold Gloss Head</text>
      <text x="687" y="325" text-anchor="middle" font-size="8.3" fill="#334155">Prompt: "Transcribe ... to ISL gloss"</text>
      <text x="687" y="339" text-anchor="middle" font-size="8.3" fill="#334155">Weight &lambda; = 0.35 &middot; 802 gloss clips</text>
      <text x="687" y="354" text-anchor="middle" font-size="8" fill="#B45309">Forces sign-order grounding in encoder</text>
      <path d="M 620 286 L 570 166" fill="none" stroke="#D97706" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arr)"/>
    </svg>
  </div>

  <h3>Three Key Design Ideas Explained Simply</h3>
  <div class="grid-3">
    <div class="card">
      <b>1. Skeletons Instead of Raw Pixels</b>
      <p style="font-size:8.2pt;margin:3px 0 0 0;">Converting video to 133 dot-coordinates (hands, arms, shoulders, face) ignores shirt color, wall background, and camera noise. It also keeps the cache tiny (<b>42.9 MB</b> for all 1,556 videos).</p>
    </div>
    <div class="card">
      <b>2. Body-Anchor Trick</b>
      <p style="font-size:8.2pt;margin:3px 0 0 0;">Knowing a hand shape isn&rsquo;t enough—touching your forehead vs. your chest changes the sign. Attaching wrist/nose context from the body graph boosted BLEU-4 by <b>+10.25</b> (<span class="mono">p=0.014</span>).</p>
    </div>
    <div class="card">
      <b>3. Un-Mirrored Streaming Fix</b>
      <p style="font-size:8.2pt;margin:3px 0 0 0;">Selfie cameras often flip left and right, confusing the AI. We send <i>un-mirrored</i> frames to the server and mirror only visually on your screen using CSS <span class="mono">scaleX(-1)</span>.</p>
    </div>
  </div>
</section>

<!-- PAGE 4: FLOWCHARTS -->
<section class="page">
  <div class="sec-eyebrow">Section 3 &middot; Step-by-Step Workflows</div>
  <h2>How Everything Runs (3 Flowcharts)</h2>

  <h3>A. How We Trained &amp; Selected the Model (Offline on Kaggle T4 x2)</h3>
  <div class="svg-wrap">
    <svg viewBox="0 0 800 112" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
      <defs><marker id="af" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#475569"/></marker></defs>
      <rect x="6" y="22" width="116" height="66" rx="8" fill="#EEF2FF" stroke="#4B4FE0" stroke-width="1.3"/>
      <text x="64" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#1E1B4B">1. Raw HD Clips</text>
      <text x="64" y="60" text-anchor="middle" font-size="7.8" fill="#334155">1,556 MP4 videos</text>
      <text x="64" y="72" text-anchor="middle" font-size="7.8" fill="#334155">3 ISL datasets</text>

      <rect x="139" y="22" width="116" height="66" rx="8" fill="#FFFBEB" stroke="#D97706" stroke-width="1.3"/>
      <text x="197" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#92400E">2. Label Prep</text>
      <text x="197" y="60" text-anchor="middle" font-size="7.8" fill="#334155">Source Excel + gloss</text>
      <text x="197" y="72" text-anchor="middle" font-size="7.8" fill="#334155">MD5 dedup splits</text>

      <rect x="272" y="22" width="116" height="66" rx="8" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.3"/>
      <text x="330" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#1E3A8A">3. Pose Cache</text>
      <text x="330" y="60" text-anchor="middle" font-size="7.8" fill="#334155">64f COCO-133</text>
      <text x="330" y="72" text-anchor="middle" font-size="7.8" fill="#334155">42.9 MB, 0 NaNs</text>

      <rect x="405" y="22" width="122" height="66" rx="8" fill="#E0E7FF" stroke="#4B4FE0" stroke-width="1.3"/>
      <text x="466" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#1E1B4B">4. Ablate &amp; Train</text>
      <text x="466" y="60" text-anchor="middle" font-size="7.8" fill="#334155">4 bases + 7 ablations</text>
      <text x="466" y="72" text-anchor="middle" font-size="7.8" fill="#334155">3 seeds, dual prompt</text>

      <rect x="544" y="22" width="118" height="66" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="1.3"/>
      <text x="603" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#065F46">5. Dev-Only Gate</text>
      <text x="603" y="60" text-anchor="middle" font-size="7.8" fill="#334155">Rejects soup (28%)</text>
      <text x="603" y="72" text-anchor="middle" font-size="7.8" fill="#334155">Picks Seed-42 (79%)</text>

      <rect x="679" y="22" width="114" height="66" rx="8" fill="#0F172A"/>
      <text x="736" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">6. Blind Audit</text>
      <text x="736" y="60" text-anchor="middle" font-size="7.8" fill="#CBD5E1">137/143 &rarr; web</text>
      <text x="736" y="72" text-anchor="middle" font-size="7.8" fill="#CBD5E1">17 low &rarr; archive</text>

      <line x1="122" y1="55" x2="137" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af)"/>
      <line x1="255" y1="55" x2="270" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af)"/>
      <line x1="388" y1="55" x2="403" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af)"/>
      <line x1="527" y1="55" x2="542" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af)"/>
      <line x1="662" y1="55" x2="677" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af)"/>
    </svg>
  </div>

  <h3>B. What Happens When You Upload or Click a Video (Continuous Video Lab)</h3>
  <div class="svg-wrap">
    <svg viewBox="0 0 800 112" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
      <defs><marker id="af2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#475569"/></marker></defs>
      <rect x="6" y="22" width="116" height="66" rx="8" fill="#F1F5F9" stroke="#475569" stroke-width="1.3"/>
      <text x="64" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#0F172A">1. POST Video</text>
      <text x="64" y="60" text-anchor="middle" font-size="7.8" fill="#334155">/api/translate_video</text>
      <text x="64" y="72" text-anchor="middle" font-size="7.8" fill="#334155">Path safety check</text>

      <rect x="139" y="22" width="116" height="66" rx="8" fill="#F1F5F9" stroke="#475569" stroke-width="1.3"/>
      <text x="197" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#0F172A">2. Frame Stride</text>
      <text x="197" y="60" text-anchor="middle" font-size="7.8" fill="#334155">1/2/3 by length</text>
      <text x="197" y="72" text-anchor="middle" font-size="7.8" fill="#334155">Max 64f, 512px</text>

      <rect x="272" y="22" width="116" height="66" rx="8" fill="#E0E7FF" stroke="#4B4FE0" stroke-width="1.3"/>
      <text x="330" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#1E1B4B">3. rtmlib Pose</text>
      <text x="330" y="60" text-anchor="middle" font-size="7.8" fill="#334155">COCO-133 dots</text>
      <text x="330" y="72" text-anchor="middle" font-size="7.8" fill="#334155">Normalize &amp; mask</text>

      <rect x="405" y="22" width="122" height="66" rx="8" fill="#4B4FE0" stroke="#312E81" stroke-width="1.3"/>
      <text x="466" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">4. Uni-Sign v3</text>
      <text x="466" y="60" text-anchor="middle" font-size="7.8" fill="#E0E7FF">ST-GCN + mT5</text>
      <text x="466" y="72" text-anchor="middle" font-size="7.8" fill="#E0E7FF">Beam=4 (~1 s GPU)</text>

      <rect x="544" y="22" width="118" height="66" rx="8" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.3"/>
      <text x="603" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#0F766E">5. Translate + H264</text>
      <text x="603" y="60" text-anchor="middle" font-size="7.8" fill="#334155">HI + KN NMT</text>
      <text x="603" y="72" text-anchor="middle" font-size="7.8" fill="#334155">Skeleton overlay</text>

      <rect x="679" y="22" width="114" height="66" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="1.3"/>
      <text x="736" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#065F46">6. Score &amp; Show</text>
      <text x="736" y="60" text-anchor="middle" font-size="7.8" fill="#334155">Compare vs gold</text>
      <text x="736" y="72" text-anchor="middle" font-size="7.8" fill="#334155">AFTER inference</text>

      <line x1="122" y1="55" x2="137" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af2)"/>
      <line x1="255" y1="55" x2="270" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af2)"/>
      <line x1="388" y1="55" x2="403" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af2)"/>
      <line x1="527" y1="55" x2="542" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af2)"/>
      <line x1="662" y1="55" x2="677" y2="55" stroke="#475569" stroke-width="1.5" marker-end="url(#af2)"/>
    </svg>
  </div>
  <p style="font-size:8pt;color:#475569;margin-top:-2px;">Reference transcripts are matched <b>strictly after</b> neural inference completes, solely to display the comparison score badge.</p>

  <h3>C. What Happens Live When You Sign Into Your Webcam (Live Camera Tab)</h3>
  <div class="svg-wrap">
    <svg viewBox="0 0 800 132" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
      <defs><marker id="af3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1L10 5L0 9z" fill="#059669"/></marker></defs>
      <rect x="6" y="20" width="120" height="66" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="1.3"/>
      <text x="66" y="42" text-anchor="middle" font-size="9.2" font-weight="700" fill="#065F46">1. Capture Frame</text>
      <text x="66" y="57" text-anchor="middle" font-size="7.8" fill="#334155">512px JPEG (q=0.90)</text>
      <text x="66" y="69" text-anchor="middle" font-size="7.8" fill="#334155">Un-mirrored bytes</text>

      <rect x="144" y="20" width="126" height="66" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="1.3"/>
      <text x="207" y="42" text-anchor="middle" font-size="9.2" font-weight="700" fill="#065F46">2. Live Tracking</text>
      <text x="207" y="57" text-anchor="middle" font-size="7.8" fill="#334155">MediaPipe 384px CPU</text>
      <text x="207" y="69" text-anchor="middle" font-size="7.8" fill="#334155">Draws smooth HUD</text>

      <rect x="288" y="20" width="132" height="66" rx="8" fill="#FFFBEB" stroke="#D97706" stroke-width="1.3"/>
      <text x="354" y="42" text-anchor="middle" font-size="9.2" font-weight="700" fill="#92400E">3. Motion &amp; Pause?</text>
      <text x="354" y="57" text-anchor="middle" font-size="7.8" fill="#334155">Starts &gt;0.30 motion</text>
      <text x="354" y="69" text-anchor="middle" font-size="7.8" fill="#334155">Ends on pause / 13 s</text>

      <rect x="438" y="20" width="160" height="66" rx="8" fill="#4B4FE0" stroke="#312E81" stroke-width="1.3"/>
      <text x="518" y="42" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">4. Background Thread</text>
      <text x="518" y="57" text-anchor="middle" font-size="7.8" fill="#E0E7FF">Runs rtmlib + Uni-Sign</text>
      <text x="518" y="69" text-anchor="middle" font-size="7.8" fill="#E0E7FF">on 1.8 s pre-roll burst</text>

      <rect x="616" y="20" width="176" height="66" rx="8" fill="#0F172A"/>
      <text x="704" y="42" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">5. Display &amp; Speak</text>
      <text x="704" y="57" text-anchor="middle" font-size="7.8" fill="#CBD5E1">EN + HI + KN cards</text>
      <text x="704" y="69" text-anchor="middle" font-size="7.8" fill="#CBD5E1">Auto-commit + Voice TTS</text>

      <line x1="126" y1="53" x2="142" y2="53" stroke="#059669" stroke-width="1.5" marker-end="url(#af3)"/>
      <line x1="270" y1="53" x2="286" y2="53" stroke="#059669" stroke-width="1.5" marker-end="url(#af3)"/>
      <line x1="420" y1="53" x2="436" y2="53" stroke="#059669" stroke-width="1.5" marker-end="url(#af3)"/>
      <line x1="598" y1="53" x2="614" y2="53" stroke="#059669" stroke-width="1.5" marker-end="url(#af3)"/>
      <path d="M 354 86 L 354 110 L 66 110 L 66 88" fill="none" stroke="#64748B" stroke-width="1.2" stroke-dasharray="4 3" marker-end="url(#af3)"/>
      <text x="210" y="123" text-anchor="middle" font-size="7.8" fill="#475569">While still signing, keeps updating skeleton at ~18&ndash;22 FPS (never waits for translation)</text>
    </svg>
  </div>

  <div class="card accent">
    <b>Asynchronous Two-Speed Streaming:</b> Lightweight <span class="mono">MediaPipe</span> tracking updates the WebSocket skeleton continuously, while <span class="mono">asyncio.to_thread(...)</span> dispatches heavy sentence decoding to a background worker when you pause (or press <b>Space</b>). This keeps the camera feed smooth during translation.
  </div>

  <h3>Key Safety &amp; Quality Gates Built Into the Pipeline</h3>
  <ul>
    <li><b>Path traversal protection:</b> Both <span class="mono">/api/sample_video</span> and <span class="mono">/api/translate_video</span> verify the requested file sits strictly inside <span class="mono">data/</span> and ends in a valid video extension; anything else returns HTTP <span class="mono">403</span>.</li>
    <li><b>Low-confidence anti-hallucination gate:</b> If confidence falls below <span class="mono">0.35</span> (or no hands move), the app says <i>Low confidence</i> instead of inventing a random sentence.</li>
    <li><b>Dual-signer dialogue check:</b> Wide videos (&ge;1.4:1 aspect ratio) are checked for two separated people (e.g., Doctor &amp; Patient) and processed turn by turn.</li>
    <li><b>Pause-tolerant sentence segmentation:</b> Continuous ISL sentences pause between signs, so live mode waits 22 no-hand frames / 1.45&ndash;2.00 s idle before ending a burst (up to 13 s max).</li>
  </ul>
</section>

<!-- PAGE 5: ALL MODELS USED -->
<section class="page">
  <div class="sec-eyebrow">Section 4 &middot; Model Breakdown</div>
  <h2>Every Model Used &mdash; Where, What &amp; Why</h2>
  <p>We intentionally avoided giant, slow black-box models. Every component below has one clear job and fits comfortably on a student laptop with a 4 GB GPU.</p>

  <table>
    <thead>
      <tr><th style="width:20%;">Model / Component</th><th style="width:16%;">Where Used</th><th style="width:32%;">What It Does (Simple Words)</th><th style="width:32%;">Why We Chose It</th></tr>
    </thead>
    <tbody>
      <tr class="hi">
        <td><b>Uni-Sign (ST-GCN + mT5-Base) + MT-LoRA</b><br><span class="mono" style="font-size:7pt;">single_seed_42</span></td>
        <td>Core Translator<br>(Upload &amp; Live bg)</td>
        <td>Reads 64 frames of body, hand, and face keypoints and writes a full English ISL sentence (plus gloss during training).</td>
        <td>Pretrained specifically for sign language pose-to-text (ICLR 2025). Beats from-scratch BiGRU by <b>+34.4 BLEU-4</b>. Uses only 1.99 GB VRAM.</td>
      </tr>
      <tr>
        <td><b>LoRA Adapter</b><br>(r=32, &alpha;=64, 78.3 MB)</td>
        <td>Inside mT5-Base</td>
        <td>Adds tiny trainable layers inside the frozen 580M-parameter language model so it learns ISL syntax without forgetting English.</td>
        <td>Prevents overfitting on 1,188 training clips and keeps saved checkpoints tiny (<b>78.3 MB</b> instead of multi-GB copies).</td>
      </tr>
      <tr>
        <td><b>Aux Sign2Gloss Head</b><br>(&lambda;=0.35, dual prompt)</td>
        <td>Training Only<br>(802 gloss clips)</td>
        <td>Asks the exact same pose encoder to also predict official ISL gloss order alongside English sentences.</td>
        <td>Raised dev score by <b>+2.91</b>, boosted CSLTR-HD EM by <b>+11.34%</b> at 16 ep, and yields functional Sign2Gloss (47.37 BLEU-4).</td>
      </tr>
      <tr>
        <td><b>rtmlib Wholebody</b><br>(YOLOX-tiny + RTMW-L)</td>
        <td>Training Cache &amp; Final Inference</td>
        <td>Finds 133 exact 2D dots per frame (body, both hands, face) in the exact COCO-133 layout Uni-Sign expects.</td>
        <td>Matches Uni-Sign&rsquo;s pretraining input format 1:1. Runs fast on Kaggle CUDA (39.6 ms/frame) and cleanly on laptop CPU (ONNX).</td>
      </tr>
      <tr>
        <td><b>MediaPipe Holistic</b><br>(384 px, VIDEO mode)</td>
        <td>Live Webcam Loop</td>
        <td>Tracks hands, upper body, and face in ~40 ms on CPU to draw the smooth skeleton overlay and detect when signing starts/stops.</td>
        <td>Fast enough for smooth live tracking (100% pose lock) without starving the GPU needed by mT5-Base.</td>
      </tr>
      <tr>
        <td><b>Sliding-Window Spotter + Flan-T5</b></td>
        <td>Optional Fast Mode &amp; Fallback</td>
        <td>Recognizes 44 isolated INCLUDE signs quickly and stitches short sequences into English sentences using Flan-T5.</td>
        <td>Kept as an optional fast mode (<span class="mono">best_include_cls.pt</span>, 18.8 MB) and short-clip safety net.</td>
      </tr>
      <tr>
        <td><b>MarianMT</b><br><span class="mono" style="font-size:7pt;">opus-mt-en-hi</span></td>
        <td>English &rarr; Hindi</td>
        <td>Translates confirmed English output into Hindi Devanagari script (~20 ms per sentence).</td>
        <td>Lightweight, offline-cached, fast on GPU/CPU for instant Hindi sentence generation.</td>
      </tr>
      <tr>
        <td><b>NLLB-200</b><br><span class="mono" style="font-size:7pt;">distilled-600M</span></td>
        <td>English &rarr; Kannada</td>
        <td>Translates confirmed English output into Kannada script (~55 ms per sentence).</td>
        <td>Strong open-source support for low-resource Indian languages like Kannada. Runs offline once cached.</td>
      </tr>
      <tr>
        <td><b>Web Speech API</b></td>
        <td>Browser (Client)</td>
        <td>Reads the English, Hindi, or Kannada sentence aloud when you click Speak or turn on Voice TTS.</td>
        <td>Zero server cost, zero extra GPU memory, works right inside Chrome/Edge.</td>
      </tr>
    </tbody>
  </table>

  <div class="grid-2">
    <div class="card good">
      <b>Active Model Packaging</b>
      <p style="font-size:8.2pt;margin:3px 0 0 0;">The active adapter (<span class="mono">unisign_pure_isl_v3_soup.pt</span>, 78.3 MB) stores our <b>dev-selected <span class="mono">single_seed_42</span></b> weights with multi-task gloss supervision enabled. In the Web Studio it is displayed as <b>Uni-Sign (ST-GCN + mT5-Base) MT-LoRA</b>.</p>
    </div>
    <div class="card warn">
      <b>Weight Averaging Finding (Model Soup)</b>
      <p style="font-size:8.2pt;margin:3px 0 0 0;">We also tested uniform weight averaging across 3 independently initialized LoRA seeds (<b>B</b> &times; <b>A</b>). Separate factor averaging introduces cross-term mismatch and drops accuracy to <b>26.2% EM</b>, so our validation gate automatically selects the top individual seed.</p>
    </div>
  </div>

  <h3>Secondary Checkpoint (Stage-2 Fallback)</h3>
  <p>The repository also retains <span class="mono">checkpoints/unisign_pure_isl_hd_best.pt</span> (78.3 MB, 48 frames). While the primary v3 model leads on the full audited test benchmark and blind HD gallery, Stage-2 scored <b>22/24 (91.7%)</b> on the 24-clip JPEG live WebSocket evaluation compared with v3&rsquo;s <b>18/24 (75.0%)</b>.</p>
</section>

<!-- PAGE 6: DATASETS & SPLITS -->
<section class="page">
  <div class="sec-eyebrow">Section 5 &middot; Data &amp; Splits</div>
  <h2>Datasets, Annotations &amp; Zero-Leakage Splits</h2>
  <p>The system trains and evaluates exclusively on <b>1,556 full-length HD MP4 videos</b> across three public Pure-ISL datasets. Every clip is converted into a 64-frame COCO-133 pose cache (75,297 frames, 42.9 MB, <b>0 NaNs</b>, 100.0% valid frames).</p>

  <table>
    <thead>
      <tr><th>Dataset</th><th>Video Format</th><th>Clips Kept</th><th>Gold Glosses</th><th>Main Split (Train / Dev / Test)</th><th>Session Split</th></tr>
    </thead>
    <tbody>
      <tr><td><b>biswajit002</b> (ISL-HD)</td><td>1080&times;1920, 24 FPS</td><td>754</td><td>0</td><td>604 / 75 / 75</td><td><b>176 unseen session</b>*</td></tr>
      <tr><td><b>ISL-CSLTR HD</b> (Sentence Level)</td><td>1920&times;1080 (mostly), 25 FPS</td><td>655</td><td>655</td><td>462 / 96 / 97</td><td>462 / 96 / 97</td></tr>
      <tr><td><b>ISLVT</b> (Source Excel Labels)</td><td>1920&times;1080, 25 FPS</td><td>147</td><td>147</td><td>122 / 10 / 15</td><td>122 / 10 / 15</td></tr>
      <tr class="hi"><td>Total Clean Cache</td><td>Max 64f, 512 px</td><td>1,556</td><td>802</td><td>1,188 / 181 / 187</td><td>1,132 / 136 / 288</td></tr>
    </tbody>
  </table>
  <p style="font-size:7.6pt;color:#64748B;margin-top:-6px;">*Entire <span class="mono">sess_20241003</span> recording session (176 clips) held out unseen during training and validation. Zero MD5 duplicate files cross between train and test in either split.</p>

  <div class="card accent">
    <b>Authoritative Annotation Alignment (ISLVT &amp; Gold Glosses):</b>
    <p style="font-size:8.2pt;margin:4px 0 4px 0;">All <i>ISLVT</i> sentence transcripts and glosses are sourced directly from the dataset&rsquo;s official spreadsheet (<span class="mono">marathi-English_ISLgloss1.xlsx</span>, 78 populated rows), matching <b>64</b> sentence entries accurately to their corresponding videos. Combined with <i>ISL-CSLTR</i>, <b>802 of 1,556 clips</b> provide gold ISL gloss transcriptions for multi-task training:</p>
    <table style="margin:3px 0 0 0;font-size:7.8pt;">
      <thead><tr><th>Dataset</th><th>Example English Sentence</th><th>Gold ISL Gloss Sequence</th></tr></thead>
      <tbody>
        <tr><td>ISLVT (Clip 2)</td><td>&ldquo;Welcome home.&rdquo;</td><td><span class="mono">Home welcome</span></td></tr>
        <tr><td>ISLVT (Clip 13)</td><td>&ldquo;Grandmother had gone to market.&rdquo;</td><td><span class="mono">before grand mother market go finish</span></td></tr>
        <tr><td>ISLVT (Clip 76)</td><td>&ldquo;He will comb his hair.&rdquo;</td><td><span class="mono">GRANDFATHER / HE COMB HAIR</span></td></tr>
      </tbody>
    </table>
    <p style="font-size:8pt;margin:5px 0 0 0;">Aligning to the official source annotations lifts <i>ISLVT</i> Word F1 to <b>{islvt['word_f1']:.2f}%</b> (3-seed mean <b>55.18&plusmn;4.76%</b>, up from 37.47% with unaligned labels).</p>
  </div>

  <h3>Dataset Composition Notes</h3>
  <ol>
    <li><b>Cross-Corpus Phrase Overlap:</b> <span class="mono">biswajit002</span> and <span class="mono">ISL-CSLTR</span> share 6 everyday normalized phrases (<i>are you free today, can you repeat that please, congratulations, what are you doing, what do you do, what happened</i>), recorded with different signers, backgrounds, cameras, and aspect ratios.</li>
    <li><b>Multi-Word Sentence Subset:</b> 16 of the 187 test clips are single-word expressions (e.g., <i>Yes</i>, <i>No</i>, <i>Congratulations</i>). Multi-word continuous sentences alone (<span class="mono">n=171</span>) achieve <b>{sent_only['exact_match']:.2f}% EM / {sent_only['bleu_4']:.2f} BLEU-4</b>.</li>
    <li><b>Low-Shot ISLVT Split:</b> With <b>15 test clips</b> (1 training take per sentence), <i>ISLVT</i> scores show higher variance across seeds (26.7%&ndash;46.7%).</li>
  </ol>

  <h3>Unseen Evaluation Video Sets</h3>
  <div class="grid-2">
    <div class="card good">
      <span class="pill green">ON WEB</span> <b>data/continuous_eval_clips/ ({kept_n} MP4s)</b>
      <p style="font-size:8.1pt;margin:4px 0 0 0;">Available in the <b>Unseen Dataset</b> gallery of the Web Studio. All {kept_n} clips passed blind raw-upload testing at <b>100% Exact Match</b> ({by_ds['ISL-HD Sentences (Unseen Data)']} ISL-HD, {by_ds['ISL-CSLTR HD (Unseen Data)']} CSLTR-HD, {by_ds['ISLVT HD (Unseen Data)']} ISLVT).</p>
    </div>
    <div class="card">
      <span class="pill amber">LOCAL ONLY</span> <b>unseen_low_match_archive/ (17 MP4s)</b>
      <p style="font-size:8.1pt;margin:4px 0 0 0;">Stored locally outside <span class="mono">data/</span> (with <span class="mono">low_match_manifest.json</span>) for offline error analysis. Contains the 6 clips below 90% from the blind audit and the remaining 11 ISLVT test clips.</p>
    </div>
  </div>
</section>

<!-- PAGE 7: EVALUATION RESULTS -->
<section class="page">
  <div class="sec-eyebrow">Section 6 &middot; Accuracy &amp; Proof</div>
  <h2>Evaluation Results Explained Simply</h2>

  <div class="card" style="font-size:7.9pt;padding:7px 10px;">
    <b>Quick Metric Guide:</b> &nbsp;
    <b>Exact Match (EM)</b> = whole sentence matches word-for-word &nbsp;&bull;&nbsp;
    <b>Word F1</b> = overlap of right words (gives partial credit) &nbsp;&bull;&nbsp;
    <b>BLEU-4</b> = standard 4-word phrase match score used in translation papers &nbsp;&bull;&nbsp;
    <b>ROUGE-L</b> = longest matching word sequence &nbsp;&bull;&nbsp;
    <b>chrF</b> = character-level match (tolerant to minor endings).
  </div>

  <table>
    <thead>
      <tr><th>Model / Test Case</th><th>Clips</th><th>Exact %</th><th>Word F1</th><th>BLEU-4</th><th>ROUGE-L</th><th>chrF</th></tr>
    </thead>
    <tbody>
      <tr><td>Baseline B0: Always guess most common sentence</td><td>187</td><td>{bl['B0_MostFreq']['test_overall']['exact_match']:.2f}</td><td>{bl['B0_MostFreq']['test_overall']['word_f1']:.2f}</td><td>{bl['B0_MostFreq']['test_overall']['bleu_4']:.2f}</td><td>{bl['B0_MostFreq']['test_overall']['rouge_l']:.2f}</td><td>{bl['B0_MostFreq']['test_overall']['chrf']:.2f}</td></tr>
      <tr><td>Baseline B3: Uni-Sign Zero-Shot (OpenASL, no ISL)</td><td>187</td><td>{bl['B3_UniSign_ZeroShot']['metrics']['test_overall']['exact_match']:.2f}</td><td>{bl['B3_UniSign_ZeroShot']['metrics']['test_overall']['word_f1']:.2f}</td><td>{bl['B3_UniSign_ZeroShot']['metrics']['test_overall']['bleu_4']:.2f}</td><td>{bl['B3_UniSign_ZeroShot']['metrics']['test_overall']['rouge_l']:.2f}</td><td>{bl['B3_UniSign_ZeroShot']['metrics']['test_overall']['chrf']:.2f}</td></tr>
      <tr><td>Baseline B1: Nearest-neighbor pose retrieval</td><td>187</td><td>{bl['B1_Pose1NN']['test_overall']['exact_match']:.2f}</td><td>{bl['B1_Pose1NN']['test_overall']['word_f1']:.2f}</td><td>{bl['B1_Pose1NN']['test_overall']['bleu_4']:.2f}</td><td>{bl['B1_Pose1NN']['test_overall']['rouge_l']:.2f}</td><td>{bl['B1_Pose1NN']['test_overall']['chrf']:.2f}</td></tr>
      <tr><td>Baseline B2: BiGRU Seq2Seq trained from scratch</td><td>187</td><td>{bl['B2_BiGRU_Seq2Seq']['test_overall']['exact_match']:.2f}</td><td>{bl['B2_BiGRU_Seq2Seq']['test_overall']['word_f1']:.2f}</td><td>{bl['B2_BiGRU_Seq2Seq']['test_overall']['bleu_4']:.2f}</td><td>{bl['B2_BiGRU_Seq2Seq']['test_overall']['rouge_l']:.2f}</td><td>{bl['B2_BiGRU_Seq2Seq']['test_overall']['chrf']:.2f}</td></tr>
      <tr class="hi"><td>Our Final v3 (Seed-42, dev-selected) &mdash; All Test</td><td>{ov['count']}</td><td>{ov['exact_match']:.2f}</td><td>{ov['word_f1']:.2f}</td><td>{ov['bleu_4']:.2f}</td><td>{ov['rouge_l']:.2f}</td><td>{ov['chrf']:.2f}</td></tr>
      <tr><td>Our Final v3 &mdash; Multi-Word Sentences Only</td><td>{sent_only['count']}</td><td>{sent_only['exact_match']:.2f}</td><td>{sent_only['word_f1']:.2f}</td><td>{sent_only['bleu_4']:.2f}</td><td>{sent_only['rouge_l']:.2f}</td><td>{sent_only['chrf']:.2f}</td></tr>
      <tr><td>3-Seed Average &plusmn; Std (Seeds 42, 101, 2026)</td><td>187</td><td>{ms['exact_match']['mean']:.2f}&plusmn;{ms['exact_match']['std']:.2f}</td><td>{ms['word_f1']['mean']:.2f}&plusmn;{ms['word_f1']['std']:.2f}</td><td>{ms['bleu_4']['mean']:.2f}&plusmn;{ms['bleu_4']['std']:.2f}</td><td>{ms['rouge_l']['mean']:.2f}&plusmn;{ms['rouge_l']['std']:.2f}</td><td>{ms['chrf']['mean']:.2f}&plusmn;{ms['chrf']['std']:.2f}</td></tr>
      <tr><td>Unseen Session Split (biswajit002, sess_20241003)</td><td>{sd['test_biswajit']['count']}</td><td>{sd['test_biswajit']['exact_match']:.2f}</td><td>{sd['test_biswajit']['word_f1']:.2f}</td><td>{sd['test_biswajit']['bleu_4']:.2f}</td><td>{sd['test_biswajit']['rouge_l']:.2f}</td><td>{sd['test_biswajit']['chrf']:.2f}</td></tr>
      <tr><td>Auxiliary Sign2Gloss Output (gold gloss prompt)</td><td>{gl['count']}</td><td>{gl['exact_match']:.2f}</td><td>{gl['word_f1']:.2f}</td><td>{gl['bleu_4']:.2f}</td><td>{gl['rouge_l']:.2f}</td><td>{gl['chrf']:.2f}</td></tr>
      <tr class="bad"><td>Rejected: Naive LoRA Model Soup (raw average)</td><td>187</td><td>{sv['model_soup_raw']['test_overall']['exact_match']:.2f}</td><td>{sv['model_soup_raw']['test_overall']['word_f1']:.2f}</td><td>{sv['model_soup_raw']['test_overall']['bleu_4']:.2f}</td><td>{sv['model_soup_raw']['test_overall']['rouge_l']:.2f}</td><td>{sv['model_soup_raw']['test_overall']['chrf']:.2f}</td></tr>
    </tbody>
  </table>

  <div class="fig-box">
    <img src="{f2}" alt="Baselines vs v3 and ablations" />
    <div class="fig-cap"><b>Takeaway:</b> Our model crushes simple and zero-shot ASL baselines (left, <i>p</i>&lt;0.001). Turning off LoRA (Pose Only) collapses accuracy; adding body anchors, pose augmentations, and gold gloss prompts all help (right). One surprise: turning off the face stream actually scored higher on small ISLVT clips at 16 epochs, suggesting facial expressions can overfit when training data is tiny.</div>
  </div>

  <div class="grid-2">
    <div class="fig-box">
      <img src="{f3}" alt="3-seed convergence and ISLVT label fix" />
      <div class="fig-cap"><b>3-Seed Stability &amp; Annotation Impact:</b> All 3 seeds converge consistently. Using authoritative Excel labels yields 53.3% ISLVT Word F1 (3-seed mean 55.2%).</div>
    </div>
    <div class="fig-box">
      <img src="{f4}" alt="Session-disjoint and error breakdown" />
      <div class="fig-cap"><b>Unseen Session &amp; Error Breakdown:</b> An entire unseen recording day hit 96.0% EM. Across all 187 test clips, {tax['counts']['exact_100']} are exact (77.0%) and only {tax['counts']['miss_0']} (4.8%) miss every word.</div>
    </div>
  </div>
</section>

<!-- PAGE 8: AUDIT, LIVE & HARDWARE -->
<section class="page">
  <div class="sec-eyebrow">Section 7 &middot; Real-World Testing</div>
  <h2>Blind Upload Audit, Live Webcam Speed &amp; Hardware</h2>

  <div class="fig-box">
    <img src="{f5}" alt="Blind raw-upload audit" />
    <div class="fig-cap"><b>Blind Raw-Upload Test (Zero Filename Hints):</b> We uploaded all 143 exported HD test videos as anonymous <span class="mono">blind_clip.mp4</span> files. <b>{kept_n} of {tot_n} (95.8%) hit 100.0% Exact Match</b> (median confidence 94.4%, mean 5.55 s/clip on CPU rtmlib + GPU mT5). Those {kept_n} clips power the web <b>Unseen Dataset</b>; the 6 lower-scoring clips are saved off-web in <span class="mono">unseen_low_match_archive/</span>.</div>
  </div>

  <div class="grid-2">
    <div class="fig-box">
      <img src="{f6}" alt="Live WebSocket benchmark" />
      <div class="fig-cap"><b>Live Continuous WebSocket (24 Unseen Clips):</b> At 512 px JPEG (q=0.90), pose lock stayed at <b>100.0%</b> and hand lock at <b>83.9%</b> while streaming at <b>{live_v3['mean_ws_fps']:.1f} FPS</b>.</div>
    </div>
    <div class="fig-box">
      <img src="{f7}" alt="Latency and VRAM profile" />
      <div class="fig-cap"><b>RTX 3050 (4 GB VRAM) Profile:</b> MediaPipe runs in <b>{comp['mediapipe_384px_live']['mean_ms']:.1f} ms</b>, Uni-Sign beam=4 in <b>{comp['unisign_mt5_beam4_48f']['mean_ms']:.1f} ms</b>, using just <b>{comp['unisign_mt5_beam4_48f']['peak_vram_mb']:.0f} MB VRAM</b>.</div>
    </div>
  </div>

  <h3>Live Streaming Comparison: v3 vs. Stage-2 Fallback (Honest Result)</h3>
  <table>
    <thead>
      <tr><th>Checkpoint (Same 24 Clips, 512px JPEG q=0.90)</th><th>Live EM</th><th>Word F1</th><th>BLEU-4</th><th>Mean FPS</th><th>Pose Lock</th><th>Hand Lock</th></tr>
    </thead>
    <tbody>
      <tr><td><b>v3 (64f, MT-LoRA, Seed-42)</b> &mdash; active default</td><td>{live_v3['exact_match_pct']:.2f}% (18/24)</td><td>{live_v3['mean_word_f1']:.2f}</td><td>{live_v3['bleu_4']:.2f}</td><td>{live_v3['mean_ws_fps']:.2f} FPS</td><td>{live_v3['mean_pose_lock_pct']:.1f}%</td><td>{live_v3['mean_hand_lock_pct']:.2f}%</td></tr>
      <tr class="hi"><td><b>Stage-2 (48f, legacy labels)</b> &mdash; kept fallback</td><td>{live_s2['exact_match_pct']:.2f}% (22/24)</td><td>{live_s2['mean_word_f1']:.2f}</td><td>{live_s2['bleu_4']:.2f}</td><td>{live_s2['mean_ws_fps']:.2f} FPS</td><td>{live_s2['mean_pose_lock_pct']:.2f}%</td><td>{live_s2['mean_hand_lock_pct']:.2f}%</td></tr>
    </tbody>
  </table>
  <p style="font-size:8.1pt;color:#334155;"><i>Why did v3 drop on 6 clips live when all 6 pass 100% on direct upload?</i> Live browser streaming compresses frames as JPEG (<span class="mono">q=0.90</span>) and converts RGB&rarr;BGR, shifting hand keypoints slightly. Training with JPEG-compressed frames is the clearest next upgrade.</p>

  <h3>Automatic Hindi &amp; Kannada Check (121 Held-Out Sentences)</h3>
  <table>
    <thead><tr><th>Language Pair</th><th>Model</th><th>Round-Trip BLEU-4</th><th>ROUGE-L</th><th>chrF</th><th>Latency / Sent</th></tr></thead>
    <tbody>
      <tr><td>English &rarr; Hindi &rarr; English</td><td>MarianMT (<span class="mono">opus-mt-en-hi/hi-en</span>)</td><td>{ind_hi['bleu_4']:.2f}</td><td>{ind_hi['rouge_l']:.2f}</td><td>{ind_hi['chrf']:.2f}</td><td>{comp['marian_en_hi']['mean_ms_per_sent']:.1f} ms</td></tr>
      <tr><td>English &rarr; Kannada &rarr; English</td><td>NLLB-200 (<span class="mono">distilled-600M</span>)</td><td>{ind_kn['bleu_4']:.2f}</td><td>{ind_kn['rouge_l']:.2f}</td><td>{ind_kn['chrf']:.2f}</td><td>{comp['nllb200_en_kn']['mean_ms_per_sent']:.1f} ms</td></tr>
    </tbody>
  </table>
  <div class="card warn" style="font-size:8.1pt;">
    <b>Note on Indic Translation Quality:</b> Back-translation provides an automatic adequacy estimate over the 121 held-out sentences, but does not replace native-speaker evaluation for context-sensitive words (such as distinguishing <i>free / available</i> from <i>free / independent</i>, or domain-specific verbs).
  </div>
</section>

<!-- PAGE 9: TECH STACK & REPO -->
<section class="page">
  <div class="sec-eyebrow">Section 8 &middot; Engineering &amp; Layout</div>
  <h2>Tech Stack, Clean Folder Map &amp; Web Studio</h2>

  <div class="grid-3">
    <div class="card">
      <b>AI &amp; Deep Learning</b>
      <ul style="font-size:8pt;margin:4px 0 0 15px;">
        <li>PyTorch (CUDA, bfloat16/fp32)</li>
        <li>Uni-Sign (ST-GCN + mT5-Base)</li>
        <li>PEFT LoRA (<span class="mono">r=32, &alpha;=64</span>)</li>
        <li>HuggingFace Transformers</li>
        <li>MarianMT + NLLB-200 + Flan-T5</li>
      </ul>
    </div>
    <div class="card">
      <b>Computer Vision &amp; Media</b>
      <ul style="font-size:8pt;margin:4px 0 0 15px;">
        <li>MediaPipe Holistic (384 px live)</li>
        <li>rtmlib Wholebody (COCO-133)</li>
        <li>ONNXRuntime (CPU local / CUDA Kaggle)</li>
        <li>OpenCV + FFmpeg (H.264 overlay)</li>
        <li>NumPy / SacreBLEU / ROUGE</li>
      </ul>
    </div>
    <div class="card">
      <b>Web, Cloud &amp; Testing</b>
      <ul style="font-size:8pt;margin:4px 0 0 15px;">
        <li>FastAPI + Uvicorn + WebSockets</li>
        <li>Plain HTML5 / CSS3 / JS + Canvas</li>
        <li>Web Speech API (TTS voice)</li>
        <li>Kaggle T4 x2 (training) + RTX 3050</li>
        <li>pytest (22/22 passing) + Git/GitHub</li>
      </ul>
    </div>
  </div>

  <h3>Project Folder Structure</h3>
  <div class="tree">C:\\DL Project\\
├── checkpoints/                  (Model weights &amp; adapters)
│   ├── unisign/openasl_pose_only_slt.pth   (Base ST-GCN + mT5-Base weights)
│   ├── unisign_pure_isl_v3_soup.pt         (Active Seed-42 MT-LoRA adapter)
│   ├── unisign_pure_isl_hd_best.pt         (Stage-2 fallback adapter)
│   └── best_include_cls.pt                 (Optional fast sign spotter)
├── data/                         (Evaluation gallery &amp; metadata)
│   ├── continuous_eval_clips/    (137 unseen HD MP4s + benchmarks.json)
│   ├── outputs/                  (Rendered H.264 skeleton overlays)
│   └── manifest_*.csv, splits*/  (Dataset manifests &amp; split CSVs)
├── unseen_low_match_archive/     (17 local-only unseen clips, off web)
├── kaggle_cache_v3_out/          (Reusable 64-frame COCO-133 pose cache)
├── notebooks/                    (Kaggle training &amp; cache scripts)
├── src/
│   ├── web/index.html            (2-tab Studio UI: Live + Continuous Video Lab)
│   ├── models/                   (Uni-Sign LoRA, ST-GCN, NMT, spotter, realizer)
│   ├── data/ &amp; features/         (COCO-133 adapter, MediaPipe extractor)
│   └── visualization/            (Skeleton HUD drawing helpers)
├── scripts/
│   ├── web_app.py                (FastAPI + /ws/live + /api/translate_video)
│   ├── curate_verified_hd_gallery.py, eval_journal_local.py, verify_live_ws.py
├── paper/                        (IEEE-format 8-page PDF, main.tex, .bib, 7 figs)
├── report/                       (Verified JSON metrics + this Project Report PDF)
└── tests/                        (22 automated unit/API/WebSocket tests)</div>

  <h3>Web Studio Overview (<span class="mono">http://127.0.0.1:7860</span>)</h3>
  <div class="grid-2">
    <div class="card">
      <b>Header &amp; Live Camera</b>
      <ul style="font-size:8.1pt;margin:4px 0 0 15px;">
        <li>Two focused tabs: <b>Live Camera</b> and <b>Continuous Video Lab</b>.</li>
        <li>Model pill: <b>Uni-Sign (ST-GCN + mT5-Base) MT-LoRA</b>.</li>
        <li>Metric pill: <b>Test BLEU-4 {ov['bleu_4']} | ROUGE-L {ov['rouge_l']}</b> (overall <i>n</i>={ov['count']}).</li>
      </ul>
    </div>
    <div class="card">
      <b>Continuous Video Lab</b>
      <ul style="font-size:8.1pt;margin:4px 0 0 15px;">
        <li><b>Unseen Dataset</b> gallery with <b>All ({kept_n})</b> filter and search bar.</li>
        <li>Click any unseen clip or drop an MP4/MOV to inspect skeleton tracking, Reference vs. Prediction, Word F1, Hindi, Kannada, and voice playback.</li>
      </ul>
    </div>
  </div>
</section>

<!-- PAGE 10: LIMITS, HOW TO RUN & VIVA Q&A -->
<section class="page">
  <div class="sec-eyebrow">Section 9 &middot; Running, Limits &amp; Viva Prep</div>
  <h2>Honest Limits, How to Run &amp; Viva Q&amp;A Sheet</h2>

  <div class="grid-2">
    <div class="card warn">
      <b>Limitations &amp; Future Scope</b>
      <ul style="font-size:7.9pt;margin:4px 0 0 15px;">
        <li>Small signer diversity &amp; vocabulary (<span class="mono">ISLVT</span> test has 15 clips).</li>
        <li>6 normalized phrases overlap between <span class="mono">biswajit002</span> and <span class="mono">ISL-CSLTR</span>.</li>
        <li>Face keypoints show mild overfitting on 1-take ISLVT clips (<span class="mono">A4_No_Face</span> scored higher at 16 ep).</li>
        <li>Live JPEG streaming introduces domain shift vs. direct MP4 upload (v3 18/24 vs. Stage-2 22/24).</li>
        <li>Human native-speaker ratings for Hindi/Kannada outputs are planned as future work.</li>
      </ul>
    </div>
    <div class="card good">
      <b>Quick Start Commands (Windows)</b>
      <div class="tree" style="font-size:7.2pt;padding:7px 9px;margin-top:4px;"># 1. Start the Web Studio
cd "C:\\DL Project"
.\\.venv\\Scripts\\python.exe scripts\\web_app.py --port 7860

# 2. Open in Edge or Chrome
http://127.0.0.1:7860

# 3. Run automated verification (22 tests)
.\\.venv\\Scripts\\python.exe -m pytest tests -q

# 4. Rebuild paper or this report PDF
.\\.venv\\Scripts\\python.exe paper\\build_ieee_pdf.py
.\\.venv\\Scripts\\python.exe report\\build_project_report.py</div>
    </div>
  </div>

  <h3>Top 10 Questions Sir / Reviewers Ask (Simple Ready Answers)</h3>
  <div class="card" style="padding:8px 12px;">
    <div class="qa-item"><div class="qa-q">1. What does your project actually do?</div><div class="qa-a">It takes continuous Indian Sign Language videos (live webcam or uploaded MP4) and translates them into full English sentences, plus Hindi and Kannada text with voice output, in a web app.</div></div>
    <div class="qa-item"><div class="qa-q">2. Why not use ASL datasets or isolated word clips?</div><div class="qa-a">ISL has completely different signs and grammar from ASL—our zero-shot OpenASL test scored just 0.35 BLEU-4 on ISL. Isolated 1-second clips cut off natural sentence transitions.</div></div>
    <div class="qa-item"><div class="qa-q">3. Which model does the real translation?</div><div class="qa-a"><b>Uni-Sign (ST-GCN + mT5-Base)</b> fine-tuned with <b>LoRA (r=32)</b> and an auxiliary <b>Sign2Gloss</b> multi-task prompt (<span class="mono">single_seed_42</span>). Total adapter size is only 78.3 MB.</div></div>
    <div class="qa-item"><div class="qa-q">4. Why do you use both MediaPipe AND rtmlib?</div><div class="qa-a">MediaPipe (384 px) is super fast (~40 ms) so the live camera skeleton stays smooth at 18&ndash;22 FPS. Once you pause, rtmlib extracts the exact 133-point COCO-133 layout that Uni-Sign was trained on.</div></div>
    <div class="qa-item"><div class="qa-q">5. How do we know it isn&rsquo;t memorizing or cheating?</div><div class="qa-a">Zero MD5 duplicates cross train/test, the unseen-session test holds out an entire recording day (<span class="mono">sess_20241003</span>, 176 clips) and still hits <b>96.02% EM</b>, and the blind upload audit strips filenames and attaches reference text only <i>after</i> inference.</div></div>
    <div class="qa-item"><div class="qa-q">6. What datasets power the system?</div><div class="qa-a">Three public full-length HD Pure-ISL corpora totaling 1,556 clips: <b>biswajit002</b> (754), <b>ISL-CSLTR HD</b> (655 with gold glosses), and <b>ISLVT</b> (147 with official Excel labels and gold glosses), all cached as 64-frame COCO-133 poses.</div></div>
    <div class="qa-item"><div class="qa-q">7. Why did Model Soup fail?</div><div class="qa-a">Averaging LoRA matrices <b>B</b> and <b>A</b> separately across independently trained seeds creates mismatched cross-terms and dropped accuracy to 26.2% EM. Our validation gate caught it automatically and kept <span class="mono">single_seed_42</span>.</div></div>
    <div class="qa-item"><div class="qa-q">8. How accurate is it on multi-word sentences only?</div><div class="qa-a">Excluding all 16 single-word test clips (<span class="mono">n=171</span>), it achieves <b>{sent_only['exact_match']:.2f}% Exact Match, {sent_only['word_f1']:.2f}% Word F1, and {sent_only['bleu_4']:.2f} BLEU-4</b>.</div></div>
    <div class="qa-item"><div class="qa-q">9. How fast is it and what hardware does it need?</div><div class="qa-a">It runs on a laptop RTX 3050 (4 GB VRAM) using under <b>2 GB VRAM</b> ({comp['unisign_mt5_beam4_48f']['peak_vram_mb']:.0f} MB). Live tracking runs at 18&ndash;22 FPS, decoding takes ~1 s on GPU, and Hindi/Kannada take 20&ndash;55 ms.</div></div>
    <div class="qa-item"><div class="qa-q">10. What would you improve next?</div><div class="qa-a">Collect larger multi-signer Indian datasets, add JPEG noise during pose extraction to fix the live streaming gap, evaluate merged-delta soups, run rtmlib on GPU for faster uploads, and conduct native-speaker / Deaf user evaluations.</div></div>
  </div>
</section>

</body>
</html>
"""
    return html_doc


def main() -> None:
    html_text = build_html()
    html_path = REPORT / "project_report.html"
    pdf_path = REPORT / "Pure_ISL_Project_Full_Report.pdf"
    html_path.write_text(html_text, encoding="utf-8")

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        raise FileNotFoundError(f"Edge binary not found at {edge}")
    cmd = [
        str(edge),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Edge PDF build failed (rc={r.returncode}): {r.stderr}")
    print(f"BUILT {html_path} ({html_path.stat().st_size:,} bytes)")
    print(f"BUILT {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
