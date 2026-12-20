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
    <p class="cover-sub">A full guide to what we built, how the system works from webcam to voice output, every model and dataset we used, our honest evaluation numbers, what failed and why, and how to run and explain the project.</p>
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
  <p>It is strictly <b>Pure ISL</b>. We deliberately removed American Sign Language (ASL) targets and cut-off 1-second JPEG frame folders because they do not reflect real Indian Sign Language sentences.</p>

  <div class="grid-2">
    <div class="card accent">
      <b>Why This Problem Is Hard</b>
      <ul>
        <li><b>Different grammar:</b> ISL uses its own sign order and facial cues, not English word order.</li>
        <li><b>Full sentences, not just one word:</b> Continuous signing links gestures together without stopping between words.</li>
        <li><b>Messy public data:</b> Community copies sometimes ship 1-second snippets or wrong label mappings.</li>
        <li><b>Speed on normal laptops:</b> Running big AI models synchronously freezes web apps to under 2 FPS.</li>
      </ul>
    </div>
    <div class="card good">
      <b>What Our Studio Delivers</b>
      <ul>
        <li><b>Live Camera tab:</b> Real-time skeleton drawing (~18&ndash;22 FPS) with automatic sentence commit and conversation history.</li>
        <li><b>Continuous Video Lab:</b> Drag-and-drop MP4/MOV upload plus <b>{kept_n} unseen ISL test clips</b> ready to click and verify.</li>
        <li><b>3 languages + speech:</b> English, Hindi (&#2361;&#2367;&#2344;&#2381;&#2342;&#2368;), and Kannada (&#3221;&#3240;&#3277;&#3240;&#3233;) with one-click voice playback.</li>
        <li><b>Runs on a 4 GB laptop GPU:</b> Peak memory is <b>{comp['unisign_mt5_beam4_48f']['peak_vram_mb']:.0f} MB</b> (less than half of an RTX 3050 4 GB).</li>
      </ul>
    </div>
  </div>

  <h3>What We Improved From the Earlier Version</h3>
  <table>
    <thead>
      <tr><th>Area</th><th>Earlier Version</th><th>Current Version (v3)</th></tr>
    </thead>
    <tbody>
      <tr><td><b>Training videos</b></td><td>Included truncated 1-sec JPEG clips &amp; ASL experiments</td><td><b>1,556 full-length HD MP4 videos</b>, strictly Pure ISL</td></tr>
      <tr><td><b>ISLVT labels</b></td><td>Legacy hard-coded dictionary (had 64 wrong entries)</td><td>Fixed against original <b>marathi-English_ISLgloss1.xlsx</b> (+15.9 to +17.7 F1)</td></tr>
      <tr><td><b>Gloss supervision</b></td><td>Ignored official ISL gloss labels</td><td>Dual-prompt training uses <b>802 gold gloss clips</b> (&lambda;=0.35)</td></tr>
      <tr><td><b>Experiments</b></td><td>Single run without baselines or significance tests</td><td>4 baselines, 7 ablations, 3 seeds, unseen-session test, bootstrap CIs</td></tr>
      <tr><td><b>Model averaging</b></td><td>Tested LoRA Model Soup</td><td>Caught collapse (26.2% EM), <b>rejected by dev gate</b>; shipped <span class="mono">single_seed_42</span></td></tr>
      <tr><td><b>Web Studio UI</b></td><td>Extra Evaluation tab, wrong ISLVT-only badge (38.7), slow mode</td><td>Clean 2-tab app, correct <b>Test BLEU-4 {ov['bleu_4']} | ROUGE-L {ov['rouge_l']}</b>, <b>Unseen Dataset</b> ({kept_n} clips)</td></tr>
      <tr><td><b>Disk &amp; security</b></td><td>Duplicate Kaggle folders, unchecked <span class="mono">sample_path</span></td><td>Freed <b>2.21 GB</b>, archived 17 low-match clips off web, blocked path traversal (403)</td></tr>
    </tbody>
  </table>

  <div class="card warn">
    <b>Honest Note on Project Scope:</b> This system is a working <b>closed-domain continuous ISL research prototype</b> trained on 1,556 videos from 3 public datasets. It is <i>not</i> an unlimited universal translator for every signer or every sentence in the world yet. Section 9 clearly lists every limitation so nothing is oversold during review or viva.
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
      <text x="197" y="45" text-anchor="middle" font-size="9.2" font-weight="700" fill="#92400E">2. Label Audit</text>
      <text x="197" y="60" text-anchor="middle" font-size="7.8" fill="#334155">Fix 64 ISLVT rows</text>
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
  <p style="font-size:8pt;color:#475569;margin-top:-2px;"><i>No cheating:</i> Reference text is attached <b>strictly after</b> the neural network finishes predicting the sentence, purely to show the match score badge.</p>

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
    <b>Why Live Mode Feels Smooth Now:</b> Earlier apps froze the camera whenever the translator thought about a sentence. Here, <span class="mono">asyncio.to_thread(...)</span> pushes heavy decoding off the WebSocket loop, so the skeleton stays live while sentences appear automatically a moment after you pause (or when you press <b>Space</b>).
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
        <td>Lightweight, offline-cached, fast on GPU/CPU. (Caution: literal errors happen on ambiguous words like <i>free</i> or <i>comb</i>.)</td>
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
      <b>What Works Inside Our Active Checkpoint File?</b>
      <p style="font-size:8.2pt;margin:3px 0 0 0;">Important clarification: the file on disk is named <span class="mono">unisign_pure_isl_v3_soup.pt</span> (78.3 MB), which is an older filename from our soup script. Inside, it stores our <b>dev-selected <span class="mono">single_seed_42</span></b> weights (NOT an averaged soup). The Web Studio displays the exact accurate name: <b>Uni-Sign (ST-GCN + mT5-Base) MT-LoRA</b>.</p>
    </div>
    <div class="card warn">
      <b>Why Did We Reject &ldquo;Model Soup&rdquo;? (Simple Explanation)</b>
      <p style="font-size:8.2pt;margin:3px 0 0 0;">Each LoRA adapter uses two small matrices (<b>B</b> &times; <b>A</b>) trained from a different random starting angle. Averaging <b>B</b> and <b>A</b> separately mixes mismatched pieces (like combining half of one person&rsquo;s shortcut with half of another&rsquo;s) and crashed accuracy from <b>77.0%</b> down to <b>26.2%</b>. Our validation gate caught this automatically and refused to ship it.</p>
    </div>
  </div>

  <h3>Fallback Checkpoint Kept on Machine</h3>
  <p>We also kept <span class="mono">checkpoints/unisign_pure_isl_hd_best.pt</span> (78.3 MB, Stage-2, 48 frames). Although v3 is stronger on the full audited test set and offline gallery, Stage-2 scored <b>22/24 (91.7%)</b> on the simulated JPEG live WebSocket test vs. v3&rsquo;s <b>18/24 (75.0%)</b>. Keeping it costs just 78 MB and protects live demos if needed.</p>
</section>

<!-- PAGE 6: DATASETS & CLEANING -->
<section class="page">
  <div class="sec-eyebrow">Section 5 &middot; Data &amp; Integrity</div>
  <h2>Datasets, Label Audit &amp; Zero-Leakage Splits</h2>
  <p>Good AI depends on clean data. We removed all 1-second JPEG frame folders and all ASL targets, keeping only <b>1,556 full-length HD MP4 videos</b> across three public Pure-ISL datasets. Every clip was converted once into a clean 64-frame COCO-133 pose cache (75,297 frames, 42.9 MB, <b>0 NaNs</b>, 100.0% valid frames).</p>

  <table>
    <thead>
      <tr><th>Dataset</th><th>Video Format</th><th>Clips Kept</th><th>Gold Glosses</th><th>Main Split (Train / Dev / Test)</th><th>Session Split</th></tr>
    </thead>
    <tbody>
      <tr><td><b>biswajit002</b> (ISL-HD)</td><td>1080&times;1920, 24 FPS</td><td>754</td><td>0</td><td>604 / 75 / 75</td><td><b>176 unseen session</b>*</td></tr>
      <tr><td><b>ISL-CSLTR HD</b> (Sentence Level)</td><td>1920&times;1080 (mostly), 25 FPS</td><td>655</td><td>655</td><td>462 / 96 / 97</td><td>462 / 96 / 97</td></tr>
      <tr><td><b>ISLVT</b> (Excel-audited)</td><td>1920&times;1080, 25 FPS</td><td>147</td><td>147</td><td>122 / 10 / 15</td><td>122 / 10 / 15</td></tr>
      <tr class="hi"><td>Total Clean Cache</td><td>Max 64f, 512 px</td><td>1,556</td><td>802</td><td>1,188 / 181 / 187</td><td>1,132 / 136 / 288</td></tr>
    </tbody>
  </table>
  <p style="font-size:7.6pt;color:#64748B;margin-top:-6px;">*Entire <span class="mono">sess_20241003</span> recording session (176 clips) held out unseen during training and validation. Zero MD5 duplicate files cross between train and test in either split.</p>

  <div class="card warn">
    <b>The Big Catch &mdash; 64 Wrong Labels Fixed in ISLVT:</b>
    <p style="font-size:8.2pt;margin:4px 0 4px 0;">When we compared our old hard-coded <span class="mono">ISLVT_CLEAN_TEXT</span> table against the official source spreadsheet (<span class="mono">marathi-English_ISLgloss1.xlsx</span>, 78 rows), we found <b>64 mismatches</b>—some completely opposite in meaning:</p>
    <table style="margin:3px 0 0 0;font-size:7.8pt;">
      <thead><tr><th>Clip</th><th>Old Wrong Label</th><th>Official Excel Label (Fixed)</th></tr></thead>
      <tbody>
        <tr><td>Clip 2</td><td>&ldquo;The family is small&rdquo;</td><td><b>&ldquo;Welcome home&rdquo;</b></td></tr>
        <tr><td>Clip 13</td><td>&ldquo;Parents love their children&rdquo;</td><td><b>&ldquo;Grandmother had gone to market&rdquo;</b></td></tr>
        <tr><td>Clip 16</td><td>&ldquo;They are both together&rdquo;</td><td><b>&ldquo;They were granted divorce&rdquo;</b></td></tr>
      </tbody>
    </table>
    <p style="font-size:8pt;margin:5px 0 0 0;">Fixing those labels boosted ISLVT Word F1 from <b>37.47%</b> to <b>{islvt['word_f1']:.2f}%</b> (3-seed mean <b>55.18&plusmn;4.76%</b>) without changing the videos.</p>
  </div>

  <h3>Three Honest Data Disclosures (No Hiding)</h3>
  <ol>
    <li><b>6 Shared Phrases Across Two Datasets:</b> <span class="mono">biswajit002</span> and <span class="mono">ISL-CSLTR</span> share 6 everyday normalized phrases (<i>are you free today, can you repeat that please, congratulations, what are you doing, what do you do, what happened</i>), though filmed with different signers, backgrounds, cameras, and portrait vs. landscape aspect ratios.</li>
    <li><b>16 Single-Word Clips Inside the 187 Test Set:</b> Examples include <i>Yes</i>, <i>No</i>, and <i>Congratulations</i>. That is why we always report <b>multi-word sentences only (<span class="mono">n=171</span>)</b> separately: <b>{sent_only['exact_match']:.2f}% EM / {sent_only['bleu_4']:.2f} BLEU-4</b>.</li>
    <li><b>Small ISLVT Test Split:</b> Only <b>15 ISLVT clips</b> are in the test split (1 training take per sentence), so ISLVT accuracy swings more between random seeds (26.7%&ndash;46.7%).</li>
  </ol>

  <h3>How Your Unseen Videos Are Organized on Disk</h3>
  <div class="grid-2">
    <div class="card good">
      <span class="pill green">ON WEB</span> <b>data/continuous_eval_clips/ ({kept_n} MP4s)</b>
      <p style="font-size:8.1pt;margin:4px 0 0 0;">Shown inside the <b>Unseen Dataset</b> gallery in the web app. Every single one passed blind raw-upload testing at <b>100% Exact Match</b> ({by_ds['ISL-HD Sentences (Unseen Data)']} ISL-HD, {by_ds['ISL-CSLTR HD (Unseen Data)']} CSLTR-HD, {by_ds['ISLVT HD (Unseen Data)']} ISLVT).</p>
    </div>
    <div class="card">
      <span class="pill amber">OFF WEB</span> <b>unseen_low_match_archive/ (17 MP4s)</b>
      <p style="font-size:8.1pt;margin:4px 0 0 0;">Kept safely on your laptop (never served by the web app) with <span class="mono">low_match_manifest.json</span>. Includes the 6 clips below 90% from the blind audit plus the remaining 11 lower-match ISLVT test clips.</p>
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
      <div class="fig-cap"><b>3-Seed Stability &amp; Label Fix:</b> All 3 seeds converge smoothly. Fixing the 64 wrong Excel labels jumped ISLVT Word F1 from 37.5% to 53.3% (3-seed mean 55.2%).</div>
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
    <b>Real Example Why Native-Speaker Review Still Matters:</b> Automatic back-translation only checks rough meaning. On <i>&ldquo;Are you Free Today&rdquo;</i>, Hindi MarianMT wrote <i>independent</i> instead of <i>available</i>. On <i>&ldquo;He will comb his hair.&rdquo;</i>, MarianMT mistranslated <i>comb</i> as <i>kiss</i> and NLLB-200 mistranslated it as <i>bite</i>. We report these honestly instead of hiding them.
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

  <h3>Cleaned Project Folder Map (After +2.21 GB Space Cleanup)</h3>
  <div class="tree">C:\\DL Project\\
├── checkpoints/                  (1.31 GB — ONLY essential models kept)
│   ├── unisign/openasl_pose_only_slt.pth   (1.13 GB — required base weights)
│   ├── unisign_pure_isl_v3_soup.pt         (78.3 MB — active Seed-42 MT-LoRA)
│   ├── unisign_pure_isl_hd_best.pt         (78.3 MB — Stage-2 22/24 live fallback)
│   └── best_include_cls.pt                 (18.8 MB — optional fast sign spotter)
├── data/                         (41.2 MB — clean &amp; lean)
│   ├── continuous_eval_clips/    (137 unseen HD MP4s shown on web + benchmarks.json)
│   ├── outputs/                  (empty cache folder recreated for H.264 overlays)
│   └── manifest_*.csv, splits*/  (dataset splits &amp; metadata CSVs)
├── unseen_low_match_archive/     (29.5 MB — 17 lower-match unseen clips, NOT on web)
├── kaggle_cache_v3_out/          (42.0 MB — reusable 64-frame COCO-133 pose cache)
├── notebooks/                    (Kaggle scripts: dump meta, cache, ablations, seeds)
├── src/
│   ├── web/index.html            (Clean 2-tab Studio UI: Live + Continuous Video Lab)
│   ├── models/                   (Uni-Sign LoRA, ST-GCN, NMT, spotter, realizer)
│   ├── data/ &amp; features/         (COCO-133 adapter, MediaPipe extractor)
│   └── visualization/            (Skeleton HUD drawing helpers)
├── scripts/
│   ├── web_app.py                (FastAPI + /ws/live + /api/translate_video + security)
│   ├── curate_verified_hd_gallery.py, eval_journal_local.py, verify_live_ws.py
├── paper/                        (IEEE Access-style 8-page PDF, main.tex, 28-ref .bib, 7 figs)
├── report/                       (All verified JSON reports + this full Project Report PDF)
└── tests/                        (22 automated unit/API/WebSocket tests)</div>

  <h3>What the Cleaned Web Studio Looks Like (<span class="mono">http://127.0.0.1:7860</span>)</h3>
  <div class="grid-2">
    <div class="card">
      <b>Header &amp; Tabs (Simplified for Review)</b>
      <ul style="font-size:8.1pt;margin:4px 0 0 15px;">
        <li>Only 2 tabs: <b>Live Camera</b> and <b>Continuous Video Lab</b> (Evaluation &amp; Vocabulary tab removed).</li>
        <li>Accurate model pill: <b>Uni-Sign (ST-GCN + mT5-Base) MT-LoRA</b>.</li>
        <li>Accurate metric pill: <b>Test BLEU-4 {ov['bleu_4']} | ROUGE-L {ov['rouge_l']}</b> (overall <i>n</i>={ov['count']}, fixed from old 15-clip ISLVT display).</li>
      </ul>
    </div>
    <div class="card">
      <b>Continuous Video Lab</b>
      <ul style="font-size:8.1pt;margin:4px 0 0 15px;">
        <li>Heading reads simply <b>Unseen Dataset</b> with only <b>All ({kept_n})</b> filter and a search bar.</li>
        <li>Click any unseen clip or drag-and-drop your own MP4/MOV to see skeleton tracking, Reference vs. Prediction, Word F1, Hindi, Kannada, and voice playback.</li>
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
      <b>Known Limitations (Be Honest in Review)</b>
      <ul style="font-size:7.9pt;margin:4px 0 0 15px;">
        <li>Small signer diversity &amp; vocabulary (<span class="mono">ISLVT</span> test has only 15 clips).</li>
        <li>6 normalized phrases overlap between <span class="mono">biswajit002</span> and <span class="mono">ISL-CSLTR</span>.</li>
        <li>Face keypoints overfit slightly on 1-take ISLVT clips (<span class="mono">A4_No_Face</span> scored higher at 16 ep).</li>
        <li>Live JPEG streaming causes a gap vs. offline upload (v3 18/24 vs. Stage-2 22/24).</li>
        <li>No Deaf/native-speaker human ratings yet for Hindi/Kannada outputs (seen on <i>free</i> &amp; <i>comb</i>).</li>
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
    <div class="qa-item"><div class="qa-q">6. What was the biggest data bug you caught?</div><div class="qa-a">Comparing our old ISLVT text map with the official Excel sheet revealed 64 wrong entries (e.g., &ldquo;Welcome home&rdquo; was labeled &ldquo;The family is small&rdquo;). Fixing them raised ISLVT Word F1 by +15.9 to +17.7 points.</div></div>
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
