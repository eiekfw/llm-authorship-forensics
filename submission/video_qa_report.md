# Video, Audio, Subtitle & Cover QA Verification Report

> **Project**: Name That LLM — Authorship Forensics Stack (Kaggle 2027)  
> **Primary Deliverable**: `submission/demo.mp4` (100% live Chromium 1080p capture of the running Authorship Forensics Workbench — zero static-slide stitching)  
> **Overall QA Status**: **PASS (All Specification, Sync, Visual, and Hygiene Gates Verified)**

---

## 1. FFprobe Technical Specification Audit

### 1.1 Demo Video (`submission/demo.mp4`)

| Specification | Target Requirement | Verified `ffprobe` Output | Status |
| :--- | :--- | :--- | :---: |
| **Container / Faststart** | MP4 (`+faststart`) | `mov,mp4,m4a,3gp,3g2,mj2` (`isom`, `moov` moved to front) | **PASS** |
| **Duration** | `90–120 s` | **`114.57 s`** (`00:01:54.57`) | **PASS** |
| **Video Resolution & Aspect** | `1920×1080`, `16:9` | **`1920×1080`**, `SAR 1:1`, `DAR 16:9` | **PASS** |
| **Frame Rate** | `30 FPS` | `r_frame_rate = 30/1`, `avg_frame_rate = 30/1` (`3,437` frames) | **PASS** |
| **Video Codec & Pixel Format** | `H.264` (`yuv420p`) | `h264 (High, Level 4.0)`, `yuv420p`, `progressive`, `1,302 kbps` | **PASS** |
| **Audio Codec & Sample Rate** | `AAC 48 kHz` | `aac (LC)`, **`48000 Hz`**, `stereo (2 ch)`, `192 kbps` | **PASS** |
| **Audio / Video Sync** | Zero drift | Video `114.567 s` vs. Audio `114.557 s` (`Δ = 0.010 s`) | **PASS** |
| **Audio Loudness & Clipping** | Stable, zero clipping | `mean_volume = -18.3 dB`, **`max_volume = -1.3 dB`** (`-16 LUFS` voice norm, `-27 dB` ambient bed) | **PASS** |
| **File Size** | Web/YouTube friendly | `20.50 MB` (`20,500,819 bytes`) | **PASS** |

### 1.2 Independent Cover Artwork (`submission/cover.png`)

| Specification | Target Requirement | Verified `ffprobe` Output | Status |
| :--- | :--- | :--- | :---: |
| **Resolution & Aspect** | `1920×1080` (`16:9`) | **`1920×1080`**, `png`, `rgb24` | **PASS** |
| **Design Independence** | Independent artwork (not video screenshot) | Custom Daylight Scientific Blueprint prism illustration splitting prose into the 6 color-coded AI lab bands (`OpenAI`, `Anthropic`, `Google`, `ZAI`, `Qwen`, `Moonshot`) with letterpress forensic symbols (`—`, `’`, `"`, `;`) | **PASS** |

---

## 2. Iterative 6-Frame Visual QA Inspection

### Pass 1 Defects Caught & Remediated
- **Pass 1 Inspection** caught two real visual issues before sign-off:
  1. Playwright began capturing WebM before initial font/JSON page load completed, leaving ~7.8s of blank white frames at the start and shifting scene cues late.
  2. Default `libass` subtitle scaling (`FontSize=18`, raw BGR hex) produced oversized captions.
- **Remediation Applied**: Automatically detected exact first rendered frame (`t = 7.8s → trim 8.00s`), re-mastered `submission/demo.mp4` with frame-accurate A/V sync, and refined captions to crisp translucent Prussian-navy pill styling (`Segoe UI`, `FontSize=13`, `#102033` ABGR `&H38332010`, `MarginV=20`).

### Pass 2 Final Visual Verification (6 Keyframes Across All 6 Scenes)

| Frame | Timestamp | Live UI Scene Verified | Subtitle & Visual Check | Status |
| :---: | :---: | :--- | :--- | :---: |
| 1 | `00:03` | Opening live Workbench overview (`46.27%` BAcc, `76.95%` 6-Lab Acc, `2,699` OOF passages) | Zero blank frames; crisp typography; legible bottom caption; zero UI chrome | **PASS** |
| 2 | `00:26` | Tab 1: 18×18 Confusion Matrix + Passage Forensic Inspector (`gemini-3.8-flash` vs `gemini-3.7-flash` with inline highlights) | Exact narration-to-UI sync; zero black bars or stretch | **PASS** |
| 3 | `00:46` | Tab 2: Stylometry Fingerprint Radar (`Claude Opus Spaced-Dash Split` active, `Spaced Em-Dash` spike visible) | All 10 radar labels unclipped; raw table aligned cleanly | **PASS** |
| 4 | `01:02` | Tab 3: Phase 2 → Phase 3 Upgrade Summary (`43.04% → 46.27%`, Sinkhorn `46.67%`, LogLoss `1.604 → 1.526`) + 9-checkpoint progression | Sharp legibility; captions match exact spoken narration | **PASS** |
| 5 | `01:28` | Tab 4: Live Counterfactual Threshold & Sinkhorn Lab (`2,699` live OOF recomputation) | Controls unobstructed; crisp slider & delta table contrast | **PASS** |
| 6 | `01:48` | Clean closing Workbench overview (`46.27%` / `76.95%` telemetry) | Smooth return to hero view; clean outro fade | **PASS** |

---

## 3. Centralized Submission Manifest (`submission/`)

- [x] `submission/demo.mp4` — Master 1080p 30 FPS H.264 / AAC 48 kHz live browser demo with burned English subtitles (`114.57 s`, `20.50 MB`)
- [x] `submission/cover.png` — Independent 1920×1080 16:9 scientific blueprint cover artwork
- [x] `submission/subtitles.srt` — Verbatim time-aligned standalone English SRT subtitle file
- [x] `submission/voiceover_script.md` — Complete scene-by-scene English narration script
- [x] `submission/video_qa_report.md` — This technical QA report & final sign-off checklist

---

## 4. Recommended GitHub Repository Name & Demo Video Titles

### Recommended GitHub Repository Name
- **`llm-authorship-forensics`** *(short, memorable, English kebab-case; alternative: `name-that-llm-forensics`)*

### Recommended English Demo Video Titles (Strictly < 100 Characters, YouTube-Compliant)
1. **`Name That LLM: Authorship Forensics Stack for 18 Frontier Models (LEACE + Multi-Modal)`** *(86 chars)*
2. **`Identifying 18 Frontier LLMs with Closed-Form LEACE & Stylometry | Kaggle 2027 Demo`** *(83 chars)*
3. **`Authorship Forensics Workbench: Uncovering Hidden Fingerprints Across 18 Frontier LLMs`** *(86 chars)*

---

## 5. Final Sign-Off Checklist
- [x] 100% live browser recording of authentic OOF metrics (`46.27%` raw / `46.67%` Sinkhorn across 2,699 passages) — zero fabricated data or static screenshot slides
- [x] English voiceover (`en-US-AndrewNeural`), verbatim burned + standalone `subtitles.srt`, subtle non-intrusive ambient audio
- [x] `ffprobe` verified (`1920×1080`, `16:9`, `30 FPS`, `H.264`, `AAC 48 kHz`, `114.57 s`, peak `-1.3 dB`)
- [x] 6-frame visual inspection passed after remediation of initial load offset and subtitle styling
- [x] Independent `1920×1080` `cover.png` verified visually and via `ffprobe`
- [x] Repository cleaned of temporary files, ready for GitHub push & final submission
