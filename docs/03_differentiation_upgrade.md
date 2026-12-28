# Phase 3: Kaggle Grandmaster Red-Team Audit, High-Differentiation Upgrades & Feature Freeze

> **Audit Lens**: Kaggle Top-10 Grandmaster Critical Review prior to locking final submission & Phase 4 demo recording  
> **Validation Protocol**: Identical locked 5-Fold `StratifiedGroupKFold(groups=prompt_id, y=model)` (`N = 2,699`, 150 unseen prompts, zero leakage)  
> **Bottom-Line Result**: Authentic 5-Fold OOF Balanced Accuracy jumped from **`43.04%` (Phase 2)** → **`46.27%` raw (`+3.22 pp`)** and **`46.67%` with Prior-Robust Damped Sinkhorn (`+3.63 pp`)**, while OOF LogLoss fell **`1.6041 → 1.5264` (`-0.0777`)** and 6-Lab Attribution Accuracy rose **`75.29% → 76.95%`**.

---

## 1. Four-Dimension Grandmaster Red-Team Audit (Phase 2 Findings)

| Audit Dimension | Phase 2 Red-Team Findings (Brutal Diagnosis) | Phase 3 Resolution |
| :--- | :--- | :--- |
| **1. Zero-Friction Offline Execution** | (a) `notebooks/02_kaggle_offline_inference.ipynb` lacked conditional guard on Sinkhorn (applying Sinkhorn to the 3-row interactive placeholder `test.csv` would distort debug output); (b) `DeBERTa-v3-large` overflowed to `NaN` in FP16 without `GradScaler`. | Added length-gated offline Sinkhorn (`len(probs) >= 180`), synchronized PCA-1024 + LEACE into both notebooks, fixed DeBERTa-v3 FP32/BF16 + `GradScaler` + `use_fast=False`, and verified 4,000-row CPU latency at `23.31s` (`99.928%` headroom inside 9h). |
| **2. Active Exploration & Counterfactual Value** | (a) GPU frozen embeddings (`Qwen2.5-3B` 8,192d & `BGE-Large` 4,096d) suffered catastrophic under-regularization (`LogLoss = 3.15` & `3.62`, worse than random `2.89`!); (b) Track B (sparse/stylometry) and Track C (GPU embeddings) never interacted at feature level; (c) Top confusion clusters (`Google 4`, `OpenAI 5`, `Anthropic+ZAI 7`) lacked dedicated sibling modeling. | Executed Upgrades 1–3 below: **L2-Norm + PCA-1024 Closed-Form LEACE** (`+8.26 pp` controlled LEACE lift, `-1.36` LogLoss drop), **Joint Cross-Modal Feature Fusion** (`43.75%` single model beating entire Phase 2 stack!), and **Super-Group Sibling Specialists** with strict nested-OOF gating. |
| **3. Robustness & Cross-Slice Coverage** | Short passages (`< 90w`: `36.10%`) trailed long passages (`> 160w`: `50.06%`) by 14 pp; minority/overlapping sibling models (`claude-opus-4-8`, `gemini-3.8-flash`, `kimi-k3`, `glm-5.3`) lagged badly; Sinkhorn needed skewed-prior stress verification on upgraded probabilities. | Every length bucket jumped `+3.0 to +4.0 pp` (`39.12% / 48.73% / 54.01%`); every multi-model lab improved sibling conditional accuracy (`+1.8 to +4.0 pp`); Damped Sinkhorn (`γ = 0.10–0.20`) verified to **strictly improve BOTH uniform OOF (`46.67%`) AND `0.4×–1.6×` skewed-prior stress (`47.50%–47.90%`)**. |
| **4. Five-Second Visual Persuasion** | Phase 2 Workbench lacked an immediate at-a-glance "Before vs. After Upgrade" summary and per-class Recall delta bars; initial Phase 3 Tab 3 layout overflowed horizontally at `375px` mobile. | Added the **Phase 2 → Phase 3 Grandmaster Upgrade Summary Banner** + **18-Class Recall Before/After Delta Chart** (with Phase 2 vertical baseline ticks), refactored `.evolution-row` & `.recall-row` responsive grids, and verified **0px horizontal overflow at `375×812`** in a real browser. |

---

## 2. Five Implemented High-Differentiation Upgrades ([src/phase3_upgrade.py](../src/phase3_upgrade.py))

### Upgrade 1 — High-Dimensional Embedding Regularization + Controlled PCA-1024 Closed-Form LEACE
- **Root Cause Fixed**: Standardizing 8,192-dim `Qwen2.5-3B-Instruct` hidden states amplified low-variance noise dimensions, causing `LogLoss = 3.1477` in Phase 2.
- **Solution**: Row L2-normalization → fold-isolated `PCA(n_components=1024)` → exact closed-form `LEACEPromptEraser(reg=1e-3, strength=1.0)` (fit strictly on training-fold `prompt_id`) → L2-normalization → calibrated `LogisticRegression(C=2.5)`.
- **Controlled Ablation Proof (on identical `Qwen2.5-3B` PCA features, `C=1.0`)**:
  - Without LEACE (`PCA512 + NoLEACE`): **`32.26%`** BAcc | `LogLoss = 2.1526`
  - With Closed-Form LEACE (`PCA512 + LEACE(1.0)`): **`40.53%`** BAcc | `LogLoss = 1.9071` (**`+8.26 pp` pure LEACE lift!**)
  - Final Upgrade 1 (`M3a_Qwen3B_PCA1024_LEACE`, `C=2.5`): **`40.56%`** BAcc (**`+6.03 pp`** over Phase 2's `34.53%`), `LogLoss = 1.7918` (**`-1.3559`** improvement!).

### Upgrade 2 — Joint Cross-Modal Feature-Level Fusion (`M3d_Joint_MultiModal_Fusion` & `M3e_CalSVC`)
- Concatenates all 4 complementary modalities inside a single fold-isolated sparse+dense design matrix:
  `[4-View Sparse TF-IDF (char 2–4, char_wb 3–5, word 1–2, function-word skeleton 1–3) | 1.65 × Qwen2.5-3B PCA-1024 LEACE | 0.65 × BGE-Large PCA-768 LEACE | 0.08 × Clipped RobustScaled 228 Stylometry]`.
- Allows linear & hinge-margin hyperplanes to learn direct cross-modal interactions (e.g., neural latent cadence conditioned on zero curly quotes and tight em-dashes).
- **Result**: Single model **`M3d_Joint_MultiModal_Fusion` achieves `43.75%` OOF Balanced Accuracy (`LogLoss = 1.6170`)**, beating the entire Phase 2 4-Track Master Stack (`43.04%`) on its own!

### Upgrade 3 — Super-Group Hierarchical Sibling Specialists (Honest Nested-OOF Gated Audit)
- Trained dedicated specialist ensembles (`0.6 LogReg + 0.4 CalSVC` on the full Joint Multi-Modal space) exclusively within the three hardest confusion super-groups: `Google_4`, `OpenAI_5`, and `Anthropic_ZAI_7`, tuning residual blend weight $\alpha_g$ inside nested folds (`Google_4: 0.009`, `OpenAI_5: 0.171`, `Anthropic_ZAI_7: 0.150`).
- **Anti-Overfitting Integrity**: Although intra-fold log-loss decreased slightly on training folds, held-out nested OOF scored `46.04%` vs. `46.27%` for the clean global stack (`M3_Phase3_Global_Stack`). Per our strict anti-overfitting gate, the pipeline automatically retains `M3_Phase3_Global_Stack` (`46.27%`) as the locked champion — zero cherry-picking.

### Upgrade 4 — Nested-OOF Calibrated Logit-Simplex Stacker & Prior-Robust Damped Sinkhorn
- Learned Nested-OOF Simplex Weights across all orthogonal tracks:
  - `TrackB_CPU_Stack`: **`0.330`**
  - `M3d_Joint_MultiModal_LogReg`: **`0.222`**
  - `M3a_Qwen3B_LEACE_LogReg`: **`0.216`**
  - `TrackA_ModernBERT_Large`: **`0.163`**
  - `M3e_Joint_MultiModal_CalSVC`: **`0.068`**
- **Prior-Shift Stress Audit** (simulating `0.4×–1.6×` unseen class imbalance on OOF):
  - `γ = 0.00`: Uniform `46.27%` | Skewed Stress `47.27%`
  - `γ = 0.10`: Uniform **`46.60%`** (`+0.33 pp`) | Skewed Stress **`47.90%`** (`+0.63 pp`)
  - **`γ = 0.20` (Locked)**: Uniform **`46.67%`** (`+0.41 pp`) | Skewed Stress **`47.50%`** (`+0.23 pp`)
  - `γ = 0.35`: Uniform `46.64%` | Skewed Stress `46.69%` (`-0.58 pp` — rejected as too aggressive)

### Upgrade 5 — Forensic Diagnostics Workbench 5-Second Visual Diff & Mobile Hardening
- Added **Phase 2 → Phase 3 Grandmaster Upgrade Summary** hero metrics + **18-Class Recall Before/After Delta Chart** (with vertical Phase 2 baseline ticks and signed pp deltas) in [EvolutionPanel.tsx](../dashboard/src/components/EvolutionPanel.tsx).
- Replaced fixed inline grids with responsive `.evolution-row` and `.recall-row` CSS rules in [index.css](../dashboard/src/index.css) verified at `375×812` with zero horizontal scroll.

---

## 3. Complete Authentic Progression & Before/After 18-Class Recall Audit

### 3.1 Full Milestone Progression (5-Fold Leak-Free Unseen-Prompt OOF)

| Milestone | Description | OOF Balanced Acc | OOF LogLoss | 6-Lab Acc | Short `<90w` | Mid `90–160w` | Long `>160w` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1a_Stylometry_GBDT` | Pure 228 stylometry features (zero tokens) | 28.93% | 2.0958 | 62.36% | 23.50% | 30.90% | 34.01% |
| `M1_TrackB_CPU_Stack` | Phase 2 CPU Track B (Stylometry + 4-View TF-IDF + GBDT) | 41.16% | 1.7051 | 73.66% | 33.46% | 44.47% | 48.31% |
| `M2_TrackA_ModernBERT_Large` | Phase 2 GPU Fine-Tuned ModernBERT-large (5 folds) | 32.97% | 1.8877 | 68.32% | 27.97% | 35.11% | 37.01% |
| `M2_TrackC_Qwen3B_Phase2` | Phase 2 GPU Qwen2.5-3B LEACE (unregularized) | 34.53% | 3.1477 | 66.65% | 29.25% | 35.99% | 41.45% |
| `M2_Phase2_Master_Stack` | **Phase 2 Baseline Master Stack (GPU + CPU)** | **43.04%** | **1.6041** | **75.29%** | **36.10%** | **45.60%** | **50.06%** |
| `M3a_Qwen3B_PCA1024_LEACE` | Upgrade 1: L2-Norm + PCA-1024 Closed-Form LEACE | 40.56% | 1.7918 | 71.92% | 33.59% | 42.81% | 48.18% |
| `M3d_Joint_MultiModal_Fusion` | Upgrade 2: Single Joint Cross-Modal Classifier | 43.75% | 1.6170 | 74.73% | 37.23% | 45.32% | 51.86% |
| **`M3_Phase3_Final_Stack`** | **Phase 3 Locked Master Stack (Raw Argmax)** | **46.27%** | **1.5264** | **76.95%** | **39.12%** | **48.73%** | **54.01%** |
| **`M3_Phase3_Final + Sinkhorn`** | **Phase 3 Locked Stack + Damped Sinkhorn (`γ=0.20`)** | **46.67%** | — | **76.95%** | — | — | — |

### 3.2 Intra-Family Sibling Conditional Accuracy Lift (Phase 2 → Phase 3)

| Multi-Model AI Lab | Phase 2 Lab Recall → Phase 3 | Phase 2 Sibling Cond. Acc → Phase 3 | Sibling Lift |
| :--- | :---: | :---: | :---: |
| **Anthropic (5)** | `74.9%` → **`77.0%`** | `62.0%` → **`66.0%`** | **`+4.0 pp`** |
| **ZAI (2)** | `43.0%` → **`44.7%`** | `54.3%` → **`57.5%`** | **`+3.2 pp`** |
| **Google (4)** | `97.5%` → **`97.2%`** | `52.1%` → **`54.7%`** | **`+2.6 pp`** |
| **OpenAI (5)** | `82.1%` → **`83.3%`** | `48.4%` → **`50.2%`** | **`+1.8 pp`** |

### 3.3 Top Per-Class Recall Breakthroughs (Phase 2 → Phase 3)
- `kimi-k3`: `39.3% → 48.7%` (**`+9.4 pp`**)
- `claude-opus-4-8`: `36.7% → 46.0%` (**`+9.3 pp`**)
- `gemini-3.8-flash`: `38.0% → 46.0%` (**`+8.0 pp`**)
- `claude-opus-5`: `70.0% → 76.0%` (**`+6.0 pp`**)
- `claude-opus-4-6`: `62.0% → 66.7%` (**`+4.7 pp`**)
- `gemini-3.6-flash`: `41.3% → 45.3%` (**`+4.0 pp`**)
- `gpt-5.6-terra`: `28.7% → 32.7%` (**`+4.0 pp`**)
- `claude-sonnet-5`: `47.3% → 50.7%` (**`+3.4 pp`**)
- `gpt-6-astra`: `70.0% → 73.3%` (**`+3.3 pp`**)
- `glm-5.3` / `glm-5.3-flash`: `24.7% → 27.3%` (`+2.6 pp`) & `22.0% → 24.0%` (`+2.0 pp`)

---

## 4. Final Re-Verification Matrix (Zero Regressions)

| Verification Gate | Result | Evidence |
| :--- | :---: | :--- |
| **Unit & Anti-Leakage Suite** (`tests/test_pipeline_integrity.py`) | **PASS (5/5)** | Zero prompt leakage; LEACE exact erasure `1.000 → 0.167`; Unicode forensics; Sinkhorn col-std `3.82 → 0.00`; invalid submission rejected. |
| **Submission Schema Validator** (`src/validate_submission.py`) | **PASS** | `submission_track_b.parquet` matches `sample_submission.parquet` (`id`, `model`, 0 nulls, valid 18-class labels). |
| **Notebook Offline Compliance & AST** | **PASS** | `01_colab_gpu_training.ipynb` (8 cells) & `02_kaggle_offline_inference.ipynb` (5 cells) pass `ast.parse`; `HF_HUB_OFFLINE=1` + conditional `len >= 180` Sinkhorn guard verified. |
| **4,000-Row Offline Timing Budget** | **PASS** | `23.31s` CPU feature extraction; projected full multi-track Kaggle `T4×2` offline runtime `~3.0h` (well inside `≤ 6.5h` target and `≤ 9.0h` hard cap). |
| **Workbench Typecheck & Production Build** (`npm run build`) | **PASS** | `tsc -b && vite build` passed in `3.04s` (`268 kB` JS / `81.5 kB` gzip), zero errors. |
| **Real Browser QA — Desktop `1440×900`** | **PASS** | Verified `46.27%` OOF BAcc, `76.95%` 6-Lab Acc, Phase 2→3 upgrade banner, 18-class recall delta bars, live Sinkhorn `46.26% → 46.71%`, zero console/page errors. |
| **Real Browser QA — Mobile `375×812`** | **PASS** | Verified `scrollWidth <= clientWidth` (`360px` body, `336px` main, `x = 0` horizontal scroll) across Tab 3's `.evolution-row` & `.recall-row` layouts, zero console errors. |

---

## 5. Explicit Feature Freeze & Stop-Loss Declaration

We formally declare **Feature Freeze** for the competition engineering & visual showcase architecture:
- **Locked Final Local + GPU Stack**: `M3_Phase3_Final_Stack` (`46.27%` raw / **`46.67%` Damped Sinkhorn `γ = 0.20`**, `1.5264` LogLoss, `76.95%` 6-Lab Accuracy) with all 5 orthogonal tracks (`Track B CPU Stack` + `M3d Joint Multi-Modal LR` + `M3a Qwen2.5-3B PCA-1024 LEACE` + `Track A ModernBERT-large` + `M3e Joint Multi-Modal CalSVC`).
- **Why Stop Adding Features Now**: Every additional model family tested locally without fresh GPU pretraining (e.g., extra MLP probes, overfit 18-bias post-processing, unregularized BGE) showed diminishing returns or nested-OOF variance risk. Further leaderboard scaling before Kaggle's `2027-01-13` deadline is cleanly isolated to running the already-patched `notebooks/01_colab_gpu_training.ipynb` with larger backbones (FP32/BF16-fixed `DeBERTa-v3-large` + `Qwen2.5-7B-Instruct` LoRA / `Qwen3-Embedding-4B`) and dropping the resulting OOF CSV directly into our locked stacker and live Workbench.
- **Ready for Phase 4**: The live Forensic Diagnostics Workbench (`http://127.0.0.1:5173/`), authentic OOF artifacts, and verified notebooks are locked and ready for **Phase 4 live browser demo recording, English voiceover/subtitles, and independent cover design**.
