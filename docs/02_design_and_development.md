# Phase 2: Design, Development, Authentic OOF Benchmarks & Forensic Workbench Report

> **Project**: Name That LLM (Kaggle 2027 Code Competition) — **LLM-Forensics Stack**  
> **Validation Protocol**: Locked 5-Fold `StratifiedGroupKFold(groups=prompt_id, y=model)` (`artifacts/folds.parquet`, zero prompt overlap across folds)  
> **Data Authenticity**: 100% of metrics below are computed directly on the official Kaggle dataset (`data/train.csv`: 2,699 passages, 150 unique prompts, 18 models; `data/test.csv` + `data/sample_submission.parquet`).

---

## 1. Authentic Dataset Audit & Forensic Feature Engineering Discoveries

Running [eda_and_splits.py](../src/eda_and_splits.py) directly on `data/train.csv` revealed structural signals that immediately reshaped both our CPU Track B features and our GPU Track A tokenization strategy:

1. **Pure Single-Paragraph Prose (Zero Markdown / Newlines)**: Every passage across all 18 models has `newlines_mean = 0.000` and `bold_md_per_100w = 0.000`. Passage lengths span **36–274 words** (median 101 words, p99 248 words, max 1,900 chars), confirming that `max_length = 512` covers **100.0% of passages with zero truncation**.
2. **Exact Unicode Quote Partition Across AI Labs**:
   - **Anthropic (all 5 models) & ZAI (`glm-5.3`, `glm-5.3-flash`)** emit **0.000 curly quotes/apostrophes (`’ “ ”`)** and rely exclusively on straight ASCII quotes (`1.04–1.76` per 100 words).
   - **OpenAI (all 5 models)** heavily favors curly typography (`0.83–1.18` per 100w) with near-zero straight quotes (`0.000` for `gpt-5.6-sol`, `0.017` for `gpt-5.6-luna`).
3. **Intra-Claude Spaced Em-Dash Signature (` — ` vs. `—`)**:
   - Within Anthropic, **`claude-opus-4-6` (`0.51` spaced em-dashes/passage)** and **`claude-opus-5` (`0.45`)** are the *only* Claude models emitting spaced em-dashes (` — `), whereas `claude-fable-5`, `claude-opus-4-8`, and `claude-sonnet-5` emit **0.00** spaced em-dashes and use tight unspaced em-dashes (`—`) exclusively.
   - Meanwhile, **Google Gemini (all 4 models)** emits virtually zero em-dashes (`0.000–0.009` per 100w), explaining why even CPU-only Track B immediately achieves **96.33% Google Lab Recall**.
4. **Typographic Sentinel Prefix for Neural Backbones (`notebooks/01_colab_gpu_training.ipynb`)**:
   - Standard subword tokenizers (especially SentencePiece in DeBERTa-v3) often normalize curly quotes or collapse spaces around em-dashes. To preserve 100% of these discoveries for Track A & C GPU models, we prepend a deterministic compact header before tokenization:
     ```text
     [TYPO words=118 em_un=2 em_sp=0 curly_ap=1 str_ap=0 curly_dq=1 str_dq=0 semi=1 colon=2]
     ```

### Engineered Feature Families ([stylometry.py](../src/stylometry.py), [leace.py](../src/leace.py), [train_track_b.py](../src/train_track_b.py))
- **228 Explicit Forensic Stylometry Features**: Exact Unicode counts, rates per 100 words, presence flags, curly-vs-straight ratios, spaced-vs-unspaced em-dash ratios, sentence-length rhythm & burstiness (mean, std, CV, skew, opening/closing sentence ratios), lexical diversity (MATTR-35, Yule's K, hapax ratio), morphological suffix rates (Latinate/adverbial/gerund/contraction/passive proxies), punctuation co-occurrences (`, and`, `, which`, `not X but Y`, `rather than`), 69 discourse markers, and 59 LLM lexical tics.
- **4-View Sparse TF-IDF (Fit Strictly Inside Each Training Fold)**:
  1. Case- & Unicode-sensitive raw character n-grams `(2–4)` (`35k` cap)
  2. Word-boundary character n-grams `(3–5)` (`30k` cap)
  3. Punctuation- & Unicode-aware word n-grams `(1–2)` (`25k` cap)
  4. **Content-Masked Function-Word & Punctuation Skeleton `(1–3)`** (`25k` cap) — replaces every content word with coarse case/morphology tags (`w_CW`, `C_LONG`, `w_LY`) while preserving stopwords, punctuation, `SPACED_EMDASH`, `UNSPACED_EMDASH`, and curly/straight quote markers.
- **Closed-Form LEACE Prompt Subspace Erasure ([leace.py](../src/leace.py))**: Implements Belrose et al. (NeurIPS 2023) exact Mahalanobis-minimal oblique projection, mathematically verified in [test_pipeline_integrity.py](../tests/test_pipeline_integrity.py) to drop linear prompt predictability from **`1.000` → `0.167` (exact `1/6` chance)** while requiring **zero `prompt_id` at inference time**.

---

## 2. Authentic 5-Fold Leak-Free Experiment Log (Track B CPU Anchor)

All scores below are measured out-of-fold across all **2,699 passages (150 unseen prompts across 5 folds)** with **zero GPU neural backbones included yet** (random 18-class baseline = `5.56%`):

| Checkpoint | Modality / Architecture | OOF Balanced Acc | OOF LogLoss | 6-Lab Acc | Recall Std | Worst Class (Recall) | Best Class (Recall) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `M1a_Stylometry_GBDT` | Pure 228 stylometry features → HistGBM (zero text tokens) | **28.93%** | 2.0958 | 62.36% | 10.80% | `kimi-k3` (14.7%) | `gemini-3.1-pro` (57.3%) |
| `M1b_Skeleton_TFIDF_LogReg` | 100% topic-masked function-word skeleton TF-IDF → LogReg | **31.15%** | 2.2106 | 66.32% | 13.91% | `claude-fable-5` (11.4%) | `gemini-3.1-pro` (66.7%) |
| `M1g_Hybrid_Sty_Sparse_GBDT` | 228 stylometry + Top-64 LEACE-scrubbed SVD → HistGBM | **31.19%** | 1.9652 | 66.88% | 13.00% | `claude-fable-5` (12.1%) | `gemini-3.1-pro` (64.0%) |
| `M1f_SVD_LEACE_LogReg` | 128-dim SVD (**LEACE-erased**, strength 0.65) + Stylometry → LogReg | **32.30%** | **2.5372** | **67.51%** | **10.79%** | `claude-fable-5` (17.5%) | `gemini-3.1-pro` (54.0%) |
| `M1e_SVD_NoLEACE_LogReg` | 128-dim SVD (raw, no LEACE) + Stylometry → LogReg | **33.04%** | 2.7467 | 67.14% | 11.35% | `claude-fable-5` (15.4%) | `gemini-3.1-pro` (56.7%) |
| `M1d_MultiView_TFIDF_CalSVC` | 4-view sparse TF-IDF + Stylometry → Platt-Calibrated LinearSVC | **38.41%** | 1.9982 | 70.43% | 24.03% | `claude-fable-5` (3.4%) | `gemini-3.1-pro` (84.7%) |
| `M1c_MultiView_TFIDF_LogReg` | 4-view sparse TF-IDF + Stylometry → Multinomial LogReg (`C=5`) | **39.89%** | 1.8034 | 72.25% | 16.64% | `claude-fable-5` (14.8%) | `gemini-3.1-pro` (74.0%) |
| **`M1_TrackB_MetaStacker`** | **Nested-OOF Temp-Calibrated Logit-Simplex Meta-Ensemble** | **41.16%** | **1.7051** | **73.66%** | 18.05% | `glm-5.3-flash` (16.7%) | `gemini-3.1-pro` (80.0%) |
| `M1_TrackB + Sinkhorn (γ=0.20)` | Fold-wise conservative Damped Sinkhorn (`γ=0.20`) | **41.71%** | — | 73.66% | **17.19%** | Improved recall floor | Balanced marginals |
| `M1_TrackB + Sinkhorn (γ=0.35)` | Fold-wise Damped Sinkhorn (`γ=0.35`) | **41.86%** | — | — | — | Caution under prior skew | — |

*Learned Nested-OOF Level-2 Simplex Weights*: `M1c_MultiView_TFIDF_LogReg` (`0.573`) + `M1g_Hybrid_Sty_Sparse_GBDT` (`0.295`) + `M1d_MultiView_TFIDF_CalSVC` (`0.098`) + `M1f_SVD_LEACE_LogReg` (`0.034`).

### Key Scientific & Engineering Findings Caught During Development
1. **Caught & Fixed L-BFGS Early-Exit Bug (`M1b`)**: In our first iteration, setting `tol=2e-3` caused L-BFGS to stop at **`n_iter = 0`** on L2-normalized sparse skeleton features (`0.0556` chance score). Restoring `tol=1e-4` converged in 26 iterations and immediately jumped topic-blind `M1b` to **`31.15%` Balanced Accuracy (`66.32%` lab accuracy)** with every content word masked out.
2. **Low-Variance Stacking vs. Overparameterized Meta-Logistic**: A 108-feature unconstrained Meta-Logistic stacker overfit `N = 2,699` (`38.19%` < single-model `40.34%`). Replacing it with **Nested-OOF Temperature-Calibrated Logit-Simplex Blending** (only 6 scalar weights) lifted OOF Balanced Accuracy to **`41.16%`** (+`1.26 pp` over best single model) and cut LogLoss by `-0.0983` (`1.8034` → `1.7051`).
3. **Honest LEACE Behavior on Low-Dim SVD vs. High-Dim Embeddings**: Applying LEACE to low-dimensional 128-dim SVD features improved **LogLoss (`2.747` → `2.537`)**, **Lab Accuracy (`67.14%` → `67.51%`)**, and **Recall Balance (`11.35%` → `10.79%` std)**, earning positive meta-ensemble weight (`0.034`), while slightly reducing raw argmax BAcc (`-0.74 pp`) because 120 prompt directions consume a large fraction of 128 dimensions. This confirms our architectural decision to deploy LEACE primarily on **high-dimensional (`d = 1024–4096 >> 120`) frozen GPU embeddings in Track C (`notebooks/01_colab_gpu_training.ipynb`)**.
4. **Nested-OOF Post-Processing Discipline**: Unconstrained 18-parameter logit bias optimization overfit nested OOF (`41.16%` → `40.08%`, `-1.07 pp`), so our guardrails automatically disabled it (`use_bias_postprocess: false`). Meanwhile, **conservative Damped Sinkhorn (`γ = 0.10–0.20`)** lifted uniform OOF by **`+0.41 pp` to `+0.56 pp`** while retaining strong skewed-prior stress resilience (`41.26%` at `γ=0.10`, `40.90%` at `γ=0.20` under `0.4×–1.6×` synthetic class imbalance).

---

## 3. Colab Pro GPU & Kaggle Offline Notebooks

To unlock full Top-10 performance (pushing from Track B's 41.2% CPU anchor into the 70–85%+ regime with GPU neural backbones and generative likelihood features), we engineered and AST-verified two paired notebooks ([scripts/build_notebooks.py](../scripts/build_notebooks.py)):

1. **[notebooks/01_colab_gpu_training.ipynb](../notebooks/01_colab_gpu_training.ipynb)** (Google Colab Pro A100 / L4 / T4):
   - Mirrors the **exact** locked 5-fold `StratifiedGroupKFold(prompt_id, seed=42)` split.
   - **Track C**: Multi-layer frozen hidden-state pooling (`BAAI/bge-large-en-v1.5`, `Qwen/Qwen2.5-3B-Instruct`) + Fold-Isolated Closed-Form `LEACEPromptEraser` with automatic Pre-LEACE vs. Post-LEACE audit.
   - **Track D**: Multi-observer causal LM log-probability, entropy, exact token rank, Fast-DetectGPT curvature, and cross-observer NLL affinity deltas (`Qwen/Qwen2.5-3B`, `HuggingFaceTB/SmolLM2-1.7B`, extensible to `Gemma-2-2B` / `Mistral-7B`).
   - **Track A**: 5-fold regularized fine-tuning (`microsoft/deberta-v3-large`, `answerdotai/ModernBERT-large`) with Typographic Sentinel Prefix, 5× Multi-Sample Dropout, Label Smoothing (`0.05`), and BF16/FP16 checkpoint export.
   - Exports `kaggle_offline_bundle/` (for Kaggle Dataset attachment) and `master_4track_oof.csv` (drag-and-drop importable into our local Forensic Diagnostics Workbench!).
2. **[notebooks/02_kaggle_offline_inference.ipynb](../notebooks/02_kaggle_offline_inference.ipynb)** (100% Internet-Disabled Kaggle Code Competition Notebook):
   - Enforces `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1`.
   - Auto-detects mounted GPU bundle datasets while seamlessly running self-contained Track B + LEACE offline fallback.
   - Runs strict `submission.parquet` schema, ID-order, null, and 18-class label assertions before exiting.

---

## 4. Verification, Integrity Testing & Offline Latency Audit

| Verification Suite | Command / Artifact | Result |
| :--- | :--- | :--- |
| **Anti-Leakage & Math Unit Tests** | `python -m tests.test_pipeline_integrity` | **PASS (5/5)**: Zero prompt leakage across 5 folds; LEACE drops prompt accuracy `1.000 → 0.167`; Unicode stylometry exact; Sinkhorn col-sum std `3.82 → 0.00`; invalid submission rejected. |
| **Submission Schema Compliance** | `python -m src.validate_submission artifacts/submission_track_b.parquet` | **PASS**: Exact match with `sample_submission.parquet` (`id`, `model`), 3 rows, 0 nulls, valid labels (`claude-opus-4-8`, `gpt-6-astra`, `gemini-3.1-pro-preview`). |
| **4,000-Row Hidden Test Timing** | `python -m src.benchmark_offline_timing` (`artifacts/offline_timing_benchmark.json`) | **PASS**: 228 stylometry features (`22.67s`) + skeleton (`0.64s`) = **`23.31s` total CPU feature latency** for 4,000 passages (**99.928% headroom** inside Kaggle's 9h / 32,400s limit). |
| **Notebook AST Validation** | `ast.parse` on all code cells | **PASS**: `01_colab_gpu_training.ipynb` (8 code cells) & `02_kaggle_offline_inference.ipynb` (5 code cells) parse cleanly with zero syntax errors. |
| **Workbench Build & Typecheck** | `cd dashboard && npm run build` (`tsc -b && vite build`) | **PASS**: Zero TypeScript or bundler errors (`265 kB` JS / `81 kB` gzip). |
| **Live Browser QA (Desktop & Mobile)** | Verified at `http://127.0.0.1:5173/` (`1440×900` & `375×812`) | **PASS**: Zero console/page errors across all 4 tabs; zero horizontal page overflow at `375px`; interactive passage forensics, radar presets, and fold-wise Sinkhorn simulator (`41.15% → 41.71%`) verified live. |

---

## 5. Interactive Forensic Diagnostics Workbench & Error Findings

Built in [dashboard/](../dashboard/) (React 19 + TypeScript + Vite) using a Daylight Laboratory Blueprint design system (`IBM Plex Sans` + `IBM Plex Mono`, lab-coded categorical palette, accessible single-row `role="tablist"`, container-queried sticky tables, and `accent-color` controls shaped by Modern Web Guidance).

### Top Bottlenecks Diagnosed Directly via the Workbench
1. **Google Lab (`96.3%` Lab Recall, `51.2%` Sibling Conditional Acc)**: Top single confusion pair across the entire dataset is **`gemini-3.8-flash` vs. `gemini-3.7-flash` (49 errors)** and **`gemini-3.6-flash` vs. `gemini-3.7-flash` (29 errors)**. Because all three share nearly identical zero-em-dash formatting, **Track D Multi-Observer LogProbs** and **Track A Deep Encoders** are the decisive unlock.
2. **ZAI (`37.3%` Lab Recall, worst models `glm-5.3-flash` at `16.7%` and `glm-5.3` at `22.0%`)**: Clicking off-diagonal confusion cells reveals ZAI passages are frequently pulled into Anthropic (`claude-fable-5`, `claude-sonnet-5`) because both labs share `0.00` curly quotes + high unspaced em-dash rates.
3. **OpenAI 5.6 Siblings (`79.1%` Lab Recall, `48.7%` Sibling Conditional Acc)**: `gpt-6-astra` separates strongly (`69.3%` recall), while `gpt-5.6-luna / sol / terra` trade errors heavily among themselves.
4. **Passage Length Gradient**: Balanced Accuracy scales monotonically with length (`< 90w`: `33.46%` → `90–160w`: `44.47%` → `> 160w`: `48.31%`), highlighting short passages as a prime target for Phase 3 upgrades (intra-family specialists + high-signal lexical/logprob features).

### Known Limitations & Authentic Colab Pro GPU Integration (Phase 2 Final Update)
- **Local Windows LightGBM Conflict**: `lightgbm 4.7.0` exhibited OpenMP contention on local Windows Python 3.13 + Anaconda, so local Track B uses scikit-learn's native `HistGradientBoostingClassifier` (identical histogram GBDT algorithm, `2.4s/fold`). Linux Colab Pro & Kaggle notebooks run native `LightGBM` cleanly.
- **Authentic Colab Pro GPU Training Results (Pulled from Google Drive & Merged via `src/merge_colab_gpu_oofs.py`)**:
  - `TrackC_Qwen2.5_3B_Instruct_LEACE`: **`34.53%`** OOF BAcc (`LogLoss = 3.1477` — severe under-regularization on 8,192-dim embeddings; prime Phase 3 upgrade target!)
  - `TrackA_ModernBERT_large` (5-fold fine-tuned): **`32.97%`** OOF BAcc (`LogLoss = 1.8877`)
  - `TrackC_bge_large_en_v1_5_LEACE`: **`28.75%`** OOF BAcc (`LogLoss = 3.6188` — also under-regularized on 4,096 dims)
  - `TrackD_MultiObserver_LogProbs` (`Qwen2.5-3B` + `SmolLM2-1.7B`): **`12.97%`** OOF BAcc (`LogLoss = 2.7281`)
  - `TrackA_DeBERTa_v3_large`: Encountered FP16 gradient overflow (`NaN` → `5.56%`); automatically skipped by NaN-safe stacker and permanently fixed in `notebooks/01_colab_gpu_training.ipynb` (FP32/BF16 + `GradScaler` + `use_fast=False`) for Phase 3 retraining.
  - **Combined 4-Track GPU + CPU Master Stack (`M2_Master_4Track_GPU_CPU_Stack`)**:
    - Raw Nested-OOF Balanced Accuracy: **`43.04%`** (**`+1.89 pp`** over CPU Track B `41.16%`)
    - OOF LogLoss: **`1.6041`** (**`-0.1010`** improvement over Track B `1.7051`)
    - 6-Lab Attribution Accuracy: **`75.29%`** (**`+1.63 pp`**)
    - With Fold-wise Damped Sinkhorn (`γ = 0.20`): **`43.64%`** (`γ = 0.35`: **`43.82%`**)
    - Learned Nested-OOF Simplex Weights: `TrackB (0.551)` + `TrackC Qwen2.5-3B LEACE (0.234)` + `TrackA ModernBERT-large (0.214)`
- **Phase 3 Red-Team High-Leverage Targets Identified**:
  1. Re-probe the already-extracted 8,192-dim `emb_Qwen2_5_3B_Instruct.npy` and 4,096-dim `emb_bge_large_en_v1_5.npy` locally with proper high-dimensional regularization ($C \in [10^{-3}, 10^{-1}]$, cosine-whitened LEACE, MLP/Ridge probes) to fix `LogLoss = 3.15/3.62` overfitting.
  2. Joint Multi-Modal Feature Fusion (combining LEACE-erased GPU embeddings + 228 stylometry + sparse TF-IDF + observer logprobs).
  3. Intra-Family Sibling Specialists targeting the Top-5 confusion pairs (`gemini-3.{6,7,8}-flash`, `gpt-5.6-{luna,sol,terra}`, `ZAI vs Anthropic`).
  4. Re-train FP32/BF16-fixed `DeBERTa-v3-large` + stronger 7B–9B backbone (`Qwen2.5-7B-Instruct` LoRA / `Qwen3-Embedding`) on Colab Pro GPU.
