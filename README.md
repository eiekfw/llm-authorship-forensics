# Name That LLM — Authorship Forensics Stack (Kaggle 2027)

[![Demo Video](https://img.shields.io/badge/Demo%20Video-YouTube%201080p-red?logo=youtube)](https://youtu.be/tN8jUhh6p4o)
[![Competition](https://img.shields.io/badge/Kaggle-Name%20That%20LLM%202027-20BEFF?logo=kaggle)](https://www.kaggle.com/competitions/name-that-llm)
[![Offline Compliant](https://img.shields.io/badge/Kaggle%20Code%20Competition-100%25%20Offline%20%E2%89%A49h-0E7C66)](#offline-kaggle-compliance)

![Name That LLM — Authorship Forensics Stack Cover](submission/cover.png)

> **Live Demo Video (1080p, English Voiceover & Subtitles)**: [https://youtu.be/tN8jUhh6p4o](https://youtu.be/tN8jUhh6p4o)

An end-to-end, leak-free, offline-verified **four-track multi-modal authorship attribution pipeline** and interactive **Authorship Forensics Workbench** built for the [Name That LLM (Google LLC × Kaggle)](https://www.kaggle.com/competitions/name-that-llm) Code Competition (identifying which of **18 frontier LLMs across 6 AI labs** generated a short single-paragraph passage on completely unseen prompts, evaluated on **Balanced Accuracy**).

---

## Authentic 5-Fold Unseen-Prompt CV Progression (`N = 2,699`, 150 Prompts)

Every score below is verified strictly out-of-fold via locked **5-Fold `StratifiedGroupKFold(groups=prompt_id, y=model)`** with **zero prompt overlap across folds** (random 18-class baseline = `5.56%`):

| Milestone | Modality / Architecture | OOF Balanced Acc | OOF LogLoss | 6-Lab Acc | Short / Mid / Long BAcc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `M1a_Stylometry_GBDT` | Pure 228 explicit typographic & rhythm features (zero tokens) | `28.93%` | `2.0958` | `62.36%` | `23.5% / 30.9% / 34.0%` |
| `M1_TrackB_CPU_Stack` | Track B: 228 Stylometry + 4-View Sparse TF-IDF + GBDT | `41.16%` | `1.7051` | `73.66%` | `33.5% / 44.5% / 48.3%` |
| `M2_TrackA_ModernBERT` | Track A: Fine-tuned `ModernBERT-large` (5 folds, Colab GPU) | `32.97%` | `1.8877` | `68.32%` | `28.0% / 35.1% / 37.0%` |
| `M2_Phase2_Master_Stack` | Phase 2 Baseline GPU + CPU Stack | `43.04%` | `1.6041` | `75.29%` | `36.1% / 45.6% / 50.1%` |
| `M3a_Qwen3B_PCA1024_LEACE` | L2-Norm + PCA-1024 + **Closed-Form LEACE** (`+8.26 pp` pure LEACE lift) | `40.56%` | `1.7918` | `71.92%` | `33.6% / 42.8% / 48.2%` |
| `M3d_Joint_MultiModal` | Single Joint Cross-Modal Classifier (TF-IDF + LEACE GPU + Stylometry) | `43.75%` | `1.6170` | `74.73%` | `37.2% / 45.3% / 51.9%` |
| **`M3_Phase3_Final_Stack`** | **Locked 5-Track Nested-OOF Calibrated Simplex Ensemble** | **`46.27%`** | **`1.5264`** | **`76.95%`** | **`39.1% / 48.7% / 54.0%`** |
| **`M3_Final + Damped Sinkhorn`** | **Prior-Robust Fold-wise Damped Sinkhorn (`γ = 0.20`)** | **`46.67%`** | — | **`76.95%`** | Skewed stress: **`47.50%`** |
| **`Apex_Cluster_Qwen3B`** | **Cluster-Blind Within-Prompt Residual Centering (`Qwen2.5-3B` frozen, zero `prompt_id`)** | **`55.86%`** | **`1.3283`** | — | Single frozen 3B (`+15.3 pp` vs LEACE!) |
| **`Apex_Hungarian_Solver`** | **Cluster-Blind Prompt Reconstruction (`0.9996` ARI) + Rectangular Hungarian** | **`65.16%`** | — | — | Uneven 30%-drop stress: **`55.08%` (`+8.92 pp`)** |

---

## Key Forensic & Algorithmic Breakthroughs

1. **Unicode Typographic Hard Signals (Zero Normalization Loss)**:
   - Authentic EDA revealed **all 5 Anthropic models and both ZAI models emit `0.000` curly quotes**, whereas OpenAI relies almost exclusively on curly typography (`’ “ ”`).
   - Within Anthropic, **only `claude-opus-4-6` and `claude-opus-5` emit spaced em-dashes (` — `)**, while their siblings use tight dashes (`—`) exclusively.
   - We prepend a deterministic **Typographic Sentinel Prefix** before neural tokenization so SentencePiece/BPE never erases these cues.
2. **Closed-Form LEACE & Cluster-Blind Within-Prompt Residual Centering (`+15.3 pp` Frozen LLM Lift)**:
   - Applying Belrose et al. (NeurIPS 2023) exact Mahalanobis-minimal oblique projection inside each training fold erases linear `prompt_id` directions from `Qwen2.5-3B` hidden states (requiring **zero `prompt_id` at inference time**), jumping standalone OOF Balanced Accuracy from `32.26% → 40.53%` and slashing LogLoss from `3.15 → 1.79`.
   - Reconstructing hidden prompt clusters purely from cosine embeddings achieves **`Prompt-ARI = 0.9996`** strictly blind to `prompt_id`. Subtracting the reconstructed cluster centroid ($x_i - \bar{x}_{C_p}$) boosts a single frozen `Qwen2.5-3B` linear probe to **`55.86%` OOF (`LogLoss = 1.3283`)** and **`64.13%`** with Rectangular Hungarian!
3. **Prior-Safe Within-Cluster Rectangular Hungarian (`+18.90 pp` Verified OOF Lift)**:
   - Unlike global uniform Sinkhorn (which assumes equal class counts across the hidden test set), **Within-Cluster Rectangular Linear Sum Assignment** enforces only the structural constraint *"each model answers each prompt at most once"* ($\le 1$). It lifts Phase 3 OOF from **`46.27% → 65.16%` (`+18.90 pp`)**, and under a brutal 30%-dropped uneven class-skew stress test (`0.45×–0.95×`) STILL lifts OOF **`46.17% → 55.08%` (`+8.92 pp`)**.
4. **Apex-90 Two-Stage QLoRA Multi-Passage Contrastive Group Reader (`notebooks/03` & `04`)**:
   - Feeds 6 same-prompt passages simultaneously into `Qwen3-14B` / `Qwen3-8B` / `Phi-4` with `TypoGuard` prefixes, pre-trained on Section-6 compliant public external corpora (`12,209` verified + `223,840` open pool) and fine-tuned on host `train.csv`, paired with a 100% offline Kaggle `T4×2` inference notebook (`04_kaggle_apex90_gpu_submission.ipynb`).
5. **Interactive Authorship Forensics Workbench (`dashboard/`)**:
   - React 19 + TypeScript + Vite diagnostic instrument featuring a family-grouped 18×18 Confusion Matrix with clickable highlighted error passages, 18-model Stylometry Fingerprint Radar, Phase 2 → Phase 3 OOF & 18-Class Recall diff bars, and a real-time browser Threshold / Logit-Bias / Sinkhorn Counterfactual Lab supporting custom Colab OOF CSV imports.

---

## Repository Structure

```text
├── docs/
│   ├── 01_project_proposal.md         # Competition audit, 6-route evaluation & architecture blueprint
│   ├── 02_design_and_development.md   # Phase 2 authentic OOF benchmarks, EDA & Workbench QA
│   └── 03_differentiation_upgrade.md  # Phase 3 Grandmaster red-team audit & +3.63 pp upgrade report
├── notebooks/
│   ├── 01_colab_gpu_training.ipynb            # Phase 2 Colab Pro GPU training (Tracks A, C, D & Stack)
│   ├── 02_kaggle_offline_inference.ipynb      # Lightweight CPU-only offline submission.parquet notebook (0.393 LB verified)
│   ├── 03_colab_apex90_group_reader_training.ipynb # Apex-90 Colab Pro A100/L4 Two-Stage QLoRA Group Reader (group_size=6)
│   └── 04_kaggle_apex90_gpu_submission.ipynb  # Apex-90 100% Offline Kaggle T4x2 GPU Submission Engine
├── scripts/
│   └── build_apex90_notebooks.py              # Reproducible generator for Apex-90 Colab & Kaggle GPU notebooks
├── src/
│   ├── config.py                              # Official 18 models & 6 AI lab family definitions
│   ├── eda_and_splits.py                      # Forensic typography EDA & leak-free 5-fold CV lock
│   ├── stylometry.py                          # 228 stylometry features & content-masked skeleton extractor
│   ├── leace.py                               # Closed-form LEACE prompt-concept erasure transformer
│   ├── prompt_cluster_solver.py               # Cluster-blind prompt reconstruction (0.9996 ARI) + Residual Centering + Rectangular Hungarian
│   ├── postprocess.py                         # Nested-OOF temperature, logit-bias & Sinkhorn stress testing
│   ├── train_track_b.py                       # 5-fold CPU Track B + LEACE + Stacker + Workbench export
│   ├── merge_colab_gpu_oofs.py                # Colab Pro GPU + CPU 4-Track integration
│   ├── phase3_upgrade.py                      # Phase 3 PCA-LEACE, Joint Multi-Modal & Sibling Specialists
│   ├── benchmark_offline_timing.py            # 4,000-row hidden test latency benchmark (23.31s CPU)
│   └── validate_submission.py                 # Strict submission.parquet compliance checker
├── tests/
│   └── test_pipeline_integrity.py     # 5/5 anti-leakage, LEACE math, stylometry & submission tests
├── dashboard/                         # Interactive Authorship Forensics Workbench (React + TS + Vite)
└── submission/
    ├── demo.mp4                       # 1080p 30 FPS live browser demo with burned English subtitles
    ├── cover.png                      # Independent 1920x1080 scientific blueprint cover artwork
    ├── subtitles.srt                  # Verbatim standalone English SRT subtitles
    ├── voiceover_script.md            # Complete scene-by-scene narration script
    └── video_qa_report.md             # FFprobe specification & 6-frame visual QA report
```

---

## Quick Start & Offline Kaggle Compliance

```bash
# 1. Place official Kaggle train.csv, test.csv, sample_submission.parquet into data/
python -m src.eda_and_splits

# 2. Run 5-fold Track B + LEACE + Stacker (exports authentic OOF & submission.parquet)
python -m src.train_track_b

# 3. Run all 5 integrity tests & 4,000-row offline timing benchmark (23.31s CPU / 99.93% 9h headroom)
python -m tests.test_pipeline_integrity
python -m src.benchmark_offline_timing

# 4. Launch Interactive Authorship Forensics Workbench
cd dashboard && npm install && npm run dev
```

For Kaggle Code Competition submission, upload [notebooks/02_kaggle_offline_inference.ipynb](notebooks/02_kaggle_offline_inference.ipynb) with **Internet Disabled** (optionally attaching the Colab GPU bundle from [notebooks/01_colab_gpu_training.ipynb](notebooks/01_colab_gpu_training.ipynb) as a Kaggle Dataset) to emit a schema-verified `submission.parquet`.
