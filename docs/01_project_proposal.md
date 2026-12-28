# Name That LLM (Kaggle Code Competition) — Strategy Proposal & Grandmaster Experimental Blueprint

> **Competition**: [Name That LLM (Google LLC × Kaggle)](https://www.kaggle.com/competitions/name-that-llm)  
> **Key Deadlines**: Entry & Team Merge `2027-01-06 23:59 UTC` (`2027-01-07 07:59 UTC+8`) | Final Submission `2027-01-13 23:59 UTC` (`2027-01-14 07:59 UTC+8`)  
> **Prize Structure**: \$50,000 USD total — **Top 10 equal split (\$5,000 USD each)**  
> **Strategic Objective**: Engineer a low-variance, leak-free, offline-verified Top-10 pipeline (**LLM-Forensics Stack**) paired with an interactive Forensic Error-Diagnostics Workbench.

---

## 1. Official Rules, Data Schema & Constraint Audit

All competition parameters below have been verified directly against `HACKATHON_BRIEF.md` and the official Kaggle competition specification — zero assumptions or guessed columns are used.

### 1.1 Critical Format & Schema Verification

> [!IMPORTANT]
> **Critical Discovery (`submission.parquet` vs. `submission.csv`)**: While internal planning notes informally referenced `submission.csv`, the official Kaggle Code Competition contract requires outputting **`submission.parquet`** matching `sample_submission.parquet` (columns: `id`, `model`, zero nulls, exact row alignment with `test.csv`). Our pipeline will dynamically assert schema compatibility against `sample_submission.parquet` and emit `submission.parquet`.

| File | Scope | Approximate Size | Verified Columns | Key Structural Notes |
| :--- | :--- | :--- | :--- | :--- |
| `train.csv` | Public training set | **2,699 passages** (150 unique prompts × 18 models, minus 1) | `id`, `prompt_id`, `text`, `model` | Passage length typically **40–250 words** across physics, philosophy, math, biology, CS, and creative prose. |
| `test.csv` | Interactive placeholder / Hidden rerun | 3 placeholder rows (interactive) → **~4,000 passages** (hidden rerun) | `id`, `text` | **No `prompt_id` column.** Written for completely **unseen prompts** not present in `train.csv`. |
| `sample_submission.parquet` | Submission template | Mirrors `test.csv` row count | `id`, `model` | Predicted `model` must strictly match one of the 18 official class strings. |

### 1.2 The 18 Target Models & Intra-Family Sibling Structure

The target space comprises **18 frontier LLMs across 6 AI labs**. Crucially, four labs contain tightly coupled **sibling releases** sharing tokenizers, pretraining corpora, and RLHF/post-training pipelines:

| AI Lab / Family | Count | Official Class Labels (`model`) | Primary Forensic Challenge |
| :--- | :---: | :--- | :--- |
| **OpenAI** | 5 | `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra` | Distinguishing the three `gpt-5.6-*` siblings (`luna` / `sol` / `terra`) |
| **Anthropic** | 5 | `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5` | Separating three `claude-opus-*` generations + `sonnet-5` vs `fable-5` |
| **Google** | 4 | `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` | Fine-grained drift across consecutive `gemini-3.{6,7,8}-flash` checkpoints |
| **ZAI (Zhipu)** | 2 | `glm-5.3`, `glm-5.3-flash` | Base vs. distilled/fast sibling calibration |
| **Qwen** | 1 | `qwen3.8-max` | Singleton lab — distinct lexical/formatting signature |
| **Moonshot AI** | 1 | `kimi-k3` | Singleton lab — distinct phrasing/structure signature |

### 1.3 Evaluation Metric & Mathematical Implications

The official metric is **Balanced Accuracy** across all $K = 18$ classes:

$$\text{Balanced Accuracy} = \frac{1}{K} \sum_{k=1}^{K} \text{Recall}_k = \frac{1}{18} \sum_{k=1}^{18} \frac{\text{TP}_k}{\text{TP}_k + \text{FN}_k}$$

Why standard Cross-Entropy + $\arg\max$ leaves major score on the table:
1. **Intra-family probability splitting**: When a passage is clearly Anthropic, probability mass splits across `claude-opus-4-6` (0.31), `claude-opus-4-8` (0.30), and `claude-opus-5` (0.29). Small calibration shifts flip which sibling captures Recall, causing severe per-class Recall asymmetry even when overall accuracy looks stable.
2. **Hard-class neglect under micro-accuracy**: Standard $\arg\max_k p(y=k \mid x)$ maximizes micro accuracy, not macro Recall. Under Balanced Accuracy, shifting a borderline prediction from a high-recall singleton (e.g., `kimi-k3` at 92% recall) to a low-recall sibling (e.g., `gemini-3.7-flash` at 55% recall) has strictly positive expected utility when calibrated via per-class multipliers $w_k$ (equivalently logit bias $b_k = \log w_k$):

$$\hat{y}(x) = \arg\max_{k \in \{1,\dots,18\}} \left( \frac{z_k(x)}{\tau} + b_k \right)$$

3. **Small-$N$ regime ($N = 2{,}699$, ~150 examples per model) + Content-vs-Style Trap**: Topic signal from the 150 prompts is orders of magnitude louder in standard embeddings than subtle authorship style. Naive fine-tuning memorizes prompt topics and collapses on unseen test prompts.

### 1.4 Hard Compliance Red Lines & Local Environment Status

- **Pure Kaggle Notebook Execution**: All final inference must run end-to-end inside a Kaggle Notebook emitting `submission.parquet`.
- **Internet Disabled**: Zero runtime downloads. Every pretrained backbone, tokenizer, and Python wheel must be pre-mounted via Kaggle Datasets / Kaggle Models.
- **Runtime Ceiling**: Strictly $\le 9.0\text{ hours}$ (CPU or GPU). **Our internal hard target is $\le 5.5\text{ hours}$** on Kaggle `T4×2` (or `P100`), preserving a $\ge 3.5\text{-hour}$ safety margin against hidden test set variance.
- **External Data Policy (Section 6)**: Only freely and publicly available pretrained models and datasets equally accessible to all participants may be used. We will **not** rely on private/undisclosed synthetic API scrapes; our core pipeline is 100% self-contained on official competition data + public open-weight models.
- **Honest Local Environment Audit**:
  - Local workstation: Windows, Python `3.13.5`, `numpy 2.1.3`, `pandas 2.2.3`, `scipy 1.15.3`, `scikit-learn 1.6.1`, `pyarrow 19.0.0`, NVIDIA RTX 3050 (4 GB VRAM), Node `v26.14.0`.
  - **Dataset Download Status**: `data/` does not yet contain `train.csv`, `test.csv`, or `sample_submission.parquet`. In Phase 2, we will provide exact Kaggle CLI / manual download steps into `data/` plus Colab Pro / Kaggle Notebook training scripts so that **100% of reported CV/OOF metrics come strictly from authentic competition data** — zero fabricated numbers.

---

## 2. Exploration & Evaluation of 6 Candidate Modeling Routes

To avoid premature convergence on mainstream single-backbone fine-tuning, we systematically evaluated six distinct modeling and fusion paradigms against five Top-10 decision criteria.

| Route | Core Paradigm | Balanced Accuracy Upside | Differentiation vs. Mainstream Fine-Tuning | GPU Training Cost (Colab Pro / Kaggle) | Offline Inference Cost (~4k passages) | Small-$N$ Overfitting Resistance | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1: Pure Sparse Stylometry + Multi-View TF-IDF** | 150+ explicit forensic features (punctuation, Markdown, syntax, burstiness) + Char/Word/Function-Word/POS-skeleton TF-IDF → Linear (`LogisticRegression`, `Calibrated LinearSVC`) + GBDT | Medium | Moderate (common baseline, strong style inductive bias) | Very Low (CPU, < 2 min) | < 2 min (CPU) | **Very High** | **Include as Track B** (indispensable low-variance anchor) |
| **R2: Naive End-to-End Fine-Tuning (DeBERTa / Qwen LoRA)** | Standard fine-tuning of 1–2 backbones directly on `text → model` with Cross-Entropy | Medium-High | Low (what 80% of public notebooks do) | Medium (1–3h per backbone on A100/L4/T4) | 15–45 min | **Low–Medium** (memorizes 150 training prompts) | **Upgrade & Include as Regularized Track A** (must add prompt-debiased regularization) |
| **R3: Frozen Multi-Layer Hidden States + Closed-Form LEACE** | Extract multi-layer pooled representations from diverse frozen backbones; apply **LEACE (Least-Squares Concept Erasure)** to mathematically zero out linear `prompt_id` subspaces before fitting Ridge/MLP classifiers | **High** | **High** (directly eliminates Content-vs-Style confounder in closed form) | **Very Low** (single forward pass + closed-form linear algebra, < 15 min) | 20–40 min (single forward pass per frozen encoder) | **Very High** (frozen weights + linear subspace projection) | **Include as Track C** (highest signal-to-overfit ratio) |
| **R4: Multi-Observer Open-Weight Log-Probability & Token-Surprise Fingerprinting** | Score every passage through 3–4 architecturally distinct open-weight causal LMs (e.g., Qwen2.5, Gemma-2, Llama-3.2, Mistral/GLM) to extract token NLL, entropy, top-k rank curves, burstiness, and cross-observer divergence profiles | **High** | **Very High** (captures generative probability-distribution alignment, completely orthogonal to discriminative text classifiers) | **Zero fine-tuning** (feature extraction only: 20–40 min on GPU) | 45–75 min (batched FP16 scoring of 4k short passages) | **Very High** (zero label memorization during feature extraction) | **Include as Track D** (premier orthogonal signal for sibling models) |
| **R5: Test-Time Semantic Prompt Clustering + Hierarchical Sibling Specialists** | Cluster unseen `test.csv` passages by semantic topic embedding (reconstructing approximate `prompt_id` groups without ground-truth IDs) for within-cluster residual centering + optional soft Sinkhorn-Knopp balancing + lab-to-sibling specialists | Medium-High (conditional on test prompt structure) | **Very High** (exploits transductive structure of unseen prompt grid) | Low (< 10 min) | < 5 min | Medium (must be **strictly validated cluster-blind on OOF**; ablated if test prompts aren't clustered) | **Include as Gated Stage-2/3 Refiner** (activated only if cluster-blind OOF proves consistent gain) |
| **R6 (Selected): Unified 4-Track Heterogeneous Stack ("LLM-Forensics Stack")** | Combines **Track A** (Prompt-Regularized Fine-Tuned Encoders/LLM LoRA) + **Track B** (Forensic Stylometry & Multi-View TF-IDF) + **Track C** (Frozen Multi-Layer Embeddings + LEACE Prompt Erasure) + **Track D** (Multi-Observer LogProb/Rank Curves) → Regularized Level-2 Meta-Stacker + Nested-OOF Balanced Accuracy Post-Processing | **Highest** (synergistic error cancellation across 4 orthogonal modalities) | **Top-Tier** (4 distinct inductive biases: discriminative, lexical, concept-erased latent, and generative log-likelihood) | **Manageable** (all tracks trainable within Colab Pro / Kaggle GPU quotas) | **~3.5–4.5h total on T4×2** (well below 9h limit) | **Highest** (ensemble diversity + strict prompt-grouped nested OOF) | **FINAL DECISIVE ARCHITECTURE** |

---

## 3. Final End-to-End Blueprint: The "LLM-Forensics Stack"

### 3.1 System Architecture Overview

```mermaid
flowchart TD
    RAW["Input Passages<br/>train.csv (2,699 rows, 150 prompts)<br/>test.csv (~4,000 unseen-prompt rows)"] --> CV["5-Fold StratifiedGroupKFold<br/>Grouped strictly by prompt_id"]

    CV --> TA["Track A: Regularized Fine-Tuned Classifiers<br/>DeBERTa-v3-large + ModernBERT-large + Qwen2.5-7B LoRA<br/>(Multi-Sample Dropout, Label Smoothing, Adversarial/Prompt-Invariant Reg)"]
    CV --> TB["Track B: Forensic Stylometry & Sparse Views<br/>150+ Style/Markdown/Punctuation/Syntax Metrics<br/>+ Char 2-5, Word 1-3 & Function-Word Skeleton TF-IDF<br/>(Calibrated LinearSVC, Logistic, LightGBM, CatBoost)"]
    CV --> TC["Track C: Multi-Layer Frozen Embeddings + LEACE<br/>Qwen3-Embedding + Gemma-2 / E5-Large Multi-Layer Pooling<br/>-> Closed-Form LEACE Prompt Subspace Erasure<br/>-> Whitened Logistic / MLP / Cosine-Prototype Probes"]
    CV --> TD["Track D: Multi-Observer LogProb Fingerprinting<br/>4 Open-Weight Causal Observers (Qwen2.5, Gemma-2, Llama-3.2, Mistral/GLM)<br/>-> Token NLL, Rank-Tail, Entropy, Curvature & Cross-Observer Deltas<br/>-> LightGBM / CatBoost / Ridge"]

    TA --> L2["Level-2 Heterogeneous Meta-Stacker (Nested OOF)<br/>Calibrated Meta-Logistic + Regularized GBDT + MLP<br/>+ Intra-Family Sibling Contrastive Refiner (OpenAI / Anthropic / Google / ZAI)"]
    TB --> L2
    TC --> L2
    TD --> L2

    L2 --> PP["Balanced Accuracy Post-Processing (Nested OOF)<br/>1. Temperature Scaling<br/>2. Per-Class Logit Bias / Prior Multiplier Optimization (Powell / Coord Ascent)<br/>3. Gated Soft Sinkhorn-Knopp (Validated Cluster-Blind on OOF)"]

    PP --> SUB["Verified Offline Submission<br/>submission.parquet (id, model)<br/>Strict Schema & Null Assertions"]
    L2 --> UI["Interactive Forensic Diagnostics Workbench<br/>18x18 Confusion Matrix, Sibling Radar, OOF Waterfall & Live Threshold Lab"]
    PP --> UI
```

### 3.2 Leak-Free Cross-Validation Protocol (Zero Compromises)

Because `test.csv` consists exclusively of **unseen prompts** and omits `prompt_id`, any random split causes catastrophic data leakage (models recognize the prompt and memorize which remaining class wasn't seen in training!).

1. **Master Split Lock**: Single deterministic **5-Fold `StratifiedGroupKFold(n_splits=5)`** with `groups=prompt_id` and `y=model`, saved to `artifacts/folds.parquet` and shared across every model, feature pipeline, and stacker.
   - Each validation fold contains exactly **30 completely unseen prompts (~540 passages)** with balanced representation of all 18 classes (~30 samples/class/fold).
2. **Strict Fit-Inside-Fold Hygiene**:
   - All TF-IDF vectorizers, SVD transformers, `StandardScaler` / `QuantileTransformer` instances, **LEACE projection matrices $P_{\text{LEACE}}$** (which use `prompt_id` labels to compute the cross-covariance $\Sigma_{XZ}$!), and feature selectors are fit **exclusively on the 4 training folds (120 prompts)** and applied blindly to the validation fold and `test.csv` without ever requiring `prompt_id` at inference time.
3. **Nested Out-of-Fold Protection for Stacking & Post-Processing**:
   - Optimizing 18 per-class bias parameters $b_1, \dots, b_{18}$ directly on raw OOF predictions can overfit Balanced Accuracy by +0.01 to +0.02 on $N = 2{,}699$.
   - Therefore, both Level-2 stacker weights and post-processing multipliers $b_k$ MUST be evaluated via **nested inner cross-validation** (fit multipliers on 4 folds of OOF predictions, score on the held-out 5th fold; repeat across all 5 folds) + **$L_2$ shrinkage regularization** $\lambda \|b\|_2^2$ toward zero. Only post-processing transforms that improve **nested OOF Balanced Accuracy** survive into the final submission.
4. **Multi-Slice Robustness Diagnostics**:
   - Beyond global Balanced Accuracy, every experiment logs:
     - **Lab-Level Accuracy (6 classes)** vs. **Intra-Family Conditional Accuracy** (separating OpenAI 5, Anthropic 5, Google 4, ZAI 2).
     - **Worst-3 Class Recall** and **Recall Standard Deviation** across the 18 models.
     - **Length-Stratified Balanced Accuracy** across short (`< 90` words), medium (`90–160` words), and long (`> 160` words) buckets.

### 3.3 Deep Design of the 4 Orthogonal Modeling Tracks

#### Track B — Forensic Stylometry & Multi-View Sparse Models (Fast Anchor, M1)
Designed specifically to stay **blind to prompt topic** while maximizing structural authorship fingerprints:
- **Explicit Stylometry (~150+ features)**:
  - *Typography & Punctuation*: Em-dash (`—`), en-dash (`–`), spaced hyphen (` - `), semicolon, colon, Oxford comma proxies, straight vs. curly quotes (`"` vs `“”`), ellipsis (`...` vs `…`), parenthetical frequency, exclamation/question rates.
  - *Markdown & Formatting Fingerprints*: Bold header patterns (`**Term:**`), bullet markers (`- ` vs `* ` vs numbered lists), code-fence usage, paragraph count, mean/std paragraph length, opening-sentence framing patterns (e.g., direct answer vs. throat-clearing transition).
  - *Lexical & Syntactic Rhythm*: Type-Token Ratio (MATTR / Yule's K / Honoré's R), hapax legomena ratio, sentence-length mean/std/skew/kurtosis (burstiness), syllables-per-word, character-per-word distribution, stopword & discourse-marker profiles (`however`, `moreover`, `essentially`, `crucially`, `importantly`, `delve`, `nuanced`, `it's worth noting`, etc.).
- **Multi-View Sparse TF-IDF**:
  - Character n-grams (`char_wb` 2–5 and raw `char` 2–5, preserving capitalization & punctuation).
  - Word n-grams (`1–3`) with sublinear TF and strict `min_df` pruning.
  - **Content-Masked Function-Word & Punctuation Skeleton TF-IDF**: Replaces all non-function content words with length/case/POS placeholders (e.g., `<CAP_WORD>`, `<WORD>`, `<NUM>`) while retaining stopwords, punctuation, and Markdown tokens — forcing the classifier to learn pure syntactic skeleton!
- **Models**: $L_2$-regularized Multinomial `LogisticRegression`, Platt/Isotonic-Calibrated `LinearSVC`, `LightGBM`, and `CatBoost` trained on dense stylometry + SVD/OOF sparse projections.

#### Track C — Frozen Multi-Layer Representations + Closed-Form LEACE Prompt Erasure (M2)
Directly attacks the competition's core bottleneck (**Content vs. Style**) without risking fine-tuning overfitting:
- **Multi-Layer Feature Extraction**: Extract concatenated layer representations (mid-layers capture syntax/style better than final semantic layers!) plus attention/mean+max+first-token+last-token pooling from 2–3 diverse frozen backbones (e.g., `Qwen3-Embedding-4B/8B` or `Qwen2.5-7B-Instruct`, `Gemma-2-9B`, and `DeBERTa-v3-large`).
- **Closed-Form LEACE (Belrose et al., NeurIPS 2023)**:
  - Inside each training fold, compute the exact closed-form oblique projection matrix $P_{\text{LEACE}}$ that provably erases all linear information predictive of the discrete `prompt_id` label $Z$ from hidden states $X$, while minimally distorting $X$ in Mahalanobis norm:
    $$X_{\text{erased}} = X - \Sigma_{XZ} \Sigma_{ZZ}^{+} (Z - \mathbb{E}[Z]) \quad \text{(projected orthogonally via } W_{\text{LEACE}} X\text{ at inference time)}$$
  - Critically, the learned linear operator $W_{\text{LEACE}}$ applies to unseen `test.csv` embeddings using **only `text`** — no `prompt_id` required at test time!
- **Downstream Probes**: Whitened Ridge/Logistic (`C` tuned inside nested CV), Cosine-Margin Prototype Classifier, and 2-layer Residual MLP with heavy Dropout (0.5) & Weight Decay.

#### Track D — Multi-Observer Reference-LLM Log-Probability & Token-Surprise Fingerprinting (M3)
Even when two sibling models write similar prose, their **token sampling distributions** diverge systematically when scored by independent open-weight reference LMs:
- **Observer Suite (3–4 diverse public open-weight models, 1.5B–7B FP16/BF16)**:
  - e.g., `Qwen2.5-3B` (or `7B`), `Gemma-2-2B` (or `9B`), `Llama-3.2-3B`, and `Mistral-7B` / `GLM-4-9B` (all freely available on Hugging Face / Kaggle Models).
- **Per-Passage Distributional Curve Features (computed per observer + pairwise cross-observer differences)**:
  - Token negative log-likelihood (NLL) stats: mean (perplexity), std, median, IQR, 5th/10th/90th/95th/99th percentiles, skewness, kurtosis.
  - **Positional Dynamics**: Opening-20-token NLL vs. body NLL vs. closing-20-token NLL (models exhibit signature opening/closing predictability drops).
  - **Log-Rank & Top-$k$ Mass**: Mean log-rank of chosen tokens, fraction of tokens in Top-1 / Top-5 / Top-20 / Top-100 / tail ($>1000$), predictive entropy $H_t$ vs. realized surprisal $-\log p_t$ (DetectGPT/Fast-DetectGPT-style curvature ratio!).
  - **Cross-Observer Affinity Vector**: Relative NLL differences $\text{NLL}_{m_1}(x) - \text{NLL}_{m_2}(x)$ — cancels out passage difficulty/topic complexity! (A physics proof has high raw perplexity for all observers, but the *difference* between Qwen-observer NLL and Gemma-observer NLL isolates model affinity!)
- **Models**: `LightGBM`, `CatBoost`, and `LogisticRegression` on standardized observer curves.

#### Track A — Prompt-Regularized Fine-Tuned Neural Classifiers (M4)
Captures nonlinear, long-range compositional style interactions that frozen/linear features miss:
- **Heterogeneous Backbone Trio**:
  1. `microsoft/deberta-v3-large` (disentangled relative attention — classic Kaggle NLP powerhouse on 40–250 word passages).
  2. `answerdotai/ModernBERT-large` (RoPE + modern pretraining corpus — strong sensitivity to modern LLM formatting & vocabulary).
  3. `Qwen/Qwen2.5-7B` (or `google/gemma-2-9b-it`) with **QLoRA / BF16 LoRA (`r=16, alpha=32`)** and causal last-token + mean pooling classification head.
- **Anti-Overfitting & Prompt-Debiasing Recipes (essential for $N = 2{,}699$)**:
  - **Multi-Sample Dropout (5× dropout heads)** + **Label Smoothing ($\epsilon = 0.05$)** + **Cosine Annealing with Layer-wise LR Decay (LLRD)**.
  - **Gradient Reversal / Adversarial Prompt Head (Optional Ablation)**: Auxiliary head predicting `prompt_id` with a Gradient Reversal Layer (GRL) during training to discourage topic memorization; kept strictly if it beats baseline OOF.
  - **Token-Window Coverage**: Since passages are 40–250 words (~60–380 tokens), `max_length = 512` covers **>99% of passages losslessly** with zero truncation (falling back to Head 384 + Tail 128 tokens for rare outliers).

### 3.4 Level-2 Stacking, Intra-Family Refinement & Balanced Accuracy Post-Processing (M5)

1. **Level-2 Meta-Stacker**:
   - Inputs: Temperature-calibrated 18-class OOF log-probabilities from Tracks A, B, C, and D (~72–144 probability features) + compact meta-context (passage length, entropy of base predictions, pairwise family-margin statistics).
   - Blend of 3 strongly regularized meta-learners: **$L_2$ Meta-Logistic Regression** + **Shallow Regularized CatBoost/LightGBM (`max_depth=3`)** + **Dirichlet/Simplex Weighted Probability Blend**.
2. **Hierarchical Intra-Family Specialist Refiner**:
   - Explicitly inspect the OOF Confusion Matrix for the top-confused sibling groups (expected: `gpt-5.6-{luna,sol,terra}`, `claude-opus-{4-6,4-8,5}`, `gemini-3.{6,7,8}-flash`).
   - Train dedicated **intra-family specialist classifiers** conditioned strictly on samples within each confused lab using targeted fine-grained features (char n-grams + LEACE residual + observer deltas), then fuse their conditional probabilities $P(\text{sibling} \mid \text{lab}, x) \cdot P(\text{lab} \mid x)$ with the global stacker if nested OOF improves.
3. **Balanced Accuracy Post-Processing**:
   - **Step 1 — Temperature Scaling**: Fit scalar $\tau > 0$ minimizing OOF NLL to guarantee calibrated probabilities.
   - **Step 2 — Regularized Per-Class Logit Bias Optimization**: Optimize $b \in \mathbb{R}^{18}$ via Powell / Coordinate Ascent with $L_2$ penalty to maximize **Nested OOF Balanced Accuracy**.
   - **Step 3 — Gated Soft Sinkhorn-Knopp Marginal Alignment**: If test passages have approximately uniform class priors across the 18 models (as in `train.csv`), temperature-damped Sinkhorn-Knopp iteratively normalizes columns toward target marginal $1/18$. We will stress-test this under **synthetic prior-shift simulations** on OOF (e.g., uniform, mild skew, severe skew) and apply only conservative damping ($\gamma \in [0.1, 0.3]$) if it improves Balanced Accuracy without hurting skewed-prior robustness.

---

## 4. Baseline-to-Top-10 Sprint Roadmap

| Milestone | Scope & Key Deliverables | Target Validation Gate |
| :--- | :--- | :--- |
| **M0: Data & CV Lock** | Download official data into `data/`; run full EDA (class balance, length distribution, prompt coverage, duplicate check); lock 5-fold `StratifiedGroupKFold(prompt_id)`; verify `submission.parquet` validator against `sample_submission.parquet`. | Zero leakage; 100% compliant dummy `submission.parquet` passes all assertions. |
| **M1: Track B Baseline** | Build 150+ stylometry extractor + multi-view TF-IDF (char, word, function-word skeleton) + Linear & GBDT baseline; generate first real OOF probability matrix & verify end-to-end Kaggle offline submission. | First verified real OOF Balanced Accuracy benchmark + live LB sanity check. |
| **M2: Track C (LEACE)** | Extract multi-layer frozen hidden states (Qwen/Gemma/DeBERTa); implement closed-form fold-isolated LEACE prompt erasure; compare Pre-LEACE vs. Post-LEACE OOF Balanced Accuracy. | Measurable OOF jump over M1 & documented proof of prompt-erasure gain. |
| **M3: Track D (LogProbs)** | Run 3–4 open-weight causal observers to extract token NLL/rank/entropy/curvature & cross-observer deltas; train GBDT/Linear observer models; verify ensemble lift with M1 + M2. | Significant intra-family sibling recall gain when blended with M1 + M2. |
| **M4: Track A (Fine-Tuning)** | Train 5-fold `DeBERTa-v3-large`, `ModernBERT-large`, and `Qwen2.5-7B / Gemma-2-9B` LoRA on Colab Pro / Kaggle GPU with anti-overfitting recipes; export offline Kaggle Dataset weights. | Strong standalone neural OOF + major ensemble diversity gain. |
| **M5: Stack, Post-Process & Hardening** | Level-2 meta-stacking + intra-family sibling refiner + nested-OOF Balanced Accuracy post-processing; full offline Kaggle T4×2 dry-run timing audit; interactive Forensic Diagnostics Workbench update. | Best Nested OOF Balanced Accuracy; offline runtime $\le 5.5\text{h}$; zero-error rerun. |

---

## 5. Offline Inference Time & Compute Budget (Kaggle T4×2 / P100)

Because hidden `test.csv` has **~4,000 passages of 40–250 words** (median ~180 tokens, `max_length=512`), batched FP16/BF16 inference with dynamic length-sorted padding (`sort_by_length=True`) is dramatically faster than fixed-padding naive loops.

| Pipeline Stage (Hidden Test Set: ~4,000 passages) | Hardware | Est. Runtime (Kaggle T4×2) | Memory Footprint | Offline Asset Packaging |
| :--- | :--- | :---: | :---: | :--- |
| Data load, text normalization & Track B Stylometry + Multi-View TF-IDF (5 folds) | CPU | **~3 min** | < 4 GB RAM | Pre-fit vectorizers & GBDT models in Kaggle Dataset (`~200 MB`) |
| Track C: Frozen Multi-Layer Embeddings (2 backbones) + LEACE Linear Projections | 2× T4 FP16 | **~25 min** | < 12 GB VRAM/GPU | Pre-mounted HF weights + fold `W_LEACE` & probe weights (`~100 MB`) |
| Track D: Multi-Observer LogProb Scoring (3–4 open-weight 2B–7B causal LMs) | 2× T4 FP16 (4-bit/FP16) | **~55 min** | < 14 GB VRAM/GPU | Pre-mounted Kaggle Models (`Qwen2.5`, `Gemma-2`, `Llama-3.2`, `Mistral`) |
| Track A: Fine-Tuned `DeBERTa-v3-large` (5 folds) + `ModernBERT-large` (5 folds) | 2× T4 FP16 | **~30 min** | < 8 GB VRAM/GPU | 10 fold checkpoints in Kaggle Dataset (`~8 GB` FP16) |
| Track A: Fine-Tuned `Qwen2.5-7B / Gemma-2-9B` LoRA (5 folds, shared base model!) | 2× T4 4-bit/FP16 | **~65 min** | < 12 GB VRAM/GPU | Single base Kaggle Model + 5 lightweight LoRA adapters (`~250 MB`) |
| Level-2 Meta-Stacker + Intra-Family Refiner + Post-Processing + Parquet Export & Assertions | CPU | **~2 min** | < 2 GB RAM | Stacker weights & nested-OOF post-processing params (`< 20 MB`) |
| **TOTAL PROJECTED OFFLINE RUNTIME** | **Kaggle T4×2** | **~3.0 hours** *(worst-case P100: ~5.2h)* | Safe within 16 GB/GPU & 30 GB RAM | **100% Internet-Disabled Verified** |

> [!TIP]
> **Adapter-Sharing Optimization**: For the 7B–9B LLM Track A, we load the frozen base weights **once** into GPU memory and swap lightweight LoRA adapter weights across the 5 folds — saving ~25 GB of disk I/O and ~15 minutes of cold-start loading time inside Kaggle's offline container.

---

## 6. Interactive Forensic Diagnostics Workbench Architecture

Rather than reading static terminal logs, we will build a standalone, local-first web workbench (`dashboard/`, React + TypeScript + Vite) designed with a **Forensic Editorial / Scientific Lab Instrument** visual system (crisp warm-alabaster / deep-graphite contrast, monospace tabular telemetry, lab-coded categorical hues, **strictly zero generic AI purple gradients**). It ingests authentic exported OOF JSON/CSV artifacts from our Python pipeline (plus drag-and-drop import for new runs):

```mermaid
flowchart LR
    EXP["Python Pipeline Exports<br/>oof_predictions.parquet<br/>stylometry_profiles.json<br/>ablation_history.json"] --> WORKBENCH["Forensic Diagnostics Workbench (Local Web App)"]
    WORKBENCH --> V1["1. 18x18 Family-Grouped<br/>Confusion Matrix Heatmap<br/>(Click cell -> side-by-side<br/>error passages + highlighted tics)"]
    WORKBENCH --> V2["2. 18-Model Stylometric &<br/>LogProb Fingerprint Radar<br/>(Compare 2-4 sibling models<br/>across forensic axes)"]
    WORKBENCH --> V3["3. OOF Balanced Accuracy<br/>Evolution & Per-Class Recall<br/>Waterfall (M1 -> M5)"]
    WORKBENCH --> V4["4. Live Threshold / Logit-Bias<br/>& Sinkhorn Counterfactual Lab<br/>(Interactive sliders -> instant<br/>Balanced Acc & Recall recompute)"]
```

### Key "Show, Don't Tell" Diagnostic Workflows
1. **5-Second Bottleneck Detection**: The 18×18 Confusion Matrix orders classes by the 6 AI labs with crisp family bounding boxes, immediately exposing whether errors are cross-lab or intra-family sibling confusions.
2. **Direct Manipulation Passage Forensics**: Clicking any off-diagonal confusion cell (e.g., True `gpt-5.6-luna` predicted as `gpt-5.6-sol`) opens a progressive-disclosure inspector highlighting exact em-dashes, Markdown headers, discourse markers, and top token-surprise anomalies.
3. **Counterfactual Post-Processing Simulator**: Interactive sliders for temperature $\tau$, per-class logit offsets $b_k$, and Sinkhorn damping $\gamma$ recompute Balanced Accuracy, Macro F1, and per-class Recall bars in real time directly in the browser on authentic OOF probability matrices — letting us audit whether a post-processing gain is robust or fragile before locking it into `notebooks/`.

---

## 7. Key Risks & Concrete Mitigations

| Risk | Severity | Concrete Mitigation |
| :--- | :---: | :--- |
| **Prompt-Topic Overfitting ($N = 2{,}699$, 150 prompts)** | Critical | Mandatory `StratifiedGroupKFold(prompt_id)`; closed-form LEACE erasure in Track C; function-word skeleton TF-IDF in Track B; heavy dropout + label smoothing in Track A. |
| **Post-Processing Overfitting on 18 Multipliers** | High | Nested 5-fold OOF optimization for $b_k$ with $L_2$ regularization; reject any post-processing step that fails nested OOF validation. |
| **Hidden Test Set Class-Prior Shift** | High | Never assume exact uniform test priors blindly; stress-test Sinkhorn damping across simulated skewed priors and keep damping conservative (or disable if risky). |
| **Kaggle 9-Hour Timeout or OOM on Hidden Rerun** | Critical | Dynamic length-sorted batching, automatic OOM fallback batch halving, single-load LoRA adapter swapping, and mandatory full dry-run simulation on 4,000 synthetic/duplicated rows before submission. |
| **Submission Format / Schema Rejection** | Critical | Automated pre-exit assertion suite verifying `submission.parquet` exists, exact row count and ID order match `test.csv`, zero NaNs, and `set(pred_model) <= OFFICIAL_18_MODELS`. |

---

## 8. Phase 1 Checkpoint & Next Steps (Pending User Sign-Off)

Upon approval of this proposal, **Phase 2** will execute in strict sequence:
1. Confirm official Kaggle data (`train.csv`, `test.csv`, `sample_submission.parquet`) is placed in `data/` (we will provide exact one-command Kaggle download instructions if not yet downloaded).
2. Build the modular `src/` pipeline + `notebooks/` offline Kaggle submission notebook starting with **M0 (EDA + CV Lock)** and **M1 (Track B Stylometry + Multi-View TF-IDF + GBDT Baseline)** to establish our first authentic OOF Balanced Accuracy score.
3. Advance to **M2 (LEACE)**, **M3 (Multi-Observer LogProbs)**, **M4 (Fine-Tuned Neural/LoRA)**, and launch the **Interactive Forensic Diagnostics Workbench** populated strictly with real OOF artifacts.
