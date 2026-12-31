"""Generate APEX-90 v5 Colab Pro Training Notebook:
  notebooks/06_colab_apex90_v5_specialists_and_72k.ipynb
Directly targets the exact 375 errors (32.3% of all errors) diagnosed on our 56.97% 2-LLM OOF:
  - Part 1 (~3.3h on L4): 3 Focused 3-Way Hard-Clique Specialist LoRAs on Qwen3-8B-Base
      1) spec_fable_glm    : claude-fable-5 (22.8%) vs glm-5.3 (32.0%) vs glm-5.3-flash (38.7%)
      2) spec_gemini_flash : gemini-3.6-flash vs gemini-3.7-flash (45.3%) vs gemini-3.8-flash (52.0%)
      3) spec_gpt56_trio   : gpt-5.6-sol (40.0%) vs gpt-5.6-luna (47.3%) vs gpt-5.6-terra (53.3%)
    Each specialist trains on ~7,200 focused external passages (2,400/class = 43k 18-class equivalent!) + 5-fold host passages (zero extra base load on Kaggle!).
  - Part 2 (~4.8h on L4, auto-resumes mid-Stage-1 AND per fold!): Upgraded 18-class Qwen3-8B v5 (42,000 passages — 2.1x more data!
    + lora_r=32 + 1.6x Hard-Class Upweighting on the 8 worst models + 3 optimal epochs).
  - Part 3: Exports unified `apex90_v5_specialist_bundle.zip` ready for Kaggle `04`!
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").splitlines()]}


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def make_notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "L4"},
        },
        "cells": cells,
    }


def build_colab_v5_notebook() -> Path:
    cells = [
        md_cell(
            """# Name That LLM — APEX-90 v5: Hard-Clique Sibling Specialists + 42k Hard-Upweighted Qwen3-8B

Built directly from forensic error analysis of our **`56.97%` Cluster-Free RAW OOF (`0.496+` LB)**:
- **62.0% of ALL remaining errors** are within-family siblings (`Top-2 Oracle = 76.21%`, `Top-3 Oracle = 87.14%`!).
- **Just 3 Hard Cliques account for 375 / 1,161 errors (32.3% of ALL errors!)**:
  1. `spec_fable_glm`: `claude-fable-5` (`22.8%`) vs `glm-5.3` (`32.0%`) vs `glm-5.3-flash` (`38.7%`)
  2. `spec_gemini_flash`: `gemini-3.6-flash` vs `gemini-3.7-flash` (`45.3%`) vs `gemini-3.8-flash` (`52.0%`)
  3. `spec_gpt56_trio`: `gpt-5.6-sol` (`40.0%`) vs `gpt-5.6-luna` (`47.3%`) vs `gpt-5.6-terra` (`53.3%`)

### What This Notebook Trains (100% Auto-Resumable to Google Drive — Even Mid-Stage-1!)
- **Part 1 (~3.3h total on L4)**: Trains all 3 focused 3-way Specialist LoRAs on `Qwen/Qwen3-8B-Base` (each sees `~7,200` focused external passages = `2,400/class`, equivalent to 43k 18-class passages! Hot-swaps onto the ALREADY-loaded `Qwen3-8B` on Kaggle in **~15 minutes** with ZERO extra base model load!).
- **Part 2 (~4.8h on L4, auto-resumes every 1,500 batches + per fold!)**: Trains **Upgraded `Qwen3-8B` v5 (`42,000` passages = 2.1× more data than v3! + `lora_r=32` + `1.6×` Hard-Class Upweighting on the 8 worst classes)** to replace our older `20k` `Qwen3-8B`!
- **Part 3**: Exports **`apex90_v5_specialist_bundle.zip`** combining `Qwen2.5-7B (36k)` + `Qwen3-8B v5 (42k)` (or v3 fallback) + all 3 Hard-Clique Specialists!"""
        ),
        code_cell(
            """# 1. Mount Google Drive & Install Only Needed HF Packages (NEVER upgrade scipy/sklearn!)
import os, sys, gc, re, json, math, time, random, shutil, subprocess
from pathlib import Path

try:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK_DIR = Path('/content/drive/MyDrive/name-that-llm-2027/apex90_v3')
    DATA_ROOT = Path('/content/drive/MyDrive/name-that-llm-2027/apex90/data')
except ImportError:
    WORK_DIR = Path('./apex90_v3_work')
    DATA_ROOT = Path('./apex90_work/data')

WORK_DIR.mkdir(parents=True, exist_ok=True)
(WORK_DIR / 'adapters').mkdir(exist_ok=True)
(WORK_DIR / 'oofs').mkdir(exist_ok=True)
(WORK_DIR / 'stage1_cache').mkdir(exist_ok=True)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'transformers>=4.51.0', 'accelerate', 'peft', 'bitsandbytes'], check=True)
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
SEED = 42; N_FOLDS = 5
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print(f"GPU VRAM={VRAM_GB:.1f}GB | DTYPE={DTYPE} | WORK_DIR={WORK_DIR}", flush=True)
"""
        ),
        code_cell(
            """# 2. Load Host train.csv + FULL Clean External Corpus (~100k+ Passages from Drive Cache!)
train = pd.read_csv(DATA_ROOT / 'train.csv')
OFFICIAL_MODELS = sorted(train['model'].unique().tolist())
assert len(OFFICIAL_MODELS) == 18
MODEL_TO_IDX = {m: i for i, m in enumerate(OFFICIAL_MODELS)}
train['text'] = train['text'].fillna('').astype(str)
train['target'] = train['model'].map(MODEL_TO_IDX).astype(int)
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
train['fold'] = -1
for f, (_, va_idx) in enumerate(sgkf.split(train, train['target'], groups=train['prompt_id'])):
    train.loc[va_idx, 'fold'] = f

def typo_guard_prefix(text: str) -> str:
    text = text if isinstance(text, str) else ''
    em_sp = len(re.findall(r' \\u2014 ', text))
    em_un = len(re.findall(r'(?<! )\\u2014(?! )', text))
    c_ap = text.count('\\u2019') + text.count('\\u2018')
    s_ap = text.count("'")
    c_dq = text.count('\\u201c') + text.count('\\u201d')
    s_dq = text.count('"')
    return f"[TYPO w={len(text.split())} em_u={em_un} em_s={em_sp} c_ap={c_ap} s_ap={s_ap} c_dq={c_dq} s_dq={s_dq} ;={text.count(';')} :={text.count(':')}] "

EXT_DIR = DATA_ROOT / 'external'
frames = []
for sub, max_n in [('verified_12k', 20000), ('open_pool', 110000)]:
    d = EXT_DIR / sub
    if not d.exists(): continue
    for p in sorted(d.rglob('*')):
        if p.suffix in ('.parquet', '.csv'):
            df = pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p)
            if {'text', 'model'}.issubset(df.columns):
                df = df[df['model'].isin(OFFICIAL_MODELS)].dropna(subset=['text']).copy()
                if sub == 'open_pool' and 'gen_reasoning' in df.columns:
                    df = df[(df['model'] != 'kimi-k3') | (df['gen_reasoning'].astype(str).str.lower() == 'high')]
                per_c = max(1000, max_n // 18)
                df = df.groupby('model', group_keys=False).apply(lambda g: g.sample(min(len(g), per_c), random_state=SEED))
                frames.append(df[['text', 'model']])
                if sub == 'open_pool': break

ext_df = pd.concat(frames, ignore_index=True)
ext_df['text'] = ext_df['text'].astype(str)
ext_df = ext_df[~ext_df['text'].isin(set(train['text']))].drop_duplicates(subset=['text']).reset_index(drop=True)
ext_df['target'] = ext_df['model'].map(MODEL_TO_IDX).astype(int)
all_host_texts = [typo_guard_prefix(t) + t.strip() for t in train['text'].tolist()]
all_host_y = train['target'].to_numpy()
print(f"Loaded host={len(train)} | clean external={len(ext_df)} across {ext_df['model'].nunique()} models", flush=True)
print("External counts for our 3 hard cliques:")
for m in ['claude-fable-5','glm-5.3','glm-5.3-flash','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','gpt-5.6-sol','gpt-5.6-luna','gpt-5.6-terra']:
    print(f"  {m:20s}: {(ext_df['model']==m).sum()}")
"""
        ),
        code_cell(
            """# 3. Shared Mean-Pooling QLoRA Architecture (Supports Both 3-Way Specialists AND 18-Way Models!)
class FastMeanPoolClassifier(nn.Module):
    def __init__(self, base_model_name: str, num_classes: int = 18, lora_r: int = 16, pretrained_lora_dir: Path | None = None):
        super().__init__()
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DTYPE)
        backbone = AutoModel.from_pretrained(base_model_name, quantization_config=bnb, device_map='auto', trust_remote_code=True)
        backbone.config.use_cache = False
        backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=True)
        if pretrained_lora_dir is not None and pretrained_lora_dir.exists():
            self.backbone = PeftModel.from_pretrained(backbone, str(pretrained_lora_dir), is_trainable=True)
        else:
            lora_cfg = LoraConfig(r=lora_r, lora_alpha=lora_r*2, lora_dropout=0.05, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], bias='none')
            self.backbone = get_peft_model(backbone, lora_cfg)
        h = self.backbone.config.hidden_size
        self.norm = nn.LayerNorm(h).to(self.backbone.device)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head = nn.Linear(h, num_classes).to(self.backbone.device)

    def forward(self, input_ids, attention_mask):
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state.float()
        mask = attention_mask.unsqueeze(-1).float()
        x = self.norm((hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6))
        return sum(self.head(dp(x)) for dp in self.dropouts) / len(self.dropouts)
"""
        ),
        code_cell(
            """# 4. PART 1 (~3.3h TOTAL on L4!): Train 3 Focused 3-Way Hard-Clique Specialist LoRAs on Qwen3-8B-Base!
# Directly targets 375/1161 errors (32.3% of ALL errors!) with ZERO extra base-model load time on Kaggle!
HARD_CLIQUES = {
    'spec_fable_glm':    ['claude-fable-5', 'glm-5.3', 'glm-5.3-flash'],
    'spec_gemini_flash': ['gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
    'spec_gpt56_trio':   ['gpt-5.6-sol', 'gpt-5.6-luna', 'gpt-5.6-terra'],
}

def train_clique_specialist(spec_name: str, clique_models: list[str], stage1_per_class: int = 2400, stage2_epochs: int = 4):
    backbone_name = 'Qwen/Qwen3-8B-Base'
    K = len(clique_models)
    c_global_idxs = [MODEL_TO_IDX[m] for m in clique_models]
    g2local = {g: i for i, g in enumerate(c_global_idxs)}

    save_root = WORK_DIR / 'adapters' / spec_name
    save_root.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.save_pretrained(save_root / 'tokenizer')
    meta = {
        'arch': 'clique_specialist_v5',
        'spec_name': spec_name,
        'backbone_name': backbone_name,
        'clique_models': clique_models,
        'clique_global_idxs': c_global_idxs,
        'max_passage_tokens': 256,
        'num_classes': K,
    }
    (save_root / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    # OOF array is (N_train, K) — filled on ALL 2,699 host rows for leak-free meta calibration!
    oof_probs = np.zeros((len(train), K), dtype=np.float64)
    oof_path = WORK_DIR / 'oofs' / f'oof_{spec_name}.npy'
    if oof_path.exists(): oof_probs = np.load(oof_path)
    s1_ckpt = WORK_DIR / 'stage1_cache' / spec_name
    s1_ckpt.mkdir(parents=True, exist_ok=True)

    crit = nn.CrossEntropyLoss(label_smoothing=0.04)
    bs = 4 if VRAM_GB < 18 else 8; ga = 4 if VRAM_GB < 18 else 2

    # --- Stage 1: Focused 3-Class External Pre-Training (~7,200 passages -> ~55 min on L4!) ---
    if not (s1_ckpt / 'head.pt').exists():
        sub_ext = ext_df[ext_df['model'].isin(clique_models)].copy()
        s1_df = sub_ext.groupby('model', group_keys=False).apply(lambda g: g.sample(min(len(g), stage1_per_class), random_state=SEED)).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        s1_t = [typo_guard_prefix(t) + t.strip() for t in s1_df['text'].tolist()]
        s1_y = np.array([g2local[MODEL_TO_IDX[m]] for m in s1_df['model']], dtype=np.int64)
        n_b = (len(s1_t) + bs - 1) // bs; tot = max(1, n_b // ga)
        print(f"\\n[{spec_name} Stage-1] Focused {K}-way training on {len(s1_t)} passages ({n_b} batches, max_len=256)...", flush=True)
        m1 = FastMeanPoolClassifier(backbone_name, num_classes=K, lora_r=16); dev1 = next(m1.head.parameters()).device
        opt = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, int(0.08 * tot), tot)
        m1.train(); opt.zero_grad(); t0 = time.perf_counter(); rl = 0.0; nl = 0
        for bi, st in enumerate(range(0, len(s1_t), bs)):
            enc = tok(s1_t[st:st+bs], padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev1)
            loss = crit(m1(enc['input_ids'], enc['attention_mask']), torch.tensor(s1_y[st:st+bs], dtype=torch.long, device=dev1)) / ga
            loss.backward(); rl += float(loss.item() * ga); nl += 1
            if (bi + 1) % ga == 0 or (bi + 1) == n_b:
                torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            if (bi + 1) % 150 == 0 or (bi + 1) == n_b:
                el = time.perf_counter() - t0
                print(f"  [{spec_name} S1] {bi+1}/{n_b} | loss={rl/nl:.4f} | ETA={(el/(bi+1))*(n_b-bi-1)/60:.1f}m", flush=True)
                rl = 0.0; nl = 0
        m1.backbone.save_pretrained(s1_ckpt / 'lora')
        torch.save({'norm': m1.norm.state_dict(), 'head': m1.head.state_dict()}, s1_ckpt / 'head.pt')
        del m1, opt, sched; gc.collect(); torch.cuda.empty_cache()

    # --- Stage 2: 5-Fold Host Specialist Fine-Tuning (Only ~360 rows/fold -> ~2 min/fold!) ---
    in_clique_mask = train['model'].isin(clique_models).to_numpy()
    for f in range(N_FOLDS):
        fd = save_root / f'fold_{f}'; fd.mkdir(exist_ok=True)
        va_all_idx = train.index[train['fold'] == f].to_numpy()
        va_clq_idx = train.index[(train['fold'] == f) & in_clique_mask].to_numpy()
        tr_clq_idx = train.index[(train['fold'] != f) & in_clique_mask].to_numpy()
        if (fd / 'head.pt').exists() and (fd / 'lora').exists() and (oof_probs[va_all_idx].sum(axis=1) > 0).all():
            y_va_l = np.array([g2local[all_host_y[i]] for i in va_clq_idx])
            print(f"  [{spec_name} Fold {f}] Cached ({K}-way BAcc={balanced_accuracy_score(y_va_l, oof_probs[va_clq_idx].argmax(1)):.4f})", flush=True)
            continue

        model = FastMeanPoolClassifier(backbone_name, num_classes=K, lora_r=16, pretrained_lora_dir=s1_ckpt / 'lora')
        dev = next(model.head.parameters()).device
        st_d = torch.load(s1_ckpt / 'head.pt', map_location=dev); model.norm.load_state_dict(st_d['norm']); model.head.load_state_dict(st_d['head'])
        n_b = (len(tr_clq_idx) + bs - 1) // bs; tot = max(1, (n_b // ga) * stage2_epochs)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=7e-5, weight_decay=0.02)
        sched = get_cosine_schedule_with_warmup(opt, int(0.10 * tot), tot)
        y_va_l = np.array([g2local[all_host_y[i]] for i in va_clq_idx])
        best_bacc = -1.0; best_all_p = None

        for ep in range(stage2_epochs):
            model.train(); perm = tr_clq_idx.copy(); np.random.default_rng(SEED+f*10+ep).shuffle(perm); opt.zero_grad()
            for bi, st in enumerate(range(0, len(perm), bs)):
                idx_b = perm[st:st+bs]
                enc = tok([all_host_texts[i] for i in idx_b], padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev)
                yl = torch.tensor([g2local[all_host_y[i]] for i in idx_b], dtype=torch.long, device=dev)
                (crit(model(enc['input_ids'], enc['attention_mask']), yl) / ga).backward()
                if (bi + 1) % ga == 0 or (bi + 1) == n_b:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            model.eval(); vp = []
            with torch.no_grad():
                for st in range(0, len(va_clq_idx), 16):
                    idx_b = va_clq_idx[st:st+16]
                    enc = tok([all_host_texts[i] for i in idx_b], padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev)
                    vp.append(softmax(model(enc['input_ids'], enc['attention_mask']).cpu().numpy(), axis=1))
            fp_clq = np.vstack(vp)
            bacc = balanced_accuracy_score(y_va_l, fp_clq.argmax(1))
            ll = log_loss(y_va_l, np.clip(fp_clq, 1e-7, 1.0), labels=np.arange(K))
            print(f"  >>> [{spec_name} | Fold {f} Ep {ep+1}] {K}-Way BAcc={bacc:.4f} | LL={ll:.4f} <<<", flush=True)
            if bacc > best_bacc:
                best_bacc = bacc
                model.backbone.save_pretrained(fd / 'lora')
                torch.save({'norm': model.norm.state_dict(), 'head': model.head.state_dict()}, fd / 'head.pt')
                # Predict on ALL validation fold rows so Kaggle 04 can calibrate exact conditional clique blending leak-free!
                vp_all = []
                with torch.no_grad():
                    for st in range(0, len(va_all_idx), 16):
                        idx_b = va_all_idx[st:st+16]
                        enc = tok([all_host_texts[i] for i in idx_b], padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev)
                        vp_all.append(softmax(model(enc['input_ids'], enc['attention_mask']).cpu().numpy(), axis=1))
                best_all_p = np.vstack(vp_all)

        oof_probs[va_all_idx] = best_all_p
        np.save(oof_path, oof_probs); np.save(save_root / 'oof.npy', oof_probs)
        del model, opt, sched; gc.collect(); torch.cuda.empty_cache()

    y_clq_all = np.array([g2local[all_host_y[i]] for i in np.where(in_clique_mask)[0]])
    print(f"=== [{spec_name}] FINAL 5-Fold {K}-Way Clique BAcc = {balanced_accuracy_score(y_clq_all, oof_probs[in_clique_mask].argmax(1)):.5f} ===", flush=True)
    return oof_probs

for sname, cmodels in HARD_CLIQUES.items():
    train_clique_specialist(sname, cmodels, stage1_per_class=2400, stage2_epochs=4)
"""
        ),
        code_cell(
            """# 5. PART 2 (~4.8h on L4, Auto-Resumes Mid-Stage-1 AND Per Fold!): Upgraded 18-Class Qwen3-8B v5 (42,000 Passages + lora_r=32 + 1.6x Hard-Class Upweighting!)
HARD_8_MODELS = {
    'claude-fable-5', 'glm-5.3', 'glm-5.3-flash',
    'gpt-5.6-sol', 'gpt-5.6-luna', 'gpt-5.6-terra',
    'gemini-3.7-flash', 'gemini-3.8-flash',
}

def train_qwen3_8b_v5_hard_upweighted(stage1_samples: int = 42000, stage2_epochs: int = 3):
    backbone_name = 'Qwen/Qwen3-8B-Base'
    slug = 'Qwen3_8B_v5_hard42k'
    save_root = WORK_DIR / 'adapters' / f'fast_qlora_{slug}'
    save_root.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.save_pretrained(save_root / 'tokenizer')
    (save_root / 'meta.json').write_text(json.dumps({'arch': 'fast_qlora_v3', 'backbone_name': backbone_name, 'slug': slug, 'max_passage_tokens': 256, 'num_classes': 18}, indent=2))

    oof_probs = np.zeros((len(train), 18), dtype=np.float64)
    oof_path = WORK_DIR / 'oofs' / f'oof_fast_qlora_{slug}.npy'
    if oof_path.exists(): oof_probs = np.load(oof_path)
    s1_ckpt = WORK_DIR / 'stage1_cache' / slug; s1_ckpt.mkdir(parents=True, exist_ok=True)

    # 1.6x class weights for the 8 hardest classes we diagnosed!
    cls_w = torch.tensor([1.6 if m in HARD_8_MODELS else 1.0 for m in OFFICIAL_MODELS], dtype=torch.float32)
    bs = 4 if VRAM_GB < 18 else 8; ga = 4 if VRAM_GB < 18 else 2

    if not (s1_ckpt / 'head.pt').exists():
        # Oversample the 8 hardest classes 1.35x in Stage-1 too!
        parts = []
        base_per_c = stage1_samples // 18
        for m in OFFICIAL_MODELS:
            g = ext_df[ext_df['model'] == m]
            want = int(base_per_c * (1.35 if m in HARD_8_MODELS else 0.85))
            parts.append(g.sample(min(len(g), want), random_state=SEED + 19))
        s1_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED + 19).reset_index(drop=True)
        s1_t = [typo_guard_prefix(t) + t.strip() for t in s1_df['text'].tolist()]
        s1_y = s1_df['target'].to_numpy()
        n_b = (len(s1_t) + bs - 1) // bs; tot = max(1, n_b // ga)

        # Mid-Stage-1 auto-resume so a Colab disconnect NEVER loses more than ~45 min!
        part_dir = s1_ckpt / 'partial'
        prog_p = s1_ckpt / 'progress.json'
        start_bi = 0
        warm_part = None
        if prog_p.exists() and (part_dir / 'head.pt').exists() and (part_dir / 'lora').exists():
            start_bi = int(json.loads(prog_p.read_text()).get('done_batches', 0))
            warm_part = part_dir / 'lora'
            print(f"\\n[{slug} Stage-1] RESUMING from batch {start_bi}/{n_b}!", flush=True)
        else:
            print(f"\\n[{slug} Stage-1] Hard-Upweighted training on {len(s1_t)} passages ({n_b} batches, lora_r=32, max_len=256)...", flush=True)

        m1 = FastMeanPoolClassifier(backbone_name, num_classes=18, lora_r=32, pretrained_lora_dir=warm_part)
        dev1 = next(m1.head.parameters()).device
        if warm_part is not None:
            st_p = torch.load(part_dir / 'head.pt', map_location=dev1)
            m1.norm.load_state_dict(st_p['norm']); m1.head.load_state_dict(st_p['head'])
        crit1 = nn.CrossEntropyLoss(weight=cls_w.to(dev1), label_smoothing=0.05)
        opt = torch.optim.AdamW([p for p in m1.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, int(0.06 * tot), tot)
        for _ in range(start_bi // ga):
            sched.step()
        m1.train(); opt.zero_grad(); t0 = time.perf_counter(); rl = 0.0; nl = 0
        for bi in range(start_bi, n_b):
            st = bi * bs
            enc = tok(s1_t[st:st+bs], padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev1)
            loss = crit1(m1(enc['input_ids'], enc['attention_mask']), torch.tensor(s1_y[st:st+bs], dtype=torch.long, device=dev1)) / ga
            loss.backward(); rl += float(loss.item() * ga); nl += 1
            if (bi + 1) % ga == 0 or (bi + 1) == n_b:
                torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            if (bi + 1) % 300 == 0 or (bi + 1) == n_b:
                el = time.perf_counter() - t0
                done_now = bi + 1 - start_bi
                print(f"  [{slug} S1] {bi+1}/{n_b} | loss={rl/nl:.4f} | ETA={(el/max(1,done_now))*(n_b-bi-1)/60:.1f}m", flush=True)
                rl = 0.0; nl = 0
            if (bi + 1) % 1200 == 0 and (bi + 1) < n_b:
                part_dir.mkdir(exist_ok=True)
                m1.backbone.save_pretrained(part_dir / 'lora')
                torch.save({'norm': m1.norm.state_dict(), 'head': m1.head.state_dict()}, part_dir / 'head.pt')
                prog_p.write_text(json.dumps({'done_batches': bi + 1}))
                print(f"  [Checkpoint] Saved mid-Stage-1 resume checkpoint at batch {bi+1}/{n_b}!", flush=True)
        m1.backbone.save_pretrained(s1_ckpt / 'lora')
        torch.save({'norm': m1.norm.state_dict(), 'head': m1.head.state_dict()}, s1_ckpt / 'head.pt')
        if part_dir.exists(): shutil.rmtree(part_dir)
        if prog_p.exists(): prog_p.unlink()
        del m1, opt, sched; gc.collect(); torch.cuda.empty_cache()

    for f in range(N_FOLDS):
        fd = save_root / f'fold_{f}'; fd.mkdir(exist_ok=True)
        va_idx = train.index[train['fold'] == f].to_numpy(); tr_idx = train.index[train['fold'] != f].to_numpy()
        if (fd / 'head.pt').exists() and (fd / 'lora').exists() and (oof_probs[va_idx].sum(axis=1) > 0).all():
            print(f"  [{slug} Fold {f}] Cached (BAcc={balanced_accuracy_score(all_host_y[va_idx], oof_probs[va_idx].argmax(1)):.5f})", flush=True)
            continue
        model = FastMeanPoolClassifier(backbone_name, num_classes=18, lora_r=32, pretrained_lora_dir=s1_ckpt / 'lora')
        dev = next(model.head.parameters()).device
        st_d = torch.load(s1_ckpt / 'head.pt', map_location=dev); model.norm.load_state_dict(st_d['norm']); model.head.load_state_dict(st_d['head'])
        crit2 = nn.CrossEntropyLoss(weight=cls_w.to(dev), label_smoothing=0.05)
        n_b = (len(tr_idx) + bs - 1) // bs; tot = max(1, (n_b // ga) * stage2_epochs)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=7e-5, weight_decay=0.02)
        sched = get_cosine_schedule_with_warmup(opt, int(0.10 * tot), tot)
        best_bacc = -1.0
        for ep in range(stage2_epochs):
            model.train(); perm = tr_idx.copy(); np.random.default_rng(SEED+f*10+ep).shuffle(perm); opt.zero_grad()
            for bi, st in enumerate(range(0, len(perm), bs)):
                idx_b = perm[st:st+bs]
                enc = tok([all_host_texts[i] for i in idx_b], padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev)
                (crit2(model(enc['input_ids'], enc['attention_mask']), torch.tensor(all_host_y[idx_b], dtype=torch.long, device=dev)) / ga).backward()
                if (bi + 1) % ga == 0 or (bi + 1) == n_b:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            model.eval(); vp = []
            with torch.no_grad():
                for st in range(0, len(va_idx), 16):
                    idx_b = va_idx[st:st+16]
                    enc = tok([all_host_texts[i] for i in idx_b], padding=True, truncation=True, max_length=256, return_tensors='pt').to(dev)
                    vp.append(softmax(model(enc['input_ids'], enc['attention_mask']).cpu().numpy(), axis=1))
            fp = np.vstack(vp); bacc = balanced_accuracy_score(all_host_y[va_idx], fp.argmax(1))
            ll = log_loss(all_host_y[va_idx], np.clip(fp, 1e-7, 1.0), labels=np.arange(18))
            print(f"  >>> [{slug} | Fold {f} Ep {ep+1}] BAcc={bacc:.5f} | LL={ll:.4f} <<<", flush=True)
            if bacc > best_bacc:
                best_bacc = bacc; oof_probs[va_idx] = fp
                model.backbone.save_pretrained(fd / 'lora')
                torch.save({'norm': model.norm.state_dict(), 'head': model.head.state_dict()}, fd / 'head.pt')
        np.save(oof_path, oof_probs); np.save(save_root / 'oof.npy', oof_probs)
        del model, opt, sched; gc.collect(); torch.cuda.empty_cache()

    print(f"=== [{slug}] FINAL 5-Fold OOF BAcc = {balanced_accuracy_score(all_host_y, oof_probs.argmax(1)):.5f} ===", flush=True)
    return oof_probs

oof_q3_v5 = train_qwen3_8b_v5_hard_upweighted(stage1_samples=42000, stage2_epochs=3)
"""
        ),
        code_cell(
            """# 6. Export Clean APEX-90 v5 Specialist + Multi-Backbone Bundle (Excludes weak/superseded models!)
stage_dir = WORK_DIR / 'v5_export_stage'
if stage_dir.exists(): shutil.rmtree(stage_dir)
stage_dir.mkdir()

# Always include Qwen2.5-7B + best Qwen3-8B (v5_hard42k if done, else v3) + all 3 Hard-Clique Specialists!
want_dirs = ['fast_qlora_Qwen2_5_7B_Instruct', 'spec_fable_glm', 'spec_gemini_flash', 'spec_gpt56_trio']
if (WORK_DIR / 'adapters' / 'fast_qlora_Qwen3_8B_v5_hard42k' / 'oof.npy').exists():
    want_dirs.append('fast_qlora_Qwen3_8B_v5_hard42k')
elif (WORK_DIR / 'adapters' / 'fast_qlora_Qwen3_8B_Base' / 'oof.npy').exists():
    want_dirs.append('fast_qlora_Qwen3_8B_Base')

for dname in want_dirs:
    src = WORK_DIR / 'adapters' / dname
    if src.exists():
        shutil.copytree(src, stage_dir / dname)
        print(f"  Bundled: {dname}")

bundle_zip = WORK_DIR / 'apex90_v5_specialist_bundle'
shutil.make_archive(str(bundle_zip), 'zip', root_dir=str(stage_dir))
shutil.rmtree(stage_dir)
sz_mb = (WORK_DIR / 'apex90_v5_specialist_bundle.zip').stat().st_size / 1e6
print(f"READY FOR KAGGLE DATASETS -> {bundle_zip}.zip ({sz_mb:.1f} MB)")
print("Upload as Kaggle Dataset 'apex90-v5-specialist-bundle' and attach to 04_kaggle_apex90_gpu_submission.ipynb!")
"""
        ),
    ]
    out = NB_DIR / "06_colab_apex90_v5_specialists.ipynb"
    out.write_text(json.dumps(make_notebook(cells), indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_colab_v5_notebook()
    print("Generated APEX-90 v5 Colab notebook:", p)
