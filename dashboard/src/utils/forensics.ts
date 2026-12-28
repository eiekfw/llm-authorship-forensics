import { LiveOofSim } from '../types';

export const FAMILY_COLORS: Record<string, string> = {
  OpenAI: '#0E7C66',
  Anthropic: '#B45309',
  Google: '#1D4ED8',
  ZAI: '#BE185D',
  Qwen: '#0369A1',
  Moonshot: '#4338CA',
};

export function shortModelName(model: string): string {
  return model
    .replace('gemini-3.1-pro-preview', 'gem-3.1-pro')
    .replace('gemini-3.', 'gem-3.')
    .replace('claude-opus-', 'cl-opus-')
    .replace('claude-sonnet-', 'cl-sonnet-')
    .replace('claude-fable-', 'cl-fable-')
    .replace('gpt-5.6-', 'gpt5.6-')
    .replace('glm-5.3-flash', 'glm5.3-fl')
    .replace('qwen3.8-max', 'qwen3.8');
}

export interface CounterfactualResult {
  balancedAccuracy: number;
  labAccuracy: number;
  recallStd: number;
  perClassRecall: number[];
  worst3: { idx: number; recall: number }[];
  predCounts: number[];
}

export function simulatePostProcessing(
  sim: LiveOofSim,
  models: string[],
  modelToFamily: Record<string, string>,
  temperature: number,
  biases: number[],
  sinkhornDamping: number
): CounterfactualResult {
  const n = sim.y_true.length;
  const k = models.length;
  const eps = 1e-7;

  // Step 1: Temperature + Per-class logit bias -> softmax probabilities
  const probs: Float64Array[] = new Array(n);
  const invT = 1.0 / Math.max(0.05, temperature);

  for (let i = 0; i < n; i++) {
    const row = sim.probs[i];
    const scaled = new Float64Array(k);
    let maxVal = -Infinity;
    for (let c = 0; c < k; c++) {
      const p = Math.min(1 - eps, Math.max(eps, row[c]));
      const z = Math.log(p) * invT + biases[c];
      scaled[c] = z;
      if (z > maxVal) maxVal = z;
    }
    let sumExp = 0;
    for (let c = 0; c < k; c++) {
      const e = Math.exp(scaled[c] - maxVal);
      scaled[c] = e;
      sumExp += e;
    }
    for (let c = 0; c < k; c++) {
      scaled[c] /= sumExp;
    }
    probs[i] = scaled;
  }

  // Step 2: Optional conservative damped Sinkhorn-Knopp column balancing (fold-wise to mirror test batch evaluation)
  if (sinkhornDamping > 0.001) {
    const foldBuckets = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      const f = sim.folds[i] ?? 0;
      const arr = foldBuckets.get(f);
      if (arr) arr.push(i);
      else foldBuckets.set(f, [i]);
    }
    for (const indices of foldBuckets.values()) {
      const targetCol = indices.length / k;
      for (let iter = 0; iter < 15; iter++) {
        const colSums = new Float64Array(k);
        for (const idx of indices) {
          const r = probs[idx];
          for (let c = 0; c < k; c++) colSums[c] += r[c];
        }
        const mult = new Float64Array(k);
        for (let c = 0; c < k; c++) {
          mult[c] = Math.pow(targetCol / Math.max(1e-12, colSums[c]), sinkhornDamping);
        }
        for (const idx of indices) {
          const r = probs[idx];
          let rowSum = 0;
          for (let c = 0; c < k; c++) {
            r[c] *= mult[c];
            rowSum += r[c];
          }
          for (let c = 0; c < k; c++) r[c] /= Math.max(1e-12, rowSum);
        }
      }
    }
  }

  // Step 3: Evaluate Balanced Accuracy, Lab Accuracy, and per-class Recall
  const tp = new Int32Array(k);
  const total = new Int32Array(k);
  const predCounts = new Int32Array(k);
  let labCorrect = 0;

  for (let i = 0; i < n; i++) {
    const y = sim.y_true[i];
    total[y]++;
    const r = probs[i];
    let bestC = 0;
    let bestP = r[0];
    for (let c = 1; c < k; c++) {
      if (r[c] > bestP) {
        bestP = r[c];
        bestC = c;
      }
    }
    predCounts[bestC]++;
    if (bestC === y) tp[y]++;
    if (modelToFamily[models[bestC]] === modelToFamily[models[y]]) {
      labCorrect++;
    }
  }

  const perClassRecall = Array.from({ length: k }, (_, c) =>
    total[c] > 0 ? tp[c] / total[c] : 0
  );
  const bacc = perClassRecall.reduce((a, b) => a + b, 0) / k;
  const variance =
    perClassRecall.reduce((acc, r) => acc + Math.pow(r - bacc, 2), 0) / k;

  const worst3 = perClassRecall
    .map((recall, idx) => ({ idx, recall }))
    .sort((a, b) => a.recall - b.recall)
    .slice(0, 3);

  return {
    balancedAccuracy: bacc,
    labAccuracy: labCorrect / n,
    recallStd: Math.sqrt(variance),
    perClassRecall,
    worst3,
    predCounts: Array.from(predCounts),
  };
}

export interface HighlightSpan {
  text: string;
  kind: 'plain' | 'em-spaced' | 'em-unspaced' | 'curly' | 'straight' | 'semi';
}

export function tokenizeForensicHighlights(text: string): HighlightSpan[] {
  const regex = /( \u2014 |\u2014|[\u201c\u201d\u2018\u2019]|["']|;)/g;
  const parts = text.split(regex);
  return parts
    .filter((p) => p.length > 0)
    .map((p) => {
      if (p === ' \u2014 ') return { text: p, kind: 'em-spaced' };
      if (p === '\u2014') return { text: p, kind: 'em-unspaced' };
      if (/^[\u201c\u201d\u2018\u2019]$/.test(p)) return { text: p, kind: 'curly' };
      if (p === '"' || p === "'") return { text: p, kind: 'straight' };
      if (p === ';') return { text: p, kind: 'semi' };
      return { text: p, kind: 'plain' };
    });
}

export function parseUploadedOofCsv(
  csvText: string,
  familyOrderedModels: string[]
): { y_true: number[]; folds: number[]; probs: number[][]; bacc: number } {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 10) throw new Error('CSV file has too few rows.');
  const headers = lines[0].split(',').map((h) => h.trim());
  const modelCol = headers.indexOf('model');
  const foldCol = headers.indexOf('fold');
  if (modelCol < 0) throw new Error('CSV must include a "model" ground-truth column.');

  const probColIndices = familyOrderedModels.map((m) => {
    const idx = headers.indexOf(`prob_${m}`);
    if (idx < 0) throw new Error(`Missing required probability column: prob_${m}`);
    return idx;
  });

  const y_true: number[] = [];
  const folds: number[] = [];
  const probs: number[][] = [];

  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',');
    if (cols.length < headers.length) continue;
    const mIdx = familyOrderedModels.indexOf(cols[modelCol].trim());
    if (mIdx < 0) continue;
    y_true.push(mIdx);
    folds.push(foldCol >= 0 ? Number(cols[foldCol]) || 0 : 0);
    probs.push(probColIndices.map((ci) => Number(cols[ci]) || 0));
  }

  if (y_true.length === 0) throw new Error('No valid rows matched the 18 official models.');

  const k = familyOrderedModels.length;
  const tp = new Int32Array(k);
  const tot = new Int32Array(k);
  for (let i = 0; i < y_true.length; i++) {
    const y = y_true[i];
    tot[y]++;
    let bestC = 0;
    for (let c = 1; c < k; c++) {
      if (probs[i][c] > probs[i][bestC]) bestC = c;
    }
    if (bestC === y) tp[y]++;
  }
  const bacc =
    Array.from({ length: k }, (_, c) => (tot[c] > 0 ? tp[c] / tot[c] : 0)).reduce(
      (a, b) => a + b,
      0
    ) / k;

  return { y_true, folds, probs, bacc };
}
