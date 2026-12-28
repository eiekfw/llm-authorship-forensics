import React, { useMemo, useState } from 'react';
import { DiagnosticsPayload } from '../types';
import {
  FAMILY_COLORS,
  shortModelName,
  tokenizeForensicHighlights,
} from '../utils/forensics';

interface Props {
  data: DiagnosticsPayload;
}

export const ConfusionMatrixPanel: React.FC<Props> = ({ data }) => {
  const models = data.meta.models_family_order;
  const m2f = data.meta.model_to_family;
  const [selectedRunIdx, setSelectedRunIdx] = useState<number>(
    data.ablation_history.length - 1
  );
  const [showHighlights, setShowHighlights] = useState<boolean>(true);
  const [selectedCell, setSelectedCell] = useState<{
    trueModel: string;
    predModel: string;
  }>(() => {
    const top = data.top_confused_pairs[0];
    return top
      ? { trueModel: top.true_model, predModel: top.pred_model }
      : { trueModel: models[0], predModel: models[1] };
  });

  const activeRun = data.ablation_history[selectedRunIdx];
  const cm = activeRun.confusion_matrix_family_order;

  // Determine where each AI lab boundary begins for visual family framing
  const familyStarts = useMemo(() => {
    const starts = new Set<number>();
    let prev = '';
    models.forEach((m, idx) => {
      const fam = m2f[m];
      if (idx > 0 && fam !== prev) starts.add(idx);
      prev = fam;
    });
    return starts;
  }, [models, m2f]);

  const maxOffDiag = useMemo(() => {
    let mx = 1;
    for (let i = 0; i < cm.length; i++) {
      for (let j = 0; j < cm.length; j++) {
        if (i !== j && cm[i][j] > mx) mx = cm[i][j];
      }
    }
    return mx;
  }, [cm]);

  const pairKey = `${selectedCell.trueModel}__${selectedCell.predModel}`;
  const examples = data.error_examples[pairKey] ?? [];
  const sameFamily =
    m2f[selectedCell.trueModel] === m2f[selectedCell.predModel];

  return (
    <div className="split-2col">
      {/* Left: 18x18 Family-Grouped Confusion Matrix */}
      <section className="panel" aria-label="18 by 18 confusion matrix">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Family-Grouped 18×18 Confusion Matrix
            </h2>
            <p className="panel-desc">
              Ordered by AI lab with heavy dividers between labs. Click any
              off-diagonal cell to inspect real misclassified out-of-fold
              passages.
            </p>
          </div>
          <label style={{ fontSize: '0.82rem', display: 'flex', gap: 8, alignItems: 'center' }}>
            <span>Checkpoint:</span>
            <select
              value={selectedRunIdx}
              onChange={(e) => setSelectedRunIdx(Number(e.target.value))}
              style={{
                padding: '5px 8px',
                borderRadius: 6,
                border: '1px solid var(--border-strong)',
                background: 'var(--bg-surface)',
                fontSize: '0.8rem',
              }}
            >
              {data.ablation_history.map((run, idx) => (
                <option key={run.name} value={idx}>
                  {run.name} ({(run.balanced_accuracy * 100).toFixed(2)}%)
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="legend-row" style={{ marginBottom: 12 }}>
          {Object.entries(FAMILY_COLORS).map(([fam, col]) => (
            <span key={fam} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <span
                style={{
                  width: 9,
                  height: 9,
                  borderRadius: 2,
                  background: col,
                  display: 'inline-block',
                }}
              />
              {fam}
            </span>
          ))}
        </div>

        <div className="matrix-scroll" tabIndex={0} role="region" aria-label="Scrollable confusion matrix">
          <table className="cm-table">
            <thead>
              <tr>
                <th scope="col" style={{ textAlign: 'right', paddingRight: 8, color: 'var(--ink-muted)' }}>
                  True \ Pred
                </th>
                {models.map((m, j) => (
                  <th
                    key={m}
                    scope="col"
                    className={`cm-col-head ${familyStarts.has(j) ? 'fam-border-left' : ''}`}
                    title={`${m} (${m2f[m]})`}
                  >
                    <div
                      className="cm-col-label"
                      style={{ color: FAMILY_COLORS[m2f[m]] }}
                    >
                      {shortModelName(m)}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {models.map((mRow, i) => {
                const rowSum = cm[i].reduce((a, b) => a + b, 0) || 1;
                return (
                  <tr key={mRow}>
                    <th
                      scope="row"
                      className={`cm-row-head ${familyStarts.has(i) ? 'fam-border-top' : ''}`}
                      title={`${mRow} (${m2f[mRow]})`}
                    >
                      <span
                        style={{
                          display: 'inline-block',
                          width: 6,
                          height: 6,
                          borderRadius: 99,
                          background: FAMILY_COLORS[m2f[mRow]],
                          marginRight: 5,
                        }}
                      />
                      {shortModelName(mRow)}
                    </th>
                    {models.map((mCol, j) => {
                      const val = cm[i][j];
                      const isDiag = i === j;
                      const isSel =
                        selectedCell.trueModel === mRow &&
                        selectedCell.predModel === mCol;
                      let bg = '#F8FAFC';
                      let fg = '#94A3B8';
                      if (isDiag) {
                        const alpha = 0.14 + 0.82 * (val / rowSum);
                        bg = `rgba(15, 82, 186, ${alpha.toFixed(2)})`;
                        fg = val / rowSum > 0.48 ? '#FFFFFF' : '#102033';
                      } else if (val > 0) {
                        const intensity = Math.min(1, val / maxOffDiag);
                        const isSib = m2f[mRow] === m2f[mCol];
                        // Warm crimson for sibling confusions, amber-rust for cross-lab errors
                        bg = isSib
                          ? `rgba(190, 24, 93, ${(0.12 + 0.78 * intensity).toFixed(2)})`
                          : `rgba(180, 83, 9, ${(0.12 + 0.72 * intensity).toFixed(2)})`;
                        fg = intensity > 0.52 ? '#FFFFFF' : '#102033';
                      }
                      return (
                        <td
                          key={mCol}
                          className={`${familyStarts.has(i) ? 'fam-border-top' : ''} ${
                            familyStarts.has(j) ? 'fam-border-left' : ''
                          }`}
                        >
                          <button
                            type="button"
                            className={`cm-cell-btn ${isSel ? 'cm-cell-selected' : ''}`}
                            style={{ backgroundColor: bg, color: fg }}
                            title={`True: ${mRow} | Pred: ${mCol} | Count: ${val} (${(
                              (val / rowSum) *
                              100
                            ).toFixed(1)}%)`}
                            onClick={() =>
                              setSelectedCell({ trueModel: mRow, predModel: mCol })
                            }
                          >
                            {val > 0 ? val : '·'}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Top Confused Pairs Quick Jump */}
        <div style={{ marginTop: 16 }}>
          <div style={{ fontSize: '0.82rem', fontWeight: 600, marginBottom: 8 }}>
            Top misclassified model pairs (click to inspect passages)
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {data.top_confused_pairs.slice(0, 10).map((pair) => {
              const active =
                selectedCell.trueModel === pair.true_model &&
                selectedCell.predModel === pair.pred_model;
              return (
                <button
                  key={`${pair.true_model}-${pair.pred_model}`}
                  type="button"
                  className={`btn btn-sm ${active ? 'btn-active' : ''}`}
                  onClick={() =>
                    setSelectedCell({
                      trueModel: pair.true_model,
                      predModel: pair.pred_model,
                    })
                  }
                >
                  <span className="mono">{shortModelName(pair.true_model)}</span>
                  <span style={{ color: 'var(--ink-muted)' }}>as</span>
                  <span className="mono">{shortModelName(pair.pred_model)}</span>
                  <span
                    className="mono"
                    style={{
                      padding: '1px 5px',
                      borderRadius: 4,
                      background: pair.same_family ? '#FCE7F3' : '#FEF3C7',
                      color: pair.same_family ? '#9D174D' : '#92400E',
                      fontWeight: 600,
                    }}
                  >
                    {pair.count}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* Right: Direct-Manipulation Passage Forensics Inspector */}
      <aside className="panel" aria-label="Misclassified passage forensic inspector">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Passage Forensic Inspector</h2>
            <p className="panel-desc">
              {selectedCell.trueModel === selectedCell.predModel ? (
                <>Diagonal cell selected ({selectedCell.trueModel}). Click an off-diagonal confusion cell to inspect error passages.</>
              ) : (
                <>
                  True{' '}
                  <strong style={{ color: FAMILY_COLORS[m2f[selectedCell.trueModel]] }}>
                    {selectedCell.trueModel}
                  </strong>{' '}
                  misclassified as{' '}
                  <strong style={{ color: FAMILY_COLORS[m2f[selectedCell.predModel]] }}>
                    {selectedCell.predModel}
                  </strong>{' '}
                  ({sameFamily ? 'Intra-family sibling confusion' : 'Cross-lab confusion'})
                </>
              )}
            </p>
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
            padding: '8px 10px',
            background: 'var(--bg-recessed)',
            borderRadius: 6,
            marginBottom: 14,
            fontSize: '0.76rem',
          }}
        >
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={showHighlights}
              onChange={(e) => setShowHighlights(e.target.checked)}
            />
            <span>Highlight typographic markers</span>
          </label>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            <span className="hl-em-spaced">spaced —</span>
            <span className="hl-em-unspaced">tight—</span>
            <span className="hl-curly">curly ’ “”</span>
            <span className="hl-straight">straight ' "</span>
            <span className="hl-semi">;</span>
          </div>
        </div>

        {examples.length === 0 ? (
          <div
            style={{
              padding: '28px 16px',
              textAlign: 'center',
              color: 'var(--ink-secondary)',
              background: '#FAFBFD',
              borderRadius: 6,
              border: '1px dashed var(--border-strong)',
              fontSize: '0.85rem',
            }}
          >
            No misclassified passages recorded for this cell in the best stacker
            checkpoint. Select one of the highlighted off-diagonal confusion
            pairs on the left to inspect authentic OOF examples.
          </div>
        ) : (
          <div style={{ maxHeight: 650, overflowY: 'auto', paddingRight: 2 }}>
            {examples.map((ex) => (
              <article key={ex.id} className="passage-card">
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    justifyContent: 'space-between',
                    gap: 6,
                    fontSize: '0.76rem',
                    color: 'var(--ink-secondary)',
                  }}
                >
                  <span className="mono">
                    ID {ex.id} | Fold {ex.fold} | {ex.word_count} words
                  </span>
                  <span className="mono">
                    P(true)={(ex.true_prob * 100).toFixed(1)}% vs P(pred)=
                    {(ex.pred_prob * 100).toFixed(1)}%
                  </span>
                </div>

                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 7 }}>
                  {ex.top3.map((t, idx) => (
                    <span
                      key={t.model}
                      className="mono"
                      style={{
                        fontSize: '0.72rem',
                        padding: '2px 6px',
                        borderRadius: 4,
                        background:
                          t.model === ex.true_model
                            ? '#D1FAE5'
                            : idx === 0
                              ? '#FCE7F3'
                              : '#E9EEF4',
                        color:
                          t.model === ex.true_model
                            ? '#065F46'
                            : idx === 0
                              ? '#9D174D'
                              : '#102033',
                      }}
                    >
                      #{idx + 1} {shortModelName(t.model)} {(t.prob * 100).toFixed(1)}%
                    </span>
                  ))}
                </div>

                <p className="passage-text">
                  {showHighlights
                    ? tokenizeForensicHighlights(ex.text).map((sp, i) =>
                        sp.kind === 'plain' ? (
                          <React.Fragment key={i}>{sp.text}</React.Fragment>
                        ) : (
                          <mark key={i} className={`hl-${sp.kind}`}>
                            {sp.text}
                          </mark>
                        )
                      )
                    : ex.text}
                </p>
              </article>
            ))}
          </div>
        )}
      </aside>
    </div>
  );
};
