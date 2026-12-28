import React from 'react';
import { DiagnosticsPayload } from '../types';
import { FAMILY_COLORS } from '../utils/forensics';

interface Props {
  data: DiagnosticsPayload;
}

export const EvolutionPanel: React.FC<Props> = ({ data }) => {
  const runs = data.ablation_history;
  const bestRun = runs[runs.length - 1];
  const m2f = data.meta.model_to_family;
  const pc = data.phase_comparison;

  const sortedRecalls = Object.entries(bestRun.per_class_recall).sort(
    (a, b) => a[1] - b[1]
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Phase 2 vs Phase 3 5-Second Upgrade Impact Banner */}
      {pc && (
        <section className="panel" aria-label="Phase 2 to Phase 3 red-team upgrade lift">
          <div className="panel-header" style={{ marginBottom: 12 }}>
            <div>
              <h2 className="panel-title">
                Phase 2 to Phase 3 Grandmaster Upgrade Summary
              </h2>
              <p className="panel-desc">
                Measured on identical 5-fold unseen-prompt splits (2,699 OOF passages) after PCA-1024 LEACE regularization, Joint Cross-Modal Fusion, and Super-Group Sibling Specialists.
              </p>
            </div>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))',
              gap: 10,
            }}
          >
            <div style={{ padding: '11px 14px', borderRadius: 6, background: 'var(--accent-soft)', border: '1px solid var(--accent-primary)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--accent-primary)', fontWeight: 600 }}>
                Raw OOF Balanced Acc
              </div>
              <div className="mono" style={{ fontSize: '1.22rem', fontWeight: 700, marginTop: 3 }}>
                {(pc.phase2_bacc * 100).toFixed(2)}% → {(pc.phase3_bacc * 100).toFixed(2)}%
              </div>
              <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--positive)', fontWeight: 600 }}>
                +{((pc.phase3_bacc - pc.phase2_bacc) * 100).toFixed(2)} pp lift
              </div>
            </div>

            <div style={{ padding: '11px 14px', borderRadius: 6, background: '#FAFBFD', border: '1px solid var(--border-hairline)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--ink-secondary)' }}>
                + Damped Sinkhorn (γ=0.20)
              </div>
              <div className="mono" style={{ fontSize: '1.22rem', fontWeight: 700, marginTop: 3, color: 'var(--positive)' }}>
                {(pc.phase3_sinkhorn_020_bacc * 100).toFixed(2)}%
              </div>
              <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--ink-muted)' }}>
                Prior-shift verified
              </div>
            </div>

            <div style={{ padding: '11px 14px', borderRadius: 6, background: '#FAFBFD', border: '1px solid var(--border-hairline)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--ink-secondary)' }}>
                Multi-Class OOF LogLoss
              </div>
              <div className="mono" style={{ fontSize: '1.22rem', fontWeight: 700, marginTop: 3 }}>
                {pc.phase2_logloss.toFixed(3)} → {pc.phase3_logloss.toFixed(3)}
              </div>
              <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--positive)', fontWeight: 600 }}>
                {(pc.phase3_logloss - pc.phase2_logloss).toFixed(4)} sharper
              </div>
            </div>

            <div style={{ padding: '11px 14px', borderRadius: 6, background: '#FAFBFD', border: '1px solid var(--border-hairline)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--ink-secondary)' }}>
                6-Lab Attribution Acc
              </div>
              <div className="mono" style={{ fontSize: '1.22rem', fontWeight: 700, marginTop: 3 }}>
                {(pc.phase2_lab_acc * 100).toFixed(2)}% → {(pc.phase3_lab_acc * 100).toFixed(2)}%
              </div>
              <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--positive)', fontWeight: 600 }}>
                +{((pc.phase3_lab_acc - pc.phase2_lab_acc) * 100).toFixed(2)} pp cross-lab
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Top Row: OOF Balanced Accuracy Progression */}
      <section className="panel" aria-label="OOF balanced accuracy progression">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              5-Fold Leak-Free OOF Balanced Accuracy Progression
            </h2>
            <p className="panel-desc">
              Every checkpoint evaluated strictly on unseen prompts via locked
              StratifiedGroupKFold(prompt_id).
            </p>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {runs.map((run, idx) => {
            const pct = run.balanced_accuracy * 100;
            const labPct = run.lab_accuracy * 100;
            const isBest = idx === runs.length - 1;
            const isLeace = run.name.includes('SVD_LEACE');
            return (
              <div
                key={run.name}
                className="evolution-row"
                style={{
                  background: isBest ? 'var(--accent-soft)' : '#FAFBFD',
                  border: `1px solid ${
                    isBest ? 'var(--accent-primary)' : 'var(--border-hairline)'
                  }`,
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div
                    className="mono"
                    style={{
                      fontSize: '0.8rem',
                      fontWeight: isBest || isLeace ? 700 : 500,
                      color: 'var(--ink-primary)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                    title={run.name}
                  >
                    {run.name}
                  </div>
                  <div style={{ fontSize: '0.72rem', color: 'var(--ink-muted)' }}>
                    LogLoss {run.log_loss.toFixed(3)} | Recall Std{' '}
                    {(run.recall_std * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="evolution-bar-col">
                  <div className="bar-track" style={{ height: 14 }}>
                    <div
                      className="bar-fill"
                      style={{
                        width: `${Math.min(100, pct)}%`,
                        background: isBest
                          ? 'var(--accent-primary)'
                          : isLeace
                            ? 'var(--positive)'
                            : '#5C7FA8',
                      }}
                    />
                  </div>
                </div>

                <div style={{ textAlign: 'right' }} className="mono">
                  <div style={{ fontSize: '0.92rem', fontWeight: 700 }}>
                    {pct.toFixed(2)}%
                  </div>
                  <div style={{ fontSize: '0.72rem', color: 'var(--ink-secondary)' }}>
                    Lab {labPct.toFixed(1)}%
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Bottom Row: Per-Class Recall Balance + Intra-Family & Length Audit */}
      <div className="split-equal">
        <section className="panel" aria-label="18 class recall balance">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                18-Class Recall Balance (Worst to Best)
              </h2>
              <p className="panel-desc">
                Identifies the exact bottleneck models dragging down Balanced
                Accuracy in {bestRun.name}.
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
            {sortedRecalls.map(([model, rec]) => {
              const fam = m2f[model];
              const pct = rec * 100;
              const p2Pct = pc ? (pc.phase2_per_class_recall[model] ?? rec) * 100 : null;
              const deltaPp = p2Pct !== null ? pct - p2Pct : null;
              return (
                <div
                  key={model}
                  className={pc ? 'recall-row' : 'recall-row-simple'}
                >
                  <div
                    className="mono"
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 6,
                      minWidth: 0,
                    }}
                    title={`${model} (${fam})`}
                  >
                    <span
                      style={{
                        width: 7,
                        height: 7,
                        borderRadius: 99,
                        flexShrink: 0,
                        background: FAMILY_COLORS[fam],
                      }}
                    />
                    <span
                      style={{
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {model}
                    </span>
                  </div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${pct}%`,
                        background:
                          pct < 45
                            ? 'var(--negative)'
                            : pct < 65
                              ? 'var(--warning)'
                              : FAMILY_COLORS[fam],
                      }}
                    />
                    {p2Pct !== null && (
                      <div
                        title={`Phase 2 baseline: ${p2Pct.toFixed(1)}%`}
                        style={{
                          position: 'absolute',
                          top: 0,
                          bottom: 0,
                          left: `${Math.min(99, p2Pct)}%`,
                          width: 2,
                          background: '#102033',
                          opacity: 0.75,
                        }}
                      />
                    )}
                  </div>
                  <div className="mono" style={{ textAlign: 'right', fontWeight: 600 }}>
                    {pct.toFixed(1)}%
                  </div>
                  {deltaPp !== null && (
                    <div
                      className="mono"
                      style={{
                        textAlign: 'right',
                        fontSize: '0.72rem',
                        fontWeight: 600,
                        color:
                          deltaPp > 0.2
                            ? 'var(--positive)'
                            : deltaPp < -0.2
                              ? 'var(--negative)'
                              : 'var(--ink-muted)',
                      }}
                    >
                      {deltaPp >= 0 ? '+' : ''}
                      {deltaPp.toFixed(1)}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* Intra-Family Conditional Accuracy */}
          <section className="panel" aria-label="Intra-family sibling accuracy">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">
                  Lab Recall vs. Intra-Family Sibling Accuracy
                </h2>
                <p className="panel-desc">
                  Separates cross-lab attribution from the core fine-grained
                  sibling bottleneck inside multi-model labs.
                </p>
              </div>
            </div>

            <div className="table-wrapper" tabIndex={0} role="region" aria-label="Intra-family recall table">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">AI Lab</th>
                    <th scope="col">Lab Recall</th>
                    <th scope="col">Sibling Conditional Acc</th>
                    <th scope="col">Gap</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(bestRun.intra_family).map(([fam, st]) => {
                    const diffPp = (st.sibling_cond_acc - st.lab_recall) * 100;
                    return (
                    <tr key={fam}>
                      <th scope="row">
                        <span
                          className="pill-fam"
                          style={{ background: FAMILY_COLORS[fam] }}
                        >
                          {fam}
                        </span>
                      </th>
                      <td className="mono">{(st.lab_recall * 100).toFixed(1)}%</td>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {(st.sibling_cond_acc * 100).toFixed(1)}%
                      </td>
                      <td
                        className="mono"
                        style={{
                          color: diffPp < 0 ? 'var(--negative)' : 'var(--positive)',
                        }}
                      >
                        {diffPp >= 0 ? '+' : ''}
                        {diffPp.toFixed(1)} pp
                      </td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Passage Length Stability */}
          <section className="panel" aria-label="Passage length robustness">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Length-Bucket Robustness Audit</h2>
                <p className="panel-desc">
                  Balanced Accuracy across short, medium, and long unseen
                  passages.
                </p>
              </div>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
              {[
                { key: 'short_lt_90w', label: 'Short (< 90w)' },
                { key: 'mid_90_160w', label: 'Mid (90–160w)' },
                { key: 'long_gt_160w', label: 'Long (> 160w)' },
              ].map((b) => (
                <div
                  key={b.key}
                  style={{
                    padding: '12px 12px',
                    background: '#FAFBFD',
                    border: '1px solid var(--border-hairline)',
                    borderRadius: 6,
                  }}
                >
                  <div style={{ fontSize: '0.76rem', color: 'var(--ink-secondary)' }}>
                    {b.label}
                  </div>
                  <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 700, marginTop: 4 }}>
                    {((bestRun.length_bacc[b.key] ?? 0) * 100).toFixed(2)}%
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
