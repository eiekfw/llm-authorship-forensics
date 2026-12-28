import React, { useMemo, useState } from 'react';
import { DiagnosticsPayload, LiveOofSim } from '../types';
import { FAMILY_COLORS, simulatePostProcessing } from '../utils/forensics';

interface Props {
  data: DiagnosticsPayload;
  activeSim: LiveOofSim;
  simSourceLabel: string;
}

export const ThresholdLabPanel: React.FC<Props> = ({
  data,
  activeSim,
  simSourceLabel,
}) => {
  const models = data.meta.models_family_order;
  const m2f = data.meta.model_to_family;

  const [temperature, setTemperature] = useState<number>(1.0);
  const [sinkhorn, setSinkhorn] = useState<number>(0.0);
  const [biases, setBiases] = useState<number[]>(() => models.map(() => 0.0));
  const [activePreset, setActivePreset] = useState<'raw' | 'optimal' | 'sinkhorn' | 'both' | 'custom'>('raw');

  const baseline = useMemo(
    () =>
      simulatePostProcessing(
        activeSim,
        models,
        m2f,
        1.0,
        models.map(() => 0.0),
        0.0
      ),
    [activeSim, models, m2f]
  );

  const current = useMemo(
    () =>
      simulatePostProcessing(
        activeSim,
        models,
        m2f,
        temperature,
        biases,
        sinkhorn
      ),
    [activeSim, models, m2f, temperature, biases, sinkhorn]
  );

  const deltaBacc = (current.balancedAccuracy - baseline.balancedAccuracy) * 100;
  const deltaStd = (current.recallStd - baseline.recallStd) * 100;

  const applyPreset = (kind: 'raw' | 'optimal' | 'sinkhorn' | 'both') => {
    setActivePreset(kind);
    if (kind === 'raw') {
      setTemperature(1.0);
      setSinkhorn(0.0);
      setBiases(models.map(() => 0.0));
    } else if (kind === 'optimal') {
      setTemperature(activeSim.optimal_temperature);
      setSinkhorn(0.0);
      setBiases([...activeSim.optimal_bias_family_order]);
    } else if (kind === 'sinkhorn') {
      setTemperature(activeSim.optimal_temperature);
      setSinkhorn(0.2);
      setBiases(models.map(() => 0.0));
    } else {
      setTemperature(activeSim.optimal_temperature);
      setSinkhorn(0.2);
      setBiases([...activeSim.optimal_bias_family_order]);
    }
  };

  return (
    <div className="split-2col">
      {/* Left: Interactive Controls */}
      <section className="panel" aria-label="Interactive threshold and logit bias controls">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Counterfactual Balanced Accuracy & Logit-Bias Lab
            </h2>
            <p className="panel-desc">
              Live browser computation over all{' '}
              <span className="mono">{activeSim.y_true.length}</span> real OOF
              passages ({simSourceLabel}). Tune temperature, Sinkhorn marginal
              damping, or per-class logit offsets in real time.
            </p>
          </div>
        </div>

        {/* Presets */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 16 }}>
          <button
            type="button"
            className={`btn btn-sm ${activePreset === 'raw' ? 'btn-primary' : ''}`}
            onClick={() => applyPreset('raw')}
          >
            Reset to raw argmax
          </button>
          <button
            type="button"
            className={`btn btn-sm ${activePreset === 'optimal' ? 'btn-primary' : ''}`}
            onClick={() => applyPreset('optimal')}
          >
            Apply Nested-OOF Optimal Bias
          </button>
          <button
            type="button"
            className={`btn btn-sm ${activePreset === 'sinkhorn' ? 'btn-primary' : ''}`}
            onClick={() => applyPreset('sinkhorn')}
          >
            Damped Sinkhorn (0.20)
          </button>
          <button
            type="button"
            className={`btn btn-sm ${activePreset === 'both' ? 'btn-primary' : ''}`}
            onClick={() => applyPreset('both')}
          >
            Optimal Bias + Sinkhorn (0.20)
          </button>
        </div>

        {/* Global Calibration Sliders */}
        <div
          style={{
            padding: '12px 14px',
            background: '#FAFBFD',
            border: '1px solid var(--border-hairline)',
            borderRadius: 6,
            marginBottom: 16,
          }}
        >
          <div className="slider-row" style={{ borderBottomColor: 'var(--border-hairline)' }}>
            <label htmlFor="temp-slider" style={{ fontWeight: 600 }}>
              Temperature (τ)
            </label>
            <input
              id="temp-slider"
              type="range"
              min={0.25}
              max={2.5}
              step={0.05}
              value={temperature}
              onChange={(e) => {
                setActivePreset('custom');
                setTemperature(Number(e.target.value));
              }}
            />
            <span className="mono" style={{ textAlign: 'right', fontWeight: 600 }}>
              {temperature.toFixed(2)}
            </span>
          </div>

          <div className="slider-row" style={{ borderBottom: 'none' }}>
            <label htmlFor="sinkhorn-slider" style={{ fontWeight: 600 }}>
              Sinkhorn Damping (γ)
            </label>
            <input
              id="sinkhorn-slider"
              type="range"
              min={0}
              max={0.6}
              step={0.05}
              value={sinkhorn}
              onChange={(e) => {
                setActivePreset('custom');
                setSinkhorn(Number(e.target.value));
              }}
            />
            <span className="mono" style={{ textAlign: 'right', fontWeight: 600 }}>
              {sinkhorn.toFixed(2)}
            </span>
          </div>
        </div>

        {/* 18 Per-Class Logit Bias Sliders */}
        <div style={{ fontSize: '0.82rem', fontWeight: 600, marginBottom: 6 }}>
          Per-class logit bias b_k (-0.80 to +0.80)
        </div>
        <div style={{ maxHeight: 440, overflowY: 'auto', paddingRight: 4 }}>
          {models.map((m, idx) => (
            <div key={m} className="slider-row">
              <label
                htmlFor={`bias-${m}`}
                className="mono"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                }}
              >
                <span
                  style={{
                    width: 7,
                    height: 7,
                    borderRadius: 99,
                    background: FAMILY_COLORS[m2f[m]],
                    flexShrink: 0,
                  }}
                />
                {m}
              </label>
              <input
                id={`bias-${m}`}
                type="range"
                min={-0.8}
                max={0.8}
                step={0.02}
                value={biases[idx]}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setBiases((prev) => {
                    const next = [...prev];
                    next[idx] = val;
                    return next;
                  });
                }}
              />
              <span
                className="mono"
                style={{
                  textAlign: 'right',
                  color:
                    biases[idx] > 0.01
                      ? 'var(--positive)'
                      : biases[idx] < -0.01
                        ? 'var(--negative)'
                        : 'var(--ink-muted)',
                }}
              >
                {biases[idx] >= 0 ? '+' : ''}
                {biases[idx].toFixed(2)}
              </span>
            </div>
          ))}
        </div>
      </section>

      {/* Right: Before vs. After Live Readout + Per-Class Recall Delta */}
      <aside style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        <section className="panel" aria-label="Counterfactual metric comparison">
          <div className="panel-header">
            <h2 className="panel-title">Before vs. After Counterfactual Impact</h2>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, 1fr)',
              gap: 10,
              marginBottom: 14,
            }}
          >
            <div style={{ padding: 11, background: '#FAFBFD', borderRadius: 6, border: '1px solid var(--border-hairline)' }}>
              <div style={{ fontSize: '0.74rem', color: 'var(--ink-secondary)' }}>
                Raw Argmax
              </div>
              <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 700 }}>
                {(baseline.balancedAccuracy * 100).toFixed(2)}%
              </div>
            </div>
            <div style={{ padding: 11, background: 'var(--accent-soft)', borderRadius: 6, border: '1px solid var(--accent-primary)' }}>
              <div style={{ fontSize: '0.74rem', color: 'var(--accent-primary)', fontWeight: 600 }}>
                Simulated BAcc
              </div>
              <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--accent-primary)' }}>
                {(current.balancedAccuracy * 100).toFixed(2)}%
              </div>
            </div>
            <div style={{ padding: 11, background: '#FAFBFD', borderRadius: 6, border: '1px solid var(--border-hairline)' }}>
              <div style={{ fontSize: '0.74rem', color: 'var(--ink-secondary)' }}>
                Net Delta
              </div>
              <div
                className="mono"
                style={{
                  fontSize: '1.25rem',
                  fontWeight: 700,
                  color:
                    deltaBacc > 0.005
                      ? 'var(--positive)'
                      : deltaBacc < -0.005
                        ? 'var(--negative)'
                        : 'var(--ink-primary)',
                }}
              >
                {deltaBacc >= 0 ? '+' : ''}
                {deltaBacc.toFixed(2)} pp
              </div>
            </div>
          </div>

          <div style={{ fontSize: '0.78rem', color: 'var(--ink-secondary)', marginBottom: 12 }}>
            Recall Std: <span className="mono">{(baseline.recallStd * 100).toFixed(2)}%</span>{' '}
            to <span className="mono">{(current.recallStd * 100).toFixed(2)}%</span> (
            <span className="mono">
              {deltaStd >= 0 ? '+' : ''}
              {deltaStd.toFixed(2)} pp
            </span>
            ) | Official Nested-OOF Audit:{' '}
            <strong className="mono">
              {(data.postprocessing.nested_temp_bias_bacc * 100).toFixed(2)}%
            </strong>{' '}
            (delta{' '}
            <span className="mono">
              {data.postprocessing.delta_nested_bias >= 0 ? '+' : ''}
              {(data.postprocessing.delta_nested_bias * 100).toFixed(2)} pp
            </span>
            )
          </div>

          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Before vs after per-class recall table">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Raw Recall</th>
                  <th scope="col">After</th>
                  <th scope="col">Delta</th>
                  <th scope="col">Pred N</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m, idx) => {
                  const r0 = baseline.perClassRecall[idx] * 100;
                  const r1 = current.perClassRecall[idx] * 100;
                  const diff = r1 - r0;
                  return (
                    <tr key={m}>
                      <th scope="row" className="mono" style={{ fontSize: '0.75rem' }}>
                        {m}
                      </th>
                      <td className="mono">{r0.toFixed(1)}%</td>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {r1.toFixed(1)}%
                      </td>
                      <td
                        className="mono"
                        style={{
                          color:
                            diff > 0.05
                              ? 'var(--positive)'
                              : diff < -0.05
                                ? 'var(--negative)'
                                : 'var(--ink-muted)',
                        }}
                      >
                        {diff >= 0 ? '+' : ''}
                        {diff.toFixed(1)}
                      </td>
                      <td className="mono">{current.predCounts[idx]}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Prior-Shift Sinkhorn Stress Test Audit */}
        <section className="panel" aria-label="Sinkhorn prior shift stress test">
          <div className="panel-header">
            <h2 className="panel-title">Sinkhorn Prior-Shift Stress Test</h2>
          </div>
          <p className="panel-desc" style={{ marginBottom: 10 }}>
            Verifies whether marginal alignment survives if the hidden test set
            has skewed class priors (0.4× to 1.6× imbalance).
          </p>
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Sinkhorn damping stress table">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Damping</th>
                  <th scope="col">Uniform OOF BAcc</th>
                  <th scope="col">Skewed-Prior Stress BAcc</th>
                </tr>
              </thead>
              <tbody>
                {Object.keys(data.postprocessing.sinkhorn_uniform_oof).map((k) => (
                  <tr key={k}>
                    <th scope="row" className="mono">
                      {k.replace('damping_', 'γ = ')}
                    </th>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {(data.postprocessing.sinkhorn_uniform_oof[k] * 100).toFixed(2)}%
                    </td>
                    <td className="mono">
                      {(data.postprocessing.sinkhorn_skewed_stress[k] * 100).toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </aside>
    </div>
  );
};
