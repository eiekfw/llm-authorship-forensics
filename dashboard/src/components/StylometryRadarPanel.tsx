import React, { useState } from 'react';
import { DiagnosticsPayload } from '../types';
import { FAMILY_COLORS } from '../utils/forensics';

interface Props {
  data: DiagnosticsPayload;
}

const PRESETS: { label: string; models: string[] }[] = [
  {
    label: 'Claude Opus Spaced-Dash Split',
    models: ['claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5'],
  },
  {
    label: 'OpenAI 5.6 Siblings',
    models: ['gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra'],
  },
  {
    label: 'Gemini Flash Drift',
    models: ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
  },
  {
    label: 'Cross-Lab Quote & Dash Contrast',
    models: ['gpt-5.6-sol', 'claude-fable-5', 'gemini-3.8-flash', 'kimi-k3'],
  },
];

const SERIES_COLORS = ['#0F52BA', '#0E7C66', '#B45309', '#BE185D'];

export const StylometryRadarPanel: React.FC<Props> = ({ data }) => {
  const [selected, setSelected] = useState<string[]>(PRESETS[3].models);
  const axes = data.radar_axes;
  const profilesByModel = new Map(data.radar_profiles.map((p) => [p.model, p]));

  const toggleModel = (model: string) => {
    setSelected((prev) => {
      if (prev.includes(model)) {
        return prev.length > 1 ? prev.filter((m) => m !== model) : prev;
      }
      if (prev.length >= 4) return [...prev.slice(1), model];
      return [...prev, model];
    });
  };

  // Radar SVG geometry (wide viewBox prevents left/right axis label clipping)
  const cx = 290;
  const cy = 205;
  const maxR = 132;
  const nAxes = axes.length;

  const pointAt = (axisIdx: number, pct: number) => {
    const angle = (Math.PI * 2 * axisIdx) / nAxes - Math.PI / 2;
    const r = (pct / 100) * maxR;
    return {
      x: cx + r * Math.cos(angle),
      y: cy + r * Math.sin(angle),
    };
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="split-2col">
        {/* Left: SVG Multi-Axis Fingerprint Radar */}
        <section className="panel" aria-label="18 model stylometry fingerprint radar">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                Writing Fingerprint Radar (Normalized 0–100 Across 18 Models)
              </h2>
              <p className="panel-desc">
                Compare up to 4 models side-by-side across authentic typographic,
                punctuation, sentence rhythm, and discourse axes measured on
                train.csv.
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className="btn btn-sm"
                onClick={() => setSelected(p.models)}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', justifyContent: 'center', overflowX: 'auto' }}>
            <svg
              viewBox="0 0 580 410"
              style={{ width: '100%', maxWidth: 560, height: 'auto' }}
              role="img"
              aria-label="Radar comparison of selected LLM stylometric fingerprints"
            >
              {/* Concentric grid polygons */}
              {[25, 50, 75, 100].map((ring) => {
                const pts = axes
                  .map((_, i) => {
                    const p = pointAt(i, ring);
                    return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                  })
                  .join(' ');
                return (
                  <polygon
                    key={ring}
                    points={pts}
                    fill={ring === 100 ? '#F8FAFC' : 'none'}
                    stroke="#D3DCE6"
                    strokeWidth={ring === 100 ? 1.2 : 0.8}
                  />
                );
              })}

              {/* Radial axes & labels */}
              {axes.map((ax, i) => {
                const end = pointAt(i, 100);
                const lbl = pointAt(i, 118);
                const anchor =
                  Math.abs(lbl.x - cx) < 15
                    ? 'middle'
                    : lbl.x > cx
                      ? 'start'
                      : 'end';
                return (
                  <g key={ax.key}>
                    <line
                      x1={cx}
                      y1={cy}
                      x2={end.x}
                      y2={end.y}
                      stroke="#CBD5E1"
                      strokeWidth={0.8}
                    />
                    <text
                      x={lbl.x}
                      y={lbl.y}
                      textAnchor={anchor}
                      dominantBaseline="middle"
                      fontSize="10.5"
                      fill="#334155"
                      fontWeight={500}
                    >
                      {ax.label}
                    </text>
                  </g>
                );
              })}

              {/* Selected Model Polygons */}
              {selected.map((model, sIdx) => {
                const prof = profilesByModel.get(model);
                if (!prof) return null;
                const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
                const pts = axes
                  .map((ax, i) => {
                    const p = pointAt(i, prof.norm[ax.key] ?? 0);
                    return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                  })
                  .join(' ');
                return (
                  <g key={model}>
                    <polygon
                      points={pts}
                      fill={color}
                      fillOpacity={0.14}
                      stroke={color}
                      strokeWidth={2.2}
                    />
                    {axes.map((ax, i) => {
                      const p = pointAt(i, prof.norm[ax.key] ?? 0);
                      return (
                        <circle
                          key={ax.key}
                          cx={p.x}
                          cy={p.y}
                          r={3.2}
                          fill={color}
                        />
                      );
                    })}
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="legend-row" style={{ justifyContent: 'center', marginTop: 8 }}>
            {selected.map((m, idx) => (
              <span
                key={m}
                className="mono"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '3px 8px',
                  borderRadius: 5,
                  border: `1.5px solid ${SERIES_COLORS[idx % SERIES_COLORS.length]}`,
                  color: SERIES_COLORS[idx % SERIES_COLORS.length],
                  fontWeight: 600,
                  fontSize: '0.76rem',
                }}
              >
                {m}
              </span>
            ))}
          </div>
        </section>

        {/* Right: 18-Model Selector Matrix + Raw Comparison */}
        <section className="panel" aria-label="Select models to overlay on radar">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Model Selector (Up to 4 Active)</h2>
              <p className="panel-desc">
                Toggle models below to overlay their exact typographic and
                syntactic fingerprint.
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {Object.entries(data.meta.model_families).map(([fam, fModels]) => (
              <div key={fam}>
                <div
                  style={{
                    fontSize: '0.76rem',
                    fontWeight: 600,
                    color: FAMILY_COLORS[fam],
                    marginBottom: 4,
                  }}
                >
                  {fam}
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {fModels.map((m) => {
                    const sIdx = selected.indexOf(m);
                    const isOn = sIdx >= 0;
                    const col = isOn ? SERIES_COLORS[sIdx % SERIES_COLORS.length] : undefined;
                    return (
                      <button
                        key={m}
                        type="button"
                        className="btn btn-sm mono"
                        onClick={() => toggleModel(m)}
                        style={
                          isOn
                            ? {
                                background: col,
                                borderColor: col,
                                color: '#FFFFFF',
                              }
                            : undefined
                        }
                      >
                        {m}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          {/* Raw Metric Comparison for Selected Models */}
          <div style={{ marginTop: 18 }}>
            <div style={{ fontSize: '0.84rem', fontWeight: 600, marginBottom: 8 }}>
              Authentic raw rates (per 100 words unless noted)
            </div>
            <div className="table-wrapper" tabIndex={0} role="region" aria-label="Selected model raw stylometry metrics">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Forensic Axis</th>
                    {selected.map((m, idx) => (
                      <th
                        key={m}
                        scope="col"
                        className="mono"
                        title={m}
                        style={{
                          color: SERIES_COLORS[idx % SERIES_COLORS.length],
                          fontSize: '0.74rem',
                        }}
                      >
                        {m
                          .replace('gemini-3.1-pro-preview', 'gem-3.1-pro')
                          .replace('gemini-3.', 'gem-3.')
                          .replace('claude-', 'cl-')}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {axes.map((ax) => (
                    <tr key={ax.key}>
                      <th scope="row">{ax.label}</th>
                      {selected.map((m) => (
                        <td key={m} className="mono">
                          {(profilesByModel.get(m)?.raw[ax.key] ?? 0).toFixed(3)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
