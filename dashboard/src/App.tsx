import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Grid,
  Radar,
  Sliders,
  Upload,
} from 'lucide-react';
import { DiagnosticsPayload, LiveOofSim } from './types';
import { ConfusionMatrixPanel } from './components/ConfusionMatrixPanel';
import { StylometryRadarPanel } from './components/StylometryRadarPanel';
import { EvolutionPanel } from './components/EvolutionPanel';
import { ThresholdLabPanel } from './components/ThresholdLabPanel';
import { parseUploadedOofCsv } from './utils/forensics';

type TabKey = 'confusion' | 'radar' | 'evolution' | 'threshold';

export function App() {
  const [data, setData] = useState<DiagnosticsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>('confusion');
  const [customSim, setCustomSim] = useState<{
    sim: LiveOofSim;
    label: string;
    rawBacc: number;
  } | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetch('/data/diagnostics.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} loading /data/diagnostics.json`);
        return res.json();
      })
      .then((json: DiagnosticsPayload) => setData(json))
      .catch((err) => setError(String(err)));
  }, []);

  const handleFileUpload = (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file || !data) return;
    setUploadError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result ?? '');
        const parsed = parseUploadedOofCsv(text, data.meta.models_family_order);
        setCustomSim({
          label: `Uploaded ${file.name}`,
          rawBacc: parsed.bacc,
          sim: {
            y_true: parsed.y_true,
            folds: parsed.folds,
            probs: parsed.probs,
            optimal_bias_family_order: data.meta.models_family_order.map(() => 0),
            optimal_temperature: 1.0,
          },
        });
        setActiveTab('threshold');
      } catch (e) {
        setUploadError(e instanceof Error ? e.message : String(e));
      }
    };
    reader.readAsText(file);
    ev.target.value = '';
  };

  if (error) {
    return (
      <main className="workbench-shell">
        <div className="panel">
          <h1 className="brand-title">Diagnostics data not loaded</h1>
          <p className="brand-subtitle">
            Run <code className="mono">python -m src.train_track_b</code> in the project root to generate authentic OOF diagnostics at{' '}
            <code className="mono">dashboard/public/data/diagnostics.json</code>.
          </p>
          <p className="mono" style={{ color: 'var(--negative)', fontSize: '0.84rem' }}>
            {error}
          </p>
        </div>
      </main>
    );
  }

  if (!data) {
    return (
      <main className="workbench-shell">
        <div className="panel">Loading authentic out-of-fold diagnostics...</div>
      </main>
    );
  }

  const bestRun = data.ablation_history[data.ablation_history.length - 1];
  const topPair = data.top_confused_pairs[0];
  const activeSim = customSim ? customSim.sim : data.live_oof_sim;
  const simLabel = customSim ? customSim.label : bestRun.name;

  const tabs: { key: TabKey; label: string; icon: React.ReactNode }[] = [
    { key: 'confusion', label: 'Confusion Matrix & Passages', icon: <Grid size={15} /> },
    { key: 'radar', label: 'Stylometry Fingerprints', icon: <Radar size={15} /> },
    { key: 'evolution', label: 'OOF Evolution & Recall', icon: <Activity size={15} /> },
    { key: 'threshold', label: 'Threshold & Sinkhorn Lab', icon: <Sliders size={15} /> },
  ];

  return (
    <div className="workbench-shell">
      <header className="top-bar">
        <div>
          <h1 className="brand-title">
            Name That LLM — Authorship Forensics Workbench
          </h1>
          <p className="brand-subtitle">
            Interactive out-of-fold error diagnostics across 18 frontier models and 150 unseen-prompt splits.
          </p>
        </div>

        <div className="top-actions">
          <div className="status-chip">
            <span className="status-dot" aria-hidden="true" />
            <span className="mono">
              {data.meta.n_samples.toLocaleString()} OOF passages | {data.meta.n_prompts} prompts
            </span>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            style={{ display: 'none' }}
            onChange={handleFileUpload}
          />
          <button
            type="button"
            className="btn"
            onClick={() => fileInputRef.current?.click()}
            title="Import custom OOF probability CSV (e.g. master_4track_oof.csv from Colab GPU training)"
          >
            <Upload size={15} />
            Import OOF CSV
          </button>
          {customSim && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setCustomSim(null)}
            >
              Restore Track B OOF
            </button>
          )}
        </div>
      </header>

      {uploadError && (
        <div
          role="alert"
          style={{
            marginTop: 12,
            padding: '10px 14px',
            borderRadius: 6,
            background: '#FFF1F2',
            border: '1px solid #FECDD3',
            color: '#9F1239',
            fontSize: '0.84rem',
          }}
        >
          CSV import failed: {uploadError}
        </div>
      )}

      {/* Telemetry Readout Strip */}
      <section className="telemetry-strip" aria-label="Summary OOF metrics">
        <div className="telemetry-cell">
          <div className="telemetry-label">Best Local OOF Balanced Acc</div>
          <div className="telemetry-value mono" style={{ color: 'var(--accent-primary)' }}>
            {((customSim ? customSim.rawBacc : bestRun.balanced_accuracy) * 100).toFixed(2)}%
          </div>
          <div className="telemetry-note">{simLabel}</div>
        </div>
        <div className="telemetry-cell">
          <div className="telemetry-label">6-Lab Attribution Accuracy</div>
          <div className="telemetry-value mono">
            {(bestRun.lab_accuracy * 100).toFixed(2)}%
          </div>
          <div className="telemetry-note">Cross-lab separation rate</div>
        </div>
        <div className="telemetry-cell">
          <div className="telemetry-label">Worst-Class Recall</div>
          <div className="telemetry-value mono" style={{ color: 'var(--negative)' }}>
            {(bestRun.worst_3_classes[0].recall * 100).toFixed(1)}%
          </div>
          <div className="telemetry-note mono">
            {bestRun.worst_3_classes[0].model}
          </div>
        </div>
        <div className="telemetry-cell">
          <div className="telemetry-label">Top Confusion Bottleneck</div>
          <div className="telemetry-value mono" style={{ fontSize: '1.08rem', paddingTop: 4 }}>
            {topPair ? `${topPair.count} errors` : 'None'}
          </div>
          <div className="telemetry-note mono">
            {topPair ? `${topPair.true_model} vs ${topPair.pred_model}` : ''}
          </div>
        </div>
        <div className="telemetry-cell">
          <div className="telemetry-label">Validation Protocol</div>
          <div className="telemetry-value mono" style={{ fontSize: '1.08rem', paddingTop: 4 }}>
            5-Fold Group CV
          </div>
          <div className="telemetry-note">Zero prompt_id overlap</div>
        </div>
      </section>

      {/* Single-Row Accessible Tablist */}
      <div
        role="tablist"
        aria-label="Diagnostic workbench views"
        className="tablist-bar"
      >
        {tabs.map((t) => (
          <button
            key={t.key}
            id={`tab-${t.key}`}
            type="button"
            role="tab"
            aria-selected={activeTab === t.key}
            className="tab-btn"
            onClick={() => setActiveTab(t.key)}
          >
            {t.icon}
            <span>{t.label}</span>
          </button>
        ))}
      </div>

      {/* Tab Panels */}
      <main>
        <div
          role="tabpanel"
          aria-labelledby="tab-confusion"
          hidden={activeTab !== 'confusion'}
        >
          <div className="tabpanel-wrap">
            {activeTab === 'confusion' && <ConfusionMatrixPanel data={data} />}
          </div>
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-radar"
          hidden={activeTab !== 'radar'}
        >
          <div className="tabpanel-wrap">
            {activeTab === 'radar' && <StylometryRadarPanel data={data} />}
          </div>
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-evolution"
          hidden={activeTab !== 'evolution'}
        >
          <div className="tabpanel-wrap">
            {activeTab === 'evolution' && <EvolutionPanel data={data} />}
          </div>
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-threshold"
          hidden={activeTab !== 'threshold'}
        >
          <div className="tabpanel-wrap">
            {activeTab === 'threshold' && (
              <ThresholdLabPanel
                data={data}
                activeSim={activeSim}
                simSourceLabel={simLabel}
              />
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
