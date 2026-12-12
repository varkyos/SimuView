import React, { useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Play, Square, Sparkles } from 'lucide-react';
import type { ChipMaterialStack } from '../physics/materials/materialLibrary';
import type { BpmConfig } from '../physics/solvers/bpmMmiSolver';
import type { FdeCrossSectionConfig } from '../physics/solvers/fdeModeSolver';
import {
  runEmParameterSweepInWorker,
  type EmSweepConfig,
  type EmSweepParamKey,
  type EmSweepPoint,
  type EmSweepResult,
} from '../physics/solvers/emSceneModel';
import {
  InteractiveChartCanvas,
  type ChartMarker,
  type ChartSeries,
} from './InteractiveChartCanvas';

export interface EmSweepPanelProps {
  materialStack: ChipMaterialStack;
  wavelengthNm: number;
  baseFdeConfig: FdeCrossSectionConfig;
  baseBpmConfig: BpmConfig;
  onApplyOptimum: (paramKey: EmSweepParamKey, optimalValue: number) => void;
}

interface SweepParamMeta {
  key: EmSweepParamKey;
  label: string;
  unit: string;
  defaultStart: number;
  defaultStop: number;
  step: number;
}

const SWEEP_PARAMS: readonly SweepParamMeta[] = [
  { key: 'coreWidthUm', label: 'Waveguide Core Width', unit: 'µm', defaultStart: 0.4, defaultStop: 1.6, step: 0.05 },
  { key: 'coreThicknessUm', label: 'Core Thickness', unit: 'µm', defaultStart: 0.2, defaultStop: 0.8, step: 0.05 },
  { key: 'gapZUm', label: 'Fiber-to-Chip Gap Z', unit: 'µm', defaultStart: 0.0, defaultStop: 10.0, step: 0.5 },
  { key: 'mmiLengthUm', label: 'MMI Cavity Length', unit: 'µm', defaultStart: 28.0, defaultStop: 48.0, step: 1.0 },
  { key: 'mmiWidthUm', label: 'MMI Cavity Width', unit: 'µm', defaultStart: 4.5, defaultStop: 8.5, step: 0.25 },
  { key: 'wavelengthNm', label: 'Wavelength λ', unit: 'nm', defaultStart: 1520, defaultStop: 1580, step: 5 },
  { key: 'electrodeGapUm', label: 'EO Electrode Gap', unit: 'µm', defaultStart: 3.0, defaultStop: 12.0, step: 0.5 },
];

const SWEEP_METRICS: ReadonlyArray<{
  key: EmSweepConfig['metric'];
  label: string;
  unit: string;
}> = [
  { key: 'insertionLossDb', label: 'Insertion Loss (min)', unit: 'dB' },
  { key: 'nEff', label: 'Effective Index n_eff (max)', unit: '' },
  { key: 'vPiVolts', label: 'EO Vπ Voltage (min)', unit: 'V' },
  { key: 'couplingLossDb', label: 'Coupling Loss (min)', unit: 'dB' },
];

function extractMetricValue(pt: EmSweepPoint, metric: EmSweepConfig['metric']): number {
  switch (metric) {
    case 'nEff':
      return pt.nEff ?? 0;
    case 'vPiVolts':
      return pt.vPiVolts ?? 0;
    case 'couplingLossDb':
      return pt.couplingLossDb ?? pt.insertionLossDb;
    case 'insertionLossDb':
    default:
      return pt.insertionLossDb;
  }
}

export const EmSweepPanel: React.FC<EmSweepPanelProps> = ({
  materialStack,
  wavelengthNm,
  baseFdeConfig,
  baseBpmConfig,
  onApplyOptimum,
}) => {
  const [paramKey, setParamKey] = useState<EmSweepParamKey>('coreWidthUm');
  const [start, setStart] = useState<number>(0.4);
  const [stop, setStop] = useState<number>(1.6);
  const [steps, setSteps] = useState<number>(7);
  const [metric, setMetric] = useState<EmSweepConfig['metric']>('insertionLossDb');

  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number }>({ done: 0, total: 0 });
  const [livePoints, setLivePoints] = useState<EmSweepPoint[]>([]);
  const [result, setResult] = useState<EmSweepResult | null>(null);
  const [appliedNotice, setAppliedNotice] = useState<string | null>(null);

  const cancelRef = useRef(false);
  const abortControllerRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      cancelRef.current = true;
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, []);

  const activeParamMeta = useMemo(
    () => SWEEP_PARAMS.find((p) => p.key === paramKey) ?? SWEEP_PARAMS[0],
    [paramKey],
  );
  const activeMetricMeta = useMemo(
    () => SWEEP_METRICS.find((m) => m.key === metric) ?? SWEEP_METRICS[0],
    [metric],
  );

  const handleParamChange = (nextKey: EmSweepParamKey) => {
    setParamKey(nextKey);
    const meta = SWEEP_PARAMS.find((p) => p.key === nextKey);
    if (meta) {
      setStart(meta.defaultStart);
      setStop(meta.defaultStop);
    }
    setAppliedNotice(null);
  };

  const handleRunSweep = async () => {
    if (isRunning) return;
    cancelRef.current = false;
    setIsRunning(true);
    setResult(null);
    setLivePoints([]);
    setAppliedNotice(null);
    const clampedSteps = Math.max(2, Math.min(51, Math.round(steps)));
    setProgress({ done: 0, total: clampedSteps });

    const cfg: EmSweepConfig = {
      paramKey,
      start,
      stop,
      steps: clampedSteps,
      metric,
    };

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const res = await runEmParameterSweepInWorker(
        cfg,
        {
          materialStack,
          wavelengthNm,
          baseFdeConfig,
          baseBpmConfig,
        },
        {
          signal: controller.signal,
          shouldCancel: () => cancelRef.current,
          onProgress: (done, total, latest) => {
            if (!mountedRef.current) return;
            setProgress({ done, total });
            setLivePoints((prev) => [...prev, latest]);
          },
        },
      );
      if (mountedRef.current) {
        setResult(res);
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      if (mountedRef.current) {
        setIsRunning(false);
      }
    }
  };

  const handleCancelSweep = () => {
    cancelRef.current = true;
    abortControllerRef.current?.abort();
  };

  const plottedPoints = result ? result.points : livePoints;
  const activeMetric = result ? result.config.metric : metric;
  const chartSeries = useMemo<ChartSeries[]>(() => {
    if (plottedPoints.length === 0) return [];
    return [
      {
        id: `sweep-${paramKey}-${activeMetric}`,
        label: activeMetricMeta.label,
        color: '#38bdf8',
        xs: plottedPoints.map((p) => p.paramValue),
        ys: plottedPoints.map((p) => extractMetricValue(p, activeMetric)),
        unit: activeMetricMeta.unit,
      },
    ];
  }, [plottedPoints, paramKey, activeMetric, activeMetricMeta]);

  const chartMarkers = useMemo<ChartMarker[]>(() => {
    if (!result || result.points.length === 0) return [];
    const opt = result.optimalPoint;
    const optY = extractMetricValue(opt, result.config.metric);
    return [
      {
        x: opt.paramValue,
        y: optY,
        label: `Opt: ${opt.paramValue.toFixed(3)} ${activeParamMeta.unit} (${optY.toFixed(3)} ${activeMetricMeta.unit})`,
        color: '#fbbf24',
      },
    ];
  }, [result, activeParamMeta.unit, activeMetricMeta.unit]);

  const pct =
    progress.total > 0 ? Math.min(100, Math.round((progress.done / progress.total) * 100)) : 0;

  return (
    <div className="em-sweep-layout">
      {/* Left: Sweep Configurator */}
      <div className="ext-panel" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div className="ext-panel-title" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Sparkles size={13} className="hud-accent-cyan" />
          <span>Parameter Sweep &amp; Optimization</span>
        </div>

        <div className="designer-field">
          <label className="designer-field-label" htmlFor="em-sweep-param">
            Sweep Parameter
          </label>
          <select
            id="em-sweep-param"
            className="designer-select"
            value={paramKey}
            disabled={isRunning}
            onChange={(e) => handleParamChange(e.target.value as EmSweepParamKey)}
          >
            {SWEEP_PARAMS.map((p) => (
              <option key={p.key} value={p.key}>
                {p.label} ({p.unit})
              </option>
            ))}
          </select>
        </div>

        <div className="designer-grid-2">
          <div className="designer-field">
            <label className="designer-field-label" htmlFor="em-sweep-start">
              Start ({activeParamMeta.unit})
            </label>
            <input
              id="em-sweep-start"
              type="number"
              className="designer-input designer-mono"
              step={activeParamMeta.step}
              value={start}
              disabled={isRunning}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (Number.isFinite(v)) setStart(v);
              }}
            />
          </div>
          <div className="designer-field">
            <label className="designer-field-label" htmlFor="em-sweep-stop">
              Stop ({activeParamMeta.unit})
            </label>
            <input
              id="em-sweep-stop"
              type="number"
              className="designer-input designer-mono"
              step={activeParamMeta.step}
              value={stop}
              disabled={isRunning}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (Number.isFinite(v)) setStop(v);
              }}
            />
          </div>
        </div>

        <div className="designer-grid-2">
          <div className="designer-field">
            <label className="designer-field-label" htmlFor="em-sweep-steps">
              Steps
            </label>
            <input
              id="em-sweep-steps"
              type="number"
              className="designer-input designer-mono"
              min={2}
              max={51}
              step={1}
              value={steps}
              disabled={isRunning}
              onChange={(e) => {
                const v = parseInt(e.target.value, 10);
                if (Number.isFinite(v)) setSteps(Math.max(2, Math.min(51, v)));
              }}
            />
          </div>
          <div className="designer-field">
            <label className="designer-field-label" htmlFor="em-sweep-metric">
              Target Metric
            </label>
            <select
              id="em-sweep-metric"
              className="designer-select"
              value={metric}
              disabled={isRunning}
              onChange={(e) => setMetric(e.target.value as EmSweepConfig['metric'])}
            >
              {SWEEP_METRICS.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Run / Cancel Buttons */}
        <div style={{ display: 'flex', gap: 8 }}>
          {!isRunning ? (
            <button
              type="button"
              className="designer-btn is-primary"
              data-testid="em-run-sweep-btn"
              style={{ flex: 1 }}
              onClick={() => void handleRunSweep()}
            >
              <Play size={12} />
              Run Sweep
            </button>
          ) : (
            <button
              type="button"
              className="designer-btn is-danger"
              style={{ flex: 1 }}
              onClick={handleCancelSweep}
            >
              <Square size={12} />
              Cancel ({progress.done}/{progress.total})
            </button>
          )}
        </div>

        {/* Progress Bar */}
        {(isRunning || progress.total > 0) && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div
              style={{
                height: 6,
                borderRadius: 999,
                background: 'rgba(15, 23, 42, 0.9)',
                overflow: 'hidden',
                border: '1px solid rgba(148, 163, 184, 0.2)',
              }}
            >
              <div
                style={{
                  width: `${pct}%`,
                  height: '100%',
                  background: isRunning ? '#38bdf8' : '#34d399',
                  transition: 'width 120ms ease',
                }}
              />
            </div>
            <div className="ext-muted hud-mono" style={{ fontSize: 10.5 }}>
              {isRunning
                ? `Solving point ${progress.done} of ${progress.total} (${pct}%)…`
                : result
                  ? `Completed ${result.points.length} points in ${Math.round(result.durationMs)} ms`
                  : 'Ready'}
            </div>
          </div>
        )}

        {/* Optimal Result & 1-Click Apply */}
        {result && result.points.length > 0 && (
          <div
            style={{
              padding: '8px 10px',
              borderRadius: 7,
              background: 'rgba(245, 158, 11, 0.1)',
              border: '1px solid rgba(251, 191, 36, 0.42)',
              display: 'flex',
              flexDirection: 'column',
              gap: 6,
            }}
          >
            <div style={{ fontSize: 11.5, fontWeight: 700, color: '#fde68a' }}>
              Optimal Point Found
            </div>
            <div className="hud-mono" style={{ fontSize: 11, color: '#f8fafc' }}>
              {activeParamMeta.label} ={' '}
              <strong>
                {result.optimalPoint.paramValue.toFixed(3)} {activeParamMeta.unit}
              </strong>
              <br />
              {activeMetricMeta.label}:{' '}
              <strong style={{ color: '#fbbf24' }}>
                {extractMetricValue(result.optimalPoint, result.config.metric).toFixed(4)}{' '}
                {activeMetricMeta.unit}
              </strong>
            </div>
            <button
              type="button"
              className="ext-mini-btn is-bound"
              data-testid="em-apply-optimum-btn"
              onClick={() => {
                onApplyOptimum(result.config.paramKey, result.optimalPoint.paramValue);
                setAppliedNotice(
                  `Applied ${activeParamMeta.label} = ${result.optimalPoint.paramValue.toFixed(3)} ${activeParamMeta.unit} to setup`,
                );
              }}
            >
              <CheckCircle2 size={11} />
              Apply Optimum to Setup
            </button>
            {appliedNotice && (
              <div className="hud-mono" style={{ fontSize: 10.5, color: '#34d399' }}>
                ✓ {appliedNotice}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: Interactive Chart + Results Table */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minWidth: 0 }}>
        <InteractiveChartCanvas
          title={`${activeMetricMeta.label} vs. ${activeParamMeta.label}`}
          xLabel={`${activeParamMeta.label} (${activeParamMeta.unit})`}
          yLabel={activeMetricMeta.label}
          series={chartSeries}
          markers={chartMarkers}
          height={240}
          allowDbToggle={false}
          allowPinCompare={true}
          dataTestId="em-sweep-chart"
          csvFilename={`simuview_sweep_${paramKey}.csv`}
        />

        {plottedPoints.length > 0 && (
          <div className="ext-panel" style={{ maxHeight: 200, overflowY: 'auto' }}>
            <div className="ext-panel-title">Sweep Results Table ({plottedPoints.length} pts)</div>
            <table className="presim-table">
              <thead>
                <tr>
                  <th>
                    {activeParamMeta.label} ({activeParamMeta.unit})
                  </th>
                  <th>IL (dB)</th>
                  <th>T (%)</th>
                  <th>n_eff</th>
                  <th>Vπ (V)</th>
                </tr>
              </thead>
              <tbody>
                {plottedPoints.map((pt, idx) => {
                  const isOpt =
                    result !== null &&
                    Math.abs(pt.paramValue - result.optimalPoint.paramValue) < 1e-9;
                  return (
                    <tr
                      key={`${pt.paramValue}-${idx}`}
                      style={
                        isOpt ? { background: 'rgba(251, 191, 36, 0.14)', fontWeight: 700 } : undefined
                      }
                    >
                      <td className="hud-mono">
                        {pt.paramValue.toFixed(3)} {isOpt ? '★' : ''}
                      </td>
                      <td className="hud-mono">{pt.insertionLossDb.toFixed(3)}</td>
                      <td className="hud-mono">{(pt.transmissionFrac * 100).toFixed(1)}%</td>
                      <td className="hud-mono">
                        {pt.nEff !== undefined ? pt.nEff.toFixed(4) : '—'}
                      </td>
                      <td className="hud-mono">
                        {pt.vPiVolts !== undefined ? pt.vPiVolts.toFixed(2) : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
