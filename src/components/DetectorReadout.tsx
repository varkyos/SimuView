import { useEffect, useMemo, useRef, useState } from 'react';
import { Activity, ChevronDown, ChevronUp, Crosshair, ExternalLink, LineChart, Maximize2, Radio } from 'lucide-react';
import type { SimuViewCircuit } from '../circuit/circuitSchema';
import {
  evaluateBeamProfilerGrid,
  solveSpectrumSweep,
} from '../physics/solver/circuitSolver';
import { evaluateTflnFarField2D } from '../physics/tflnOpa4x4';
import { FarFieldComputeEngine } from '../scene/gpu/webgpuCompute';
import type {
  LightSegmentId,
  OpticalParams,
  OpticalTelemetry,
} from '../types/optics';

export interface DetectorReadoutProps {
  params: OpticalParams;
  telemetry: OpticalTelemetry;
  activeCircuit?: SimuViewCircuit;
  onOpenFloatingFarField?: () => void;
  onOpenStandaloneFarField?: () => void;
}

type InstrumentTab = 'power' | 'osa' | 'profiler' | 'opa';

const TRACE_MAX_POINTS = 60;
const TRACE_WIDTH = 280;
const TRACE_HEIGHT = 54;
const AF_WIDTH = 186;
const AF_HEIGHT = 72;

const WATERFALL_STAGES: { id: LightSegmentId; label: string }[] = [
  { id: 'laserToPort', label: 'Laser → Port' },
  { id: 'inputFiber', label: 'In UHNA3' },
  { id: 'waveguide', label: 'Waveguide' },
  { id: 'outputFiber', label: 'Out UHNA3' },
  { id: 'portToDetector', label: 'Port → PD' },
];

function formatLinearPower(mw: number): string {
  if (!Number.isFinite(mw) || mw <= 1e-9) return '0.00 nW';
  if (mw >= 1.0) return `${mw.toFixed(2)} mW`;
  if (mw >= 1e-3) return `${(mw * 1e3).toFixed(1)} µW`;
  return `${(mw * 1e6).toFixed(1)} nW`;
}

function formatDbm(dbm: number): string {
  if (!Number.isFinite(dbm) || dbm <= -75) return '<-75.0';
  return `${dbm >= 0 ? '+' : ''}${dbm.toFixed(2)}`;
}

function clampDbm(dbm: number): number {
  return Number.isFinite(dbm) ? Math.max(-60, dbm) : -60;
}

function formatSignedDeg(deg: number): string {
  const sign = deg > 0.05 ? '+' : '';
  return `${sign}${deg.toFixed(1)}°`;
}

function formatPhasePi(rad: number): string {
  const piUnits = rad / Math.PI;
  const sign = piUnits > 0.005 ? '+' : '';
  return `${sign}${piUnits.toFixed(2)}π`;
}

function computeAf1dPower(n: number, psi: number): number {
  const half = psi * 0.5;
  const denom = Math.sin(half);
  if (Math.abs(denom) < 1e-5) return 1.0;
  const ratio = Math.sin(n * half) / (n * denom);
  return ratio * ratio;
}

export function DetectorReadout({
  params,
  telemetry,
  activeCircuit,
  onOpenFloatingFarField,
  onOpenStandaloneFarField,
}: DetectorReadoutProps) {
  const isOpa = params.outputMode === 'opa';
  const [activeTab, setActiveTab] = useState<InstrumentTab>(isOpa ? 'opa' : 'power');
  const [isCollapsed, setIsCollapsed] = useState(false);
  const is2D = params.opaTopology === '2d';
  const { opa } = telemetry;

  useEffect(() => {
    setActiveTab(isOpa ? 'opa' : 'power');
  }, [isOpa]);

  const osaCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const profilerCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const spectrumSweep = useMemo(() => {
    if (activeTab !== 'osa' || !activeCircuit) return null;
    return solveSpectrumSweep(activeCircuit, params, 1520, 1580, 97);
  }, [activeTab, activeCircuit, params]);

  useEffect(() => {
    if (activeTab !== 'osa' || !spectrumSweep) return;
    const canvas = osaCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const { wavelengthsNm, powerDbm, peakDbm, minDbm } = spectrumSweep;
    const spanDb = Math.max(6, peakDbm - minDbm);
    const yMin = minDbm - spanDb * 0.15;
    const yMax = peakDbm + spanDb * 0.15;

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    for (let g = 1; g <= 3; g += 1) {
      const gy = (h * g) / 4;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    ctx.beginPath();
    for (let i = 0; i < wavelengthsNm.length; i += 1) {
      const x = (i / (wavelengthsNm.length - 1)) * w;
      const norm = (powerDbm[i] - yMin) / Math.max(1e-3, yMax - yMin);
      const y = h - 6 - norm * (h - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Current wavelength cursor
    const curX = ((params.wavelengthNm - 1520) / 60) * w;
    ctx.strokeStyle = 'rgba(255, 59, 127, 0.85)';
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(curX, 0);
    ctx.lineTo(curX, h);
    ctx.stroke();
    ctx.setLineDash([]);
  }, [activeTab, spectrumSweep, params.wavelengthNm]);

  useEffect(() => {
    if (activeTab !== 'profiler' || !telemetry.solverResult) return;
    const canvas = profilerCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const size = 64;
    const grid = evaluateBeamProfilerGrid(telemetry.solverResult, size, 2.0);
    const img = ctx.createImageData(size, size);
    for (let i = 0; i < grid.length; i += 1) {
      const v = Math.max(0, Math.min(1, grid[i]));
      const idx = i * 4;
      img.data[idx] = Math.round(255 * Math.pow(v, 0.65));
      img.data[idx + 1] = Math.round(160 * Math.pow(v, 1.5));
      img.data[idx + 2] = Math.round(255 * Math.min(1, v * 1.4));
      img.data[idx + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [activeTab, telemetry.solverResult]);

  // Photodetector imperative oscilloscope refs
  const scopeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scopeRangeRef = useRef<HTMLSpanElement | null>(null);
  const initialDbm = clampDbm(telemetry.detectedPowerDbm);
  const traceBufRef = useRef<Float32Array>(new Float32Array(TRACE_MAX_POINTS).fill(initialDbm));
  const traceCountRef = useRef<number>(18);
  const latestDbmRef = useRef<number>(initialDbm);

  // OPA Far-Field WebGPU heatmap + 1D AF plot refs
  const ffCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const ffBadgeRef = useRef<HTMLSpanElement | null>(null);
  const afCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const computeEngineRef = useRef<FarFieldComputeEngine | null>(null);

  const latestParamsRef = useRef<OpticalParams>(params);
  const latestTelemetryRef = useRef<OpticalTelemetry>(telemetry);
  latestParamsRef.current = params;
  latestTelemetryRef.current = telemetry;

  // ── Photodetector Imperative Canvas Scope ───────────────────────────────
  const drawScopeCanvas = () => {
    const canvas = scopeCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const buf = traceBufRef.current;
    const count = traceCountRef.current;

    let rawMin = Infinity;
    let rawMax = -Infinity;
    const startIdx = TRACE_MAX_POINTS - count;
    for (let i = startIdx; i < TRACE_MAX_POINTS; i++) {
      const v = buf[i];
      if (v < rawMin) rawMin = v;
      if (v > rawMax) rawMax = v;
    }

    const span = Math.max(4.0, rawMax - rawMin);
    const pad = span * 0.18;
    const yMin = rawMin - pad;
    const yMax = rawMax + pad;
    const yRange = Math.max(1e-3, yMax - yMin);

    if (scopeRangeRef.current) {
      scopeRangeRef.current.textContent = `${yMax.toFixed(1)} / ${yMin.toFixed(1)}`;
    }

    ctx.clearRect(0, 0, TRACE_WIDTH, TRACE_HEIGHT);

    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    for (let g = 1; g <= 3; g++) {
      const gy = Math.round(TRACE_HEIGHT * (g * 0.25)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(TRACE_WIDTH, gy);
      ctx.stroke();
    }
    ctx.restore();

    const stepX = TRACE_WIDTH / (TRACE_MAX_POINTS - 1);
    const startX = TRACE_WIDTH - (count - 1) * stepX;

    const fillGrad = ctx.createLinearGradient(0, 0, 0, TRACE_HEIGHT);
    fillGrad.addColorStop(0, 'rgba(255, 59, 127, 0.30)');
    fillGrad.addColorStop(1, 'rgba(255, 59, 127, 0.02)');

    ctx.beginPath();
    let lastX = TRACE_WIDTH;
    let lastY = TRACE_HEIGHT * 0.5;
    for (let j = 0; j < count; j++) {
      const v = buf[startIdx + j];
      const x = startX + j * stepX;
      const norm = (v - yMin) / yRange;
      const y = TRACE_HEIGHT - 4 - norm * (TRACE_HEIGHT - 8);
      if (j === 0) {
        ctx.moveTo(x, TRACE_HEIGHT);
        ctx.lineTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
      lastX = x;
      lastY = y;
    }
    ctx.lineTo(lastX, TRACE_HEIGHT);
    ctx.closePath();
    ctx.fillStyle = fillGrad;
    ctx.fill();

    const strokeGrad = ctx.createLinearGradient(0, 0, TRACE_WIDTH, 0);
    strokeGrad.addColorStop(0, 'rgba(255, 59, 127, 0.55)');
    strokeGrad.addColorStop(1, '#ff5e3a');

    ctx.beginPath();
    for (let j = 0; j < count; j++) {
      const v = buf[startIdx + j];
      const x = startX + j * stepX;
      const norm = (v - yMin) / yRange;
      const y = TRACE_HEIGHT - 4 - norm * (TRACE_HEIGHT - 8);
      if (j === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = strokeGrad;
    ctx.lineWidth = 1.75;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(lastX, lastY, 2.8, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#ff3b7f';
    ctx.stroke();
  };

  const pushSampleAndDraw = (sampleDbm: number) => {
    const buf = traceBufRef.current;
    buf.copyWithin(0, 1);
    buf[TRACE_MAX_POINTS - 1] = sampleDbm;
    if (traceCountRef.current < TRACE_MAX_POINTS) {
      traceCountRef.current += 1;
    }
    drawScopeCanvas();
  };

  useEffect(() => {
    const val = clampDbm(telemetry.detectedPowerDbm);
    latestDbmRef.current = val;
    if (!isOpa) {
      pushSampleAndDraw(val);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [telemetry.detectedPowerDbm, isOpa]);

  useEffect(() => {
    if (isOpa) return;
    drawScopeCanvas();
    const timer = window.setInterval(() => {
      pushSampleAndDraw(latestDbmRef.current);
    }, 200);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpa]);

  // ── OPA Imperative 1D Azimuth Array Factor Plot ─────────────────────────
  const drawAfPlot = (p: OpticalParams, t: OpticalTelemetry) => {
    const canvas = afCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = AF_WIDTH;
    const h = AF_HEIGHT;
    const topPad = 7;
    const bottomPad = 14;
    const plotH = h - topPad - bottomPad;

    ctx.clearRect(0, 0, w, h);

    // Subtle vertical angle gridlines at -30°, 0°, +30°
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    for (const deg of [-30, 0, 30]) {
      const gx = Math.round(((deg + 50) / 100) * w) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, topPad);
      ctx.lineTo(gx, h - bottomPad);
      ctx.stroke();
    }
    ctx.restore();

    // Baseline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h - bottomPad + 0.5);
    ctx.lineTo(w, h - bottomPad + 0.5);
    ctx.stroke();

    const nZ = t.opa.effectiveCountZ;
    const kPitch = (2 * Math.PI * p.emitterPitchUm) / (p.wavelengthNm / 1000);
    const phaseZ = t.opa.phaseStepZRad;
    const tfln = t.opa.tfln;
    const steerElRad = (p.steerElevationDeg * Math.PI) / 180;

    const evalAtAz = (thetaRad: number): number => {
      if (tfln) {
        return evaluateTflnFarField2D(tfln, p.wavelengthNm, thetaRad, steerElRad);
      }
      const psi = kPitch * Math.sin(thetaRad) - phaseZ;
      return computeAf1dPower(nZ, psi);
    };

    const fillGrad = ctx.createLinearGradient(0, topPad, 0, h - bottomPad);
    fillGrad.addColorStop(0, 'rgba(255, 59, 127, 0.36)');
    fillGrad.addColorStop(1, 'rgba(255, 59, 127, 0.03)');

    // Area fill
    ctx.beginPath();
    ctx.moveTo(0, h - bottomPad);
    for (let px = 0; px <= w; px++) {
      const thetaDeg = -50 + (px / w) * 100;
      const pwr = evalAtAz((thetaDeg * Math.PI) / 180);
      const disp = Math.pow(pwr, 0.65);
      const y = h - bottomPad - disp * plotH;
      ctx.lineTo(px, y);
    }
    ctx.lineTo(w, h - bottomPad);
    ctx.closePath();
    ctx.fillStyle = fillGrad;
    ctx.fill();

    // Stroke curve
    ctx.beginPath();
    for (let px = 0; px <= w; px++) {
      const thetaDeg = -50 + (px / w) * 100;
      const pwr = evalAtAz((thetaDeg * Math.PI) / 180);
      const disp = Math.pow(pwr, 0.65);
      const y = h - bottomPad - disp * plotH;
      if (px === 0) ctx.moveTo(px, y);
      else ctx.lineTo(px, y);
    }
    ctx.strokeStyle = '#ff4d88';
    ctx.lineWidth = 1.5;
    ctx.lineJoin = 'round';
    ctx.stroke();

    // Peak markers for main lobe (white-magenta) & grating lobes (amber)
    for (const lobe of t.opa.gratingLobes) {
      if (lobe.orderY !== 0) continue;
      if (lobe.azimuthDeg < -50 || lobe.azimuthDeg > 50) continue;
      const lx = ((lobe.azimuthDeg + 50) / 100) * w;
      const ly = topPad;
      const isMain = lobe.orderZ === 0;
      ctx.beginPath();
      ctx.arc(lx, ly, isMain ? 2.8 : 2.2, 0, Math.PI * 2);
      ctx.fillStyle = isMain ? '#ffffff' : '#fb923c';
      ctx.fill();
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = isMain ? '#ff3b7f' : '#f59e0b';
      ctx.stroke();
    }

    // Bottom axis labels
    ctx.fillStyle = '#64748b';
    ctx.font = '600 8.5px ui-monospace, Menlo, Consolas, monospace';
    ctx.textBaseline = 'bottom';
    ctx.textAlign = 'left';
    ctx.fillText('-50°', 1, h - 1);
    ctx.textAlign = 'center';
    ctx.fillText('0°', w * 0.5, h - 1);
    ctx.textAlign = 'right';
    ctx.fillText('+50°', w - 1, h - 1);
  };

  // Initialize FarFieldComputeEngine once
  useEffect(() => {
    const engine = new FarFieldComputeEngine();
    computeEngineRef.current = engine;

    const syncCompute = () => {
      const badge = ffBadgeRef.current;
      if (badge) {
        const active = engine.isWebGpuActive();
        badge.textContent = active ? 'WGSL COMPUTE' : 'FAST CPU';
        badge.className = `hud-mode-badge hud-mono${active ? ' is-webgpu' : ''}`;
      }
      const ffCanvas = ffCanvasRef.current;
      const ctx = ffCanvas?.getContext('2d');
      if (ctx) {
        engine.renderToCanvas(ctx, latestParamsRef.current, latestTelemetryRef.current);
      }
    };

    syncCompute();
    const timer = window.setTimeout(syncCompute, 450);

    return () => {
      window.clearTimeout(timer);
      engine.dispose();
      computeEngineRef.current = null;
    };
  }, []);

  // Re-render OPA WebGPU Far-Field Heatmap + 1D Azimuth AF plot when params/telemetry change
  useEffect(() => {
    if (!isOpa) return;
    drawAfPlot(params, telemetry);

    const engine = computeEngineRef.current;
    const ffCanvas = ffCanvasRef.current;
    if (!engine || !ffCanvas) return;
    const ctx = ffCanvas.getContext('2d');
    if (!ctx) return;

    engine.renderToCanvas(ctx, params, telemetry);
    const badge = ffBadgeRef.current;
    if (badge) {
      const active = engine.isWebGpuActive();
      badge.textContent = active ? 'WGSL COMPUTE' : 'FAST CPU';
      badge.className = `hud-mode-badge hud-mono${active ? ' is-webgpu' : ''}`;
    }
  }, [isOpa, params, telemetry]);

  const renderTabBar = () => (
    <div className="hud-inst-bar">
      <div
        className="hud-inst-tabs"
        role="tablist"
        aria-label="Virtual optical instruments"
      >
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'power'}
          className={`hud-inst-tab${activeTab === 'power' ? ' is-active' : ''}`}
          onClick={() => {
            setActiveTab('power');
            setIsCollapsed(false);
          }}
        >
          Power
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'osa'}
          className={`hud-inst-tab${activeTab === 'osa' ? ' is-active' : ''}`}
          onClick={() => {
            setActiveTab('osa');
            setIsCollapsed(false);
          }}
        >
          OSA
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'profiler'}
          className={`hud-inst-tab${activeTab === 'profiler' ? ' is-active' : ''}`}
          onClick={() => {
            setActiveTab('profiler');
            setIsCollapsed(false);
          }}
        >
          Profiler
        </button>
        {isOpa && (
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'opa'}
            className={`hud-inst-tab${activeTab === 'opa' ? ' is-active' : ''}`}
            onClick={() => {
              setActiveTab('opa');
              setIsCollapsed(false);
            }}
          >
            OPA
          </button>
        )}
      </div>
      <button
        type="button"
        className="hud-inst-collapse-btn"
        onClick={() => setIsCollapsed((c) => !c)}
        title={isCollapsed ? 'Expand instrument readout' : 'Minimize instrument readout'}
        aria-label={isCollapsed ? 'Expand instrument readout' : 'Minimize instrument readout'}
      >
        {isCollapsed ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
      </button>
    </div>
  );

  if (isCollapsed) {
    return (
      <section className="hud-glass hud-detector-card is-collapsed" aria-label="Minimized Optical Instrument Readout">
        {renderTabBar()}
        <div className="hud-detector-collapsed-summary hud-mono">
          {isOpa ? (
            <>
              <span>OPA θ_z {formatSignedDeg(params.steerAzimuthDeg)}</span>
              <span className="hud-gpu-sep">·</span>
              <span>FWHM {opa.fwhmAzimuthDeg.toFixed(2)}°</span>
              <span className="hud-gpu-sep">·</span>
              <span className="hud-accent-cyan">{opa.directivityDbi.toFixed(1)} dBi</span>
            </>
          ) : (
            <>
              <span>PM400</span>
              <span className="hud-gpu-sep">·</span>
              <span>{formatDbm(telemetry.detectedPowerDbm)} dBm</span>
              <span className="hud-gpu-sep">·</span>
              <span className="hud-accent-cyan">{formatLinearPower(telemetry.detectedPowerMw)}</span>
            </>
          )}
        </div>
      </section>
    );
  }

  // ── Mode A: PIC-OPA Far-Field Analyzer ──────────────────────────────────
  if (isOpa && activeTab === 'opa') {
    const hasGratingLobes = opa.gratingLobes.length > 1;
    return (
      <section
        className="hud-glass hud-detector-card"
        aria-label="PIC-OPA Far-Field Analyzer"
      >
        {renderTabBar()}
        <div className="hud-detector-head">
          <div className="hud-detector-title-wrap">
            <Radio size={13} strokeWidth={2.2} className="hud-accent-ir" aria-hidden="true" />
            <span className="hud-detector-title">PIC-OPA · Far-Field</span>
          </div>
          <span className={`hud-state-badge hud-mono${is2D ? ' is-cyan-badge' : ' is-active'}`}>
            {opa.tfln ? 'TFLN 4×4' : is2D ? '2D PLANAR' : '1D LINEAR'}
          </span>
        </div>

        {/* Steered Main Lobe Hero Readout */}
        <div className="hud-power-display">
          <div className="hud-power-main hud-mono">
            <span className="hud-opa-angle-label">θ_z</span>
            <span className="hud-power-value hud-opa-angle-val">
              {formatSignedDeg(params.steerAzimuthDeg)}
            </span>
            {is2D && (
              <>
                <span className="hud-opa-angle-sep">/</span>
                <span className="hud-opa-angle-label">θ_y</span>
                <span className="hud-opa-angle-sub">
                  {formatSignedDeg(params.steerElevationDeg)}
                </span>
              </>
            )}
          </div>
          <div className="hud-power-linear hud-mono" title="Progressive phase shift per emitter">
            Δφ {formatPhasePi(opa.phaseStepZRad)}
            {is2D ? ` / ${formatPhasePi(opa.phaseStepYRad)}` : ''}
          </div>
        </div>

        {/* 4-Tile OPA Metrics Grid */}
        <div className="hud-metrics-grid">
          <div className="hud-metric-tile">
            <span className="hud-metric-label">FWHM Width</span>
            <span className="hud-metric-val hud-mono">
              {opa.fwhmAzimuthDeg.toFixed(2)}°
            </span>
          </div>
          <div className="hud-metric-tile">
            <span className="hud-metric-label">Alias-Free FOV</span>
            <span className="hud-metric-val hud-mono">
              {opa.gratingLobeFreeFovDeg.toFixed(1)}°
            </span>
          </div>
          <div className={`hud-metric-tile${hasGratingLobes ? ' is-alert' : ''}`}>
            <span className="hud-metric-label">Visible Lobes</span>
            <span className="hud-metric-val hud-mono">
              {opa.gratingLobes.length}
            </span>
          </div>
          <div className="hud-metric-tile">
            <span className="hud-metric-label">Directivity</span>
            <span className="hud-metric-val hud-mono">
              {opa.directivityDbi.toFixed(1)} dBi
            </span>
          </div>
        </div>

        {/* Side-by-side Live WebGPU 64x64 Far-Field Heatmap + 1D Azimuth AF Plot */}
        <div className="hud-opa-viz-box">
          <div className="hud-opa-viz-head">
            <span className="hud-scope-label">Far-Field |AF(θ)|²</span>
            <div className="hud-opa-viz-actions">
              <span ref={ffBadgeRef} className="hud-mode-badge hud-mono">
                FAST CPU
              </span>
              {onOpenFloatingFarField && (
                <button
                  type="button"
                  className="hud-ff-mini-btn"
                  onClick={onOpenFloatingFarField}
                  title="Pop out Far-Field Monitor as floating window"
                  aria-label="Open Floating Far-Field Monitor"
                >
                  <ExternalLink size={11} />
                </button>
              )}
              {onOpenStandaloneFarField && (
                <button
                  type="button"
                  className="hud-ff-mini-btn"
                  onClick={onOpenStandaloneFarField}
                  title="Open Standalone Far-Field Screen & GIF Studio"
                  aria-label="Open Standalone Far-Field Screen"
                >
                  <Maximize2 size={11} />
                </button>
              )}
            </div>
          </div>
          <div className="hud-opa-viz-row">
            <canvas
              ref={ffCanvasRef}
              width={64}
              height={64}
              className={`hud-ff-canvas${onOpenFloatingFarField ? ' is-clickable' : ''}`}
              onClick={onOpenFloatingFarField}
              title={onOpenFloatingFarField ? 'Click to pop out Far-Field Monitor' : undefined}
              aria-label="Live 2D OPA Far-Field intensity heatmap"
            />
            <canvas
              ref={afCanvasRef}
              width={AF_WIDTH}
              height={AF_HEIGHT}
              className="hud-af-canvas"
              aria-label="Live 1D Azimuth Array Factor profile from -50 to +50 degrees"
            />
          </div>
        </div>
      </section>
    );
  }

  // ── Mode B: OSA Spectrum Analyzer ───────────────────────────────────────
  if (activeTab === 'osa') {
    return (
      <section className="hud-glass hud-detector-card" aria-label="Optical Spectrum Analyzer">
        {renderTabBar()}
        <div className="hud-detector-head">
          <div className="hud-detector-title-wrap">
            <LineChart size={13} strokeWidth={2.2} className="hud-accent-cyan" aria-hidden="true" />
            <span className="hud-detector-title">OSA · 1520–1580 nm</span>
          </div>
          <span className="hud-state-badge hud-mono is-cyan-badge">
            {spectrumSweep?.estimatedFsrNm
              ? `FSR ${spectrumSweep.estimatedFsrNm.toFixed(1)} nm`
              : 'CW SWEEP'}
          </span>
        </div>
        <div className="hud-metrics-grid">
          <div className="hud-metric-tile">
            <span className="hud-metric-label">Peak</span>
            <span className="hud-metric-val hud-mono">
              {spectrumSweep ? `${spectrumSweep.peakDbm.toFixed(1)} dBm` : '—'}
            </span>
          </div>
          <div className="hud-metric-tile">
            <span className="hud-metric-label">Extinction</span>
            <span className="hud-metric-val hud-mono">
              {spectrumSweep ? `${spectrumSweep.extinctionDb.toFixed(1)} dB` : '—'}
            </span>
          </div>
        </div>
        <div className="hud-scope-box">
          <div className="hud-scope-header">
            <span className="hud-scope-label">Transmission (dBm vs nm)</span>
            <span className="hud-scope-range hud-mono">λ₀ {params.wavelengthNm.toFixed(1)} nm</span>
          </div>
          <canvas
            ref={osaCanvasRef}
            width={TRACE_WIDTH}
            height={78}
            className="hud-scope-canvas"
            aria-label="Optical Spectrum Analyzer trace"
          />
        </div>
      </section>
    );
  }

  // ── Mode C: 2D Beam Profiler ────────────────────────────────────────────
  if (activeTab === 'profiler') {
    const spotUm = (telemetry.solverResult?.detectedSpotRadiusMm ?? 0.45) * 1000;
    return (
      <section className="hud-glass hud-detector-card" aria-label="2D Beam Profiler">
        {renderTabBar()}
        <div className="hud-detector-head">
          <div className="hud-detector-title-wrap">
            <Crosshair size={13} strokeWidth={2.2} className="hud-accent-ir" aria-hidden="true" />
            <span className="hud-detector-title">2D Beam Profiler</span>
          </div>
          <span className="hud-state-badge hud-mono is-active">{params.laserMode}</span>
        </div>
        <div className="hud-metrics-grid">
          <div className="hud-metric-tile">
            <span className="hud-metric-label">Spot Radius w</span>
            <span className="hud-metric-val hud-mono">{spotUm.toFixed(0)} µm</span>
          </div>
          <div className="hud-metric-tile">
            <span className="hud-metric-label">Total Power</span>
            <span className="hud-metric-val hud-mono">
              {formatLinearPower(telemetry.detectedPowerMw)}
            </span>
          </div>
        </div>
        <div className="hud-opa-viz-box" style={{ display: 'flex', justifyContent: 'center', padding: 6 }}>
          <canvas
            ref={profilerCanvasRef}
            width={64}
            height={64}
            style={{ width: 112, height: 112, borderRadius: 6, border: '1px solid rgba(148,163,184,0.2)' }}
            aria-label="2D transverse beam intensity profile"
          />
        </div>
      </section>
    );
  }

  // ── Mode D: PM400 Photodetector + Real Waterfall ────────────────────────
  const malusPct = (telemetry.polarizerTransmission * 100).toFixed(1);
  const isIdealMode = params.physicsMode === 'ideal-lossless';
  const realWaterfall = telemetry.waterfall;

  return (
    <section
      className="hud-glass hud-detector-card"
      aria-label="PM400 Photodetector telemetry and power trace"
    >
      {renderTabBar()}
      <div className="hud-detector-head">
        <div className="hud-detector-title-wrap">
          <Activity size={13} strokeWidth={2.2} className="hud-accent-ir" aria-hidden="true" />
          <span className="hud-detector-title">
            PM400 · {isIdealMode ? 'Ideal PD' : 'Realistic PD'}
          </span>
        </div>
        <span className={`hud-state-badge hud-mono ${isIdealMode ? 'is-emerald' : 'is-active'}`}>
          {isIdealMode ? 'IDEAL' : 'REALISTIC'}
        </span>
      </div>

      {/* Main Power Readout */}
      <div className="hud-power-display">
        <div className="hud-power-main hud-mono">
          <span className="hud-power-value">{formatDbm(telemetry.detectedPowerDbm)}</span>
          <span className="hud-power-unit">dBm</span>
        </div>
        <div className="hud-power-linear hud-mono">
          {formatLinearPower(telemetry.detectedPowerMw)}
          {!isIdealMode && (telemetry.solverResult?.totalFpUncertaintyDb ?? 0) > 0.01
            ? ` · ±${telemetry.solverResult!.totalFpUncertaintyDb.toFixed(2)} dB FP`
            : ''}
        </div>
      </div>

      {/* Compact Ideal Status Grid */}
      <div className="hud-metrics-grid">
        <div className="hud-metric-tile">
          <span className="hud-metric-label">Transmission</span>
          <span className="hud-metric-val hud-mono hud-accent-emerald">100% Ideal</span>
        </div>
        <div className="hud-metric-tile">
          <span className="hud-metric-label">Polarizer cos²θ</span>
          <span className="hud-metric-val hud-mono">{malusPct}%</span>
        </div>
      </div>

      {/* Live Zero-Re-Render Canvas Oscilloscope Power Trace */}
      <div className="hud-scope-box">
        <div className="hud-scope-header">
          <span className="hud-scope-label">Power Trace (dBm)</span>
          <span ref={scopeRangeRef} className="hud-scope-range hud-mono">
            +12.0 / +6.0
          </span>
        </div>
        <canvas
          ref={scopeCanvasRef}
          width={TRACE_WIDTH}
          height={TRACE_HEIGHT}
          className="hud-scope-canvas"
          aria-label="Live detected optical power trace"
        />
      </div>

      {/* Per-Transition Optical Power Waterfall */}
      <div className="hud-waterfall">
        <div className="hud-waterfall-title">
          {realWaterfall && realWaterfall.length > 0
            ? 'Per-Transition Loss Waterfall'
            : '5-Stage Optical Waterfall'}
        </div>
        <div className="hud-waterfall-rows">
          {realWaterfall && realWaterfall.length > 0
            ? realWaterfall.slice(0, 6).map((stage) => {
                const norm = Math.min(1, Math.max(0.04, (stage.outputDbm + 40) / 55));
                const rawTag = stage.modelTag ?? '';
                const lower = rawTag.toLowerCase();
                let shortTag = 'Analytic';
                let tagClass = 'is-analytic';
                if (lower.includes('fdtd')) {
                  shortTag = 'FDTD';
                  tagClass = 'is-sim';
                } else if (lower.includes('fde')) {
                  shortTag = 'FDE';
                  tagClass = 'is-sim';
                } else if (lower.includes('bpm')) {
                  shortTag = 'BPM';
                  tagClass = 'is-sim';
                } else if (lower.includes('lumerical') || lower.includes('tidy3d') || lower.includes('uhna3')) {
                  shortTag = lower.includes('uhna3') ? 'UHNA3' : lower.includes('tidy3d') ? 'Tidy3D' : 'LUM';
                  tagClass = 'is-sim';
                } else if (lower.includes('sim:') || lower.includes('maxwell') || lower.includes('table') || lower.includes('manual')) {
                  shortTag = lower.includes('manual') ? 'Manual' : 'Sim';
                  tagClass = 'is-sim';
                }
                return (
                  <div key={stage.id} className="hud-wf-row has-tag" title={`${rawTag}: -${stage.lossDb.toFixed(2)} dB`}>
                    <span className="hud-wf-label" title={stage.label}>{stage.label}</span>
                    <span className={`hud-waterfall-tag hud-mono ${tagClass}`}>{shortTag}</span>
                    <div className="hud-wf-track">
                      <div className="hud-wf-bar" style={{ width: `${(norm * 100).toFixed(1)}%` }} />
                    </div>
                    <span className="hud-wf-val hud-mono">
                      {stage.outputDbm > -75 ? `${stage.outputDbm.toFixed(1)}` : '—'}
                    </span>
                  </div>
                );
              })
            : WATERFALL_STAGES.map((stage) => {
                const intensity = Math.min(1, Math.max(0, telemetry.segmentIntensities[stage.id] ?? 0));
                const powerDbm = telemetry.segmentPowerDbm[stage.id];
                return (
                  <div key={stage.id} className="hud-wf-row">
                    <span className="hud-wf-label">{stage.label}</span>
                    <div className="hud-wf-track">
                      <div
                        className="hud-wf-bar"
                        style={{ width: `${(intensity * 100).toFixed(1)}%` }}
                      />
                    </div>
                    <span className="hud-wf-val hud-mono">
                      {Number.isFinite(powerDbm) && powerDbm > -75 ? `${powerDbm.toFixed(1)}` : '—'}
                    </span>
                  </div>
                );
              })}
        </div>
      </div>
    </section>
  );
}

export default DetectorReadout;
