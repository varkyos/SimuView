/**
 * PhysicsLabWorkspace — Full-Viewport In-Browser Maxwell & Photonic Numerical Workbench.
 *
 * Bridges component-level electromagnetic solvers directly into the system-level
 * Fiber -> Chip -> Free-Space optical bench and 4x4 TFLN OPA Far-Field monitors:
 *   1. 2D FDE & Electrostatic Laplace: waveguide n_eff(lambda), n_g, dispersion, 2D fiber
 *      coupling overlap, bi-level crosstalk, and TFLN coplanar GSG V_pi * L / V_pi.
 *   2. 2.5D Crank-Nicolson BPM: 1x2 MMI splitter (+ 4-stage 1x16 tree cascade), adiabatic
 *      Y-junction with fabrication bluntness, directional coupler, and mode taper.
 *   3. 2D Maxwell Yee-Grid FDTD & NTFF: time-domain wave propagation with graded PML,
 *      complex DFT monitors, and Angular-Spectrum NTFF element radiation pattern extraction.
 *   4. Catalog Circuit S-Matrix: live multi-port complex wave solver & C-band spectrum sweep
 *      over arbitrary connected catalog components.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Check,
  Cpu,
  FastForward,
  Layers,
  Pause,
  PenTool,
  Play,
  Radio,
  RotateCcw,
  Sliders,
  Sparkles,
  Waves,
  Zap,
} from 'lucide-react';
import { getCatalogItem } from '../catalog';
import { resolveNodePhysics } from '../catalog/skinPresets';
import type { CircuitNode, SimuViewCircuit } from '../circuit';
import { PRIMITIVE_SPECS } from '../physics/primitives';
import {
  solveSpectrumSweep,
  type CircuitSolverResult,
} from '../physics/solver/circuitSolver';
import {
  createDefaultFdeConfig,
  solveFdeCrossSection,
  type CrossSectionKind,
  type FdeCrossSectionConfig,
  type FiberCouplingPreset,
} from '../physics/solvers/fdeModeSolver';
import {
  createDefaultBpmConfig,
  solveBpmDevice,
  type BpmConfig,
  type BpmDeviceKind,
} from '../physics/solvers/bpmMmiSolver';
import {
  CalibratedFdtdSolver,
  createDefaultFdtdLabConfig,
  type FdtdLabConfig,
  type FdtdLabStructure,
  type FdtdNtffResult,
} from '../physics/solvers/fdtdEmitterSolver';
import type { OpticalParams, OpticalTelemetry } from '../types/optics';
import { sampleColormapRgb } from '../utils/farFieldRenderer';

export type PhysicsLabTab = 'fde' | 'bpm' | 'fdtd' | 'circuit';

export interface PhysicsLabWorkspaceProps {
  initialTab?: PhysicsLabTab;
  focusNode?: CircuitNode | null;
  params: OpticalParams;
  telemetry: OpticalTelemetry;
  activeCircuit: SimuViewCircuit;
  solverResult: CircuitSolverResult;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onUpdateCircuitNode: (nodeId: string, patch: Partial<CircuitNode>) => void;
  onLoadPreset: (presetId: string) => void;
  onOpenDesigner: () => void;
  onOpenFarField: () => void;
}

type FdeViewMode = 'te0' | 'te1' | 'rf-ex' | 'fiber' | 'index';
type FdtdDisplayMode = 'ez' | 'intensity';

function mapNodeToLabConfig(
  node: CircuitNode,
): {
  tab: PhysicsLabTab;
  fdeKind?: CrossSectionKind;
  bpmDevice?: BpmDeviceKind;
  fdtdStruct?: FdtdLabStructure;
} {
  const item = getCatalogItem(node.partNumber);
  if (!item) return { tab: 'fde' };
  const resolved = resolveNodePhysics(node, item);
  if (resolved.primitiveType === 'mmi-splitter') {
    return { tab: 'bpm', bpmDevice: 'mmi-1x2' };
  }
  if (resolved.primitiveType === 'y-junction') {
    return { tab: 'bpm', bpmDevice: 'y-junction' };
  }
  if (resolved.primitiveType === 'eo-phase-shifter') {
    return { tab: 'fde', fdeKind: 'tfln-hybrid-eo' };
  }
  if (resolved.primitiveType === 'opa-array') {
    return { tab: 'fdtd', fdtdStruct: 'nano-antenna-emitter' };
  }
  if (resolved.primitiveType === 'waveguide') {
    const w = typeof resolved.physics.widthUm === 'number' ? resolved.physics.widthUm : 1.0;
    return { tab: 'fde', fdeKind: w <= 0.65 ? 'sin-buried-strip' : 'sin-upper-strip' };
  }
  if (resolved.primitiveType === 'stage-alignment' || resolved.primitiveType === 'fiber-port') {
    return { tab: 'fdtd', fdtdStruct: 'edge-coupler' };
  }
  return { tab: 'circuit' };
}

function bipolarColor(v: number): [number, number, number] {
  // v in [-1, 1] -> deep cyan (-) -> obsidian dark (0) -> vibrant magenta/amber (+)
  const c = Math.max(-1, Math.min(1, v));
  if (c >= 0) {
    const t = Math.pow(c, 0.72);
    return [
      Math.round(12 + 243 * t),
      Math.round(18 + 72 * t + 110 * t * t),
      Math.round(30 + 98 * t * (1 - 0.5 * t)),
    ];
  }
  const t = Math.pow(-c, 0.72);
  return [
    Math.round(12 + 28 * t),
    Math.round(18 + 188 * t),
    Math.round(30 + 225 * t),
  ];
}

export function PhysicsLabWorkspace({
  initialTab = 'fde',
  focusNode,
  params,
  telemetry,
  activeCircuit,
  solverResult,
  onUpdateParams,
  onUpdateCircuitNode,
  onLoadPreset,
  onOpenDesigner,
  onOpenFarField,
}: PhysicsLabWorkspaceProps) {
  const [activeTab, setActiveTab] = useState<PhysicsLabTab>(initialTab);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const flashNotice = useCallback((msg: string) => {
    setStatusNotice(msg);
    window.setTimeout(() => {
      setStatusNotice((cur) => (cur === msg ? null : cur));
    }, 3200);
  }, []);

  // ── 1. FDE Mode + Electrostatic State ─────────────────────────────────────
  const [fdeConfig, setFdeConfig] = useState<FdeCrossSectionConfig>(() => ({
    ...createDefaultFdeConfig('tfln-hybrid-eo'),
    wavelengthNm: params.wavelengthNm,
  }));
  const [fdeView, setFdeView] = useState<FdeViewMode>('te0');

  const fdeSolution = useMemo(() => solveFdeCrossSection(fdeConfig), [fdeConfig]);

  // ── 2. BPM MMI / Y-Branch State ───────────────────────────────────────────
  const [bpmConfig, setBpmConfig] = useState<BpmConfig>(() => ({
    ...createDefaultBpmConfig('mmi-1x2'),
    wavelengthNm: params.wavelengthNm,
  }));

  const bpmSolution = useMemo(() => solveBpmDevice(bpmConfig), [bpmConfig]);

  // ── 3. Calibrated 2D Maxwell FDTD + NTFF State ────────────────────────────
  const [fdtdConfig, setFdtdConfig] = useState<FdtdLabConfig>(() => ({
    ...createDefaultFdtdLabConfig('nano-antenna-emitter'),
    wavelengthNm: params.wavelengthNm,
    emitterWidthUm: params.tflnConfig.emitterWidthUm,
    pitchUm: params.emitterPitchUm,
  }));
  const [fdtdDisplay, setFdtdDisplay] = useState<FdtdDisplayMode>('ez');
  const [fdtdPlaying, setFdtdPlaying] = useState(true);
  const [fdtdNtff, setFdtdNtff] = useState<FdtdNtffResult | null>(null);
  const fdtdSolverRef = useRef<CalibratedFdtdSolver | null>(null);
  const fdtdCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const ntffCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Sync incoming focusNode from 2D Designer
  useEffect(() => {
    if (!focusNode) return;
    const mapped = mapNodeToLabConfig(focusNode);
    setActiveTab(mapped.tab);
    const item = getCatalogItem(focusNode.partNumber);
    const ph = item ? resolveNodePhysics(focusNode, item).physics : {};
    if (mapped.fdeKind) {
      setFdeConfig((prev) => ({
        ...createDefaultFdeConfig(mapped.fdeKind!),
        wavelengthNm: params.wavelengthNm,
        coreWidthUm:
          typeof ph.widthUm === 'number'
            ? Math.min(2.2, Math.max(0.35, ph.widthUm))
            : createDefaultFdeConfig(mapped.fdeKind!).coreWidthUm,
        eoLengthMm:
          typeof ph.lengthMm === 'number'
            ? Math.min(8.0, Math.max(0.8, ph.lengthMm))
            : prev.eoLengthMm,
        electrodeGapUm:
          typeof ph.electrodeGapUm === 'number'
            ? Math.min(12.0, Math.max(3.5, ph.electrodeGapUm))
            : prev.electrodeGapUm,
      }));
    }
    if (mapped.bpmDevice) {
      setBpmConfig((prev) => ({
        ...createDefaultBpmConfig(mapped.bpmDevice!),
        wavelengthNm: params.wavelengthNm,
        mmiWidthUm: typeof ph.mmiWidthUm === 'number' ? ph.mmiWidthUm : prev.mmiWidthUm,
        mmiLengthUm: typeof ph.mmiLengthUm === 'number' ? ph.mmiLengthUm : prev.mmiLengthUm,
        branchLengthUm: typeof ph.branchLengthUm === 'number' ? ph.branchLengthUm : prev.branchLengthUm,
        gapOrBluntUm: typeof ph.bluntGapUm === 'number' ? ph.bluntGapUm : prev.gapOrBluntUm,
      }));
    }
    if (mapped.fdtdStruct) {
      setFdtdConfig((prev) => ({
        ...createDefaultFdtdLabConfig(mapped.fdtdStruct!),
        wavelengthNm: params.wavelengthNm,
        emitterWidthUm:
          typeof ph.widthUm === 'number' && ph.widthUm <= 2.4
            ? ph.widthUm
            : params.tflnConfig.emitterWidthUm,
        pitchUm:
          typeof ph.emitterPitchUm === 'number' ? ph.emitterPitchUm : params.emitterPitchUm,
      }));
    }
  }, [focusNode, params.wavelengthNm, params.tflnConfig.emitterWidthUm, params.emitterPitchUm]);

  // ── 4. Circuit C-Band Spectrum Sweep ──────────────────────────────────────
  const circuitSweep = useMemo(() => {
    if (activeTab !== 'circuit') return null;
    return solveSpectrumSweep(activeCircuit, params, 1520, 1580, 73);
  }, [activeTab, activeCircuit, params]);

  // ── Canvas Renderers ──────────────────────────────────────────────────────
  const fdeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bpmFieldCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bpmSweepCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const circuitSweepCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Draw FDE 2D Field Canvas
  useEffect(() => {
    if (activeTab !== 'fde') return;
    const canvas = fdeCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const padL = 44;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    ctx.fillStyle = '#070b14';
    ctx.fillRect(0, 0, W, H);

    const { nx, ny, xMinUm, xMaxUm, yMinUm, yMaxUm, modes, electrostatic, fiberOverlap, nMap, regions } = fdeSolution;
    const mode0 = modes[0];
    const mode1 = modes[1];

    const img = ctx.createImageData(plotW, plotH);
    const data = img.data;
    const rgb: [number, number, number] = [0, 0, 0];

    let maxEx = 1e-6;
    if (fdeView === 'rf-ex' && electrostatic) {
      for (let i = 0; i < electrostatic.exFieldVPerUm.length; i += 1) {
        const a = Math.abs(electrostatic.exFieldVPerUm[i]);
        if (a > maxEx) maxEx = a;
      }
    }

    for (let py = 0; py < plotH; py += 1) {
      // y increases upwards
      const fy = (1 - (py + 0.5) / plotH) * (ny - 1);
      const iy = Math.max(0, Math.min(ny - 1, Math.round(fy)));
      for (let px = 0; px < plotW; px += 1) {
        const fx = ((px + 0.5) / plotW) * (nx - 1);
        const ix = Math.max(0, Math.min(nx - 1, Math.round(fx)));
        const idx = iy * nx + ix;
        const p = (py * plotW + px) * 4;

        if (fdeView === 'index') {
          const nNorm = Math.max(0, Math.min(1, (nMap[idx] - 1.0) / 2.5));
          sampleColormapRgb(nNorm, 'ir-phosphor', -0.4, rgb);
          data[p] = Math.round(rgb[0] * 255);
          data[p + 1] = Math.round(rgb[1] * 255);
          data[p + 2] = Math.round(rgb[2] * 255);
          data[p + 3] = 255;
        } else if (fdeView === 'rf-ex' && electrostatic) {
          const val = electrostatic.exFieldVPerUm[idx] / maxEx;
          const [r, g, b] = bipolarColor(val);
          data[p] = r;
          data[p + 1] = g;
          data[p + 2] = b;
          data[p + 3] = 255;
        } else if (fdeView === 'fiber') {
          const fVal = Math.pow(Math.max(0, fiberOverlap.fiberIntensity[idx]), 0.55);
          const mVal = mode0 ? Math.pow(Math.max(0, mode0.intensity[idx]), 0.55) : 0;
          // Fiber in cool cyan, WG mode in magenta/gold -> overlapping white
          data[p] = Math.min(255, Math.round(10 + 240 * mVal + 30 * fVal));
          data[p + 1] = Math.min(255, Math.round(14 + 90 * mVal + 195 * fVal));
          data[p + 2] = Math.min(255, Math.round(24 + 130 * mVal + 230 * fVal));
          data[p + 3] = 255;
        } else {
          const srcMode = fdeView === 'te1' && mode1 ? mode1 : mode0;
          const val = srcMode ? Math.pow(Math.max(0, srcMode.intensity[idx]), 0.5) : 0;
          sampleColormapRgb(val, 'ir-phosphor', 0, rgb);
          data[p] = Math.round(rgb[0] * 255);
          data[p + 1] = Math.round(rgb[1] * 255);
          data[p + 2] = Math.round(rgb[2] * 255);
          data[p + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, padL, padT);

    // Draw dielectric region overlays
    const toX = (xUm: number) => padL + ((xUm - xMinUm) / (xMaxUm - xMinUm)) * plotW;
    const toY = (yUm: number) => padT + (1 - (yUm - yMinUm) / (yMaxUm - yMinUm)) * plotH;

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    for (const reg of regions) {
      const rx0 = toX(reg.x0Um);
      const rx1 = toX(reg.x1Um);
      const ry0 = toY(reg.y1Um);
      const ry1 = toY(reg.y0Um);
      ctx.strokeStyle = reg.color;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
      ctx.fillStyle = reg.color;
      ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText(reg.label, Math.max(padL + 4, rx0 + 4), Math.max(padT + 12, ry0 + 12));
    }
    ctx.restore();

    // Axes & border
    ctx.strokeStyle = 'rgba(148,163,184,0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
    ctx.textAlign = 'center';
    for (let t = 0; t <= 4; t += 1) {
      const xUm = xMinUm + (t / 4) * (xMaxUm - xMinUm);
      const px = padL + (t / 4) * plotW;
      ctx.fillText(`${xUm.toFixed(1)}`, px, H - 18);
    }
    ctx.fillText('x (µm)', padL + plotW / 2, H - 5);

    ctx.textAlign = 'right';
    for (let t = 0; t <= 4; t += 1) {
      const yUm = yMinUm + (t / 4) * (yMaxUm - yMinUm);
      const py = padT + (1 - t / 4) * plotH;
      ctx.fillText(`${yUm.toFixed(1)}`, padL - 6, py + 3);
    }
  }, [activeTab, fdeSolution, fdeView]);

  // Draw BPM 2D Propagation Field + C-Band Passband Chart
  useEffect(() => {
    if (activeTab !== 'bpm') return;
    const canvas = bpmFieldCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const W = canvas.width;
        const H = canvas.height;
        const padL = 44;
        const padR = 16;
        const padT = 16;
        const padB = 32;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, W, H);

        const { nx, nz, xMinUm, xMaxUm, zMaxUm, intensityMap, nMap } = bpmSolution;
        const nMid = 0.5 * (bpmSolution.config.nCore + bpmSolution.config.nClad);
        const img = ctx.createImageData(plotW, plotH);
        const data = img.data;
        const rgb: [number, number, number] = [0, 0, 0];

        for (let py = 0; py < plotH; py += 1) {
          // Transverse x along vertical axis
          const ix = Math.max(0, Math.min(nx - 1, Math.round((1 - (py + 0.5) / plotH) * (nx - 1))));
          for (let px = 0; px < plotW; px += 1) {
            // Propagation z left-to-right
            const iz = Math.max(0, Math.min(nz - 1, Math.round(((px + 0.5) / plotW) * (nz - 1))));
            const idx = iz * nx + ix;
            const rawI = Math.max(0, intensityMap[idx]);
            const val = Math.min(1, Math.pow(rawI, 0.45));
            sampleColormapRgb(val, 'ir-phosphor', 0, rgb);

            // Detect dielectric waveguide edge for crisp white outline
            const inCore = nMap[idx] > nMid;
            const edgeX = ix > 0 && (nMap[iz * nx + ix - 1] > nMid) !== inCore;
            const edgeZ = iz > 0 && (nMap[(iz - 1) * nx + ix] > nMid) !== inCore;
            const p = (py * plotW + px) * 4;
            if (edgeX || edgeZ) {
              data[p] = 220;
              data[p + 1] = 238;
              data[p + 2] = 255;
              data[p + 3] = 255;
            } else {
              data[p] = Math.round(rgb[0] * 255);
              data[p + 1] = Math.round(rgb[1] * 255);
              data[p + 2] = Math.round(rgb[2] * 255);
              data[p + 3] = 255;
            }
          }
        }
        ctx.putImageData(img, padL, padT);

        ctx.strokeStyle = 'rgba(148,163,184,0.35)';
        ctx.strokeRect(padL, padT, plotW, plotH);

        ctx.fillStyle = '#94a3b8';
        ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        for (let t = 0; t <= 4; t += 1) {
          const zUm = (t / 4) * zMaxUm;
          ctx.fillText(`${zUm.toFixed(0)}`, padL + (t / 4) * plotW, H - 17);
        }
        ctx.fillText('Propagation z (µm)', padL + plotW / 2, H - 4);

        ctx.textAlign = 'right';
        for (let t = 0; t <= 4; t += 1) {
          const xUm = xMinUm + (t / 4) * (xMaxUm - xMinUm);
          ctx.fillText(`${xUm.toFixed(1)}`, padL - 6, padT + (1 - t / 4) * plotH + 3);
        }
      }
    }

    // Draw BPM C-Band Sweep Chart
    const sweepCanvas = bpmSweepCanvasRef.current;
    if (sweepCanvas) {
      const ctx = sweepCanvas.getContext('2d');
      if (ctx) {
        const W = sweepCanvas.width;
        const H = sweepCanvas.height;
        const padL = 42;
        const padR = 14;
        const padT = 18;
        const padB = 26;
        const pW = W - padL - padR;
        const pH = H - padT - padB;

        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, W, H);

        const sweep = bpmSolution.sweep;
        const maxEl = Math.max(2.0, ...sweep.map((s) => s.excessLossDb)) * 1.15;

        // Grid
        ctx.strokeStyle = 'rgba(148,163,184,0.14)';
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g += 1) {
          const y = padT + (g / 4) * pH;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(padL + pW, y);
          ctx.stroke();
          ctx.fillStyle = '#64748b';
          ctx.font = '9.5px ui-monospace, SFMono-Regular, monospace';
          ctx.textAlign = 'right';
          ctx.fillText(`${(((4 - g) / 4) * maxEl).toFixed(1)}`, padL - 5, y + 3);
        }

        // Excess Loss curve (cyan)
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.beginPath();
        sweep.forEach((pt, idx) => {
          const x = padL + (idx / Math.max(1, sweep.length - 1)) * pW;
          const y = padT + (1 - Math.min(1, pt.excessLossDb / maxEl)) * pH;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Imbalance curve (amber)
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        sweep.forEach((pt, idx) => {
          const x = padL + (idx / Math.max(1, sweep.length - 1)) * pW;
          const y = padT + (1 - Math.min(1, pt.imbalanceDb / maxEl)) * pH;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setLineDash([]);

        // Wavelength labels
        ctx.fillStyle = '#94a3b8';
        ctx.textAlign = 'center';
        ctx.fillText('1520 nm', padL + 16, H - 8);
        ctx.fillText('1550 nm', padL + pW / 2, H - 8);
        ctx.fillText('1580 nm', padL + pW - 18, H - 8);

        // Legend
        ctx.textAlign = 'left';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText('— Excess Loss (dB)', padL + 6, padT - 5);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('-- Imbalance (dB)', padL + 130, padT - 5);
      }
    }
  }, [activeTab, bpmSolution]);

  // ── FDTD Solver Lifecycle & Animation Loop ────────────────────────────────
  const drawFdtdAndNtff = useCallback((solver: CalibratedFdtdSolver, ntff: FdtdNtffResult) => {
    const canvas = fdtdCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const W = canvas.width;
        const H = canvas.height;
        const { nx, ny, ez, intensityAvg, nMap } = solver;
        const img = ctx.createImageData(W, H);
        const data = img.data;
        const rgb: [number, number, number] = [0, 0, 0];

        let maxI = 1e-4;
        if (fdtdDisplay === 'intensity') {
          for (let k = 0; k < intensityAvg.length; k += 1) {
            if (intensityAvg[k] > maxI) maxI = intensityAvg[k];
          }
        }

        for (let py = 0; py < H; py += 1) {
          const iy = Math.min(ny - 1, Math.floor((py / H) * ny));
          for (let px = 0; px < W; px += 1) {
            const ix = Math.min(nx - 1, Math.floor((px / W) * nx));
            const idx = iy * nx + ix;
            const p = (py * W + px) * 4;

            // Subtle dielectric edge contour
            const nHere = nMap[idx];
            const isEdge =
              (ix > 0 && Math.abs(nHere - nMap[idx - 1]) > 0.15) ||
              (iy > 0 && Math.abs(nHere - nMap[idx - nx]) > 0.15);

            if (isEdge) {
              data[p] = 226;
              data[p + 1] = 240;
              data[p + 2] = 255;
              data[p + 3] = 255;
              continue;
            }

            if (fdtdDisplay === 'ez') {
              const [r, g, b] = bipolarColor(ez[idx] * 2.2);
              const tint = nHere > 1.6 ? 16 : nHere > 1.2 ? 6 : 0;
              data[p] = Math.min(255, r + tint);
              data[p + 1] = Math.min(255, g + tint);
              data[p + 2] = Math.min(255, b + tint + (nHere > 1.6 ? 12 : 0));
              data[p + 3] = 255;
            } else {
              const v = Math.min(1, Math.pow(intensityAvg[idx] / maxI, 0.45));
              sampleColormapRgb(v, 'ir-phosphor', 0, rgb);
              data[p] = Math.round(rgb[0] * 255);
              data[p + 1] = Math.round(rgb[1] * 255);
              data[p + 2] = Math.round(rgb[2] * 255);
              data[p + 3] = 255;
            }
          }
        }
        ctx.putImageData(img, 0, 0);

        // Draw PML boundary and DFT monitors
        const sx = W / nx;
        const sy = H / ny;
        ctx.strokeStyle = 'rgba(148,163,184,0.35)';
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(16 * sx, 16 * sy, (nx - 32) * sx, (ny - 32) * sy);
        ctx.setLineDash([]);

        // Source plane (amber)
        ctx.strokeStyle = 'rgba(251,191,36,0.75)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(solver.srcX * sx, 16 * sy);
        ctx.lineTo(solver.srcX * sx, (ny - 16) * sy);
        ctx.stroke();

        // NTFF radiation monitor (cyan)
        ctx.strokeStyle = 'rgba(56,189,248,0.85)';
        ctx.lineWidth = 1.8;
        if (solver.getConfig().structure === 'grating-coupler') {
          ctx.beginPath();
          ctx.moveTo(16 * sx, solver.monTopY * sy);
          ctx.lineTo((nx - 16) * sx, solver.monTopY * sy);
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.moveTo(solver.monX * sx, 16 * sy);
          ctx.lineTo(solver.monX * sx, (ny - 16) * sy);
          ctx.stroke();
        }

        // Overlay labels
        ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('SRC', solver.srcX * sx + 4, 28);
        ctx.fillStyle = '#38bdf8';
        ctx.fillText(
          'NTFF MON',
          solver.getConfig().structure === 'grating-coupler' ? 28 : solver.monX * sx - 56,
          solver.getConfig().structure === 'grating-coupler' ? solver.monTopY * sy - 5 : 28,
        );
        ctx.fillStyle = '#cbd5e1';
        ctx.fillText(
          `Step ${solver.stepCount} · Grid ${nx}×${ny} (60 nm/cell)`,
          22,
          H - 12,
        );
      }
    }

    // Draw NTFF Angular Pattern Comparison Canvas
    const nCanvas = ntffCanvasRef.current;
    if (nCanvas) {
      const ctx = nCanvas.getContext('2d');
      if (ctx) {
        const W = nCanvas.width;
        const H = nCanvas.height;
        const padL = 36;
        const padR = 14;
        const padT = 20;
        const padB = 26;
        const pW = W - padL - padR;
        const pH = H - padT - padB;

        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, W, H);

        // Grid
        ctx.strokeStyle = 'rgba(148,163,184,0.14)';
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g += 1) {
          const y = padT + (g / 4) * pH;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(padL + pW, y);
          ctx.stroke();
        }
        // Center 0 deg line
        ctx.beginPath();
        ctx.moveTo(padL + pW / 2, padT);
        ctx.lineTo(padL + pW / 2, padT + pH);
        ctx.stroke();

        // Analytic sinc*cos curve (amber dashed)
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ntff.analyticSincPattern.forEach((v, idx) => {
          const x = padL + (idx / (ntff.anglesDeg.length - 1)) * pW;
          const y = padT + (1 - Math.max(0, Math.min(1, v))) * pH;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setLineDash([]);

        // FDTD NTFF curve (cyan solid + subtle fill)
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ntff.fdtdPattern.forEach((v, idx) => {
          const x = padL + (idx / (ntff.anglesDeg.length - 1)) * pW;
          const y = padT + (1 - Math.max(0, Math.min(1, v))) * pH;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Axis ticks
        ctx.fillStyle = '#94a3b8';
        ctx.font = '9.5px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('-60°', padL + 10, H - 8);
        ctx.fillText('-30°', padL + pW * 0.25, H - 8);
        ctx.fillText('0°', padL + pW * 0.5, H - 8);
        ctx.fillText('+30°', padL + pW * 0.75, H - 8);
        ctx.fillText('+60°', padL + pW - 12, H - 8);

        ctx.textAlign = 'right';
        ctx.fillText('1.0', padL - 5, padT + 4);
        ctx.fillText('0.5', padL - 5, padT + pH * 0.5 + 3);
        ctx.fillText('0.0', padL - 5, padT + pH + 3);

        ctx.textAlign = 'left';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText('— FDTD Maxwell NTFF', padL + 6, padT - 6);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('-- Analytic sinc·cos', padL + 148, padT - 6);
      }
    }
  }, [fdtdDisplay]);

  // Rebuild FDTD solver whenever config changes
  useEffect(() => {
    const solver = new CalibratedFdtdSolver(fdtdConfig);
    // Warm up 360 steps so guided wave propagates past facet and accumulates converged steady-state DFT phasors
    solver.step(360);
    fdtdSolverRef.current = solver;
    const ntff = solver.extractNtffAndMetrics();
    setFdtdNtff(ntff);
    if (activeTab === 'fdtd') {
      drawFdtdAndNtff(solver, ntff);
    }
  }, [fdtdConfig]); // eslint-disable-line react-hooks/exhaustive-deps

  // Animate FDTD while tab is active & playing
  useEffect(() => {
    if (activeTab !== 'fdtd') return;
    const solver = fdtdSolverRef.current;
    if (!solver) return;
    if (!fdtdPlaying) {
      const ntff = solver.extractNtffAndMetrics();
      setFdtdNtff(ntff);
      drawFdtdAndNtff(solver, ntff);
      return;
    }

    let raf = 0;
    let frame = 0;
    const loop = () => {
      solver.step(4);
      frame += 1;
      const ntff = solver.extractNtffAndMetrics();
      if (frame % 4 === 0) {
        setFdtdNtff(ntff);
      }
      drawFdtdAndNtff(solver, ntff);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [activeTab, fdtdPlaying, drawFdtdAndNtff]);

  // Draw Circuit C-Band Transfer Function Canvas
  useEffect(() => {
    if (activeTab !== 'circuit' || !circuitSweep) return;
    const canvas = circuitSweepCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const padL = 48;
    const padR = 16;
    const padT = 18;
    const padB = 28;
    const pW = W - padL - padR;
    const pH = H - padT - padB;

    ctx.fillStyle = '#070b14';
    ctx.fillRect(0, 0, W, H);

    const { wavelengthsNm, powerDbm, peakDbm, minDbm } = circuitSweep;
    const yMax = Math.ceil(Math.max(peakDbm + 2, 10) / 5) * 5;
    const yMin = Math.max(-55, Math.floor((minDbm - 4) / 5) * 5);
    const ySpan = Math.max(10, yMax - yMin);

    ctx.strokeStyle = 'rgba(148,163,184,0.14)';
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g += 1) {
      const y = padT + (g / 4) * pH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pW, y);
      ctx.stroke();
      const val = yMax - (g / 4) * ySpan;
      ctx.fillStyle = '#64748b';
      ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(`${val.toFixed(0)}`, padL - 6, y + 3);
    }

    // Current wavelength vertical marker
    const curFrac = (params.wavelengthNm - 1520) / 60;
    if (curFrac >= 0 && curFrac <= 1) {
      const cx = padL + curFrac * pW;
      ctx.strokeStyle = 'rgba(255,59,127,0.6)';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + pH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Spectrum trace
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    wavelengthsNm.forEach((_, idx) => {
      const x = padL + (idx / Math.max(1, wavelengthsNm.length - 1)) * pW;
      const clamped = Math.max(yMin, Math.min(yMax, powerDbm[idx]));
      const y = padT + (1 - (clamped - yMin) / ySpan) * pH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'center';
    ctx.fillText('1520 nm', padL + 18, H - 8);
    ctx.fillText('1535 nm', padL + pW * 0.25, H - 8);
    ctx.fillText('1550 nm', padL + pW * 0.5, H - 8);
    ctx.fillText('1565 nm', padL + pW * 0.75, H - 8);
    ctx.fillText('1580 nm', padL + pW - 18, H - 8);

    ctx.textAlign = 'left';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('Primary Output Power (dBm)', padL + 6, padT - 5);
  }, [activeTab, circuitSweep, params.wavelengthNm]);

  // ── Push-to-Chip Bridge Handlers ──────────────────────────────────────────
  const handlePushFdeToChip = () => {
    const mode0 = fdeSolution.modes[0];
    if (!mode0) return;
    const patchTfln = { ...params.tflnConfig };
    if (fdeConfig.kind === 'tfln-hybrid-eo') {
      patchTfln.fdeNEffHybridEoOverride = mode0.nEff;
      if (fdeSolution.electrostatic) {
        patchTfln.eoVpiVolts = Number(fdeSolution.electrostatic.vPiVolts.toFixed(2));
        patchTfln.eoShifterLengthMm = fdeConfig.eoLengthMm;
      }
      flashNotice(
        `Pushed FDE TFLN Hybrid EO (n_eff=${mode0.nEff.toFixed(4)}, V_π=${patchTfln.eoVpiVolts.toFixed(2)} V) to TFLN 4×4 Chip`,
      );
    } else if (fdeConfig.kind === 'sin-buried-strip') {
      patchTfln.fdeNEffBuriedOverride = mode0.nEff;
      patchTfln.buriedWaveguideWidthUm = fdeConfig.coreWidthUm;
      flashNotice(`Pushed Buried WG FDE n_eff=${mode0.nEff.toFixed(4)} to TFLN 4×4 Chip`);
    } else {
      patchTfln.fdeNEffUpperOverride = mode0.nEff;
      patchTfln.upperWaveguideWidthUm = fdeConfig.coreWidthUm;
      flashNotice(`Pushed Upper WG FDE n_eff=${mode0.nEff.toFixed(4)} to TFLN 4×4 Chip`);
    }
    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      tflnConfig: patchTfln,
    });
  };

  const handlePushBpmToChip = () => {
    const stageLoss = Number(Math.min(1.5, Math.max(0.05, bpmSolution.excessLossDb)).toFixed(3));
    const stageImb = Number(Math.min(0.8, Math.max(0, bpmSolution.imbalanceDb)).toFixed(3));
    const patchTfln = {
      ...params.tflnConfig,
      mmiExcessLossDbPerStage: stageLoss,
      mmiSplitImbalanceDb: stageImb,
    };
    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      tflnConfig: patchTfln,
    });
    flashNotice(
      `Pushed BPM 1×2 Loss (${stageLoss.toFixed(2)} dB/stage → ${bpmSolution.tree1x16ExcessLossDb.toFixed(2)} dB 1×16 tree) to TFLN 4×4 Chip`,
    );
  };

  const handlePushFdtdToFarField = () => {
    if (!fdtdNtff) return;
    const labelMap: Record<FdtdLabStructure, string> = {
      'nano-antenna-emitter': `FDTD Nano-Antenna (${fdtdConfig.emitterWidthUm.toFixed(2)} µm)`,
      'emitter-unit-cell-3x': `FDTD 3× Unit Cell (${fdtdConfig.pitchUm.toFixed(2)} µm pitch)`,
      'grating-coupler': `FDTD Grating (Λ=${fdtdConfig.gratingPeriodUm.toFixed(2)} µm)`,
      'edge-coupler': `FDTD Edge Coupler (gap=${fdtdConfig.gapZUm.toFixed(1)} µm)`,
      'mmi-1x2-fdtd': `FDTD 1×2 MMI`,
    };
    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      tflnConfig: {
        ...params.tflnConfig,
        emitterWidthUm: fdtdConfig.emitterWidthUm,
        fdtdElementPattern121: [...fdtdNtff.fdtdPattern],
        fdtdElementLabel: labelMap[fdtdConfig.structure],
      },
    });
    flashNotice(`Pushed live Maxwell FDTD NTFF pattern (${fdtdNtff.beamwidth3dBDeg.toFixed(0)}° 3-dB BW) to all Far-Field Monitors`);
  };

  const handleClearFdtdPattern = () => {
    onUpdateParams({
      tflnConfig: {
        ...params.tflnConfig,
        fdtdElementPattern121: undefined,
        fdtdElementLabel: undefined,
      },
    });
    flashNotice('Reverted Far-Field element envelope to analytical sinc·cos aperture');
  };

  // Editable microstructure nodes in current circuit for Tab 4
  const tunableCircuitNodes = useMemo(() => {
    return activeCircuit.nodes
      .map((node) => {
        const item = getCatalogItem(node.partNumber);
        if (!item) return null;
        const resolved = resolveNodePhysics(node, item);
        const spec = PRIMITIVE_SPECS[resolved.primitiveType];
        if (!spec || spec.parameters.length === 0) return null;
        return { node, item, resolved, spec };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [activeCircuit]);

  const mode0 = fdeSolution.modes[0];

  return (
    <div className="plab-shell">
      <div className="plab-topbar">
        <div className="plab-brand">
          <Cpu size={15} className="plab-accent-icon" />
          <div>
            <div className="plab-title">Maxwell & Photonic Physics Lab</div>
            <div className="plab-subtitle">
              Fiber → Chip → Free-Space Numerical Solvers (2D FDE · 2D Electrostatic · 2.5D BPM · 2D Yee FDTD + NTFF)
            </div>
          </div>
        </div>

        <div className="plab-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'fde'}
            className={`plab-tab${activeTab === 'fde' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('fde')}
          >
            <Layers size={13} />
            <span>2D FDE & TFLN EO</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'bpm'}
            className={`plab-tab${activeTab === 'bpm' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('bpm')}
          >
            <Waves size={13} />
            <span>2.5D BPM (MMI / Y)</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'fdtd'}
            className={`plab-tab${activeTab === 'fdtd' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('fdtd')}
          >
            <Zap size={13} />
            <span>2D FDTD & NTFF</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'circuit'}
            className={`plab-tab${activeTab === 'circuit' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('circuit')}
          >
            <Activity size={13} />
            <span>Circuit S-Matrix</span>
          </button>
        </div>

        <div className="plab-top-actions">
          <button type="button" className="plab-btn-ghost" onClick={onOpenDesigner}>
            <PenTool size={12} />
            <span>2D Catalog Designer</span>
          </button>
          <button type="button" className="plab-btn-ghost" onClick={onOpenFarField}>
            <Radio size={12} />
            <span>Far-Field Monitor</span>
          </button>
        </div>
      </div>

      {statusNotice && (
        <div className="plab-toast" role="status">
          <Check size={14} />
          <span>{statusNotice}</span>
        </div>
      )}

      {/* ═══════════════════ TAB 1: 2D FDE MODE & TFLN EO ═══════════════════ */}
      {activeTab === 'fde' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            <div className="plab-card">
              <div className="plab-card-label">Cross-Section Structure</div>
              <div className="plab-btn-grid">
                {(
                  [
                    ['tfln-hybrid-eo', 'TFLN Hybrid EO'],
                    ['sin-upper-strip', 'Upper 1.0µm Si₃N₄'],
                    ['sin-buried-strip', 'Buried 0.5µm Si₃N₄'],
                    ['bilevel-crosstalk', 'Bi-Level Crosstalk'],
                    ['soi-strip', 'SOI 220×450nm'],
                  ] as Array<[CrossSectionKind, string]>
                ).map(([kind, label]) => (
                  <button
                    key={kind}
                    type="button"
                    className={`plab-chip-btn${fdeConfig.kind === kind ? ' is-active' : ''}`}
                    onClick={() =>
                      setFdeConfig({
                        ...createDefaultFdeConfig(kind),
                        wavelengthNm: fdeConfig.wavelengthNm,
                      })
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-card">
              <div className="plab-card-label">Waveguide & Electrode Geometry</div>
              <label className="plab-slider-row">
                <span>Wavelength λ</span>
                <span className="hud-mono">{fdeConfig.wavelengthNm.toFixed(1)} nm</span>
                <input
                  type="range"
                  min={1520}
                  max={1580}
                  step={1}
                  value={fdeConfig.wavelengthNm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, wavelengthNm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Core Width w</span>
                <span className="hud-mono">{fdeConfig.coreWidthUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={0.35}
                  max={2.0}
                  step={0.05}
                  value={fdeConfig.coreWidthUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, coreWidthUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Core Thickness h</span>
                <span className="hud-mono">{(fdeConfig.coreHeightUm * 1000).toFixed(0)} nm</span>
                <input
                  type="range"
                  min={0.18}
                  max={0.5}
                  step={0.02}
                  value={fdeConfig.coreHeightUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, coreHeightUm: parseFloat(e.target.value) }))
                  }
                />
              </label>

              {fdeConfig.kind === 'tfln-hybrid-eo' && (
                <>
                  <label className="plab-slider-row">
                    <span>TFLN Slab Thickness</span>
                    <span className="hud-mono">
                      {(fdeConfig.tflnThicknessUm * 1000).toFixed(0)} nm
                    </span>
                    <input
                      type="range"
                      min={0.15}
                      max={0.6}
                      step={0.02}
                      value={fdeConfig.tflnThicknessUm}
                      onChange={(e) =>
                        setFdeConfig((c) => ({
                          ...c,
                          tflnThicknessUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>GSG Electrode Gap g</span>
                    <span className="hud-mono">{fdeConfig.electrodeGapUm.toFixed(1)} µm</span>
                    <input
                      type="range"
                      min={3.5}
                      max={11.0}
                      step={0.1}
                      value={fdeConfig.electrodeGapUm}
                      onChange={(e) =>
                        setFdeConfig((c) => ({
                          ...c,
                          electrodeGapUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>EO Shifter Length L</span>
                    <span className="hud-mono">{fdeConfig.eoLengthMm.toFixed(2)} mm</span>
                    <input
                      type="range"
                      min={1.0}
                      max={7.0}
                      step={0.1}
                      value={fdeConfig.eoLengthMm}
                      onChange={(e) =>
                        setFdeConfig((c) => ({ ...c, eoLengthMm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                </>
              )}

              {fdeConfig.kind === 'bilevel-crosstalk' && (
                <label className="plab-slider-row">
                  <span>Inter-Layer Offset</span>
                  <span className="hud-mono">{fdeConfig.crosstalkSepUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={0.5}
                    max={2.0}
                    step={0.05}
                    value={fdeConfig.crosstalkSepUm}
                    onChange={(e) =>
                      setFdeConfig((c) => ({
                        ...c,
                        crosstalkSepUm: parseFloat(e.target.value),
                      }))
                    }
                  />
                </label>
              )}
            </div>

            <div className="plab-card">
              <div className="plab-card-label">2D Fiber-to-Chip Overlap Integral</div>
              <div className="plab-seg-row">
                {(['uhna3', 'smf28', 'lensed'] as FiberCouplingPreset[]).map((fp) => (
                  <button
                    key={fp}
                    type="button"
                    className={`plab-chip-btn${fdeConfig.fiberPreset === fp ? ' is-active' : ''}`}
                    onClick={() => setFdeConfig((c) => ({ ...c, fiberPreset: fp }))}
                  >
                    {fp.toUpperCase()}
                  </button>
                ))}
              </div>
              <label className="plab-slider-row">
                <span>Lateral Offset Δx</span>
                <span className="hud-mono">{fdeConfig.fiberDxUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.1}
                  value={fdeConfig.fiberDxUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, fiberDxUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Axial Gap z</span>
                <span className="hud-mono">{fdeConfig.fiberGapZUm.toFixed(1)} µm</span>
                <input
                  type="range"
                  min={0}
                  max={15}
                  step={0.5}
                  value={fdeConfig.fiberGapZUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, fiberGapZUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-check-row">
                <input
                  type="checkbox"
                  checked={fdeConfig.indexMatchGel}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, indexMatchGel: e.target.checked }))
                  }
                />
                <span>Index-Matching Gel (n = 1.45, suppresses Fabry-Pérot)</span>
              </label>
            </div>

            <button type="button" className="plab-btn-primary" onClick={handlePushFdeToChip}>
              <Sparkles size={13} />
              <span>Push FDE & V_π Calibration to TFLN 4×4 Chip</span>
            </button>
          </aside>

          <section className="plab-main">
            <div className="plab-kpi-grid">
              <div className="plab-kpi">
                <span className="plab-kpi-label">Fundamental n_eff</span>
                <span className="plab-kpi-val hud-mono">{mode0 ? mode0.nEff.toFixed(4) : '—'}</span>
                <span className="plab-kpi-sub">
                  n_g = {fdeSolution.nGroup.toFixed(3)} · D = {fdeSolution.dispersionPsNmKm.toFixed(0)} ps/nm·km
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Modal Confinement</span>
                <span className="plab-kpi-val hud-mono">
                  {mode0 ? `${mode0.confinementCorePct.toFixed(1)}%` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  {fdeConfig.kind === 'tfln-hybrid-eo' && mode0
                    ? `TFLN slab: ${mode0.confinementTflnPct.toFixed(1)}% · A_eff ${mode0.effectiveAreaUm2.toFixed(2)} µm²`
                    : `MFD ${mode0?.mfdXUm.toFixed(2)} × ${mode0?.mfdYUm.toFixed(2)} µm`}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">2D Fiber Overlap Loss</span>
                <span className="plab-kpi-val hud-mono">
                  {fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB
                </span>
                <span className="plab-kpi-sub">
                  η={(fdeSolution.fiberOverlap.overlapEfficiency * 100).toFixed(1)}% · FP [
                  {fdeSolution.fiberOverlap.fpMinLossDb.toFixed(2)}..
                  {fdeSolution.fiberOverlap.fpMaxLossDb.toFixed(2)} dB]
                </span>
              </div>
              {fdeSolution.electrostatic ? (
                <div className="plab-kpi is-highlight">
                  <span className="plab-kpi-label">Electrostatic TFLN V_π</span>
                  <span className="plab-kpi-val hud-mono">
                    {fdeSolution.electrostatic.vPiVolts.toFixed(2)} V
                  </span>
                  <span className="plab-kpi-sub">
                    V_π·L = {fdeSolution.electrostatic.vPiLCm.toFixed(2)} V·cm · Γ_EO ={' '}
                    {fdeSolution.electrostatic.eoOverlapGamma.toFixed(2)}
                  </span>
                </div>
              ) : fdeSolution.crosstalk ? (
                <div className="plab-kpi is-highlight">
                  <span className="plab-kpi-label">Bi-Level Crosstalk</span>
                  <span className="plab-kpi-val hud-mono">
                    {fdeSolution.crosstalk.crosstalkDbAtLength.toFixed(1)} dB
                  </span>
                  <span className="plab-kpi-sub">
                    L_c = {fdeSolution.crosstalk.couplingLengthUm > 9999 ? '>10 mm' : `${fdeSolution.crosstalk.couplingLengthUm.toFixed(0)} µm`} · Δn ={' '}
                    {fdeSolution.crosstalk.deltaN.toExponential(2)}
                  </span>
                </div>
              ) : (
                <div className="plab-kpi">
                  <span className="plab-kpi-label">Solve Time (2D FDE)</span>
                  <span className="plab-kpi-val hud-mono">{fdeSolution.solveTimeMs.toFixed(1)} ms</span>
                  <span className="plab-kpi-sub">
                    Grid {fdeSolution.nx}×{fdeSolution.ny} · Inverse Iter + SOR
                  </span>
                </div>
              )}
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  2D Transverse Field Map — {fdeConfig.kind}
                </div>
                <div className="plab-seg-inline">
                  {(
                    [
                      ['te0', 'TE₀ |E|²'],
                      ['te1', fdeConfig.kind === 'bilevel-crosstalk' ? 'Odd Supermode' : 'TE₁ |E|²'],
                      ...(fdeSolution.electrostatic ? [['rf-ex', 'RF Field E_x']] : []),
                      ['fiber', 'Fiber Overlap'],
                      ['index', 'Index n(x,y)'],
                    ] as Array<[FdeViewMode, string]>
                  ).map(([vm, lbl]) => (
                    <button
                      key={vm}
                      type="button"
                      className={`plab-mini-btn${fdeView === vm ? ' is-active' : ''}`}
                      onClick={() => setFdeView(vm)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
              <canvas
                ref={fdeCanvasRef}
                width={680}
                height={430}
                className="plab-canvas"
              />
            </div>
          </section>
        </div>
      )}

      {/* ═══════════════════ TAB 2: 2.5D BPM (MMI / Y-BRANCH) ═══════════════════ */}
      {activeTab === 'bpm' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            <div className="plab-card">
              <div className="plab-card-label">Photonic Microstructure</div>
              <div className="plab-btn-grid">
                {(
                  [
                    ['mmi-1x2', '1×2 MMI Splitter'],
                    ['y-junction', 'Adiabatic Y-Branch'],
                    ['directional-coupler', 'Directional Coupler'],
                    ['mode-taper', '1.0→0.5µm Taper'],
                  ] as Array<[BpmDeviceKind, string]>
                ).map(([dev, lbl]) => (
                  <button
                    key={dev}
                    type="button"
                    className={`plab-chip-btn${bpmConfig.device === dev ? ' is-active' : ''}`}
                    onClick={() =>
                      setBpmConfig({
                        ...createDefaultBpmConfig(dev),
                        wavelengthNm: bpmConfig.wavelengthNm,
                      })
                    }
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-card">
              <div className="plab-card-label">BPM Geometry Parameters</div>
              <label className="plab-slider-row">
                <span>Wavelength λ</span>
                <span className="hud-mono">{bpmConfig.wavelengthNm.toFixed(1)} nm</span>
                <input
                  type="range"
                  min={1520}
                  max={1580}
                  step={1}
                  value={bpmConfig.wavelengthNm}
                  onChange={(e) =>
                    setBpmConfig((c) => ({ ...c, wavelengthNm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Slab Effective Index n_r</span>
                <span className="hud-mono">{bpmConfig.nCore.toFixed(3)}</span>
                <input
                  type="range"
                  min={1.6}
                  max={2.4}
                  step={0.005}
                  value={bpmConfig.nCore}
                  onChange={(e) =>
                    setBpmConfig((c) => ({ ...c, nCore: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Access WG Width</span>
                <span className="hud-mono">{bpmConfig.accessWidthUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={0.5}
                  max={1.8}
                  step={0.05}
                  value={bpmConfig.accessWidthUm}
                  onChange={(e) =>
                    setBpmConfig((c) => ({ ...c, accessWidthUm: parseFloat(e.target.value) }))
                  }
                />
              </label>

              {bpmConfig.device === 'mmi-1x2' && (
                <>
                  <label className="plab-slider-row">
                    <span>MMI Width W_MMI</span>
                    <span className="hud-mono">{bpmConfig.mmiWidthUm.toFixed(2)} µm</span>
                    <input
                      type="range"
                      min={3.5}
                      max={10.0}
                      step={0.1}
                      value={bpmConfig.mmiWidthUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({
                          ...c,
                          mmiWidthUm: parseFloat(e.target.value),
                          portOffsetUm: Number((parseFloat(e.target.value) * 0.25).toFixed(2)),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>MMI Length L_MMI</span>
                    <span className="hud-mono">{bpmConfig.mmiLengthUm.toFixed(1)} µm</span>
                    <input
                      type="range"
                      min={8.0}
                      max={55.0}
                      step={0.2}
                      value={bpmConfig.mmiLengthUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({ ...c, mmiLengthUm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                  <button
                    type="button"
                    className="plab-btn-ghost"
                    style={{ width: '100%' }}
                    onClick={() =>
                      setBpmConfig((c) => ({
                        ...c,
                        mmiLengthUm: Number(bpmSolution.optimalMmiLengthUm.toFixed(1)),
                        portOffsetUm: Number((c.mmiWidthUm * 0.25).toFixed(2)),
                      }))
                    }
                  >
                    <Sparkles size={12} />
                    <span>Auto-Tune L = 3L_π/8 ({bpmSolution.optimalMmiLengthUm.toFixed(1)} µm)</span>
                  </button>
                </>
              )}

              {(bpmConfig.device === 'y-junction' || bpmConfig.device === 'directional-coupler') && (
                <>
                  <label className="plab-slider-row">
                    <span>Active Length</span>
                    <span className="hud-mono">{bpmConfig.branchLengthUm.toFixed(1)} µm</span>
                    <input
                      type="range"
                      min={10}
                      max={55}
                      step={0.5}
                      value={bpmConfig.branchLengthUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({
                          ...c,
                          branchLengthUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>
                      {bpmConfig.device === 'y-junction' ? 'Crotch Bluntness' : 'Coupling Gap'}
                    </span>
                    <span className="hud-mono">{(bpmConfig.gapOrBluntUm * 1000).toFixed(0)} nm</span>
                    <input
                      type="range"
                      min={0.04}
                      max={0.6}
                      step={0.02}
                      value={bpmConfig.gapOrBluntUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({
                          ...c,
                          gapOrBluntUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                </>
              )}

              {bpmConfig.device === 'mode-taper' && (
                <label className="plab-slider-row">
                  <span>Output Taper Width</span>
                  <span className="hud-mono">{bpmConfig.taperOutWidthUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={0.35}
                    max={2.0}
                    step={0.05}
                    value={bpmConfig.taperOutWidthUm}
                    onChange={(e) =>
                      setBpmConfig((c) => ({
                        ...c,
                        taperOutWidthUm: parseFloat(e.target.value),
                      }))
                    }
                  />
                </label>
              )}
            </div>

            <button type="button" className="plab-btn-primary" onClick={handlePushBpmToChip}>
              <Sparkles size={13} />
              <span>Push 1×2 Loss & Imbalance to 1×16 TFLN Tree</span>
            </button>
          </aside>

          <section className="plab-main">
            <div className="plab-kpi-grid">
              <div className="plab-kpi">
                <span className="plab-kpi-label">Port Split (Top / Bot)</span>
                <span className="plab-kpi-val hud-mono">
                  {(bpmSolution.topPortPower * 100).toFixed(1)}% /{' '}
                  {(bpmSolution.botPortPower * 100).toFixed(1)}%
                </span>
                <span className="plab-kpi-sub">
                  Total T = {(bpmSolution.totalTransmission * 100).toFixed(1)}% · Δφ ={' '}
                  {bpmSolution.phaseDiffDeg.toFixed(1)}°
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Single-Stage Excess Loss</span>
                <span className="plab-kpi-val hud-mono">
                  {bpmSolution.excessLossDb.toFixed(2)} dB
                </span>
                <span className="plab-kpi-sub">
                  Imbalance: {bpmSolution.imbalanceDb.toFixed(3)} dB
                </span>
              </div>
              <div className="plab-kpi is-highlight">
                <span className="plab-kpi-label">4-Stage 1×16 Tree Cascade</span>
                <span className="plab-kpi-val hud-mono">
                  {bpmSolution.tree1x16ExcessLossDb.toFixed(2)} dB
                </span>
                <span className="plab-kpi-sub">
                  Worst-case 16-ch imbalance: ±{bpmSolution.tree1x16MaxImbalanceDb.toFixed(2)} dB
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Beat Length L_π</span>
                <span className="plab-kpi-val hud-mono">{bpmSolution.lPiEstimateUm.toFixed(1)} µm</span>
                <span className="plab-kpi-sub">
                  3L_π/8 = {bpmSolution.optimalMmiLengthUm.toFixed(1)} µm · {bpmSolution.solveTimeMs.toFixed(1)} ms
                </span>
              </div>
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  2.5D Crank-Nicolson BPM Propagation |E(x, z)|² (Dielectric Outlines Overlaid)
                </div>
              </div>
              <canvas
                ref={bpmFieldCanvasRef}
                width={680}
                height={265}
                className="plab-canvas"
              />
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  C-Band Wavelength Passband (1520 – 1580 nm)
                </div>
              </div>
              <canvas
                ref={bpmSweepCanvasRef}
                width={680}
                height={155}
                className="plab-canvas"
              />
            </div>
          </section>
        </div>
      )}

      {/* ═══════════════════ TAB 3: 2D MAXWELL FDTD & NTFF ═══════════════════ */}
      {activeTab === 'fdtd' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            <div className="plab-card">
              <div className="plab-card-label">Full-Wave Maxwell Structure</div>
              <div className="plab-btn-grid">
                {(
                  [
                    ['nano-antenna-emitter', '1.2µm Nano-Antenna'],
                    ['emitter-unit-cell-3x', '3× Unit Cell (2.0µm)'],
                    ['grating-coupler', 'Etched Grating'],
                    ['edge-coupler', 'Fiber-Chip Edge'],
                    ['mmi-1x2-fdtd', '1×2 MMI (FDTD)'],
                  ] as Array<[FdtdLabStructure, string]>
                ).map(([st, lbl]) => (
                  <button
                    key={st}
                    type="button"
                    className={`plab-chip-btn${fdtdConfig.structure === st ? ' is-active' : ''}`}
                    onClick={() =>
                      setFdtdConfig({
                        ...createDefaultFdtdLabConfig(st),
                        wavelengthNm: fdtdConfig.wavelengthNm,
                      })
                    }
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-card">
              <div className="plab-card-label">Time-Domain Controls</div>
              <div className="plab-seg-row">
                <button
                  type="button"
                  className={`plab-chip-btn${fdtdPlaying ? ' is-active' : ''}`}
                  onClick={() => setFdtdPlaying((p) => !p)}
                >
                  {fdtdPlaying ? <Pause size={12} /> : <Play size={12} />}
                  <span>{fdtdPlaying ? 'Pause' : 'Run'}</span>
                </button>
                <button
                  type="button"
                  className="plab-chip-btn"
                  onClick={() => {
                    const s = fdtdSolverRef.current;
                    if (!s) return;
                    s.step(320);
                    const ntff = s.extractNtffAndMetrics();
                    setFdtdNtff(ntff);
                    drawFdtdAndNtff(s, ntff);
                  }}
                >
                  <FastForward size={12} />
                  <span>+320 Steps</span>
                </button>
                <button
                  type="button"
                  className="plab-chip-btn"
                  onClick={() => {
                    const s = fdtdSolverRef.current;
                    if (!s) return;
                    s.resetFields();
                    s.step(180);
                    const ntff = s.extractNtffAndMetrics();
                    setFdtdNtff(ntff);
                    drawFdtdAndNtff(s, ntff);
                  }}
                >
                  <RotateCcw size={12} />
                  <span>Reset</span>
                </button>
              </div>
              <div className="plab-seg-row" style={{ marginTop: 6 }}>
                <button
                  type="button"
                  className={`plab-chip-btn${fdtdDisplay === 'ez' ? ' is-active' : ''}`}
                  onClick={() => setFdtdDisplay('ez')}
                >
                  Ez(x,y,t) Wavefield
                </button>
                <button
                  type="button"
                  className={`plab-chip-btn${fdtdDisplay === 'intensity' ? ' is-active' : ''}`}
                  onClick={() => setFdtdDisplay('intensity')}
                >
                  Steady-State |E|²
                </button>
              </div>
            </div>

            <div className="plab-card">
              <div className="plab-card-label">Aperture & Boundary Geometry</div>
              <label className="plab-slider-row">
                <span>Wavelength λ</span>
                <span className="hud-mono">{fdtdConfig.wavelengthNm.toFixed(1)} nm</span>
                <input
                  type="range"
                  min={1520}
                  max={1580}
                  step={2}
                  value={fdtdConfig.wavelengthNm}
                  onChange={(e) =>
                    setFdtdConfig((c) => ({ ...c, wavelengthNm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Emitter Aperture Width</span>
                <span className="hud-mono">{fdtdConfig.emitterWidthUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={0.45}
                  max={2.4}
                  step={0.05}
                  value={fdtdConfig.emitterWidthUm}
                  onChange={(e) =>
                    setFdtdConfig((c) => ({ ...c, emitterWidthUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              {fdtdConfig.structure === 'emitter-unit-cell-3x' && (
                <label className="plab-slider-row">
                  <span>Lattice Pitch d</span>
                  <span className="hud-mono">{fdtdConfig.pitchUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={1.4}
                    max={3.2}
                    step={0.05}
                    value={fdtdConfig.pitchUm}
                    onChange={(e) =>
                      setFdtdConfig((c) => ({ ...c, pitchUm: parseFloat(e.target.value) }))
                    }
                  />
                </label>
              )}
              {fdtdConfig.structure === 'grating-coupler' && (
                <label className="plab-slider-row">
                  <span>Grating Period Λ</span>
                  <span className="hud-mono">{fdtdConfig.gratingPeriodUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={0.65}
                    max={1.3}
                    step={0.02}
                    value={fdtdConfig.gratingPeriodUm}
                    onChange={(e) =>
                      setFdtdConfig((c) => ({
                        ...c,
                        gratingPeriodUm: parseFloat(e.target.value),
                      }))
                    }
                  />
                </label>
              )}
              {fdtdConfig.structure === 'edge-coupler' && (
                <>
                  <label className="plab-slider-row">
                    <span>Air Gap z</span>
                    <span className="hud-mono">{fdtdConfig.gapZUm.toFixed(2)} µm</span>
                    <input
                      type="range"
                      min={0.1}
                      max={3.6}
                      step={0.1}
                      value={fdtdConfig.gapZUm}
                      onChange={(e) =>
                        setFdtdConfig((c) => ({ ...c, gapZUm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>Lateral Offset Δy</span>
                    <span className="hud-mono">{fdtdConfig.offsetYUm.toFixed(2)} µm</span>
                    <input
                      type="range"
                      min={-1.8}
                      max={1.8}
                      step={0.1}
                      value={fdtdConfig.offsetYUm}
                      onChange={(e) =>
                        setFdtdConfig((c) => ({ ...c, offsetYUm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                </>
              )}
            </div>

            <button
              type="button"
              className="plab-btn-primary"
              onClick={handlePushFdtdToFarField}
              disabled={!fdtdNtff}
            >
              <Radio size={13} />
              <span>Push FDTD Pattern to All Far-Field Monitors</span>
            </button>
            {params.tflnConfig.fdtdElementLabel && (
              <button type="button" className="plab-btn-ghost" onClick={handleClearFdtdPattern}>
                <RotateCcw size={12} />
                <span>Active: {params.tflnConfig.fdtdElementLabel} (Revert)</span>
              </button>
            )}
          </aside>

          <section className="plab-main">
            <div className="plab-kpi-grid">
              <div className="plab-kpi is-highlight">
                <span className="plab-kpi-label">NTFF 3-dB Acceptance</span>
                <span className="plab-kpi-val hud-mono">
                  {fdtdNtff ? `${fdtdNtff.beamwidth3dBDeg.toFixed(0)}°` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  Peak emission: {fdtdNtff ? `${fdtdNtff.peakAngleDeg >= 0 ? '+' : ''}${fdtdNtff.peakAngleDeg}°` : '—'}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Forward / Radiated T</span>
                <span className="plab-kpi-val hud-mono">
                  {fdtdNtff ? `${(fdtdNtff.transmissionFrac * 100).toFixed(1)}%` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  Loss:{' '}
                  {fdtdNtff
                    ? `${(-10 * Math.log10(Math.max(1e-3, fdtdNtff.transmissionFrac))).toFixed(2)} dB`
                    : '—'}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Facet Return Loss |S₁₁|</span>
                <span className="plab-kpi-val hud-mono">
                  {fdtdNtff ? `${fdtdNtff.returnLossDb.toFixed(1)} dB` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  R = {fdtdNtff ? `${(fdtdNtff.reflectionFrac * 100).toFixed(2)}%` : '—'}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Far-Field Envelope Source</span>
                <span className="plab-kpi-val hud-mono" style={{ fontSize: 12 }}>
                  {params.tflnConfig.fdtdElementLabel ? 'FDTD NTFF' : 'Analytic sinc'}
                </span>
                <span className="plab-kpi-sub">
                  {params.tflnConfig.fdtdElementLabel ?? 'Click Push to couple into 4×4 OPA'}
                </span>
              </div>
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  2D Yee-Grid Maxwell FDTD Wavefield (Cubic Graded PML + Complex DFT Monitors)
                </div>
              </div>
              <canvas
                ref={fdtdCanvasRef}
                width={680}
                height={275}
                className="plab-canvas"
              />
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  Extracted Near-to-Far-Field (NTFF) Element Radiation Pattern E_elem(θ)
                </div>
              </div>
              <canvas
                ref={ntffCanvasRef}
                width={680}
                height={155}
                className="plab-canvas"
              />
            </div>
          </section>
        </div>
      )}

      {/* ═══════════════════ TAB 4: CATALOG CIRCUIT S-MATRIX ═══════════════════ */}
      {activeTab === 'circuit' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            <div className="plab-card">
              <div className="plab-card-label">Connectable PIC Circuit Presets</div>
              <div className="plab-preset-stack">
                {(
                  [
                    ['pic-microstructure-mzi', 'Modular PIC: MMI → TFLN EO + Buried WG → MMI'],
                    ['tfln-4x4-bench', 'Fiber → TFLN 4×4 OPA → Free-Space'],
                    ['pic-opa-bench', 'PIC-OPA Optical Phased Array'],
                    ['photodetector-bench', 'Waveguide → Tabletop Photodetector'],
                    ['mzi-interferometer', 'Free-Space Coherent MZI'],
                  ] as Array<[string, string]>
                ).map(([pid, lbl]) => (
                  <button
                    key={pid}
                    type="button"
                    className={`plab-chip-btn${activeCircuit.id === pid ? ' is-active' : ''}`}
                    style={{ textAlign: 'left', justifyContent: 'space-between' }}
                    onClick={() => {
                      onLoadPreset(pid);
                      flashNotice(`Loaded circuit preset: ${lbl}`);
                    }}
                  >
                    <span>{lbl}</span>
                    <ArrowRight size={12} />
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-card plab-scroll-card">
              <div className="plab-card-label">
                <Sliders size={11} style={{ marginRight: 5, verticalAlign: -1 }} />
                Live Per-Component Parameters ({activeCircuit.name})
              </div>
              {tunableCircuitNodes.map(({ node, resolved, spec }) => (
                <div key={node.id} className="plab-node-block">
                  <div className="plab-node-head">
                    <span>{node.label ?? node.partNumber}</span>
                    <span className="hud-mono plab-node-pwr">
                      {(solverResult.nodePowerMw[node.id] ?? 0).toFixed(2)} mW
                    </span>
                  </div>
                  {spec.parameters.slice(0, 3).map((p) => {
                    const val =
                      typeof resolved.physics[p.key] === 'number'
                        ? (resolved.physics[p.key] as number)
                        : p.defaultValue;
                    return (
                      <label key={p.key} className="plab-slider-row">
                        <span>{p.label}</span>
                        <span className="hud-mono">
                          {val} {p.unit}
                        </span>
                        <input
                          type="range"
                          min={p.min}
                          max={p.max}
                          step={p.step}
                          value={Math.min(p.max, Math.max(p.min, val))}
                          onChange={(e) => {
                            const num = parseFloat(e.target.value);
                            if (Number.isFinite(num)) {
                              onUpdateCircuitNode(node.id, {
                                params: { ...(node.params ?? {}), [p.key]: num },
                                physics: { ...(node.physics ?? {}), [p.key]: num },
                              });
                            }
                          }}
                        />
                      </label>
                    );
                  })}
                </div>
              ))}
            </div>

            <button type="button" className="plab-btn-primary" onClick={onOpenDesigner}>
              <PenTool size={13} />
              <span>Drag & Wire More Components in 2D Catalog Designer</span>
            </button>
          </aside>

          <section className="plab-main">
            <div className="plab-kpi-grid">
              <div className="plab-kpi is-highlight">
                <span className="plab-kpi-label">Primary Output Power</span>
                <span className="plab-kpi-val hud-mono">
                  {solverResult.primaryDetectorPowerDbm.toFixed(2)} dBm
                </span>
                <span className="plab-kpi-sub">
                  {solverResult.primaryDetectorPowerMw.toFixed(3)} mW at {params.wavelengthNm.toFixed(1)} nm
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">C-Band Extinction</span>
                <span className="plab-kpi-val hud-mono">
                  {circuitSweep ? `${circuitSweep.extinctionDb.toFixed(1)} dB` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  Peak {circuitSweep?.peakDbm.toFixed(1)} / Min {circuitSweep?.minDbm.toFixed(1)} dBm
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Estimated FSR</span>
                <span className="plab-kpi-val hud-mono">
                  {circuitSweep?.estimatedFsrNm ? `${circuitSweep.estimatedFsrNm.toFixed(2)} nm` : 'Broadband'}
                </span>
                <span className="plab-kpi-sub">
                  {activeCircuit.nodes.length} nodes · {activeCircuit.connections.length} links
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">OPA Far-Field Directivity</span>
                <span className="plab-kpi-val hud-mono">
                  {telemetry.opa.directivityDbi.toFixed(1)} dBi
                </span>
                <span className="plab-kpi-sub">
                  FWHM {telemetry.opa.fwhmAzimuthDeg.toFixed(1)}°
                </span>
              </div>
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  Full Multi-Port Complex S-Matrix C-Band Transfer Spectrum (1520 – 1580 nm)
                </div>
              </div>
              <canvas
                ref={circuitSweepCanvasRef}
                width={680}
                height={200}
                className="plab-canvas"
              />
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">Node-by-Node Optical Budget & S-Matrix Summary</div>
              </div>
              <div className="plab-table-wrap">
                <table className="plab-table">
                  <thead>
                    <tr>
                      <th>Component</th>
                      <th>Part</th>
                      <th>Power (mW)</th>
                      <th>Level (dBm)</th>
                      <th>Key Physics Characteristics</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeCircuit.nodes.map((n) => {
                      const pMw = solverResult.nodePowerMw[n.id] ?? 0;
                      const pDbm = 10 * Math.log10(Math.max(1e-9, pMw));
                      const snap = solverResult.nodeSnapshots[n.id];
                      const summary = snap
                        ? Object.entries(snap.summaryValues)
                            .map(([k, v]) => `${k}: ${v}`)
                            .join(' · ')
                        : '—';
                      return (
                        <tr key={n.id}>
                          <td>{n.label ?? n.id}</td>
                          <td className="hud-mono">{n.partNumber}</td>
                          <td className="hud-mono">{pMw.toFixed(3)}</td>
                          <td className="hud-mono">{pDbm.toFixed(2)}</td>
                          <td className="plab-td-sub hud-mono">{summary}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

export default PhysicsLabWorkspace;
