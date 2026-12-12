import { useEffect, useMemo, useRef } from 'react';
import { ArrowRight, PenTool, Sliders } from 'lucide-react';
import { getCatalogItem } from '../catalog';
import { resolveNodePhysics } from '../catalog/skinPresets';
import type { CircuitNode, SimuViewCircuit } from '../circuit';
import { PRIMITIVE_SPECS } from '../physics/primitives';
import {
  solveSpectrumSweep,
  type CircuitSolverResult,
} from '../physics/solver/circuitSolver';
import type { OpticalParams, OpticalTelemetry } from '../types/optics';
import { taskManager } from '../utils/taskManager';

export interface CircuitTabPanelProps {
  activeCircuit: SimuViewCircuit;
  params: OpticalParams;
  telemetry: OpticalTelemetry;
  solverResult: CircuitSolverResult;
  onUpdateCircuitNode: (nodeId: string, patch: Partial<CircuitNode>) => void;
  onLoadPreset: (presetId: string) => void;
  onOpenDesigner: () => void;
  flashNotice: (msg: string) => void;
}

export function CircuitTabPanel({
  activeCircuit,
  params,
  telemetry,
  solverResult,
  onUpdateCircuitNode,
  onLoadPreset,
  onOpenDesigner,
  flashNotice,
}: CircuitTabPanelProps) {
  const circuitSweepCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const circuitSweep = useMemo(() => {
    const t0 = performance.now();
    const res = solveSpectrumSweep(activeCircuit, params, 1520, 1580, 73);
    const dt = performance.now() - t0;
    taskManager.recordCompletedBurst({
      id: 'solver-circuit-sweep',
      name: 'Circuit S-Matrix C-Band Sweep',
      detail: `${activeCircuit.nodes.length} nodes · 73 λ bins (1520–1580 nm)`,
      engine: 'Transfer Matrix',
      elapsedMs: Math.max(1, dt),
    });
    return res;
  }, [activeCircuit, params]);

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

  useEffect(() => {
    if (!circuitSweep) return;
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
  }, [circuitSweep, params.wavelengthNm]);

  return (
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
          <span>Drag &amp; Wire More Components in 2D Catalog Designer</span>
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
            <div className="plab-card-label">Node-by-Node Optical Budget &amp; S-Matrix Summary</div>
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
  );
}

export default CircuitTabPanel;
