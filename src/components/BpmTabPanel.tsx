import type React from 'react';
import { useEffect, useRef } from 'react';
import { Layers, Link2, Sparkles } from 'lucide-react';
import {
  evaluateLayerScalarForPolarization,
  type ChipMaterialStack,
} from '../physics/materials/materialLibrary';
import {
  createDefaultBpmConfig,
  type BpmConfig,
  type BpmDeviceKind,
  type BpmSolution,
} from '../physics/solvers/bpmMmiSolver';
import { sampleColormapRgb } from '../utils/farFieldRenderer';

export interface BpmTabPanelProps {
  bpmConfig: BpmConfig;
  setBpmConfig: React.Dispatch<React.SetStateAction<BpmConfig>>;
  bpmSolution: BpmSolution;
  activeMaterialStack: ChipMaterialStack;
  isGlobalTflnTarget: boolean;
  targetShortLabel: string;
  onLinkBpmToTarget: () => void;
  flashNotice: (msg: string) => void;
}

export function BpmTabPanel({
  bpmConfig,
  setBpmConfig,
  bpmSolution,
  activeMaterialStack,
  isGlobalTflnTarget,
  targetShortLabel,
  onLinkBpmToTarget,
  flashNotice,
}: BpmTabPanelProps) {
  const bpmFieldCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bpmSweepCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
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
          const ix = Math.max(0, Math.min(nx - 1, Math.round((1 - (py + 0.5) / plotH) * (nx - 1))));
          for (let px = 0; px < plotW; px += 1) {
            const iz = Math.max(0, Math.min(nz - 1, Math.round(((px + 0.5) / plotW) * (nz - 1))));
            const idx = iz * nx + ix;
            const rawI = Math.max(0, intensityMap[idx]);
            const val = Math.min(1, Math.pow(rawI, 0.45));
            sampleColormapRgb(val, 'ir-phosphor', 0, rgb);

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

        ctx.fillStyle = '#94a3b8';
        ctx.textAlign = 'center';
        ctx.fillText('1520 nm', padL + 16, H - 8);
        ctx.fillText('1550 nm', padL + pW / 2, H - 8);
        ctx.fillText('1580 nm', padL + pW - 18, H - 8);

        ctx.textAlign = 'left';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText('— Excess Loss (dB)', padL + 6, padT - 5);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('-- Imbalance (dB)', padL + 130, padT - 5);
      }
    }
  }, [bpmSolution]);

  return (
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
              min={1.4}
              max={3.6}
              step={0.005}
              value={bpmConfig.nCore}
              onChange={(e) =>
                setBpmConfig((c) => ({ ...c, nCore: parseFloat(e.target.value) }))
              }
            />
          </label>
          <button
            type="button"
            className="plab-btn-ghost"
            style={{ width: '100%' }}
            onClick={() => {
              const nCoreStack = evaluateLayerScalarForPolarization(
                activeMaterialStack.core,
                bpmConfig.wavelengthNm,
                activeMaterialStack.polarization,
              );
              const nCladStack = evaluateLayerScalarForPolarization(
                activeMaterialStack.box,
                bpmConfig.wavelengthNm,
                activeMaterialStack.polarization,
              );
              setBpmConfig((c) => ({
                ...c,
                nCore: Number(Math.min(3.6, Math.max(1.4, nCoreStack)).toFixed(3)),
                nClad: Number(Math.min(2.2, Math.max(1.0, nCladStack)).toFixed(3)),
              }));
              flashNotice(
                `Synced BPM indices from 3D Chip Stack (n_core=${nCoreStack.toFixed(3)}, n_clad=${nCladStack.toFixed(3)})`,
              );
            }}
            data-testid="bpm-sync-stack-btn"
          >
            <Layers size={12} />
            <span>Sync n_r / n_clad from 3D Chip Stack</span>
          </button>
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

        <div className="plab-target-diff hud-mono" data-testid="bpm-target-diff">
          Will link IL: {bpmSolution.excessLossDb.toFixed(2)} dB (imb{' '}
          {bpmSolution.imbalanceDb.toFixed(2)} dB) → {targetShortLabel}
        </div>

        <button
          type="button"
          className="plab-btn-primary"
          onClick={onLinkBpmToTarget}
          data-testid="bpm-link-target-btn"
        >
          {isGlobalTflnTarget ? <Sparkles size={13} /> : <Link2 size={13} />}
          <span>
            {isGlobalTflnTarget
              ? 'Push 1×2 Loss & Imbalance to 1×16 TFLN Tree'
              : `Link BPM Result to ${targetShortLabel}`}
          </span>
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
  );
}

export default BpmTabPanel;
