import type React from 'react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Crop, Link2, Sparkles } from 'lucide-react';
import type { ChipMaterialStack } from '../physics/materials/materialLibrary';
import {
  createDefaultFdeConfig,
  type CrossSectionKind,
  type CrossSectionRoiUm,
  type FdeCrossSectionConfig,
  type FdeSolution,
  type FiberCouplingPreset,
} from '../physics/solvers/fdeModeSolver';
import { sampleColormapRgb } from '../utils/farFieldRenderer';

export interface RoiDraftNorm {
  cx: number;
  cy: number;
  w: number;
  h: number;
}

export function applyRoiPointerMove(
  e: React.PointerEvent<HTMLDivElement>,
  wrapEl: HTMLDivElement | null,
  dragState: { mode: 'move' | 'resize'; startX: number; startY: number; orig: RoiDraftNorm } | null,
  setter: React.Dispatch<React.SetStateAction<RoiDraftNorm>>,
) {
  if (!dragState || !wrapEl) return;
  const rect = wrapEl.getBoundingClientRect();
  if (rect.width <= 1 || rect.height <= 1) return;
  const dx = (e.clientX - dragState.startX) / rect.width;
  const dy = (e.clientY - dragState.startY) / rect.height;

  if (dragState.mode === 'move') {
    const hw = dragState.orig.w * 0.5;
    const hh = dragState.orig.h * 0.5;
    setter({
      ...dragState.orig,
      cx: Math.max(hw, Math.min(1 - hw, dragState.orig.cx + dx)),
      cy: Math.max(hh, Math.min(1 - hh, dragState.orig.cy + dy)),
    });
  } else {
    const left = dragState.orig.cx - dragState.orig.w * 0.5;
    const top = dragState.orig.cy - dragState.orig.h * 0.5;
    const nextW = Math.max(0.12, Math.min(1 - left, dragState.orig.w + dx));
    const nextH = Math.max(0.12, Math.min(1 - top, dragState.orig.h + dy));
    setter({
      cx: left + nextW * 0.5,
      cy: top + nextH * 0.5,
      w: nextW,
      h: nextH,
    });
  }
}

function bipolarColor(v: number): [number, number, number] {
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

type FdeViewMode = 'te0' | 'te1' | 'rf-ex' | 'fiber' | 'index';

export interface FdeTabPanelProps {
  fdeConfig: FdeCrossSectionConfig;
  setFdeConfig: React.Dispatch<React.SetStateAction<FdeCrossSectionConfig>>;
  fdeSolution: FdeSolution;
  activeMaterialStack: ChipMaterialStack;
  fdeRoiEnabled: boolean;
  setFdeRoiEnabled: React.Dispatch<React.SetStateAction<boolean>>;
  selectedTargetKind: 'node' | 'conn' | 'tfln-global';
  targetShortLabel: string;
  onLinkFdeToTarget: () => void;
  flashNotice: (msg: string) => void;
}

export function FdeTabPanel({
  fdeConfig,
  setFdeConfig,
  fdeSolution,
  activeMaterialStack,
  fdeRoiEnabled,
  setFdeRoiEnabled,
  selectedTargetKind,
  targetShortLabel,
  onLinkFdeToTarget,
  flashNotice,
}: FdeTabPanelProps) {
  const [fdeView, setFdeView] = useState<FdeViewMode>('te0');
  const [fdeFitPreset, setFdeFitPreset] = useState<string>('whole');
  const [fdeRoiDraft, setFdeRoiDraft] = useState<RoiDraftNorm>({
    cx: 0.5,
    cy: 0.5,
    w: 0.48,
    h: 0.48,
  });
  const fdeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fdeRoiWrapRef = useRef<HTMLDivElement | null>(null);
  const fdeRoiDragRef = useRef<{
    mode: 'move' | 'resize';
    startX: number;
    startY: number;
    orig: RoiDraftNorm;
  } | null>(null);

  const fdeRoiPhysical = useMemo<CrossSectionRoiUm>(() => {
    const b = fdeSolution.domainBoundsUm;
    const spanX = Math.max(0.6, b.xMaxUm - b.xMinUm);
    const spanY = Math.max(0.6, b.yMaxUm - b.yMinUm);
    return {
      centerXUm: b.xMinUm + fdeRoiDraft.cx * spanX,
      centerYUm: b.yMaxUm - fdeRoiDraft.cy * spanY,
      widthUm: Math.max(0.6, fdeRoiDraft.w * spanX),
      heightUm: Math.max(0.6, fdeRoiDraft.h * spanY),
    };
  }, [fdeSolution.domainBoundsUm, fdeRoiDraft]);

  useEffect(() => {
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
          data[p] = Math.min(255, Math.round(10 + 240 * mVal + 30 * fVal));
          data[p + 1] = Math.min(255, Math.round(14 + 90 * mVal + 195 * fVal));
          data[p + 2] = Math.min(255, Math.round(24 + 130 * mVal + 230 * fVal));
          data[p + 3] = 255;
        } else {
          const srcMode = fdeView === 'te1' && mode1 ? mode1 : mode0;
          const val = srcMode ? Math.pow(Math.max(0, srcMode.intensity[idx]), 0.5) : 0;
          sampleColormapRgb(val, 'ir-phosphor', 0, rgb);
          const nHere = nMap[idx];
          let bgR = 7;
          let bgG = 11;
          let bgB = 20;
          if (nHere > 3.0) {
            bgR = 96;
            bgG = 52;
            bgB = 38;
          } else if (nHere > 2.08) {
            bgR = 118;
            bgG = 98;
            bgB = 56;
          } else if (nHere > 1.72) {
            bgR = 82;
            bgG = 72;
            bgB = 132;
          } else if (nHere > 1.25) {
            bgR = 28;
            bgG = 38;
            bgB = 56;
          }
          const mix = Math.min(1, val * 1.15);
          data[p] = Math.round(bgR * (1 - mix) + rgb[0] * 255 * mix);
          data[p + 1] = Math.round(bgG * (1 - mix) + rgb[1] * 255 * mix);
          data[p + 2] = Math.round(bgB * (1 - mix) + rgb[2] * 255 * mix);
          data[p + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, padL, padT);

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
      const isMetal = /au|tin|gsg|electrode|metal/i.test(reg.label);
      ctx.save();
      ctx.globalAlpha = isMetal ? 0.32 : 0.12;
      ctx.fillStyle = reg.color;
      ctx.fillRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
      ctx.restore();

      ctx.strokeStyle = reg.color;
      ctx.lineWidth = isMetal ? 1.8 : 1.4;
      ctx.strokeRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
      ctx.fillStyle = reg.color;
      ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText(reg.label, Math.max(padL + 4, rx0 + 4), Math.max(padT + 12, ry0 + 12));
    }
    ctx.restore();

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
  }, [fdeSolution, fdeView]);

  const mode0 = fdeSolution.modes[0];

  return (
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
                ['custom-fiber', 'Custom Fiber'],
                ['custom-waveguide', 'Custom Waveguide'],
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
          <div className="plab-card-label">Waveguide &amp; Electrode Geometry</div>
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

          {fdeConfig.kind === 'custom-fiber' && (
            <>
              <label className="plab-slider-row">
                <span>Fiber Core Diameter</span>
                <span className="hud-mono">
                  {(fdeConfig.customFiber?.coreDiameterUm ?? 8.2).toFixed(1)} µm
                </span>
                <input
                  type="range"
                  min={2.0}
                  max={62.5}
                  step={0.2}
                  value={fdeConfig.customFiber?.coreDiameterUm ?? 8.2}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setFdeConfig((c) => ({
                      ...c,
                      customFiber: {
                        coreDiameterUm: v,
                        claddingDiameterUm: c.customFiber?.claddingDiameterUm ?? 125,
                        nCore: c.customFiber?.nCore ?? 1.45,
                        nClad: c.customFiber?.nClad ?? 1.444,
                      },
                    }));
                  }}
                />
              </label>
              <label className="plab-slider-row">
                <span>Fiber Cladding Diameter</span>
                <span className="hud-mono">
                  {(fdeConfig.customFiber?.claddingDiameterUm ?? 125).toFixed(0)} µm
                </span>
                <input
                  type="range"
                  min={40}
                  max={250}
                  step={5}
                  value={fdeConfig.customFiber?.claddingDiameterUm ?? 125}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setFdeConfig((c) => ({
                      ...c,
                      customFiber: {
                        coreDiameterUm: c.customFiber?.coreDiameterUm ?? 8.2,
                        claddingDiameterUm: v,
                        nCore: c.customFiber?.nCore ?? 1.45,
                        nClad: c.customFiber?.nClad ?? 1.444,
                      },
                    }));
                  }}
                />
              </label>
              <label className="plab-slider-row">
                <span>Core Index n_core</span>
                <span className="hud-mono">
                  {(fdeConfig.customFiber?.nCore ?? 1.45).toFixed(4)}
                </span>
                <input
                  type="range"
                  min={1.4}
                  max={2.2}
                  step={0.002}
                  value={fdeConfig.customFiber?.nCore ?? 1.45}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setFdeConfig((c) => ({
                      ...c,
                      customFiber: {
                        coreDiameterUm: c.customFiber?.coreDiameterUm ?? 8.2,
                        claddingDiameterUm: c.customFiber?.claddingDiameterUm ?? 125,
                        nCore: v,
                        nClad: c.customFiber?.nClad ?? 1.444,
                      },
                    }));
                  }}
                />
              </label>
              <label className="plab-slider-row">
                <span>Cladding Index n_clad</span>
                <span className="hud-mono">
                  {(fdeConfig.customFiber?.nClad ?? 1.444).toFixed(4)}
                </span>
                <input
                  type="range"
                  min={1.35}
                  max={2.1}
                  step={0.002}
                  value={fdeConfig.customFiber?.nClad ?? 1.444}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setFdeConfig((c) => ({
                      ...c,
                      customFiber: {
                        coreDiameterUm: c.customFiber?.coreDiameterUm ?? 8.2,
                        claddingDiameterUm: c.customFiber?.claddingDiameterUm ?? 125,
                        nCore: c.customFiber?.nCore ?? 1.45,
                        nClad: v,
                      },
                    }));
                  }}
                />
              </label>
            </>
          )}

          {fdeConfig.kind === 'custom-waveguide' && (
            <>
              <label className="plab-slider-row">
                <span>Cladding Thickness</span>
                <span className="hud-mono">
                  {(fdeConfig.customWaveguide?.claddingThicknessUm ?? 2.0).toFixed(2)} µm
                </span>
                <input
                  type="range"
                  min={0.5}
                  max={6.0}
                  step={0.1}
                  value={fdeConfig.customWaveguide?.claddingThicknessUm ?? 2.0}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setFdeConfig((c) => ({
                      ...c,
                      customWaveguide: {
                        coreWidthUm: c.customWaveguide?.coreWidthUm ?? c.coreWidthUm,
                        coreThicknessUm: c.customWaveguide?.coreThicknessUm ?? c.coreHeightUm,
                        claddingThicknessUm: v,
                        nCore: c.customWaveguide?.nCore ?? 1.996,
                        nClad: c.customWaveguide?.nClad ?? 1.444,
                        birefringenceDeltaN: c.customWaveguide?.birefringenceDeltaN ?? 0,
                      },
                    }));
                  }}
                />
              </label>
              <label className="plab-slider-row">
                <span>Core Index n_core</span>
                <span className="hud-mono">
                  {(fdeConfig.customWaveguide?.nCore ?? 1.996).toFixed(3)}
                </span>
                <input
                  type="range"
                  min={1.5}
                  max={3.6}
                  step={0.01}
                  value={fdeConfig.customWaveguide?.nCore ?? 1.996}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setFdeConfig((c) => ({
                      ...c,
                      customWaveguide: {
                        coreWidthUm: c.customWaveguide?.coreWidthUm ?? c.coreWidthUm,
                        coreThicknessUm: c.customWaveguide?.coreThicknessUm ?? c.coreHeightUm,
                        claddingThicknessUm: c.customWaveguide?.claddingThicknessUm ?? 2.0,
                        nCore: v,
                        nClad: c.customWaveguide?.nClad ?? 1.444,
                        birefringenceDeltaN: c.customWaveguide?.birefringenceDeltaN ?? 0,
                      },
                    }));
                  }}
                />
              </label>
              <label className="plab-slider-row">
                <span>Cladding Index n_clad</span>
                <span className="hud-mono">
                  {(fdeConfig.customWaveguide?.nClad ?? 1.444).toFixed(3)}
                </span>
                <input
                  type="range"
                  min={1.0}
                  max={2.2}
                  step={0.01}
                  value={fdeConfig.customWaveguide?.nClad ?? 1.444}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setFdeConfig((c) => ({
                      ...c,
                      customWaveguide: {
                        coreWidthUm: c.customWaveguide?.coreWidthUm ?? c.coreWidthUm,
                        coreThicknessUm: c.customWaveguide?.coreThicknessUm ?? c.coreHeightUm,
                        claddingThicknessUm: c.customWaveguide?.claddingThicknessUm ?? 2.0,
                        nCore: c.customWaveguide?.nCore ?? 1.996,
                        nClad: v,
                        birefringenceDeltaN: c.customWaveguide?.birefringenceDeltaN ?? 0,
                      },
                    }));
                  }}
                />
              </label>
            </>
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

        {mode0 && (
          <div className="plab-target-diff hud-mono" data-testid="fde-target-diff">
            {selectedTargetKind === 'conn'
              ? `Will link IL: ${fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB (η ${(fdeSolution.fiberOverlap.overlapEfficiency * 100).toFixed(1)}%) → ${targetShortLabel}`
              : `Will link n_eff=${mode0.nEff.toFixed(4)}${fdeSolution.electrostatic ? `, V_π=${fdeSolution.electrostatic.vPiVolts.toFixed(2)} V` : ''}, IL=${fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB → ${targetShortLabel}`}
          </div>
        )}

        <button
          type="button"
          className="plab-btn-primary"
          onClick={onLinkFdeToTarget}
          disabled={!mode0}
          data-testid="fde-link-target-btn"
        >
          {selectedTargetKind === 'tfln-global' ? <Sparkles size={13} /> : <Link2 size={13} />}
          <span>
            {selectedTargetKind === 'tfln-global'
              ? 'Push FDE & V_π Calibration to TFLN 4×4 Chip'
              : `Link FDE Result to ${targetShortLabel}`}
          </span>
        </button>
      </aside>

      <section className="plab-main">
        <div className="plab-kpi-grid">
          <div className="plab-kpi">
            <span className="plab-kpi-label">
              Fundamental n_eff ({activeMaterialStack.polarization === 'TM' ? 'TM' : 'TE'})
            </span>
            <span className="plab-kpi-val hud-mono">{mode0 ? mode0.nEff.toFixed(4) : '—'}</span>
            <span className="plab-kpi-sub">
              n_g = {fdeSolution.nGroup.toFixed(3)} · D = {fdeSolution.dispersionPsNmKm.toFixed(0)} ps/nm·km
              {fdeSolution.birefringenceDeltaNEff !== undefined &&
                Math.abs(fdeSolution.birefringenceDeltaNEff) > 1e-5 && (
                  <>
                    {' · '}
                    <strong>
                      Δn_eff (TE−TM) = {fdeSolution.birefringenceDeltaNEff >= 0 ? '+' : ''}
                      {fdeSolution.birefringenceDeltaNEff.toFixed(4)}
                    </strong>
                  </>
                )}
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
          <div className="plab-roi-toolbar">
            <button
              type="button"
              className={`plab-mini-btn${fdeRoiEnabled ? ' is-active' : ''}`}
              onClick={() => setFdeRoiEnabled((v) => !v)}
              data-testid="fde-roi-toggle-btn"
            >
              <Crop size={11} />
              <span>{fdeRoiEnabled ? 'Hide ROI Square' : 'Select ROI Square'}</span>
            </button>
            <select
              className="plab-fit-select"
              aria-label="Fit FDE ROI to chip geometry"
              data-testid="fde-fit-geometry-select"
              value={fdeFitPreset}
              onChange={(e) => {
                const val = e.target.value;
                setFdeFitPreset(val);
                if (val === 'whole') {
                  setFdeConfig((c) => ({ ...c, roi: undefined }));
                  setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.48, h: 0.48 });
                  flashNotice('Fit FDE to Whole Cross-Section');
                  return;
                }
                const roiMap: Record<string, CrossSectionRoiUm> = {
                  core: { centerXUm: 0, centerYUm: 0.15, widthUm: 1.8, heightUm: 1.4 },
                  'core-cladding': { centerXUm: 0, centerYUm: 0.15, widthUm: 3.4, heightUm: 2.8 },
                  'eo-electrodes': { centerXUm: 0, centerYUm: 0.1, widthUm: 6.0, heightUm: 3.2 },
                };
                const nextRoi = roiMap[val] ?? roiMap.core;
                setFdeRoiEnabled(true);
                setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.62, h: 0.62 });
                setFdeConfig((c) => ({ ...c, roi: nextRoi }));
                flashNotice(
                  `Fit FDE ROI to ${val} (${nextRoi.widthUm.toFixed(1)} × ${nextRoi.heightUm.toFixed(1)} µm)`,
                );
              }}
            >
              <option value="whole">Fit: Whole Cross-Section</option>
              <option value="core">Fit: Auto-Fit to Core</option>
              <option value="core-cladding">Fit: Core + Cladding</option>
              <option value="eo-electrodes">Fit: EO Electrodes &amp; Core</option>
            </select>
            {fdeRoiEnabled && (
              <>
                <span className="plab-roi-readout hud-mono" data-testid="fde-roi-readout">
                  ROI: ({fdeRoiPhysical.centerXUm.toFixed(2)}, {fdeRoiPhysical.centerYUm.toFixed(2)}) µm ·{' '}
                  {fdeRoiPhysical.widthUm.toFixed(2)} × {fdeRoiPhysical.heightUm.toFixed(2)} µm
                </span>
                <button
                  type="button"
                  className="plab-mini-btn is-active"
                  onClick={() => {
                    setFdeConfig((c) => ({ ...c, roi: fdeRoiPhysical }));
                    setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.6, h: 0.6 });
                    flashNotice(
                      `Solved 2D FDE inside ROI (${fdeRoiPhysical.widthUm.toFixed(2)} × ${fdeRoiPhysical.heightUm.toFixed(2)} µm)`,
                    );
                  }}
                  data-testid="fde-roi-apply-btn"
                >
                  Simulate Selected Square
                </button>
              </>
            )}
            {(fdeConfig.roi || fdeRoiEnabled) && (
              <button
                type="button"
                className="plab-mini-btn"
                onClick={() => {
                  setFdeFitPreset('whole');
                  setFdeConfig((c) => ({ ...c, roi: undefined }));
                  setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.48, h: 0.48 });
                  flashNotice('Reset 2D FDE to full cross-section domain');
                }}
                data-testid="fde-roi-reset-btn"
              >
                Reset Full Cross-Section
              </button>
            )}
          </div>
          <div
            ref={fdeRoiWrapRef}
            className="plab-canvas-roi-wrap"
            onPointerMove={(e) =>
              applyRoiPointerMove(e, fdeRoiWrapRef.current, fdeRoiDragRef.current, setFdeRoiDraft)
            }
            onPointerUp={() => {
              fdeRoiDragRef.current = null;
            }}
            onPointerCancel={() => {
              fdeRoiDragRef.current = null;
            }}
          >
            <canvas
              ref={fdeCanvasRef}
              width={680}
              height={430}
              className="plab-canvas"
            />
            {fdeRoiEnabled && (
              <div
                className="plab-roi-box"
                data-testid="fde-roi-box"
                style={{
                  left: `${(fdeRoiDraft.cx - fdeRoiDraft.w * 0.5) * 100}%`,
                  top: `${(fdeRoiDraft.cy - fdeRoiDraft.h * 0.5) * 100}%`,
                  width: `${fdeRoiDraft.w * 100}%`,
                  height: `${fdeRoiDraft.h * 100}%`,
                }}
                onPointerDown={(e) => {
                  e.preventDefault();
                  fdeRoiWrapRef.current?.setPointerCapture(e.pointerId);
                  fdeRoiDragRef.current = {
                    mode: 'move',
                    startX: e.clientX,
                    startY: e.clientY,
                    orig: { ...fdeRoiDraft },
                  };
                }}
              >
                <span className="plab-roi-tag hud-mono">
                  {fdeRoiPhysical.widthUm.toFixed(1)}×{fdeRoiPhysical.heightUm.toFixed(1)} µm
                </span>
                <div
                  className="plab-roi-handle"
                  data-testid="fde-roi-handle"
                  title="Drag to resize ROI square"
                  onPointerDown={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    fdeRoiWrapRef.current?.setPointerCapture(e.pointerId);
                    fdeRoiDragRef.current = {
                      mode: 'resize',
                      startX: e.clientX,
                      startY: e.clientY,
                      orig: { ...fdeRoiDraft },
                    };
                  }}
                />
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}

export default FdeTabPanel;
