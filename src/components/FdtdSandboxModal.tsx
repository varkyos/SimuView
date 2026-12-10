import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw, Waves, X } from 'lucide-react';
import {
  FDTD_NX,
  FDTD_NY,
  Fdtd2DEngine,
  type FdtdFluxMetrics,
  type FdtdStructureKind,
} from '../physics/fdtd/fdtdEngine';

export interface FdtdSandboxModalProps {
  isOpen: boolean;
  initialStructure?: FdtdStructureKind;
  wavelengthNm: number;
  onClose: () => void;
}

export const FdtdSandboxModal: React.FC<FdtdSandboxModalProps> = ({
  isOpen,
  initialStructure = 'edge-coupler',
  wavelengthNm: initialWl = 1550,
  onClose,
}) => {
  const [structure, setStructure] = useState<FdtdStructureKind>(initialStructure);
  const [viewMode, setViewMode] = useState<'field' | 'intensity'>('field');
  const [wavelengthNm, setWavelengthNm] = useState(
    Number.isFinite(initialWl) ? initialWl : 1550
  );
  const [gapZUm, setGapZUm] = useState(2.0);
  const [dxUm, setDxUm] = useState(0);
  const [phaseStepRad, setPhaseStepRad] = useState(0.4);
  const [playing, setPlaying] = useState(true);
  const [metrics, setMetrics] = useState<FdtdFluxMetrics>({
    step: 0,
    fluxIn: 0,
    fluxOut: 0,
    transmissionPct: 0,
    maxAbsEz: 0,
  });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<Fdtd2DEngine | null>(null);

  useEffect(() => {
    setStructure(initialStructure);
  }, [initialStructure]);

  useEffect(() => {
    if (!isOpen) {
      engineRef.current = null;
      return;
    }
    const engine = new Fdtd2DEngine({
      structure,
      wavelengthNm,
      coreWidthUm: 3.5,
      gapZUm,
      dxUm,
      phaseStepRad,
    });
    engineRef.current = engine;
  }, [isOpen, structure, wavelengthNm, gapZUm, dxUm, phaseStepRad]);

  useEffect(() => {
    if (!isOpen) return;
    let rafId = 0;

    const renderFrame = () => {
      const engine = engineRef.current;
      const canvas = canvasRef.current;
      if (engine && canvas) {
        if (playing) {
          const m = engine.step(6);
          setMetrics(m);
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const img = ctx.createImageData(FDTD_NX, FDTD_NY);
          const ez = engine.ez;
          const eps = engine.eps;
          for (let i = 0; i < ez.length; i += 1) {
            const val = ez[i];
            const isCore = eps[i] > 2.5;
            const idx = i * 4;
            if (viewMode === 'intensity') {
              const inten = Math.min(1, val * val * 2.2);
              img.data[idx] = Math.min(255, Math.round(inten * 255 + (isCore ? 28 : 0)));
              img.data[idx + 1] = Math.min(255, Math.round(inten * 140 + (isCore ? 34 : 0)));
              img.data[idx + 2] = Math.min(255, Math.round(inten * 220 + (isCore ? 48 : 0)));
            } else {
              const pos = Math.max(0, Math.min(1, val * 1.4));
              const neg = Math.max(0, Math.min(1, -val * 1.4));
              img.data[idx] = Math.min(255, Math.round(pos * 255 + (isCore ? 24 : 0)));
              img.data[idx + 1] = Math.min(255, Math.round((pos + neg) * 60 + (isCore ? 32 : 0)));
              img.data[idx + 2] = Math.min(255, Math.round(neg * 255 + (isCore ? 46 : 0)));
            }
            img.data[idx + 3] = 255;
          }
          ctx.putImageData(img, 0, 0);
        }
      }
      rafId = requestAnimationFrame(renderFrame);
    };

    rafId = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(rafId);
  }, [isOpen, playing, viewMode]);

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-label="In-Browser 2D FDTD Maxwell Sandbox"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 120,
        background: 'rgba(4, 8, 16, 0.78)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div
        className="hud-glass"
        style={{
          width: 'min(760px, 96vw)',
          padding: 16,
          borderRadius: 12,
          color: '#e2e8f0',
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Waves size={16} className="hud-accent-cyan" />
            <strong>2D TM Yee-FDTD Maxwell Sandbox (192 × 128 · PML)</strong>
          </div>
          <button type="button" className="hud-icon-btn" onClick={onClose} aria-label="Close FDTD Sandbox">
            <X size={15} />
          </button>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <select
            className="designer-select"
            style={{ width: 190 }}
            value={structure}
            onChange={(e) => setStructure(e.target.value as FdtdStructureKind)}
          >
            <option value="edge-coupler">UHNA3 → SiN Edge Coupler</option>
            <option value="waveguide">SiN Strip Waveguide</option>
            <option value="mmi-splitter">1×2 MMI Beamsplitter</option>
            <option value="opa-emitters">OPA Phased Array</option>
            <option value="microring">Micro-Ring Resonator</option>
          </select>

          <button
            type="button"
            className={`hud-seg-btn${viewMode === 'field' ? ' is-active' : ''}`}
            onClick={() => setViewMode('field')}
          >
            Re(Ez) Wave
          </button>
          <button
            type="button"
            className={`hud-seg-btn${viewMode === 'intensity' ? ' is-active is-cyan' : ''}`}
            onClick={() => setViewMode('intensity')}
          >
            |Ez|² Intensity
          </button>

          <button
            type="button"
            className="hud-icon-btn"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            <span>{playing ? 'Pause' : 'Run'}</span>
          </button>
          <button
            type="button"
            className="hud-icon-btn"
            onClick={() => engineRef.current?.resetFields()}
          >
            <RotateCcw size={13} />
            <span>Reset</span>
          </button>

          <span className="hud-mono" style={{ marginLeft: 'auto', fontSize: 12, color: '#38bdf8' }}>
            Step {metrics.step} · Flux T: {metrics.transmissionPct.toFixed(1)}%
          </span>
        </div>

        <canvas
          ref={canvasRef}
          width={FDTD_NX}
          height={FDTD_NY}
          style={{
            width: '100%',
            height: 300,
            borderRadius: 8,
            border: '1px solid rgba(148,163,184,0.22)',
            background: '#050811',
            imageRendering: 'pixelated',
          }}
        />

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12, fontSize: 12 }}>
          <label>
            Wavelength: <span className="hud-mono">{wavelengthNm.toFixed(0)} nm</span>
            <input
              type="range"
              min={1520}
              max={1580}
              step={2}
              value={wavelengthNm}
              onChange={(e) => setWavelengthNm(Number(e.target.value))}
              style={{ width: '100%' }}
            />
          </label>
          {structure === 'edge-coupler' ? (
            <>
              <label>
                Gap z: <span className="hud-mono">{gapZUm.toFixed(1)} µm</span>
                <input
                  type="range"
                  min={0}
                  max={10}
                  step={0.5}
                  value={gapZUm}
                  onChange={(e) => setGapZUm(Number(e.target.value))}
                  style={{ width: '100%' }}
                />
              </label>
              <label>
                Offset Δx: <span className="hud-mono">{dxUm.toFixed(1)} µm</span>
                <input
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.1}
                  value={dxUm}
                  onChange={(e) => setDxUm(Number(e.target.value))}
                  style={{ width: '100%' }}
                />
              </label>
            </>
          ) : structure === 'opa-emitters' ? (
            <label>
              Phase Step Δφ: <span className="hud-mono">{phaseStepRad.toFixed(2)} rad</span>
              <input
                type="range"
                min={-1.5}
                max={1.5}
                step={0.05}
                value={phaseStepRad}
                onChange={(e) => setPhaseStepRad(Number(e.target.value))}
                style={{ width: '100%' }}
              />
            </label>
          ) : null}
        </div>
      </div>
    </div>
  );
};
