import { useMemo, useState } from 'react';
import {
  Cpu,
  Layers,
  Power,
  RefreshCw,
  RotateCcw,
  Shuffle,
  SlidersHorizontal,
  X,
  Zap,
} from 'lucide-react';
import { createDefaultTflnOpaConfig, solveTflnOpa4x4 } from '../physics/tflnOpa4x4';
import type {
  EmitterChannelState,
  OpticalParams,
  OpticalTelemetry,
  TflnOpaConfig,
} from '../types/optics';

export interface TflnChipModalProps {
  isOpen: boolean;
  params: OpticalParams;
  telemetry: OpticalTelemetry;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onClose: () => void;
}

const DAC_OPTIONS: { bits: TflnOpaConfig['eoDacBits']; label: string }[] = [
  { bits: 0, label: 'Ideal' },
  { bits: 10, label: '10-bit' },
  { bits: 8, label: '8-bit' },
  { bits: 6, label: '6-bit' },
  { bits: 4, label: '4-bit' },
];

function voltageToColor(v: number, maxV: number, enabled: boolean): string {
  if (!enabled) return '#334155';
  const t = Math.max(0, Math.min(1, v / Math.max(1, maxV)));
  // Smooth scientific gradient: deep cyan (#22d3ee) -> amber (#f59e0b) -> IR crimson (#ff3b7f)
  if (t < 0.5) {
    const u = t * 2;
    const r = Math.round(34 + (245 - 34) * u);
    const g = Math.round(211 + (158 - 211) * u);
    const b = Math.round(238 + (11 - 238) * u);
    return `rgb(${r}, ${g}, ${b})`;
  }
  const u = (t - 0.5) * 2;
  const r = Math.round(245 + (255 - 245) * u);
  const g = Math.round(158 + (59 - 158) * u);
  const b = Math.round(11 + (127 - 11) * u);
  return `rgb(${r}, ${g}, ${b})`;
}

function formatSigned(val: number, decimals: number, suffix = ''): string {
  const sign = val > 0.0005 ? '+' : '';
  return `${sign}${val.toFixed(decimals)}${suffix}`;
}

export function TflnChipModal({
  isOpen,
  params,
  telemetry,
  onUpdateParams,
  onClose,
}: TflnChipModalProps) {
  const [selectedIdx, setSelectedIdx] = useState<number>(5); // Default to an interior buried channel (1,1)

  const cfg = params.tflnConfig ?? createDefaultTflnOpaConfig();
  const isTflnActive = params.opaArchitecture === 'tfln-4x4' && params.outputMode === 'opa';

  // Always compute a live TFLN solution for previewing even if user hasn't switched mode yet
  const solution = useMemo(() => {
    if (telemetry.opa.tfln) return telemetry.opa.tfln;
    const inputMw = Math.max(0.01, telemetry.segmentPowerMw.waveguide || params.laserPowerMw);
    return solveTflnOpa4x4(params, inputMw);
  }, [telemetry, params]);

  if (!isOpen) return null;

  const selectedCh: EmitterChannelState =
    solution.channels[selectedIdx] ?? solution.channels[0];

  const maxDriveV = 2 * cfg.eoVpiVolts;
  const vPiL = (cfg.eoVpiVolts * cfg.eoShifterLengthMm) / 10; // V·cm

  const updateTfln = (patch: Partial<TflnOpaConfig>) => {
    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      opaTopology: '2d',
      emitterCountZ: 4,
      emitterCountY: 4,
      tflnConfig: { ...cfg, ...patch },
    });
  };

  const handleChannelOffset = (idx: number, offsetV: number) => {
    const nextOffsets = cfg.channelVoltageOffsetsV.slice();
    while (nextOffsets.length < 16) nextOffsets.push(0);
    nextOffsets[idx] = offsetV;
    updateTfln({ channelVoltageOffsetsV: nextOffsets });
  };

  const handleToggleChannel = (idx: number) => {
    const nextEnabled = cfg.channelEnabled.slice();
    while (nextEnabled.length < 16) nextEnabled.push(true);
    nextEnabled[idx] = !nextEnabled[idx];
    updateTfln({ channelEnabled: nextEnabled });
  };

  const handleResetTrims = () => {
    updateTfln({
      channelVoltageOffsetsV: new Array(16).fill(0),
      channelEnabled: new Array(16).fill(true),
    });
  };

  const handleResetChipDefaults = () => {
    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      opaTopology: '2d',
      emitterCountZ: 4,
      emitterCountY: 4,
      emitterPitchUm: 2.0,
      tflnConfig: createDefaultTflnOpaConfig(),
    });
  };

  // Precompute SVG geometry for the 4-stage binary 1x16 MMI tree -> 16 EO shifters -> Bi-level Fan-out -> 4x4 Aperture
  const stageX = [28, 66, 104, 142, 182]; // input -> S1 -> S2 -> S3 -> S4 outputs
  const laneY = (k: number) => 28 + k * 15.2; // 16 lanes from y=28 to y=256

  // Compute node Y positions for binary tree levels 0..4
  const treeNodeY = (stage: number, idx: number): number => {
    const span = 16 / (1 << stage);
    const firstLane = idx * span;
    const lastLane = firstLane + span - 1;
    return 0.5 * (laneY(firstLane) + laneY(lastLane));
  };

  // 4x4 Aperture coordinates inside right block of SVG (x=508..618, y=82..192)
  const emitterCellX = (iz: number) => 514 + iz * 28;
  const emitterCellY = (iy: number) => 176 - iy * 28; // iy=3 top, iy=0 bottom

  // Highlight path bits for selected channel
  const selectedBits = selectedCh.mmiPathBits;

  return (
    <div
      className="tfln-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Heterogeneous Si3N4 / Thin-Film LiNbO3 4x4 OPA Chip Console"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <section className="hud-glass tfln-modal-panel">
        {/* Header */}
        <header className="tfln-header">
          <div className="tfln-header-left">
            <Cpu size={16} className="hud-accent-cyan" aria-hidden="true" />
            <div>
              <h2 className="tfln-title">
                Heterogeneous Si₃N₄ / TFLN 4×4 Optical Phased Array Console
              </h2>
              <p className="tfln-subtitle hud-mono">
                1×16 Binary MMI (2⁴) · 3.6 mm Unetched LiNbO₃ EO (Vπ={cfg.eoVpiVolts.toFixed(1)} V,{' '}
                {cfg.eoElectrodePitchUm.toFixed(0)} µm pitch) · Bi-Level 0.5 µm Buried Fan-Out ·{' '}
                {solution.apertureSizeUm.toFixed(1)}×{solution.apertureSizeUm.toFixed(1)} µm Aperture (FF{' '}
                {solution.fillFactor.toFixed(2)})
              </p>
            </div>
          </div>

          <div className="tfln-header-actions">
            {!isTflnActive && (
              <button
                type="button"
                className="ffm-primary-btn"
                onClick={() =>
                  onUpdateParams({
                    outputMode: 'opa',
                    opaArchitecture: 'tfln-4x4',
                    opaTopology: '2d',
                    emitterCountZ: 4,
                    emitterCountY: 4,
                    emitterPitchUm: 2.0,
                  })
                }
              >
                <Zap size={12} />
                <span>Activate TFLN 4×4</span>
              </button>
            )}
            <button
              type="button"
              className="hud-icon-btn"
              onClick={handleResetChipDefaults}
              title="Reset TFLN 4x4 chip parameters to nominal architecture"
            >
              <RotateCcw size={12} />
              <span>Nominal Spec</span>
            </button>
            <button
              type="button"
              className="hud-icon-btn hud-icon-only"
              onClick={onClose}
              aria-label="Close TFLN 4x4 Chip Console"
            >
              <X size={15} />
            </button>
          </div>
        </header>

        {/* Top Calibrated Telemetry Strip */}
        <div className="tfln-telemetry-strip">
          <div className="tfln-kpi">
            <span className="tfln-kpi-label">4-Stage 1×16 MMI Tree</span>
            <span className="tfln-kpi-val hud-mono">
              -{solution.mmiTreeTotalLossDb.toFixed(2)} dB
            </span>
            <span className="tfln-kpi-sub hud-mono">Excess (+12.04 dB split)</span>
          </div>

          <div className="tfln-kpi">
            <span className="tfln-kpi-label">TFLN EO Shifter Bank</span>
            <span className="tfln-kpi-val hud-mono hud-accent-ir">
              {solution.avgVoltageV.toFixed(1)} / {solution.maxVoltageV.toFixed(1)} V
            </span>
            <span className="tfln-kpi-sub hud-mono">
              Vπ·L {vPiL.toFixed(2)} V·cm · -{solution.eoStageLossDb.toFixed(2)} dB
            </span>
          </div>

          <div className="tfln-kpi">
            <span className="tfln-kpi-label">Bi-Level Routing Power</span>
            <span className="tfln-kpi-val hud-mono hud-accent-cyan">
              {solution.peripheralAvgPowerDbm.toFixed(1)} / {solution.interiorAvgPowerDbm.toFixed(1)} dBm
            </span>
            <span className="tfln-kpi-sub hud-mono">
              12 Upper vs 4 Buried (-{solution.interiorPowerPenaltyDb.toFixed(2)} dB)
            </span>
          </div>

          <div className="tfln-kpi">
            <span className="tfln-kpi-label">Modal Effective Index</span>
            <span className="tfln-kpi-val hud-mono">
              {solution.nEffUpper.toFixed(3)} / {solution.nEffBuried.toFixed(3)}
            </span>
            <span className="tfln-kpi-sub hud-mono">
              Upper / Buried · Hybrid EO {solution.nEffHybridEo.toFixed(3)}
            </span>
          </div>

          <div className="tfln-kpi">
            <span className="tfln-kpi-label">4×4 Emitting Aperture</span>
            <span className="tfln-kpi-val hud-mono hud-accent-emerald">
              FF {solution.fillFactor.toFixed(3)}
            </span>
            <span className="tfln-kpi-sub hud-mono">
              {solution.fdtdElementLabel
                ? `${solution.fdtdElementLabel}${
                    typeof solution.fdtdInsertionLossDb === 'number'
                      ? ` · -${solution.fdtdInsertionLossDb.toFixed(2)} dB`
                      : ''
                  }`
                : `${solution.apertureSizeUm.toFixed(1)}×${solution.apertureSizeUm.toFixed(1)} µm · w_e ${solution.emitterWidthUm.toFixed(2)} µm`}
            </span>
          </div>

          <div className="tfln-kpi">
            <span className="tfln-kpi-label">Far-Field Coherence</span>
            <span
              className={`tfln-kpi-val hud-mono ${
                solution.strehlRatio >= 0.85 ? 'hud-accent-emerald' : 'hud-accent-amber'
              }`}
            >
              S={solution.strehlRatio.toFixed(3)} · {solution.sidelobeSuppressionDb.toFixed(1)} dB
            </span>
            <span className="tfln-kpi-sub hud-mono">
              Strehl · SLSR · σ_err {solution.rmsPhaseErrorRad.toFixed(3)} rad
            </span>
          </div>
        </div>

        {/* Main 2-Column Body */}
        <div className="tfln-body">
          {/* LEFT COLUMN: Interactive Chip Architecture SVG + 4x4 Electrode Matrix */}
          <div className="tfln-left-col">
            {/* Live Interactive SVG Chip Layout */}
            <div className="tfln-card">
              <div className="tfln-card-head">
                <span className="tfln-card-title">
                  <Layers size={12} />
                  Photonic Die Architecture &amp; Bi-Level Routing Schematic
                </span>
                <div className="tfln-legend hud-mono">
                  <span className="tfln-leg-item">
                    <i className="tfln-dot-upper" /> Upper 1.0 µm (12)
                  </span>
                  <span className="tfln-leg-item">
                    <i className="tfln-dot-buried" /> Buried 0.5 µm (4)
                  </span>
                  <span className="tfln-leg-item">
                    <i className="tfln-dot-eo" /> TFLN EO (0–{maxDriveV.toFixed(0)} V)
                  </span>
                </div>
              </div>

              <svg
                viewBox="0 0 640 282"
                className="tfln-svg"
                role="img"
                aria-label="Interactive schematic of 4-stage MMI tree, 16 TFLN EO phase shifters, bi-level routing, and 4x4 aperture"
              >
                <defs>
                  <linearGradient id="tflnSlabGrad" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor="rgba(255, 59, 127, 0.08)" />
                    <stop offset="50%" stopColor="rgba(255, 59, 127, 0.16)" />
                    <stop offset="100%" stopColor="rgba(255, 59, 127, 0.08)" />
                  </linearGradient>
                </defs>

                {/* Background Stage Zones */}
                <rect x="6" y="16" width="184" height="252" rx="6" fill="rgba(15, 23, 42, 0.65)" stroke="rgba(148,163,184,0.16)" />
                <rect x="198" y="16" width="156" height="252" rx="6" fill="url(#tflnSlabGrad)" stroke="rgba(255,59,127,0.3)" />
                <rect x="362" y="16" width="124" height="252" rx="6" fill="rgba(15, 23, 42, 0.65)" stroke="rgba(148,163,184,0.16)" />
                <rect x="494" y="16" width="140" height="252" rx="6" fill="rgba(10, 17, 32, 0.85)" stroke="rgba(56,189,248,0.28)" />

                {/* Stage Labels */}
                <text x="98" y="11" textAnchor="middle" className="tfln-svg-stage">1. 4-STAGE 1×16 MMI TREE</text>
                <text x="276" y="11" textAnchor="middle" className="tfln-svg-stage">2. 16× TFLN EO (3.6 mm)</text>
                <text x="424" y="11" textAnchor="middle" className="tfln-svg-stage">3. BI-LEVEL FAN-OUT</text>
                <text x="564" y="11" textAnchor="middle" className="tfln-svg-stage">4. 4×4 APERTURE</text>

                {/* Input Fiber Bus */}
                <line x1="8" y1={treeNodeY(0, 0)} x2={stageX[0]} y2={treeNodeY(0, 0)} stroke="#ff5e7a" strokeWidth="2.4" />
                <text x="12" y={treeNodeY(0, 0) - 6} className="tfln-svg-micro" fill="#ff7ba9">IN</text>

                {/* 4-Stage Binary MMI Tree Connections & Coupler Blocks */}
                {[0, 1, 2, 3].map((stage) => {
                  const count = 1 << stage;
                  const x0 = stageX[stage];
                  const x1 = stageX[stage + 1];
                  const selectedBranch = parseInt(selectedBits.slice(0, stage) || '0', 2);
                  const selectedChildBit = selectedBits[stage] === '1' ? 1 : 0;

                  return (
                    <g key={`mmi-s-${stage}`}>
                      {Array.from({ length: count }).map((_, idx) => {
                        const yParent = treeNodeY(stage, idx);
                        const yChild0 = treeNodeY(stage + 1, idx * 2);
                        const yChild1 = treeNodeY(stage + 1, idx * 2 + 1);
                        const isParentOnPath = stage === 0 || idx === selectedBranch;
                        const isTopSelected = isParentOnPath && selectedChildBit === 0;
                        const isBotSelected = isParentOnPath && selectedChildBit === 1;
                        const xm = x0 + (x1 - x0) * 0.55;

                        return (
                          <g key={`mmi-${stage}-${idx}`}>
                            <path
                              d={`M ${x0 + 8} ${yParent - 1.5} C ${xm} ${yParent - 1.5}, ${xm} ${yChild0}, ${x1} ${yChild0}`}
                              fill="none"
                              stroke={isTopSelected ? '#ff6b9d' : 'rgba(56, 189, 248, 0.42)'}
                              strokeWidth={isTopSelected ? 2 : 1.05}
                            />
                            <path
                              d={`M ${x0 + 8} ${yParent + 1.5} C ${xm} ${yParent + 1.5}, ${xm} ${yChild1}, ${x1} ${yChild1}`}
                              fill="none"
                              stroke={isBotSelected ? '#ff6b9d' : 'rgba(56, 189, 248, 0.42)'}
                              strokeWidth={isBotSelected ? 2 : 1.05}
                            />
                            {/* MMI 1x2 Coupler Box */}
                            <rect
                              x={x0 - 3}
                              y={yParent - 4.5}
                              width="12"
                              height="9"
                              rx="1.5"
                              fill={isParentOnPath ? 'rgba(255, 59, 127, 0.32)' : 'rgba(14, 165, 233, 0.22)'}
                              stroke={isParentOnPath ? '#ff6b9d' : '#38bdf8'}
                              strokeWidth="0.9"
                            />
                          </g>
                        );
                      })}
                    </g>
                  );
                })}

                {/* Stage 2: 16 Dedicated EO Phase Shifters (3.6 mm Si3N4 on unetched TFLN, 30 um pitch) */}
                {solution.channels.map((ch) => {
                  const y = laneY(ch.index);
                  const isSel = ch.index === selectedIdx;
                  const col = voltageToColor(ch.driveVoltageV, maxDriveV, ch.enabled);
                  const barW = 24 + (ch.driveVoltageV / Math.max(1, maxDriveV)) * 84;
                  const targetX = emitterCellX(ch.iz);
                  const targetY = emitterCellY(ch.iy);
                  const isBuried = ch.routingLevel === 'buried-interior';

                  return (
                    <g
                      key={`ch-svg-${ch.index}`}
                      style={{ cursor: 'pointer' }}
                      onClick={() => setSelectedIdx(ch.index)}
                    >
                      {/* Link MMI out -> EO shifter */}
                      <line
                        x1={stageX[4]}
                        y1={y}
                        x2={204}
                        y2={y}
                        stroke={isSel ? '#ff6b9d' : 'rgba(56,189,248,0.45)'}
                        strokeWidth={isSel ? 1.8 : 1}
                      />

                      {/* Coplanar Gold Electrode Frame */}
                      <rect
                        x={204}
                        y={y - 5.2}
                        width={142}
                        height={10.4}
                        rx="2"
                        fill={isSel ? 'rgba(255, 59, 127, 0.16)' : 'rgba(8, 12, 22, 0.72)'}
                        stroke={isSel ? '#ffffff' : 'rgba(251, 191, 36, 0.35)'}
                        strokeWidth={isSel ? 1.2 : 0.7}
                      />

                      {/* Active Voltage-Driven Phase Bar */}
                      <rect
                        x={206}
                        y={y - 3.1}
                        width={ch.enabled ? barW : 6}
                        height={6.2}
                        rx="1.2"
                        fill={col}
                        opacity={ch.enabled ? 0.92 : 0.3}
                      />

                      {/* Right Voltage Micro-Text */}
                      <text
                        x={343}
                        y={y + 3}
                        textAnchor="end"
                        className="tfln-svg-micro"
                        fill={ch.enabled ? '#e2e8f0' : '#64748b'}
                      >
                        {ch.enabled ? `${ch.driveVoltageV.toFixed(1)}V` : 'OFF'}
                      </text>

                      {/* Stage 3: Bi-Level 2D Fan-Out Trace */}
                      <path
                        d={`M 346 ${y} C ${isBuried ? 415 : 400} ${y}, ${isBuried ? 445 : 465} ${targetY}, ${targetX - 10} ${targetY}`}
                        fill="none"
                        stroke={
                          !ch.enabled
                            ? 'rgba(100,116,139,0.28)'
                            : isSel
                              ? '#ffffff'
                              : isBuried
                                ? '#f59e0b'
                                : 'rgba(56, 189, 248, 0.52)'
                        }
                        strokeWidth={isSel ? 2.1 : isBuried ? 1.35 : 1.0}
                        strokeDasharray={isBuried ? '4 2.5' : undefined}
                      />
                    </g>
                  );
                })}

                {/* Stage 4: 4×4 Emitting Aperture Footprint (8×8 um nominal, 1.2 um emitters, 2.0 um pitch) */}
                <rect
                  x={502}
                  y={74}
                  width={124}
                  height={124}
                  rx="5"
                  fill="rgba(5, 9, 18, 0.92)"
                  stroke="rgba(56, 189, 248, 0.32)"
                  strokeDasharray="3 2"
                />
                {solution.channels.map((ch) => {
                  const cx = emitterCellX(ch.iz);
                  const cy = emitterCellY(ch.iy);
                  const isSel = ch.index === selectedIdx;
                  const isBuried = ch.routingLevel === 'buried-interior';
                  // Scale emitter square visually by fill factor sqrt(FF) = w_e / pitch
                  const boxSize = Math.max(10, Math.min(24, 24 * (solution.emitterWidthUm / solution.pitchUm)));
                  const col = voltageToColor(ch.driveVoltageV, maxDriveV, ch.enabled);

                  return (
                    <g
                      key={`emit-${ch.index}`}
                      style={{ cursor: 'pointer' }}
                      onClick={() => setSelectedIdx(ch.index)}
                    >
                      <rect
                        x={cx - boxSize / 2}
                        y={cy - boxSize / 2}
                        width={boxSize}
                        height={boxSize}
                        rx="2"
                        fill={ch.enabled ? col : 'rgba(51,65,85,0.4)'}
                        fillOpacity={ch.enabled ? 0.38 : 0.25}
                        stroke={isSel ? '#ffffff' : isBuried ? '#f59e0b' : '#38bdf8'}
                        strokeWidth={isSel ? 2 : 1.2}
                      />
                      <text
                        x={cx}
                        y={cy + 3}
                        textAnchor="middle"
                        className="tfln-svg-micro"
                        fill={ch.enabled ? '#f8fafc' : '#64748b'}
                      >
                        {ch.index}
                      </text>
                    </g>
                  );
                })}

                {/* Aperture Dimension Annotation */}
                <text x="564" y="216" textAnchor="middle" className="tfln-svg-caption" fill="#cbd5e1">
                  {solution.apertureSizeUm.toFixed(1)} × {solution.apertureSizeUm.toFixed(1)} µm
                </text>
                <text x="564" y="230" textAnchor="middle" className="tfln-svg-micro" fill="#34d399">
                  FF = {solution.fillFactor.toFixed(3)} ({solution.emitterWidthUm.toFixed(2)} / {solution.pitchUm.toFixed(2)} µm)
                </text>
                <text x="564" y="245" textAnchor="middle" className="tfln-svg-micro" fill="#94a3b8">
                  Click any channel or emitter
                </text>
                <text x="276" y="264" textAnchor="middle" className="tfln-svg-micro" fill="#fbbf24">
                  30 µm GSG Electrode Pitch · Unetched LiNbO₃ Slab
                </text>
                <text x="424" y="264" textAnchor="middle" className="tfln-svg-micro" fill="#f59e0b">
                  Dashed = Lower Buried 0.5 µm
                </text>
              </svg>
            </div>

            {/* Interactive 4×4 Emitter & 16-Line Electrical Control Matrix */}
            <div className="tfln-card">
              <div className="tfln-card-head">
                <span className="tfln-card-title">
                  <Zap size={12} />
                  16-Line Electrical Control Interface &amp; 4×4 Aperture Map
                </span>
                <button
                  type="button"
                  className="hud-icon-btn"
                  onClick={handleResetTrims}
                  title="Zero all per-channel voltage trims and re-enable all 16 emitters"
                >
                  <RefreshCw size={11} />
                  <span>Reset 16 Trims</span>
                </button>
              </div>

              <div className="tfln-matrix-grid" role="grid" aria-label="4 by 4 emitter electrode matrix">
                {[3, 2, 1, 0].map((iy) =>
                  [0, 1, 2, 3].map((iz) => {
                    const idx = iy * 4 + iz;
                    const ch = solution.channels[idx];
                    if (!ch) return null;
                    const isSel = idx === selectedIdx;
                    const isBuried = ch.routingLevel === 'buried-interior';
                    const trimV = cfg.channelVoltageOffsetsV[idx] ?? 0;

                    return (
                      <button
                        key={`cell-${idx}`}
                        type="button"
                        className={`tfln-cell${isSel ? ' is-selected' : ''}${
                          isBuried ? ' is-buried' : ' is-upper'
                        }${!ch.enabled ? ' is-muted' : ''}`}
                        onClick={() => setSelectedIdx(idx)}
                      >
                        <div className="tfln-cell-top hud-mono">
                          <span>CH {idx}</span>
                          <span className={isBuried ? 'tfln-lvl-buried' : 'tfln-lvl-upper'}>
                            {isBuried ? 'B0.5' : 'UP'}
                          </span>
                        </div>
                        <div
                          className="tfln-cell-volt hud-mono"
                          style={{
                            color: voltageToColor(ch.driveVoltageV, maxDriveV, ch.enabled),
                          }}
                        >
                          {ch.enabled ? `${ch.driveVoltageV.toFixed(2)} V` : 'MUTED'}
                        </div>
                        <div className="tfln-cell-meta hud-mono">
                          <span>({iz},{iy})</span>
                          <span>
                            {Math.abs(trimV) > 0.05
                              ? `${formatSigned(trimV, 1, 'V')}`
                              : `${ch.powerDbm.toFixed(1)} dBm`}
                          </span>
                        </div>
                      </button>
                    );
                  }),
                )}
              </div>

              {/* Selected Channel Detail & Manual Voltage Trim */}
              <div className="tfln-channel-inspector">
                <div className="tfln-ch-head">
                  <div className="tfln-ch-id hud-mono">
                    <strong>Channel {selectedCh.index}</strong> · Grid ({selectedCh.iz}, {selectedCh.iy}) ·{' '}
                    <span
                      className={
                        selectedCh.routingLevel === 'buried-interior'
                          ? 'hud-accent-amber'
                          : 'hud-accent-cyan'
                      }
                    >
                      {selectedCh.routingLevel === 'buried-interior'
                        ? `Buried Lower Level (${selectedCh.waveguideWidthUm.toFixed(2)} µm)`
                        : `Upper Edge Level (${selectedCh.waveguideWidthUm.toFixed(2)} µm)`}
                    </span>
                  </div>
                  <button
                    type="button"
                    className={`hud-icon-btn${selectedCh.enabled ? '' : ' ffm-is-rec'}`}
                    onClick={() => handleToggleChannel(selectedCh.index)}
                  >
                    <Power size={11} />
                    <span>{selectedCh.enabled ? 'Enabled' : 'Disabled'}</span>
                  </button>
                </div>

                <div className="tfln-ch-stats hud-mono">
                  <span>MMI Path: {selectedCh.mmiPathBits}</span>
                  <span>
                    Loss: {selectedCh.mmiLossDb.toFixed(2)} + {selectedCh.eoLossDb.toFixed(2)} +{' '}
                    {selectedCh.routingLossDb.toFixed(2)} = {selectedCh.totalOnChipLossDb.toFixed(2)} dB
                  </span>
                  <span>
                    Δφ err: {formatSigned(selectedCh.phaseErrorRad, 3, ' rad')}
                  </span>
                </div>

                <div className="tfln-trim-row">
                  <label htmlFor="tfln-ch-trim" className="tfln-trim-label">
                    Electrode Voltage Trim (CH {selectedCh.index})
                  </label>
                  <span className="hud-mono hud-accent-ir">
                    {formatSigned(cfg.channelVoltageOffsetsV[selectedCh.index] ?? 0, 2, ' V')} (Total{' '}
                    {selectedCh.driveVoltageV.toFixed(2)} V)
                  </span>
                </div>
                <input
                  id="tfln-ch-trim"
                  type="range"
                  className="hud-slider hud-slider-ir"
                  min={-10}
                  max={10}
                  step={0.1}
                  value={cfg.channelVoltageOffsetsV[selectedCh.index] ?? 0}
                  onChange={(e) => handleChannelOffset(selectedCh.index, Number(e.target.value))}
                />
              </div>
            </div>
          </div>

          {/* RIGHT COLUMN: 4-Stage Physical Parameter Controls */}
          <div className="tfln-right-col">
            {/* Stage 1: MMI Tree */}
            <div className="tfln-card">
              <div className="tfln-card-head">
                <span className="tfln-card-title">Stage 1 · 1×16 Binary MMI Splitter Tree</span>
                <span className="tfln-badge hud-mono">4 Stages (2⁴)</span>
              </div>

              <div className="ffm-slider-row">
                <label htmlFor="tfln-mmi-loss">Excess Loss / Stage</label>
                <span className="hud-mono hud-accent-cyan">
                  {cfg.mmiExcessLossDbPerStage.toFixed(2)} dB (4× = {(cfg.mmiExcessLossDbPerStage * 4).toFixed(2)} dB)
                </span>
              </div>
              <input
                id="tfln-mmi-loss"
                type="range"
                className="hud-slider hud-slider-cyan"
                min={0}
                max={1.0}
                step={0.05}
                value={cfg.mmiExcessLossDbPerStage}
                onChange={(e) => updateTfln({ mmiExcessLossDbPerStage: Number(e.target.value) })}
              />

              <div className="ffm-slider-row">
                <label htmlFor="tfln-mmi-imb">Lithographic Split Imbalance</label>
                <span className="hud-mono hud-accent-amber">
                  {cfg.mmiSplitImbalanceDb.toFixed(2)} dB / stage
                </span>
              </div>
              <input
                id="tfln-mmi-imb"
                type="range"
                className="hud-slider hud-slider-amber"
                min={0}
                max={1.5}
                step={0.05}
                value={cfg.mmiSplitImbalanceDb}
                onChange={(e) => updateTfln({ mmiSplitImbalanceDb: Number(e.target.value) })}
              />
            </div>

            {/* Stage 2: Heterogeneous TFLN EO Shifters */}
            <div className="tfln-card">
              <div className="tfln-card-head">
                <span className="tfln-card-title">Stage 2 · Si₃N₄ / Unetched TFLN EO Bank</span>
                <span className="tfln-badge hud-mono">30 µm Pitch</span>
              </div>

              <div className="ffm-slider-row">
                <label htmlFor="tfln-vpi">Half-Wave Voltage V_π</label>
                <span className="hud-mono hud-accent-ir">
                  {cfg.eoVpiVolts.toFixed(1)} V (2π @ {(2 * cfg.eoVpiVolts).toFixed(0)} V)
                </span>
              </div>
              <input
                id="tfln-vpi"
                type="range"
                className="hud-slider hud-slider-ir"
                min={5.0}
                max={20.0}
                step={0.5}
                value={cfg.eoVpiVolts}
                onChange={(e) => updateTfln({ eoVpiVolts: Number(e.target.value) })}
              />

              <div className="ffm-slider-row">
                <label htmlFor="tfln-eo-len">Active Shifter Length L</label>
                <span className="hud-mono hud-accent-cyan">
                  {cfg.eoShifterLengthMm.toFixed(2)} mm (Vπ·L {vPiL.toFixed(2)} V·cm)
                </span>
              </div>
              <input
                id="tfln-eo-len"
                type="range"
                className="hud-slider hud-slider-cyan"
                min={1.0}
                max={6.0}
                step={0.1}
                value={cfg.eoShifterLengthMm}
                onChange={(e) => updateTfln({ eoShifterLengthMm: Number(e.target.value) })}
              />

              <div className="ffm-slider-row">
                <label htmlFor="tfln-eo-xtalk">30 µm Adjacent Electrode Crosstalk</label>
                <span className="hud-mono hud-accent-amber">{cfg.eoCrosstalkPct.toFixed(1)}%</span>
              </div>
              <input
                id="tfln-eo-xtalk"
                type="range"
                className="hud-slider hud-slider-amber"
                min={0}
                max={15}
                step={0.5}
                value={cfg.eoCrosstalkPct}
                onChange={(e) => updateTfln({ eoCrosstalkPct: Number(e.target.value) })}
              />

              <div className="tfln-sub-label">16-Line Control DAC Quantization (0–{maxDriveV.toFixed(0)} V)</div>
              <div className="tfln-dac-row" role="group" aria-label="DAC bit resolution">
                {DAC_OPTIONS.map((opt) => (
                  <button
                    key={opt.bits}
                    type="button"
                    className={`hud-scan-btn${cfg.eoDacBits === opt.bits ? ' is-active' : ''}`}
                    onClick={() => updateTfln({ eoDacBits: opt.bits })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Stage 3: Bi-Level 2D Fan-Out */}
            <div className="tfln-card">
              <div className="tfln-card-head">
                <span className="tfln-card-title">Stage 3 · Bi-Level 2D Fan-Out Routing</span>
                <span className="tfln-badge hud-mono">12 UP / 4 B0.5</span>
              </div>

              <div className="ffm-slider-row">
                <label htmlFor="tfln-buried-loss">Buried 0.5 µm Corridor Extra Loss</label>
                <span className="hud-mono hud-accent-amber">
                  +{cfg.buriedExtraLossDb.toFixed(2)} dB
                </span>
              </div>
              <input
                id="tfln-buried-loss"
                type="range"
                className="hud-slider hud-slider-amber"
                min={0}
                max={3.0}
                step={0.05}
                value={cfg.buriedExtraLossDb}
                onChange={(e) => updateTfln({ buriedExtraLossDb: Number(e.target.value) })}
              />

              <div className="tfln-sub-label">Buried Lower-Level Δn_eff Path Phase Calibration</div>
              <div className="hud-medium-toggle">
                <button
                  type="button"
                  className={`hud-seg-btn${cfg.buriedPhaseCalibrated ? ' is-active is-cyan' : ''}`}
                  onClick={() => updateTfln({ buriedPhaseCalibrated: true })}
                >
                  Calibrated (Δφ = 0)
                </button>
                <button
                  type="button"
                  className={`hud-seg-btn${!cfg.buriedPhaseCalibrated ? ' is-active' : ''}`}
                  onClick={() => updateTfln({ buriedPhaseCalibrated: false })}
                >
                  Uncalibrated (Raw Δn_eff)
                </button>
              </div>
            </div>

            {/* Stage 4: Emitting Aperture, Noise & Live Steering */}
            <div className="tfln-card">
              <div className="tfln-card-head">
                <span className="tfln-card-title">
                  <SlidersHorizontal size={12} />
                  Stage 4 · 4×4 Emitting Aperture &amp; Live Steer
                </span>
              </div>

              <div className="ffm-slider-row">
                <label htmlFor="tfln-emit-w">Emitter Width w_e</label>
                <span className="hud-mono hud-accent-emerald">
                  {cfg.emitterWidthUm.toFixed(2)} µm (FF {solution.fillFactor.toFixed(3)})
                </span>
              </div>
              <input
                id="tfln-emit-w"
                type="range"
                className="hud-slider hud-slider-cyan"
                min={0.6}
                max={1.8}
                step={0.05}
                value={cfg.emitterWidthUm}
                onChange={(e) => updateTfln({ emitterWidthUm: Number(e.target.value) })}
              />

              <div className="ffm-slider-row">
                <label htmlFor="tfln-pitch">Uniform Lattice Pitch d</label>
                <span className="hud-mono hud-accent-cyan">
                  {params.emitterPitchUm.toFixed(2)} µm ({(4 * params.emitterPitchUm).toFixed(1)}×
                  {(4 * params.emitterPitchUm).toFixed(1)} µm)
                </span>
              </div>
              <input
                id="tfln-pitch"
                type="range"
                className="hud-slider hud-slider-cyan"
                min={1.0}
                max={4.0}
                step={0.05}
                value={params.emitterPitchUm}
                onChange={(e) =>
                  onUpdateParams({
                    outputMode: 'opa',
                    opaArchitecture: 'tfln-4x4',
                    emitterPitchUm: Number(e.target.value),
                  })
                }
              />

              <div className="ffm-slider-row">
                <label htmlFor="tfln-noise">Fabrication / Thermal Phase Noise σ_φ</label>
                <span className="hud-mono hud-accent-amber">
                  {cfg.phaseNoiseStdRad.toFixed(2)} rad
                </span>
              </div>
              <div className="tfln-noise-row">
                <input
                  id="tfln-noise"
                  type="range"
                  className="hud-slider hud-slider-amber"
                  min={0}
                  max={0.8}
                  step={0.02}
                  value={cfg.phaseNoiseStdRad}
                  onChange={(e) => updateTfln({ phaseNoiseStdRad: Number(e.target.value) })}
                />
                <button
                  type="button"
                  className="hud-icon-btn"
                  onClick={() => updateTfln({ phaseNoiseSeed: cfg.phaseNoiseSeed + 1 })}
                  title="Draw new random phase error realization"
                >
                  <Shuffle size={11} />
                  <span>Seed</span>
                </button>
              </div>

              <div className="hud-divider" />

              <div className="ffm-slider-row">
                <label htmlFor="tfln-az">Live Azimuth θ_z</label>
                <span className="hud-mono hud-accent-ir">
                  {formatSigned(params.steerAzimuthDeg, 1, '°')}
                </span>
              </div>
              <input
                id="tfln-az"
                type="range"
                className="hud-slider hud-slider-ir"
                min={-45}
                max={45}
                step={0.5}
                value={params.steerAzimuthDeg}
                onChange={(e) =>
                  onUpdateParams({
                    outputMode: 'opa',
                    opaArchitecture: 'tfln-4x4',
                    steerAzimuthDeg: Number(e.target.value),
                    scanMode: 'manual',
                  })
                }
              />

              <div className="ffm-slider-row">
                <label htmlFor="tfln-el">Live Elevation θ_y</label>
                <span className="hud-mono hud-accent-cyan">
                  {formatSigned(params.steerElevationDeg, 1, '°')}
                </span>
              </div>
              <input
                id="tfln-el"
                type="range"
                className="hud-slider hud-slider-cyan"
                min={-35}
                max={35}
                step={0.5}
                value={params.steerElevationDeg}
                onChange={(e) =>
                  onUpdateParams({
                    outputMode: 'opa',
                    opaArchitecture: 'tfln-4x4',
                    steerElevationDeg: Number(e.target.value),
                    scanMode: 'manual',
                  })
                }
              />
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

export default TflnChipModal;
