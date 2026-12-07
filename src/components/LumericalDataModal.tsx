import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Database, Download, Upload, X } from 'lucide-react';
import { getCatalogItem } from '../catalog';
import type { SimuViewCircuit } from '../circuit/circuitSchema';
import { generateLinkBudgetMarkdown, generateThorlabsBomCsv, triggerTextDownload } from '../circuit/labExports';
import {
  listLumericalCsvs,
  registerLumericalCsv,
  registerNumericalTable,
} from '../physics/numerical/numericalTableRegistry';
import { parseGenericLumericalCsv, parseNumericalFile } from '../physics/numerical/sParamParser';
import {
  evaluateUhna3Coupling,
  sampleUhna3AlignCurve,
  sampleUhna3GapCurve,
} from '../physics/numerical/uhna3CouplingPreset';
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';
import type { OpticalParams } from '../types/optics';

export interface LumericalDataModalProps {
  isOpen: boolean;
  circuit: SimuViewCircuit;
  params: OpticalParams;
  solverResult?: CircuitSolverResult;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onClose: () => void;
}

export const LumericalDataModal: React.FC<LumericalDataModalProps> = ({
  isOpen,
  circuit,
  params,
  solverResult,
  onUpdateParams,
  onClose,
}) => {
  const [widthUm, setWidthUm] = useState(3.5);
  const [indexMedium, setIndexMedium] = useState<'air' | 'gel'>('air');
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const gapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const alignCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const gapCurve = useMemo(() => sampleUhna3GapCurve(widthUm), [widthUm]);
  const alignCurve = useMemo(() => sampleUhna3AlignCurve(widthUm), [widthUm]);
  const currentUhna3 = useMemo(
    () =>
      evaluateUhna3Coupling({
        waveguideWidthUm: widthUm,
        dxUm: params.alignmentDxUm,
        dyUm: params.alignmentDyUm,
        gapZUm: params.alignmentGapZUm,
        indexMedium,
        fpBound: 'avg',
      }),
    [widthUm, params.alignmentDxUm, params.alignmentDyUm, params.alignmentGapZUm, indexMedium]
  );

  // Draw Working Distance Sweep (Gap_z)
  useEffect(() => {
    if (!isOpen) return;
    const canvas = gapCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const maxLoss = 18;
    const toX = (g: number) => (g / 25) * (w - 20) + 10;
    const toY = (db: number) => h - 14 - (Math.min(maxLoss, db) / maxLoss) * (h - 24);

    // FP Min-Max shaded band (Air)
    ctx.beginPath();
    gapCurve.forEach((pt, i) => {
      const x = toX(pt.gapZUm);
      const y = toY(pt.airMaxDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    for (let i = gapCurve.length - 1; i >= 0; i -= 1) {
      ctx.lineTo(toX(gapCurve[i].gapZUm), toY(gapCurve[i].airMinDb));
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 59, 127, 0.20)';
    ctx.fill();

    // Air Avg curve
    ctx.beginPath();
    gapCurve.forEach((pt, i) => {
      const x = toX(pt.gapZUm);
      const y = toY(pt.airAvgDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#ff4d88';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Index Gel curve
    ctx.beginPath();
    gapCurve.forEach((pt, i) => {
      const x = toX(pt.gapZUm);
      const y = toY(pt.gelDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Live operating crosshair
    const cx = toX(params.alignmentGapZUm);
    const cy = toY(currentUhna3.lossDb);
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#fbbf24';
    ctx.fill();
  }, [isOpen, gapCurve, params.alignmentGapZUm, currentUhna3.lossDb]);

  // Draw Alignment Tolerance (dx & TE1)
  useEffect(() => {
    if (!isOpen) return;
    const canvas = alignCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const toX = (off: number) => ((off + 2.5) / 5.0) * (w - 20) + 10;
    const toYLoss = (db: number) => h - 14 - (Math.min(12, db) / 12) * (h - 24);
    const toYTe1 = (pct: number) => h - 14 - (Math.min(20, pct) / 20) * (h - 24);

    ctx.beginPath();
    alignCurve.forEach((pt, i) => {
      const x = toX(pt.offsetUm);
      const y = toYLoss(pt.deltaDxDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.beginPath();
    alignCurve.forEach((pt, i) => {
      const x = toX(pt.offsetUm);
      const y = toYTe1(pt.te1Pct);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // Live dx crosshair
    const cx = toX(params.alignmentDxUm);
    ctx.strokeStyle = 'rgba(255,255,255,0.6)';
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(cx, 6);
    ctx.lineTo(cx, h - 12);
    ctx.stroke();
    ctx.setLineDash([]);
  }, [isOpen, alignCurve, params.alignmentDxUm]);

  if (!isOpen) return null;

  const customCsvs = listLumericalCsvs();

  const handleFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      if (file.name.toLowerCase().endsWith('.csv')) {
        const csv = parseGenericLumericalCsv(text, file.name);
        if (csv) {
          registerLumericalCsv(csv);
          setUploadStatus(`Loaded CSV "${file.name}" (${csv.rows.length} rows, cols: ${csv.headers.join(', ')})`);
          return;
        }
      }
      const tbl = parseNumericalFile(file.name, text);
      if (tbl) {
        registerNumericalTable(tbl);
        setUploadStatus(`Loaded S-Parameter table "${file.name}" (${tbl.points.length} pts)`);
      } else {
        setUploadStatus(`Could not parse "${file.name}"`);
      }
    };
    reader.readAsText(file);
  };

  return (
    <div
      role="dialog"
      aria-label="Lumerical Numerical Data Manager"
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
          width: 'min(780px, 96vw)',
          maxHeight: '88vh',
          overflowY: 'auto',
          padding: 18,
          borderRadius: 12,
          color: '#e2e8f0',
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Database size={16} className="hud-accent-cyan" />
            <strong>Lumerical Numerical Data &amp; Lab Exports</strong>
          </div>
          <button type="button" className="hud-icon-btn" onClick={onClose} aria-label="Close Lumerical Data">
            <X size={15} />
          </button>
        </div>

        {/* Upload & Export Bar */}
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <button
            type="button"
            className="hud-icon-btn"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={13} />
            <span>Drop / Import Lumerical .csv / .dat / .s2p</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.dat,.s1p,.s2p,.s4p"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFile(f);
            }}
          />

          <button
            type="button"
            className="hud-icon-btn"
            style={{ marginLeft: 'auto' }}
            onClick={() =>
              triggerTextDownload(
                `${circuit.id}-bom.csv`,
                generateThorlabsBomCsv(circuit, getCatalogItem),
                'text/csv'
              )
            }
          >
            <Download size={13} />
            <span>Thorlabs BOM (.csv)</span>
          </button>
          {solverResult && (
            <button
              type="button"
              className="hud-icon-btn"
              onClick={() =>
                triggerTextDownload(
                  `${circuit.id}-link-budget.md`,
                  generateLinkBudgetMarkdown(circuit, solverResult),
                  'text/markdown'
                )
              }
            >
              <Download size={13} />
              <span>Link Budget (.md)</span>
            </button>
          )}
        </div>

        {uploadStatus && (
          <div className="hud-mono" style={{ fontSize: 11.5, color: '#34d399', background: 'rgba(16,185,129,0.12)', padding: '6px 10px', borderRadius: 6 }}>
            {uploadStatus}
          </div>
        )}

        {/* Built-in UHNA3 -> SiN Edge Coupler Live Lumerical Curves */}
        <div style={{ background: 'rgba(15, 23, 42, 0.72)', border: '1px solid rgba(148,163,184,0.2)', borderRadius: 8, padding: 12 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <strong style={{ fontSize: 12.5 }}>Built-in Lumerical FDE: UHNA3 → SiN Edge Coupler</strong>
            <span className="hud-mono" style={{ fontSize: 11.5, color: '#fbbf24' }}>
              Loss: {currentUhna3.lossDb.toFixed(2)} dB · Overlap: {currentUhna3.overlapPct.toFixed(1)}% · TE1: {currentUhna3.te1ExcitationPct.toFixed(1)}%
            </span>
          </div>

          <div style={{ display: 'flex', gap: 12, alignItems: 'center', marginBottom: 10, fontSize: 12 }}>
            <label>
              SiN Width: <strong className="hud-mono">{widthUm.toFixed(1)} µm</strong>
              <input
                type="range"
                min={2.0}
                max={4.5}
                step={0.5}
                value={widthUm}
                onChange={(e) => setWidthUm(Number(e.target.value))}
                style={{ marginLeft: 8, verticalAlign: 'middle' }}
              />
            </label>
            <button
              type="button"
              className={`hud-seg-btn${indexMedium === 'air' ? ' is-active' : ''}`}
              onClick={() => setIndexMedium('air')}
            >
              Air Gap (FP)
            </button>
            <button
              type="button"
              className={`hud-seg-btn${indexMedium === 'gel' ? ' is-active is-cyan' : ''}`}
              onClick={() => setIndexMedium('gel')}
            >
              Index Gel
            </button>
            <button
              type="button"
              className="hud-icon-btn"
              onClick={() => onUpdateParams({ alignmentDxUm: 0, alignmentDyUm: 0, alignmentGapZUm: 0 })}
            >
              Zero Alignment
            </button>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
            <div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 4 }}>
                Working Distance Sweep (Gap z: 0–25 µm · Pink=Air+FP, Blue=Gel)
              </div>
              <canvas
                ref={gapCanvasRef}
                width={340}
                height={140}
                style={{ width: '100%', height: 140, background: '#070b14', borderRadius: 6 }}
              />
            </div>
            <div>
              <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 4 }}>
                Alignment Tolerance z=0 (±2.5 µm · Green=ΔLoss, Amber=TE1 %)
              </div>
              <canvas
                ref={alignCanvasRef}
                width={340}
                height={140}
                style={{ width: '100%', height: 140, background: '#070b14', borderRadius: 6 }}
              />
            </div>
          </div>
        </div>

        {customCsvs.length > 0 && (
          <div style={{ fontSize: 12 }}>
            <strong>Imported Lumerical CSVs ({customCsvs.length}):</strong>
            {customCsvs.map((c) => (
              <div key={c.id} className="hud-mono" style={{ fontSize: 11, color: '#94a3b8', marginTop: 4 }}>
                • {c.name} — {c.rows.length} rows · Axes: [{c.axisColumns.join(', ')}] · Loss: [{c.lossColumns.join(', ')}]
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
