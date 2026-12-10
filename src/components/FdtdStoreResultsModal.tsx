import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  HardDrive,
  Link2,
  Radio,
  Save,
  ShieldAlert,
  X,
} from 'lucide-react';
import { triggerTextDownload } from '../circuit/labExports';
import { registerExternalCompactModel } from '../physics/cosim/compactModelRegistry';
import { buildFdtdLabCompactModel } from '../physics/cosim/labModelBuilders';
import type { Fdtd3dGridSpec } from '../physics/solvers/fdtd3dGeometry';
import type { FdtdLabConfig, FdtdNtffResult } from '../physics/solvers/fdtdEmitterSolver';

export const FDTD_STORE_CANCEL_COOLDOWN_SEC = 5;
export const FDTD_RESULTS_STORAGE_KEY = 'simuview.fdtdResultsHistory.v1';

export interface FdtdStoreResultsModalProps {
  open: boolean;
  ntff: FdtdNtffResult | null;
  config: FdtdLabConfig;
  engine: 'webgpu-3d' | 'cpu-2d';
  grid: Fdtd3dGridSpec;
  stepCount: number;
  targetLabel?: string;
  onLinkToTarget?: () => void;
  onPushCalibration: () => void;
  onClose: () => void;
}

/**
 * Protected Store Simulation Results Modal.
 *
 * Prevents accidental dismissal (backdrop clicks, Escape key, or tab close)
 * when simulation results have not been stored yet. Attempting to close without
 * storing opens a confirmation menu with a mandatory 5-second cooldown before
 * the "Cancel & Discard" button becomes active.
 */
export function FdtdStoreResultsModal({
  open,
  ntff,
  config,
  engine,
  grid,
  stepCount,
  targetLabel,
  onLinkToTarget,
  onPushCalibration,
  onClose,
}: FdtdStoreResultsModalProps) {
  const [hasStored, setHasStored] = useState(false);
  const [hasPushed, setHasPushed] = useState(false);
  const [hasLinked, setHasLinked] = useState(false);
  const [storedNote, setStoredNote] = useState<string | null>(null);
  const [confirmDiscardOpen, setConfirmDiscardOpen] = useState(false);
  const [cooldownSec, setCooldownSec] = useState(FDTD_STORE_CANCEL_COOLDOWN_SEC);

  // Reset state whenever the modal opens
  useEffect(() => {
    if (!open) return;
    setHasStored(false);
    setHasPushed(false);
    setHasLinked(false);
    setStoredNote(null);
    setConfirmDiscardOpen(false);
    setCooldownSec(FDTD_STORE_CANCEL_COOLDOWN_SEC);
  }, [open]);

  // 5-second cooldown timer for the discard confirmation menu
  useEffect(() => {
    if (!open || !confirmDiscardOpen || cooldownSec <= 0) return;
    const id = window.setInterval(() => {
      setCooldownSec((prev) => (prev <= 1 ? 0 : prev - 1));
    }, 1000);
    return () => window.clearInterval(id);
  }, [open, confirmDiscardOpen, cooldownSec]);

  const requestClose = useCallback(() => {
    if (hasStored) {
      onClose();
      return;
    }
    if (!confirmDiscardOpen) {
      setCooldownSec(FDTD_STORE_CANCEL_COOLDOWN_SEC);
      setConfirmDiscardOpen(true);
    }
  }, [hasStored, confirmDiscardOpen, onClose]);

  // Intercept Escape key so the user cannot accidentally dismiss the store prompt
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        if (hasStored) {
          onClose();
        } else if (!confirmDiscardOpen) {
          setCooldownSec(FDTD_STORE_CANCEL_COOLDOWN_SEC);
          setConfirmDiscardOpen(true);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [open, hasStored, confirmDiscardOpen, onClose]);

  // Warn before accidental tab close / refresh while results are unstored
  useEffect(() => {
    if (!open || hasStored) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [open, hasStored]);

  if (!open) return null;

  const handleDownloadJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      engine,
      structure: config.structure,
      wavelengthNm: config.wavelengthNm,
      grid,
      stepCount,
      metrics: ntff
        ? {
            beamwidth3dBDeg: ntff.beamwidth3dBDeg,
            transmissionFrac: ntff.transmissionFrac,
            reflectionFrac: ntff.reflectionFrac,
            insertionLossDb: -10 * Math.log10(Math.max(1e-6, ntff.transmissionFrac)),
            returnLossDb: ntff.returnLossDb,
            fresnelBenchmark: ntff.fresnelBenchmark ?? null,
            broadbandSpectrum: ntff.broadbandSpectrum ?? null,
            ntff2D: ntff.ntff2D
              ? {
                  azAnglesDeg: ntff.ntff2D.azAnglesDeg,
                  elAnglesDeg: ntff.ntff2D.elAnglesDeg,
                  pattern2D: Array.from(ntff.ntff2D.pattern2D),
                }
              : null,
          }
        : null,
    };
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const filename = `simuview-fdtd-${config.structure}-${stamp}.json`;
    triggerTextDownload(filename, JSON.stringify(payload, null, 2), 'application/json');
    setHasStored(true);
    setConfirmDiscardOpen(false);
    setStoredNote(`Downloaded ${filename} to your Downloads folder.`);
  };

  const saveHistorySnapshot = () => {
    try {
      const storage = globalThis.localStorage;
      if (!storage) return;
      const raw = storage.getItem(FDTD_RESULTS_STORAGE_KEY);
      const existing = raw ? (JSON.parse(raw) as unknown[]) : [];
      const list = Array.isArray(existing) ? existing : [];
      const entry = {
        savedAt: new Date().toISOString(),
        engine,
        structure: config.structure,
        wavelengthNm: config.wavelengthNm,
        grid: `${grid.nx}x${grid.ny}x${grid.nz}`,
        stepCount,
        beamwidth3dBDeg: ntff?.beamwidth3dBDeg ?? null,
        insertionLossDb: ntff ? -10 * Math.log10(Math.max(1e-6, ntff.transmissionFrac)) : null,
        returnLossDb: ntff?.returnLossDb ?? null,
      };
      const next = [entry, ...list].slice(0, 10);
      storage.setItem(FDTD_RESULTS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore history snapshot quota errors cleanly
    }
  };

  const handleSaveToSimulationLibrary = () => {
    if (!ntff) return;
    const engineTag = engine === 'webgpu-3d' ? '3D FDTD' : '2D FDTD';
    const model = buildFdtdLabCompactModel({
      label: `${engineTag} ${config.structure} (${config.wavelengthNm.toFixed(0)} nm)`,
      structure: config.structure,
      engine,
      wavelengthNm: config.wavelengthNm,
      ntff,
      emitterWidthUm: config.emitterWidthUm,
    });
    registerExternalCompactModel(model);
    saveHistorySnapshot();
    setHasStored(true);
    setConfirmDiscardOpen(false);
    setStoredNote(
      `Saved "${model.name}" to Simulation Library — available in 2D/3D inspectors & Import Studio.`,
    );
  };

  const handleSaveAndLink = () => {
    if (!ntff || !onLinkToTarget) return;
    onLinkToTarget();
    saveHistorySnapshot();
    setHasStored(true);
    setHasLinked(true);
    setConfirmDiscardOpen(false);
    setStoredNote(
      `Saved to Simulation Library & linked directly to ${targetLabel ?? 'selected target'}.`,
    );
  };

  const handlePush = () => {
    onPushCalibration();
    setHasPushed(true);
    setStoredNote('Pushed 2D NTFF & loss calibration to TFLN 4×4 OPA and Far-Field.');
  };

  const cooldownProgressPct =
    ((FDTD_STORE_CANCEL_COOLDOWN_SEC - cooldownSec) / FDTD_STORE_CANCEL_COOLDOWN_SEC) * 100;

  return (
    <div
      className="ext-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        // Never close on backdrop click; open discard confirmation if unstored
        if (e.target === e.currentTarget) {
          requestClose();
        }
      }}
    >
      <div
        className="ext-modal-shell plab-confirm-modal plab-store-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="fdtd-store-title"
        data-testid="fdtd-store-modal"
      >
        <div className="ext-modal-header">
          <div className="ext-modal-title-group">
            <Save size={18} className="plab-confirm-icon" />
            <div>
              <h3 id="fdtd-store-title" className="plab-confirm-title">
                Store FDTD Simulation Results
              </h3>
              <p className="ext-modal-sub">
                {engine === 'webgpu-3d' ? '3D WebGPU WGSL' : '2D CPU Fallback'} ·{' '}
                {config.structure} · {stepCount.toLocaleString()} steps
              </p>
            </div>
          </div>
          <button
            type="button"
            className="plab-btn-ghost"
            onClick={requestClose}
            aria-label="Close store results dialog"
            data-testid="fdtd-store-close-x"
          >
            <X size={14} />
          </button>
        </div>

        {ntff && (
          <div className="plab-confirm-grid">
            <div className="plab-confirm-stat">
              <span className="plab-kpi-label">3-dB Beamwidth</span>
              <span className="plab-kpi-val hud-mono">{ntff.beamwidth3dBDeg.toFixed(1)}°</span>
              <span className="plab-kpi-sub hud-mono">λ = {config.wavelengthNm.toFixed(1)} nm</span>
            </div>
            <div className="plab-confirm-stat">
              <span className="plab-kpi-label">Insertion / Return Loss</span>
              <span className="plab-kpi-val hud-mono">
                {(-10 * Math.log10(Math.max(1e-6, ntff.transmissionFrac))).toFixed(2)} dB /{' '}
                {ntff.returnLossDb.toFixed(1)} dB
              </span>
              <span className="plab-kpi-sub hud-mono">
                T = {(ntff.transmissionFrac * 100).toFixed(1)}% · R ={' '}
                {(ntff.reflectionFrac * 100).toFixed(1)}%
              </span>
            </div>
          </div>
        )}

        {storedNote && (
          <div className="plab-store-saved-banner" role="status">
            <CheckCircle2 size={14} />
            <span>{storedNote}</span>
          </div>
        )}

        {!confirmDiscardOpen ? (
          <>
            <div className="plab-confirm-note">
              Active FDTD results live in browser memory and will be lost on reset or page reload
              unless you download or save them below.
            </div>

            <div className="plab-store-actions-grid">
              {onLinkToTarget && targetLabel && (
                <button
                  type="button"
                  className="plab-btn-primary"
                  onClick={handleSaveAndLink}
                  disabled={!ntff || hasLinked}
                  data-testid="fdtd-store-save-and-link"
                >
                  <Link2 size={13} />
                  <span>
                    {hasLinked ? `Linked to ${targetLabel}` : `Save & Link to ${targetLabel}`}
                  </span>
                </button>
              )}

              <button
                type="button"
                className="plab-btn-amber"
                onClick={handleSaveToSimulationLibrary}
                disabled={!ntff}
                data-testid="fdtd-store-save-local"
              >
                <HardDrive size={13} />
                <span>Save to Simulation Library</span>
              </button>

              <button
                type="button"
                className="plab-btn-ghost"
                onClick={handleDownloadJson}
                disabled={!ntff}
                data-testid="fdtd-store-download-json"
              >
                <Download size={13} />
                <span>Download Results (.json)</span>
              </button>

              <button
                type="button"
                className="plab-btn-ghost"
                onClick={handlePush}
                disabled={!ntff || hasPushed}
                data-testid="fdtd-store-push-opa"
              >
                <Radio size={13} />
                <span>{hasPushed ? 'Pushed to TFLN 4×4 & Far-Field' : 'Push to TFLN 4×4 & Far-Field'}</span>
              </button>
            </div>

            <div className="plab-confirm-actions">
              <button
                type="button"
                className="plab-btn-ghost"
                onClick={requestClose}
                data-testid="fdtd-store-cancel-btn"
              >
                <span>{hasStored ? 'Close' : 'Cancel'}</span>
              </button>
            </div>
          </>
        ) : (
          <div
            className="plab-discard-confirm-box"
            role="alertdialog"
            aria-labelledby="fdtd-discard-title"
            data-testid="fdtd-store-discard-confirm"
          >
            <div className="plab-discard-header">
              <ShieldAlert size={18} className="plab-discard-icon" />
              <div>
                <h4 id="fdtd-discard-title" className="plab-discard-title">
                  Discard Unsaved Simulation Results?
                </h4>
                <p className="plab-discard-sub">
                  You have not downloaded or saved these FDTD results yet. Closing now will
                  permanently lose the in-memory simulation data.
                </p>
              </div>
            </div>

            <div className="plab-cooldown-track" aria-hidden="true">
              <div
                className="plab-cooldown-fill"
                style={{ width: `${cooldownProgressPct}%` }}
              />
            </div>

            <div className="plab-confirm-actions">
              <button
                type="button"
                className="plab-btn-primary"
                onClick={() => setConfirmDiscardOpen(false)}
                data-testid="fdtd-store-go-back"
              >
                <AlertTriangle size={13} />
                <span>Go Back &amp; Store Results</span>
              </button>

              <button
                type="button"
                className="plab-btn-danger"
                disabled={cooldownSec > 0}
                onClick={onClose}
                data-testid="fdtd-store-confirm-cancel"
              >
                <span>
                  {cooldownSec > 0 ? `Cancel & Discard (${cooldownSec}s)` : 'Cancel & Discard'}
                </span>
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default FdtdStoreResultsModal;
