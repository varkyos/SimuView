import { AlertTriangle, Cpu, HardDrive, Play, SlidersHorizontal, X } from 'lucide-react';
import {
  formatBytes,
  type Fdtd3dMemoryEstimate,
} from '../physics/solvers/webgpuFdtdContext';

export interface FdtdConfirmModalProps {
  open: boolean;
  estimate: Fdtd3dMemoryEstimate;
  safePresetDims: { nx: number; ny: number; nz: number };
  onProceed: () => void;
  onAutoDownscale: () => void;
  onCancel: () => void;
}

/**
 * Amber Pre-Flight Confirmation Modal displayed whenever a 3D FDTD run exceeds
 * the configured VRAM safety threshold (default 512 MB).
 */
export function FdtdConfirmModal({
  open,
  estimate,
  safePresetDims,
  onProceed,
  onAutoDownscale,
  onCancel,
}: FdtdConfirmModalProps) {
  if (!open) return null;

  return (
    <div
      className="ext-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onCancel();
      }}
    >
      <div
        className="ext-modal-shell plab-confirm-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="fdtd-confirm-title"
        data-testid="fdtd-confirm-modal"
      >
        <div className="ext-modal-header">
          <div className="ext-modal-title-group">
            <AlertTriangle size={18} className="plab-confirm-icon" />
            <div>
              <h3 id="fdtd-confirm-title" className="plab-confirm-title">
                High GPU VRAM Allocation Pre-Flight Check
              </h3>
              <p className="ext-modal-sub">
                Grid {estimate.nx} × {estimate.ny} × {estimate.nz} (
                {(estimate.totalCells / 1e6).toFixed(2)}M Yee cells) exceeds the{' '}
                {estimate.confirmThresholdMb} MB VRAM safety threshold.
              </p>
            </div>
          </div>
          <button
            type="button"
            className="plab-btn-ghost"
            onClick={onCancel}
            aria-label="Close confirmation dialog"
          >
            <X size={14} />
          </button>
        </div>

        <div className="plab-confirm-grid">
          <div className="plab-confirm-stat is-amber">
            <span className="plab-kpi-label">Total GPU VRAM to Allocate</span>
            <span className="plab-kpi-val hud-mono">
              {formatBytes(estimate.totalVramBytes)} VRAM
            </span>
            <span className="plab-kpi-sub hud-mono">
              6 Fields ({formatBytes(estimate.fieldBuffersBytes)}) + Mat (
              {formatBytes(estimate.materialBuffersBytes)}) + CPML (
              {formatBytes(estimate.cpmlBuffersBytes)})
            </span>
          </div>

          <div className="plab-confirm-stat">
            <span className="plab-kpi-label">Peak Single Buffer vs. Limit</span>
            <span className="plab-kpi-val hud-mono">
              {formatBytes(estimate.singleLargestBufferBytes)}
            </span>
            <span className="plab-kpi-sub hud-mono">
              Browser ceiling: {formatBytes(estimate.effectiveSingleBufferLimitBytes)} (
              {(
                (estimate.singleLargestBufferBytes /
                  Math.max(1, estimate.effectiveSingleBufferLimitBytes)) *
                100
              ).toFixed(1)}
              % used)
            </span>
          </div>

          <div className="plab-confirm-stat">
            <span className="plab-kpi-label">
              <HardDrive size={11} style={{ marginRight: 4, verticalAlign: -1 }} />
              System RAM &amp; Export Storage
            </span>
            <span className="plab-kpi-val hud-mono">
              {formatBytes(estimate.estimatedSystemRamBytes)}
            </span>
            <span className="plab-kpi-sub hud-mono">
              Voxelization staging + {formatBytes(estimate.estimatedExportBytes)} DFT/NTFF export
            </span>
          </div>

          <div className="plab-confirm-stat">
            <span className="plab-kpi-label">
              <Cpu size={11} style={{ marginRight: 4, verticalAlign: -1 }} />
              Estimated Throughput &amp; Duration
            </span>
            <span className="plab-kpi-val hud-mono">
              {estimate.estimatedRunDurationSec.toFixed(1)} s / 1,000 steps
            </span>
            <span className="plab-kpi-sub hud-mono">
              ~{estimate.estimatedStepMs.toFixed(2)} ms/step ·{' '}
              {estimate.estimatedThroughputMCellsPerSec} Mcells/s est.
            </span>
          </div>
        </div>

        <div className="plab-confirm-note">
          All previous GPUBuffers will be explicitly destroyed before allocation. The on-GPU
          field-energy stability guard samples every 200 steps and automatically frees VRAM if
          numerical divergence occurs.
        </div>

        <div className="plab-confirm-actions">
          <button
            type="button"
            className="plab-btn-ghost"
            onClick={onCancel}
            data-testid="fdtd-confirm-cancel"
          >
            <span>Cancel</span>
          </button>
          <button
            type="button"
            className="plab-btn-amber"
            onClick={onAutoDownscale}
            data-testid="fdtd-confirm-downscale"
          >
            <SlidersHorizontal size={13} />
            <span>
              Auto-Downscale to Safe Preset ({estimate.confirmThresholdMb} MB ·{' '}
              {safePresetDims.nx}×{safePresetDims.ny}×{safePresetDims.nz})
            </span>
          </button>
          <button
            type="button"
            className="plab-btn-primary"
            onClick={onProceed}
            data-testid="fdtd-confirm-proceed"
          >
            <Play size={13} />
            <span>Proceed Anyway</span>
          </button>
        </div>
      </div>
    </div>
  );
}

export default FdtdConfirmModal;
