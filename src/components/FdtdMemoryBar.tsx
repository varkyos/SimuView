import { AlertTriangle, Cpu, HardDrive, ShieldAlert, Wrench } from 'lucide-react';
import {
  formatBytes,
  type Fdtd3dMemoryEstimate,
} from '../physics/solvers/webgpuFdtdContext';

export interface FdtdMemoryBarProps {
  estimate: Fdtd3dMemoryEstimate;
  webgpuAvailable: boolean;
  adapterName: string;
  onAutoFit: () => void;
}

/**
 * Live Pre-Flight GPU VRAM & System RAM Footprint Bar for the 3D WebGPU FDTD panel.
 *
 * Enforces explicit visual + textual guardrails:
 *  - OK (emerald/cyan): single buffer under device limits & VRAM <= threshold
 *  - CONFIRM (amber): VRAM > 512 MB (or user threshold) -> triggers confirmation modal on Run
 *  - BLOCKED (red): Single Largest Buffer > maxStorageBufferBindingSize or maxBufferSize
 *    -> disables Run and provides 1-click "Auto-Fit Grid to GPU"
 */
export function FdtdMemoryBar({
  estimate,
  webgpuAvailable,
  adapterName,
  onAutoFit,
}: FdtdMemoryBarProps) {
  const singleRatio = Math.min(
    1,
    estimate.singleLargestBufferBytes / Math.max(1, estimate.effectiveSingleBufferLimitBytes),
  );
  const vramBarCeilingBytes = Math.max(
    estimate.confirmThresholdMb * 1024 * 1024 * 2,
    estimate.totalVramBytes,
  );
  const vramRatio = Math.min(1, estimate.totalVramBytes / Math.max(1, vramBarCeilingBytes));
  const thresholdMarkerPct = Math.min(
    96,
    ((estimate.confirmThresholdMb * 1024 * 1024) / Math.max(1, vramBarCeilingBytes)) * 100,
  );

  const statusText =
    estimate.status === 'blocked'
      ? 'BLOCKED · EXCEEDS GPU LIMIT'
      : estimate.status === 'confirm'
        ? `CONFIRM · >${estimate.confirmThresholdMb} MB VRAM`
        : 'SAFE · WITHIN GPU LIMITS';

  return (
    <div
      className={`plab-card plab-mem-card is-${estimate.status}`}
      data-testid="fdtd-memory-bar"
      data-status={estimate.status}
    >
      <div className="plab-mem-head">
        <span className="plab-card-label">
          <HardDrive size={11} style={{ marginRight: 5, verticalAlign: -1 }} />
          VRAM &amp; Storage
        </span>
        <span className={`plab-mem-state hud-mono is-${estimate.status}`}>
          {statusText}
        </span>
      </div>

      <div className="plab-mem-adapter hud-mono" title={adapterName}>
        <Cpu size={11} />
        <span>
          {webgpuAvailable ? adapterName : 'WebGPU Unavailable · CPU 2D Fallback Active'}
        </span>
      </div>

      {/* Largest Single GPUBuffer vs Device Limit */}
      <div className="plab-mem-metric">
        <div className="plab-mem-row">
          <span>Largest Buffer (1 field, f32)</span>
          <span className="hud-mono">
            {formatBytes(estimate.singleLargestBufferBytes)} /{' '}
            {formatBytes(estimate.effectiveSingleBufferLimitBytes)}
          </span>
        </div>
        <div className="plab-mem-track">
          <div
            className={`plab-mem-fill is-${estimate.status === 'blocked' ? 'blocked' : singleRatio > 0.85 ? 'confirm' : 'ok'}`}
            style={{ width: `${Math.max(2, singleRatio * 100)}%` }}
          />
        </div>
      </div>

      {/* Total Estimated GPU VRAM */}
      <div className="plab-mem-metric">
        <div className="plab-mem-row">
          <span>
            Estimated GPU VRAM
            {estimate.freqCount > 1 ? ` (${estimate.freqCount}-λ DFT)` : ''}
          </span>
          <span className="hud-mono">
            {formatBytes(estimate.totalVramBytes)}
          </span>
        </div>
        <div className="plab-mem-track">
          <div
            className={`plab-mem-fill is-${estimate.status}`}
            style={{ width: `${Math.max(2, vramRatio * 100)}%` }}
          />
          <div
            className="plab-mem-marker"
            style={{ left: `${thresholdMarkerPct}%` }}
            title={`Confirmation threshold: ${estimate.confirmThresholdMb} MB`}
          />
        </div>
      </div>

      {/* Breakdown & System RAM / Export Storage */}
      <div className="plab-mem-grid hud-mono">
        <div>
          <span className="plab-mem-k">System RAM</span>
          <span className="plab-mem-v">{formatBytes(estimate.estimatedSystemRamBytes)}</span>
        </div>
        <div>
          <span className="plab-mem-k">
            {estimate.adeMetalBuffersBytes > 0 ? 'ADE Metal + DFT' : 'DFT Planes'}
          </span>
          <span className="plab-mem-v">
            {formatBytes(estimate.dftBuffersBytes + estimate.adeMetalBuffersBytes)}
          </span>
        </div>
        <div>
          <span className="plab-mem-k">Grid Cells</span>
          <span className="plab-mem-v">
            {(estimate.totalCells / 1e6).toFixed(2)}M
          </span>
        </div>
        <div>
          <span className="plab-mem-k">Est. 1k Steps</span>
          <span className="plab-mem-v">
            {estimate.estimatedRunDurationSec < 1
              ? `${(estimate.estimatedRunDurationSec * 1000).toFixed(0)} ms`
              : `${estimate.estimatedRunDurationSec.toFixed(1)} s`}
          </span>
        </div>
      </div>

      {/* Hard Block (Red): Single Largest Buffer > GPU Limit */}
      {estimate.status === 'blocked' && (
        <div className="plab-mem-alert is-blocked" role="alert">
          <div className="plab-mem-alert-text">
            <ShieldAlert size={13} />
            <span>
              Single buffer ({formatBytes(estimate.singleLargestBufferBytes)}) exceeds{' '}
              <strong className="hud-mono">{estimate.exceededLimitName}</strong> (
              {formatBytes(estimate.exceededLimitBytes ?? estimate.effectiveSingleBufferLimitBytes)}
              ). Run disabled to prevent GPU driver reset.
            </span>
          </div>
          <button
            type="button"
            className="plab-btn-autofit"
            onClick={onAutoFit}
            data-testid="fdtd-autofit-btn"
          >
            <Wrench size={12} />
            <span>Auto-Fit Grid to GPU</span>
          </button>
        </div>
      )}

      {/* Confirmation Notice (Amber): VRAM > 512 MB */}
      {estimate.status === 'confirm' && (
        <div className="plab-mem-alert is-confirm">
          <div className="plab-mem-alert-text">
            <AlertTriangle size={13} />
            <span>
              Requires <strong>{formatBytes(estimate.totalVramBytes)} VRAM</strong> (&gt;
              {estimate.confirmThresholdMb} MB threshold). Confirmation prompt will appear before
              allocating GPU memory.
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

export default FdtdMemoryBar;
