import { useEffect, useRef, useState } from 'react';
import { Cpu, Info, Loader2, Settings, X } from 'lucide-react';
import type {
  GpuAdapterOption,
  GpuPerfStats,
  GpuQualityMode,
  GpuSelectionId,
  MaxFrameRate,
} from '../types/optics';

export interface SettingsMenuProps {
  gpuStats: GpuPerfStats | null;
  gpuSelection: GpuSelectionId;
  isSwitchingGpu: boolean;
  qualityMode: GpuQualityMode;
  maxFps: MaxFrameRate;
  onSelectGpu: (id: GpuSelectionId) => void;
  onQualityModeChange: (mode: GpuQualityMode) => void;
  onMaxFpsChange: (fps: MaxFrameRate) => void;
}

const QUALITY_MODES: { id: GpuQualityMode; label: string; hint: string }[] = [
  { id: 'low', label: 'Low', hint: '0.75× · MSAA Off · No Shadows' },
  { id: 'medium', label: 'Medium', hint: '1.0× · Low AA · Soft Shadows' },
  { id: 'high', label: 'High', hint: '1.5× · 2×/4× MSAA · Crisp Shadows' },
  { id: 'ultra', label: 'Ultra', hint: '2.0× · 4× MSAA · Max Fidelity' },
];

const MAX_FPS_OPTIONS: { value: MaxFrameRate; label: string }[] = [
  { value: 15, label: '15 FPS' },
  { value: 30, label: '30 FPS' },
  { value: 60, label: '60 FPS' },
];

function getFpsHealthClass(fps: number | null, maxFps: MaxFrameRate): string {
  if (fps === null) return '';
  if (fps >= maxFps * 0.85) return 'is-fps-good';
  if (fps >= maxFps * 0.6) return 'is-fps-warn';
  return 'is-fps-low';
}

function formatTriangles(tris: number): string {
  if (tris >= 1_000_000) return `${(tris / 1_000_000).toFixed(2)}M`;
  if (tris >= 1_000) return `${(tris / 1_000).toFixed(1)}k`;
  return String(tris);
}

function formatAdapterOptionLabel(opt: GpuAdapterOption): string {
  if (opt.label.includes(`(${opt.backend}`)) {
    return opt.label;
  }
  if (opt.backend === 'WebGPU') {
    const pref =
      opt.powerPreference === 'high-performance'
        ? 'High Perf'
        : opt.powerPreference === 'low-power'
          ? 'Low Power'
          : 'Default';
    return `${opt.label} (WebGPU · ${pref})`;
  }
  return `${opt.label} (WebGL2)`;
}

export function SettingsMenu({
  gpuStats,
  gpuSelection,
  isSwitchingGpu,
  qualityMode,
  maxFps,
  onSelectGpu,
  onQualityModeChange,
  onMaxFpsChange,
}: SettingsMenuProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [showMiniFps, setShowMiniFps] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;

    const handlePointerDown = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setIsOpen(false);
      }
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setIsOpen(false);
      }
    };

    window.addEventListener('mousedown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('mousedown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen]);

  const fps = gpuStats ? Math.round(gpuStats.fps) : null;
  const fpsClass = getFpsHealthClass(fps, maxFps);
  const hasGpuTimer = gpuStats !== null && gpuStats.gpuFrameMs !== null;
  const frameMs = gpuStats
    ? hasGpuTimer
      ? `${gpuStats.gpuFrameMs!.toFixed(1)} ms`
      : `${gpuStats.cpuFrameMs.toFixed(1)} ms`
    : '—';
  const frameMsLabel = hasGpuTimer ? 'GPU Time' : 'Frame Time';

  const activeQualityMeta =
    QUALITY_MODES.find((m) => m.id === qualityMode) ?? QUALITY_MODES[2];

  const availableGpus = gpuStats?.availableGpus ?? [];
  const showIntegratedTip =
    gpuStats !== null &&
    !gpuStats.isDiscreteGpu &&
    /intel|uhd|iris|radeon\(tm\) graphics|integrated|apple/i.test(
      gpuStats.activeGpuName
    );

  return (
    <div ref={containerRef} className="hud-settings-anchor">
      <div className="hud-settings-trigger-row">
        <button
          type="button"
          className={`hud-glass hud-gear-btn${isOpen ? ' is-open' : ''}`}
          onClick={() => setIsOpen((prev) => !prev)}
          aria-expanded={isOpen}
          aria-haspopup="dialog"
          aria-label="Engine and GPU settings"
          title="Engine & GPU Settings"
        >
          <Settings
            size={17}
            strokeWidth={2}
            className="hud-gear-icon"
            aria-hidden="true"
          />
          <span
            className={`hud-gear-dot${fpsClass ? ` ${fpsClass}` : ''}`}
            aria-hidden="true"
          />
        </button>

        {showMiniFps && (
          <div className="hud-glass hud-mini-fps-pill hud-mono" aria-label="Mini FPS readout">
            <span className={`hud-gpu-fps${fpsClass ? ` ${fpsClass}` : ''}`}>
              {fps !== null ? `${fps} FPS` : '-- FPS'}
            </span>
            <span className="hud-gpu-sep" aria-hidden="true">·</span>
            <span className="hud-gpu-stat">{frameMs}</span>
            <span className="hud-gpu-sep" aria-hidden="true">·</span>
            <span className="hud-gpu-stat">
              {gpuStats?.rendererBackend.startsWith('WebGPU') ? 'WebGPU' : 'WebGL2'}
            </span>
          </div>
        )}
      </div>

      {isOpen && (
        <div
          className="hud-glass hud-settings-popover"
          role="dialog"
          aria-label="Engine and GPU Settings"
        >
          {/* Header */}
          <div className="hud-settings-header">
            <div className="hud-settings-title-wrap">
              <Cpu size={14} strokeWidth={2.2} className="hud-accent-cyan" aria-hidden="true" />
              <span className="hud-settings-title">Engine &amp; GPU Settings</span>
            </div>
            <button
              type="button"
              className="hud-icon-btn hud-icon-only"
              onClick={() => setIsOpen(false)}
              aria-label="Close settings menu"
              title="Close"
            >
              <X size={14} strokeWidth={2.2} aria-hidden="true" />
            </button>
          </div>

          <div className="hud-settings-body">
            {/* Graphics Processor Selector */}
            <div className="hud-settings-section">
              <div className="hud-settings-label-row">
                <label htmlFor="simuview-gpu-select" className="hud-settings-label">
                  Graphics Processor (GPU)
                </label>
                {isSwitchingGpu && (
                  <span className="hud-switching-pill hud-mono">
                    <Loader2 size={11} className="hud-spin" aria-hidden="true" />
                    Switching GPU…
                  </span>
                )}
              </div>

              <select
                id="simuview-gpu-select"
                className="hud-gpu-select"
                value={gpuSelection}
                disabled={isSwitchingGpu}
                onChange={(e) => onSelectGpu(e.target.value as GpuSelectionId)}
              >
                <option value="auto">
                  Auto (Best) — {gpuStats?.bestGpuName ?? 'Detecting...'}
                </option>
                {availableGpus.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {formatAdapterOptionLabel(opt)}
                  </option>
                ))}
              </select>

              {/* Active Hardware Card */}
              <div className="hud-hw-card">
                <div className="hud-hw-row">
                  <span className="hud-hw-key">Active GPU</span>
                  <div className="hud-hw-val-wrap">
                    <span
                      className="hud-hw-val hud-mono"
                      title={gpuStats?.activeGpuName ?? 'Detecting...'}
                    >
                      {gpuStats?.activeGpuName ?? 'Detecting...'}
                    </span>
                    {gpuStats && (
                      <span
                        className={`hud-hw-badge hud-mono${
                          gpuStats.isDiscreteGpu ? ' is-discrete' : ''
                        }`}
                      >
                        {gpuStats.isDiscreteGpu ? 'Discrete' : 'Integrated'}
                      </span>
                    )}
                  </div>
                </div>

                <div className="hud-hw-subgrid">
                  <div className="hud-hw-subitem">
                    <span className="hud-hw-key">Graphics API</span>
                    <span className="hud-hw-subval hud-mono">
                      {gpuStats?.rendererBackend ?? 'Initializing…'}
                    </span>
                  </div>
                  <div className="hud-hw-subitem">
                    <span className="hud-hw-key">Compute</span>
                    <span
                      className={`hud-hw-subval hud-mono${
                        gpuStats?.webgpuComputeAvailable ? ' hud-accent-emerald' : ''
                      }`}
                    >
                      {gpuStats?.webgpuComputeAvailable ? 'WGSL GPU' : 'Fast CPU'}
                    </span>
                  </div>
                </div>
              </div>

              {showIntegratedTip && (
                <div className="hud-hw-tip">
                  <Info size={12} strokeWidth={2} className="hud-hw-tip-icon" aria-hidden="true" />
                  <span>
                    Only an integrated GPU was exposed by Chrome. On Windows laptops, setting Chrome
                    to High Performance in Windows Settings → Display → Graphics unlocks your
                    discrete GPU.
                  </span>
                </div>
              )}
            </div>

            <div className="hud-divider" />

            {/* Render Quality */}
            <div className="hud-settings-section">
              <div className="hud-settings-label-row">
                <span className="hud-settings-label">Render Quality</span>
                <span className="hud-settings-scale hud-mono">
                  {gpuStats ? `${gpuStats.pixelRatio.toFixed(2)}×` : '—×'}
                </span>
              </div>

              <div className="hud-gpu-quality hud-gpu-quality-4" role="group" aria-label="Render quality tier">
                {QUALITY_MODES.map((m) => {
                  const isActive = qualityMode === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className={`hud-gpu-qbtn${isActive ? ' is-active' : ''}`}
                      onClick={() => onQualityModeChange(m.id)}
                      aria-pressed={isActive}
                      title={m.hint}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
              <div className="hud-quality-hint hud-mono">{activeQualityMeta.hint}</div>
            </div>

            {/* Max Frame Rate */}
            <div className="hud-settings-section">
              <div className="hud-settings-label-row">
                <span className="hud-settings-label">Max Frame Rate</span>
                <span className="hud-settings-scale hud-mono">{maxFps} FPS Cap</span>
              </div>

              <div className="hud-gpu-quality" role="group" aria-label="Maximum frame rate cap">
                {MAX_FPS_OPTIONS.map((opt) => {
                  const isActive = maxFps === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      className={`hud-gpu-qbtn${isActive ? ' is-active' : ''}`}
                      onClick={() => onMaxFpsChange(opt.value)}
                      aria-pressed={isActive}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="hud-divider" />

            {/* Live Engine Telemetry (2x2 Grid) */}
            <div className="hud-settings-section">
              <span className="hud-settings-label">Live Engine Telemetry</span>
              <div className="hud-metrics-grid">
                <div className="hud-metric-tile">
                  <span className="hud-metric-label">FPS</span>
                  <span
                    className={`hud-metric-val hud-mono${fpsClass ? ` hud-gpu-fps ${fpsClass}` : ''}`}
                  >
                    {fps !== null ? `${fps}` : '—'}
                  </span>
                </div>
                <div className="hud-metric-tile">
                  <span className="hud-metric-label">{frameMsLabel}</span>
                  <span className="hud-metric-val hud-mono">{frameMs}</span>
                </div>
                <div className="hud-metric-tile">
                  <span className="hud-metric-label">Draw Calls</span>
                  <span className="hud-metric-val hud-mono">
                    {gpuStats ? gpuStats.drawCalls : '—'}
                  </span>
                </div>
                <div className="hud-metric-tile">
                  <span className="hud-metric-label">Triangles</span>
                  <span className="hud-metric-val hud-mono">
                    {gpuStats ? formatTriangles(gpuStats.triangles) : '—'}
                  </span>
                </div>
              </div>
            </div>

            <div className="hud-divider" />

            {/* Optional Mini FPS Badge Toggle */}
            <button
              type="button"
              role="switch"
              aria-checked={showMiniFps}
              className="hud-toggle-row"
              onClick={() => setShowMiniFps((prev) => !prev)}
            >
              <span className="hud-toggle-label">Show mini FPS badge</span>
              <span className={`hud-switch${showMiniFps ? ' is-on' : ''}`} aria-hidden="true">
                <span className="hud-switch-knob" />
              </span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default SettingsMenu;
