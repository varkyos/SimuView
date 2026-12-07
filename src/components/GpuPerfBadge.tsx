import { Cpu } from 'lucide-react';
import type { GpuPerfStats, GpuQualityMode } from '../types/optics';

export interface GpuPerfBadgeProps {
  gpuStats: GpuPerfStats | null;
  qualityMode: GpuQualityMode;
  onQualityModeChange: (mode: GpuQualityMode) => void;
}

const QUALITY_MODES: { id: GpuQualityMode; label: string }[] = [
  { id: 'low', label: 'Low' },
  { id: 'medium', label: 'Medium' },
  { id: 'high', label: 'High' },
  { id: 'ultra', label: 'Ultra' },
];

function getFpsClass(fps: number): string {
  if (fps >= 55) return 'is-fps-good';
  if (fps >= 35) return 'is-fps-warn';
  return 'is-fps-low';
}

export function GpuPerfBadge({
  gpuStats,
  qualityMode,
  onQualityModeChange,
}: GpuPerfBadgeProps) {
  const fps = gpuStats ? Math.round(gpuStats.fps) : null;
  const hasGpuTimer = gpuStats !== null && gpuStats.gpuFrameMs !== null;
  const frameMsText = gpuStats
    ? hasGpuTimer
      ? `${gpuStats.gpuFrameMs!.toFixed(1)} ms GPU`
      : `${gpuStats.cpuFrameMs.toFixed(1)} ms CPU`
    : '— ms';

  const drawCallsText = gpuStats ? `${gpuStats.drawCalls} DC` : '— DC';
  const scaleText = gpuStats ? `${gpuStats.pixelRatio.toFixed(2)}×` : '—×';

  return (
    <div
      className="hud-glass hud-gpu-badge"
      aria-label="GPU performance telemetry and quality mode"
    >
      <div className="hud-gpu-metrics hud-mono">
        <span className="hud-gpu-icon-wrap" aria-hidden="true">
          <Cpu size={12} strokeWidth={2.2} />
        </span>
        <span className={`hud-gpu-fps${fps !== null ? ` ${getFpsClass(fps)}` : ''}`}>
          {fps !== null ? `${fps} FPS` : '-- FPS'}
        </span>
        <span className="hud-gpu-sep" aria-hidden="true">·</span>
        <span className="hud-gpu-stat" title={hasGpuTimer ? 'Hardware WebGL2 GPU frame time' : 'CPU frame time'}>
          {frameMsText}
        </span>
        <span className="hud-gpu-sep" aria-hidden="true">·</span>
        <span className="hud-gpu-stat" title="WebGL draw calls per frame">
          {drawCallsText}
        </span>
        <span className="hud-gpu-sep" aria-hidden="true">·</span>
        <span className="hud-gpu-stat" title="Dynamic Resolution Scaling pixel ratio">
          {scaleText}
        </span>
      </div>

      <div className="hud-gpu-quality" role="group" aria-label="GPU quality mode">
        {QUALITY_MODES.map((m) => {
          const isActive = qualityMode === m.id;
          return (
            <button
              key={m.id}
              type="button"
              className={`hud-gpu-qbtn${isActive ? ' is-active' : ''}`}
              onClick={() => onQualityModeChange(m.id)}
              aria-pressed={isActive}
            >
              {m.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export default GpuPerfBadge;
