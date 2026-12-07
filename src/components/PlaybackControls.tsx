import type { ChangeEvent } from 'react';
import { Pause, Play, Radio, Sparkles, Tag } from 'lucide-react';

export interface PlaybackControlsProps {
  isPlaying: boolean;
  flowSpeed: number;
  showLabels: boolean;
  showLobeShell?: boolean;
  showPhaseFronts?: boolean;
  embedded?: boolean;
  onTogglePlay: () => void;
  onFlowSpeedChange: (speed: number) => void;
  onToggleLabels: () => void;
  onToggleLobeShell?: () => void;
  onTogglePhaseFronts?: () => void;
}

const MIN_SPEED = 0.2;
const MAX_SPEED = 3.0;
const SPEED_STEP = 0.1;

export function PlaybackControls({
  isPlaying,
  flowSpeed,
  showLabels,
  showLobeShell,
  showPhaseFronts,
  embedded = false,
  onTogglePlay,
  onFlowSpeedChange,
  onToggleLabels,
  onToggleLobeShell,
  onTogglePhaseFronts,
}: PlaybackControlsProps) {
  const clampedSpeed = Math.min(MAX_SPEED, Math.max(MIN_SPEED, flowSpeed));
  const fillPercent = ((clampedSpeed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)) * 100;

  const handleSpeedChange = (event: ChangeEvent<HTMLInputElement>) => {
    const parsed = Number.parseFloat(event.target.value);
    if (!Number.isNaN(parsed)) {
      onFlowSpeedChange(parsed);
    }
  };

  return (
    <div
      className={embedded ? 'hud-playback-embedded' : 'hud-glass hud-controls-panel'}
      aria-label="Beam animation and display controls"
    >
      <div className="hud-playback-row">
        <button
          type="button"
          className={`hud-play-btn${isPlaying ? ' is-playing' : ''}`}
          onClick={onTogglePlay}
          aria-pressed={isPlaying}
        >
          {isPlaying ? (
            <>
              <Pause size={13} strokeWidth={2.25} aria-hidden="true" />
              <span>Pause Flow</span>
            </>
          ) : (
            <>
              <Play size={13} strokeWidth={2.25} aria-hidden="true" />
              <span>Play Flow</span>
            </>
          )}
        </button>

        <span className={`hud-state-badge hud-mono${isPlaying ? ' is-active' : ''}`}>
          {isPlaying ? 'LIVE' : 'PAUSED'}
        </span>
      </div>

      <div className="hud-slider-group">
        <div className="hud-slider-header">
          <label htmlFor="simuview-flow-speed">Flow Speed</label>
          <span className="hud-slider-value hud-mono hud-accent-ir">
            {clampedSpeed.toFixed(1)}×
          </span>
        </div>

        <input
          id="simuview-flow-speed"
          type="range"
          className="hud-slider"
          min={MIN_SPEED}
          max={MAX_SPEED}
          step={SPEED_STEP}
          value={clampedSpeed}
          onChange={handleSpeedChange}
          aria-valuetext={`${clampedSpeed.toFixed(1)}x speed`}
          style={{
            background: `linear-gradient(90deg, #ff3b7f 0%, #ff5e3a ${fillPercent}%, rgba(148, 163, 184, 0.24) ${fillPercent}%)`,
          }}
        />
      </div>

      <div className="hud-toggles-stack">
        <button
          type="button"
          role="switch"
          aria-checked={showLabels}
          className="hud-toggle-row"
          onClick={onToggleLabels}
        >
          <span className="hud-toggle-label">
            <Tag size={13} strokeWidth={2} aria-hidden="true" />
            <span>3D Component Labels</span>
          </span>
          <span className={`hud-switch${showLabels ? ' is-on' : ''}`} aria-hidden="true">
            <span className="hud-switch-knob" />
          </span>
        </button>

        {typeof showLobeShell === 'boolean' && onToggleLobeShell && (
          <button
            type="button"
            role="switch"
            aria-checked={showLobeShell}
            className="hud-toggle-row"
            onClick={onToggleLobeShell}
          >
            <span className="hud-toggle-label">
              <Sparkles size={13} strokeWidth={2} aria-hidden="true" />
              <span>3D Radiation Lobe Shell</span>
            </span>
            <span className={`hud-switch${showLobeShell ? ' is-on' : ''}`} aria-hidden="true">
              <span className="hud-switch-knob" />
            </span>
          </button>
        )}

        {typeof showPhaseFronts === 'boolean' && onTogglePhaseFronts && (
          <button
            type="button"
            role="switch"
            aria-checked={showPhaseFronts}
            className="hud-toggle-row"
            onClick={onTogglePhaseFronts}
          >
            <span className="hud-toggle-label">
              <Radio size={13} strokeWidth={2} aria-hidden="true" />
              <span>Phase Wavefronts</span>
            </span>
            <span className={`hud-switch${showPhaseFronts ? ' is-on' : ''}`} aria-hidden="true">
              <span className="hud-switch-knob" />
            </span>
          </button>
        )}
      </div>
    </div>
  );
}

export default PlaybackControls;
