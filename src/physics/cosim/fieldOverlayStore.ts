/**
 * Live 2D Simulation Field Overlay Store.
 *
 * Lightweight pub/sub store bridging Physics Lab solvers (2.5D BPM MMI field,
 * 2D FDE cross-section mode, 2D/3D FDTD E_z / |E|^2 slices) directly into the
 * 3D Three.js optical bench (`DataTexture` field overlays on chip components)
 * without forcing React state churn on every FDTD frame.
 */
import type { OpticalPolarization } from '../materials/materialLibrary';

export type FieldOverlaySource = 'bpm-mmi' | 'fde-mode' | 'fdtd-slice';

export type FieldOverlaySurface =
  | 'mmi-tree'
  | 'waveguide-cross-section'
  | 'emitter-facet'
  | 'full-die-xy';

export interface FieldOverlay2D {
  id: string;
  source: FieldOverlaySource;
  targetSurface: FieldOverlaySurface;
  width: number;
  height: number;
  /** Normalized intensity |E|^2 in [0, 1], length = width * height, row-major. */
  intensity: Float32Array;
  /** Optional signed real field Re(E) in [-1, 1] or phase in [-pi, pi], length = width * height. */
  signedFieldOrPhase?: Float32Array;
  wavelengthNm: number;
  nEff: number;
  polarization: OpticalPolarization;
  timestamp: number;
}

const overlaysBySurface = new Map<FieldOverlaySurface, FieldOverlay2D>();
const listeners = new Set<() => void>();
let overlayVersion = 0;

function notifyOverlays(): void {
  overlayVersion += 1;
  for (const cb of listeners) cb();
}

export function getFieldOverlayVersion(): number {
  return overlayVersion;
}

export function subscribeFieldOverlays(cb: () => void): () => void {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}

export function publishFieldOverlay(overlay: FieldOverlay2D): void {
  overlaysBySurface.set(overlay.targetSurface, overlay);
  notifyOverlays();
}

export function getFieldOverlay(surface: FieldOverlaySurface): FieldOverlay2D | null {
  return overlaysBySurface.get(surface) ?? null;
}

export function getAllFieldOverlays(): FieldOverlay2D[] {
  return Array.from(overlaysBySurface.values());
}

export function clearFieldOverlays(): void {
  if (overlaysBySurface.size === 0) return;
  overlaysBySurface.clear();
  notifyOverlays();
}
