import type { PhysicsMode, SpatialModeType } from '../physics/primitives';
import type { CircuitSolverResult, WaterfallStage } from '../physics/solver/circuitSolver';

export type CameraPresetId =
  | 'overview'
  | 'chip-closeup'
  | 'target-closeup'
  | 'top-down';

export type LightSegmentId =
  | 'laserToPort'
  | 'inputFiber'
  | 'waveguide'
  | 'outputFiber'
  | 'portToDetector';

export type OutputMode = 'opa' | 'photodetector';

export type OpaTopology = 'linear' | '2d';

export type OpaScanMode = 'manual' | 'sweep-1d' | 'raster-2d' | 'lissajous';

export interface OpticalParams {
  outputMode: OutputMode;
  physicsMode: PhysicsMode;
  laserPowerMw: number;
  wavelengthNm: number;
  laserMode: SpatialModeType;
  laserLinewidthMhz: number;
  polarizerAngleDeg: number;
  alignmentDxUm: number;
  alignmentDyUm: number;
  alignmentGapZUm: number;
  phaseShiftRad: number;
  opaTopology: OpaTopology;
  emitterCountZ: number;
  emitterCountY: number;
  emitterPitchUm: number;
  steerAzimuthDeg: number;
  steerElevationDeg: number;
  scanMode: OpaScanMode;
  showLobeShell: boolean;
  showPhaseFronts: boolean;
}

export interface GratingLobeInfo {
  orderZ: number;
  orderY: number;
  azimuthDeg: number;
  elevationDeg: number;
  relativePower: number;
}

export interface OpaMetrics {
  effectiveCountZ: number;
  effectiveCountY: number;
  totalEmitters: number;
  pitchLambdaRatio: number;
  isAliasingFree: boolean;
  phaseStepZRad: number;
  phaseStepYRad: number;
  fwhmAzimuthDeg: number;
  fwhmElevationDeg: number;
  gratingLobeFreeFovDeg: number;
  directivityDbi: number;
  gratingLobes: GratingLobeInfo[];
}

export interface OpticalTelemetry {
  segmentIntensities: Record<LightSegmentId, number>;
  segmentPowerMw: Record<LightSegmentId, number>;
  segmentPowerDbm: Record<LightSegmentId, number>;
  polarizerTransmission: number;
  detectedPowerMw: number;
  detectedPowerDbm: number;
  opa: OpaMetrics;
  solverResult?: CircuitSolverResult;
  waterfall?: WaterfallStage[];
}

export interface LightSegmentConfig {
  id: LightSegmentId;
  label: string;
  /** Normalized optical transmission intensity in [0, 1]. Default 1.0 for ideal lossless mode. */
  intensity: number;
  /** Visual beam/core radius in scene units (1 unit = 10 mm). */
  radius: number;
  /** Control points along the segment in world coordinates [x, y, z]. */
  points: [number, number, number][];
  /** True for Catmull-Rom curved fiber paths, false for straight free-space/waveguide segments. */
  isCurved: boolean;
}

export interface SimuViewState {
  isPlaying: boolean;
  flowSpeed: number;
  showLabels: boolean;
  activePreset: CameraPresetId;
  params: OpticalParams;
}

export interface ComponentLabelInfo {
  id: string;
  text: string;
  partNumber?: string;
  position: [number, number, number];
  /** If omitted, label is shown in all output modes. */
  modes?: OutputMode[];
}

export interface ThorlabsPartManifestEntry {
  id: string;
  name: string;
  partNumber: string;
  category: string;
  modelPath: string;
}

export interface CameraPresetConfig {
  id: CameraPresetId;
  label: string;
  position: [number, number, number];
  target: [number, number, number];
}

export type GpuQualityMode = 'low' | 'medium' | 'high' | 'ultra';

export type MaxFrameRate = 15 | 30 | 60;

export type GpuSelectionId = 'auto' | 'webgpu-high' | 'webgpu-low' | 'webgl2';

export interface GpuAdapterOption {
  id: GpuSelectionId;
  label: string;
  backend: 'WebGPU' | 'WebGL2';
  powerPreference: 'high-performance' | 'low-power' | 'default';
  vendor: string;
  isDiscrete: boolean;
  isSoftware: boolean;
  score: number;
}

export interface GpuPerfStats {
  fps: number;
  cpuFrameMs: number;
  gpuFrameMs: number | null;
  drawCalls: number;
  triangles: number;
  pixelRatio: number;
  qualityMode: GpuQualityMode;
  maxFps: MaxFrameRate;
  rendererBackend: string;
  webgpuComputeAvailable: boolean;
  activeGpuName: string;
  activeSelectionId: GpuSelectionId;
  resolvedOptionId: GpuSelectionId;
  isDiscreteGpu: boolean;
  availableGpus: GpuAdapterOption[];
  bestGpuName: string;
}
