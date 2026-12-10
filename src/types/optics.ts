import type { ChipMaterialStack } from '../physics/materials/materialLibrary';
import type { PhysicsMode, SpatialModeType } from '../physics/primitives';
import type { CircuitSolverResult, WaterfallStage } from '../physics/solver/circuitSolver';

export type CameraPresetId =
  | 'overview'
  | 'chip-closeup'
  | 'target-closeup'
  | 'top-down'
  | 'chip-xy'
  | 'chip-xz'
  | 'chip-yz';

export type FdtdFitPreset =
  | 'full-chip'
  | 'core'
  | 'core-cladding'
  | 'mmi-cavity'
  | 'input-facet'
  | 'emitter-facet'
  | 'eo-electrodes';

export interface FdtdBox3DUm {
  enabled: boolean;
  centerXUm: number;
  centerYUm: number;
  centerZUm: number;
  sizeXUm: number;
  sizeYUm: number;
  sizeZUm: number;
  fitPreset: FdtdFitPreset;
}

export type LightSegmentId =
  | 'laserToPort'
  | 'inputFiber'
  | 'waveguide'
  | 'outputFiber'
  | 'portToDetector';

export type OutputMode = 'opa' | 'photodetector';

export type OpaTopology = 'linear' | '2d';

export type OpaArchitectureMode = 'generic-ula' | 'tfln-4x4';

export type OpaEmissionMode = 'end-fire' | 'surface-grating';

export type OpaScanMode = 'manual' | 'sweep-1d' | 'raster-2d' | 'lissajous';

export interface TflnOpaConfig {
  /** 4-stage balanced 1x16 binary MMI tree excess loss per stage (dB). */
  mmiExcessLossDbPerStage: number;
  /** Lithographic per-stage MMI splitting imbalance (dB). */
  mmiSplitImbalanceDb: number;
  /** MMI design center wavelength (nm). */
  mmiDesignWavelengthNm: number;
  /** Heterogeneous Si3N4-on-TFLN EO phase shifter active length (mm). Nominal: 3.6 mm. */
  eoShifterLengthMm: number;
  /** Half-wave voltage V_pi (V) at 1550 nm. Nominal: 10.0 V (2*pi stroke at 20 V). */
  eoVpiVolts: number;
  /** Coplanar GSG electrode pitch before fan-out (um). Nominal: 30 um. */
  eoElectrodePitchUm: number;
  /** Hybrid Si3N4/TFLN propagation loss (dB/cm). */
  eoPropagationLossDbPerCm: number;
  /** Electrical DAC bit resolution (0 = ideal float, or 4/6/8/10 bits across 0-20 V). */
  eoDacBits: 0 | 4 | 6 | 8 | 10;
  /** Adjacent-electrode electro-optic crosstalk percentage (%). */
  eoCrosstalkPct: number;
  /** Upper routing waveguide width for 12 peripheral emitters (um). Nominal: 1.0 um. */
  upperWaveguideWidthUm: number;
  /** Buried lower routing waveguide width for 4 interior emitters (um). Nominal: 0.5 um. */
  buriedWaveguideWidthUm: number;
  /** Additional loss (interlayer transition + 0.5 um sidewall scattering) for 4 interior emitters (dB). */
  buriedExtraLossDb: number;
  /** Whether static path-length / n_eff offset of the 4 buried interior channels is calibrated out. */
  buriedPhaseCalibrated: boolean;
  /** Individual broad-acceptance emitter width along both axes (um). Nominal: 1.2 um (FF = 0.36 at 2.0 um pitch). */
  emitterWidthUm: number;
  /** RMS fabrication/thermal phase noise across the 16 channels (rad). */
  phaseNoiseStdRad: number;
  /** Deterministic seed for channel phase noise. */
  phaseNoiseSeed: number;
  /** Manual voltage trim offset per channel (V), length 16, row-major (iy * 4 + iz). */
  channelVoltageOffsetsV: number[];
  /** Enable/disable flag per channel, length 16, row-major (iy * 4 + iz). */
  channelEnabled: boolean[];
  /** Optional FDE-solved effective index overrides from the 2D Maxwell FDE Lab. */
  fdeNEffUpperOverride?: number;
  fdeNEffBuriedOverride?: number;
  fdeNEffHybridEoOverride?: number;
  /** Optional FDTD-extracted NTFF normalized power pattern |E_elem(theta)|^2 over -60..+60 deg (121 pts). */
  fdtdElementPattern121?: number[];
  /** Optional 3D FDTD full 2D angular NTFF element pattern |E_elem(theta_AZ, theta_EL)|^2 over [-50,+50] x [-40,+40] deg. */
  fdtdElementPattern2D?: {
    azCount: number;
    elCount: number;
    azSpanDeg: number;
    elSpanDeg: number;
    data: number[];
  };
  /** Optional FDTD-extracted emitter facet / coupler insertion loss (dB). */
  fdtdInsertionLossDb?: number;
  /** Descriptive label of which Maxwell FDTD structure generated fdtdElementPattern121 / 2D. */
  fdtdElementLabel?: string;
}

export interface EmitterChannelState {
  index: number;
  iz: number;
  iy: number;
  posZUm: number;
  posYUm: number;
  routingLevel: 'upper-peripheral' | 'buried-interior';
  waveguideWidthUm: number;
  mmiPathBits: string;
  mmiLossDb: number;
  eoLossDb: number;
  routingLossDb: number;
  totalOnChipLossDb: number;
  powerMw: number;
  powerDbm: number;
  amplitude: number;
  driveVoltageV: number;
  targetPhaseRad: number;
  actualPhaseRad: number;
  phaseErrorRad: number;
  enabled: boolean;
}

export interface TflnOpaSolution {
  channels: EmitterChannelState[];
  emitterWidthUm: number;
  pitchUm: number;
  apertureSizeUm: number;
  fillFactor: number;
  mmiTreeTotalLossDb: number;
  eoStageLossDb: number;
  avgRoutingLossDb: number;
  totalChipInsertionLossDb: number;
  totalRadiatedPowerMw: number;
  totalRadiatedPowerDbm: number;
  peripheralAvgPowerDbm: number;
  interiorAvgPowerDbm: number;
  interiorPowerPenaltyDb: number;
  maxVoltageV: number;
  avgVoltageV: number;
  rmsPhaseErrorRad: number;
  nEffUpper: number;
  nEffBuried: number;
  nEffHybridEo: number;
  strehlRatio: number;
  sidelobeSuppressionDb: number;
  /** Active FDTD NTFF element power table (-60..+60 deg, 121 samples) if pushed from Physics Lab */
  fdtdElementPattern121?: number[];
  /** Active 3D FDTD full 2D angular NTFF element pattern if pushed from Physics Lab */
  fdtdElementPattern2D?: {
    azCount: number;
    elCount: number;
    azSpanDeg: number;
    elSpanDeg: number;
    data: number[];
  };
  fdtdInsertionLossDb?: number;
  fdtdElementLabel?: string;
}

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
  opaArchitecture: OpaArchitectureMode;
  opaEmissionMode: OpaEmissionMode;
  tflnConfig: TflnOpaConfig;
  emitterCountZ: number;
  emitterCountY: number;
  emitterPitchUm: number;
  steerAzimuthDeg: number;
  steerElevationDeg: number;
  scanMode: OpaScanMode;
  showLobeShell: boolean;
  showPhaseFronts: boolean;
  /** Active foundry material & birefringence stack for 3D chip + Maxwell solvers. */
  chipMaterialStack?: ChipMaterialStack;
  /** Show live animated traveling-wave phase fronts directly on 3D chip waveguides. */
  showChipWaves?: boolean;
  /** Show projected 2D/3D BPM, FDE, and FDTD field DataTexture overlays on 3D chip components. */
  showChipFields?: boolean;
  /** Show birefringent crystal optic-axis indicator on the 3D chip die. */
  showOpticAxis?: boolean;
  /** Live 3D FDTD solid geometric simulation box positioned directly on the 3D chip die. */
  fdtdBox3D?: FdtdBox3DUm;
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
  tfln?: TflnOpaSolution;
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
  /** Associated circuit node ID used to bind live input/output loss telemetry on hover. */
  nodeId?: string;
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
