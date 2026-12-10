import type {
  CameraPresetConfig,
  CameraPresetId,
  ComponentLabelInfo,
  LightSegmentConfig,
} from '../types/optics';

/**
 * Shared spatial layout contract for SimuView.
 * Scale: 1 scene unit = 10 mm.
 * Coordinate convention:
 *   +X: Optical propagation axis (left -> right)
 *   +Y: Vertical up (breadboard top surface sits at y = 0)
 *   +Z: Toward the front/viewer of the optical table
 */

export const BREADBOARD = {
  width: 60,
  depth: 30,
  thickness: 1.27,
  holeSpacing: 2.54,
} as const;

export const OPTICAL_AXIS_Y = 7.5;

export const POSITIONS = {
  laser: -24.5,
  laserAperture: -21.5,
  collimator: -18.5,
  polarizer: -14.5,
  inputFiberPort: -10.5,
  inputPortFiberExit: -9.6,
  inputFiberClamp: { x: -5.5, z: 1.2 },
  chipCenter: 0,
  chipHalfLength: 1.8,
  outputFiberClamp: { x: 5.5, z: 1.2 },
  outputPortFiberEntry: 9.6,
  outputFiberPort: 10.5,
  outputPortBeamExit: 11.4,
  tabletopDetector: { x: 20.5, z: 1.4 },
  detectorOpticalInput: [15.8, 3.1, 1.4] as const,
  photodetector: 18.0,
  detectorFace: 16.8,
  opaScreenX: 21.5,
  opaScreenWidth: 15.0,
  opaScreenHeight: 11.0,
  opaSurfaceCenterOffsetX: 1.08,
  opaOverheadScreenHeightY: 11.4,
  opaOverheadScreenWidth: 13.0,
  opaOverheadScreenDepth: 9.6,
} as const;

export const DETECTOR_CLOSEUP_CAMERA: CameraPresetConfig = {
  id: 'target-closeup',
  label: 'Tabletop Photodetector',
  position: [18.5, 11.5, 14.5],
  target: [18.8, 3.8, 1.2],
};

export const OVERHEAD_SCREEN_CLOSEUP_CAMERA: CameraPresetConfig = {
  id: 'target-closeup',
  label: 'Overhead Far-Field Target',
  position: [7.8, 25.2, 18.8],
  target: [1.1, 14.4, 0.0],
};

export const CAMERA_PRESETS: Record<CameraPresetId, CameraPresetConfig> = {
  overview: {
    id: 'overview',
    label: 'Full Table Overview',
    position: [-1.5, 22.0, 34.0],
    target: [-2.0, 5.8, 0.0],
  },
  'chip-closeup': {
    id: 'chip-closeup',
    label: 'PIC-OPA Chip Close-Up',
    position: [4.5, 10.1, 5.1],
    target: [0.45, 7.35, 0.0],
  },
  'target-closeup': {
    id: 'target-closeup',
    label: 'Far-Field Screen',
    position: [8.5, 13.5, 20.5],
    target: [15.5, 7.5, 0.0],
  },
  'top-down': {
    id: 'top-down',
    label: 'Top-Down Schematic',
    position: [-2.0, 46.0, 0.01],
    target: [-2.0, 5.0, 0.0],
  },
  'chip-xy': {
    id: 'chip-xy',
    label: 'Chip XY (Side)',
    position: [POSITIONS.chipCenter, 7.45, 5.8],
    target: [POSITIONS.chipCenter, 7.45, 0.0],
  },
  'chip-xz': {
    id: 'chip-xz',
    label: 'Chip XZ (Top)',
    position: [POSITIONS.chipCenter, 7.45 + 5.8, 0.01],
    target: [POSITIONS.chipCenter, 7.45, 0.0],
  },
  'chip-yz': {
    id: 'chip-yz',
    label: 'Chip YZ (Facet)',
    position: [POSITIONS.chipCenter + 5.6, 7.45, 0.0],
    target: [POSITIONS.chipCenter, 7.45, 0.0],
  },
};

export const COMPONENT_LABELS: ComponentLabelInfo[] = [
  // Shared input path & stage labels (always visible)
  {
    id: 'label-laser',
    nodeId: 'laser',
    text: '1550 nm Laser',
    partNumber: 'S1FC1550',
    position: [POSITIONS.laser, 11.6, 0],
  },
  {
    id: 'label-collimator',
    nodeId: 'collimator',
    text: 'Collimator Lens',
    partNumber: 'LA1131-C / LMR1',
    position: [POSITIONS.collimator, 11.2, 0],
  },
  {
    id: 'label-polarizer',
    nodeId: 'polarizer',
    text: 'Polarizer',
    partNumber: 'LPNIR050 / LCRM1',
    position: [POSITIONS.polarizer, 11.2, 0],
  },
  {
    id: 'label-input-fiberport',
    nodeId: 'input-fiberport',
    text: 'Thorlabs FiberPort',
    partNumber: 'PAF2-7C',
    position: [POSITIONS.inputFiberPort, 11.1, 0],
  },
  {
    id: 'label-input-fiber',
    nodeId: 'input-clamp',
    text: 'Thorlabs UHNA3 Fiber',
    partNumber: 'UHNA3',
    position: [-7.5, 9.5, 1.0],
  },
  {
    id: 'label-input-fiber-clamp',
    nodeId: 'input-clamp',
    text: 'Fiber Clamp',
    partNumber: 'T711-250',
    position: [POSITIONS.inputFiberClamp.x, 9.9, POSITIONS.inputFiberClamp.z + 1.0],
  },
  {
    id: 'label-chip-clamp',
    nodeId: 'opa-chip',
    text: 'Chip Clamp',
    partNumber: 'AMA010',
    position: [POSITIONS.chipCenter, 8.8, -2.0],
  },
  {
    id: 'label-chip-stage',
    nodeId: 'opa-chip',
    text: 'Chip Translation Stage',
    partNumber: 'PT3',
    position: [POSITIONS.chipCenter, 4.3, 3.8],
  },

  // PIC-OPA mode labels
  {
    id: 'label-opa-array',
    nodeId: 'opa-chip',
    text: 'PIC-OPA Waveguide Array',
    position: [POSITIONS.chipCenter, 10.3, 0],
    modes: ['opa'],
  },
  {
    id: 'label-opa-shifters',
    nodeId: 'opa-chip',
    text: 'TiN Phase Shifters',
    position: [0.3, 9.1, 1.5],
    modes: ['opa'],
  },
  {
    id: 'label-opa-facet',
    nodeId: 'opa-chip',
    text: 'Parallel Emitting Facet',
    position: [2.1, 8.9, -1.6],
    modes: ['opa'],
  },
  {
    id: 'label-opa-screen',
    nodeId: 'opa-screen',
    text: 'Far-Field Projection Screen',
    partNumber: 'VRC4 / CF125',
    position: [POSITIONS.opaScreenX, 13.8, 0],
    modes: ['opa'],
  },

  // Tabletop Photodetector mode labels
  {
    id: 'label-waveguide',
    nodeId: 'wg-chip',
    text: 'Waveguide Chip',
    position: [POSITIONS.chipCenter, 10.3, 0],
    modes: ['photodetector'],
  },
  {
    id: 'label-output-fiber-clamp',
    nodeId: 'output-clamp',
    text: 'Fiber Clamp',
    partNumber: 'T711-250',
    position: [POSITIONS.outputFiberClamp.x, 9.9, POSITIONS.outputFiberClamp.z + 1.0],
    modes: ['photodetector'],
  },
  {
    id: 'label-output-fiber',
    nodeId: 'output-clamp',
    text: 'Thorlabs UHNA3 Fiber',
    partNumber: 'UHNA3',
    position: [7.5, 9.5, 1.0],
    modes: ['photodetector'],
  },
  {
    id: 'label-output-fiberport',
    nodeId: 'output-fiberport',
    text: 'Thorlabs FiberPort',
    partNumber: 'PAF2-7C',
    position: [POSITIONS.outputFiberPort, 11.1, 0],
    modes: ['photodetector'],
  },
  {
    id: 'label-detector-fiber',
    nodeId: 'photodetector',
    text: 'Detector Patch Fiber',
    partNumber: 'SMF-28 / FC',
    position: [13.8, 6.4, 1.2],
    modes: ['photodetector'],
  },
  {
    id: 'label-photodetector',
    nodeId: 'photodetector',
    text: 'Tabletop Photodetector',
    partNumber: 'PM400 / InGaAs',
    position: [20.5, 7.2, 1.4],
    modes: ['photodetector'],
  },
];

export const LIGHT_SEGMENTS: LightSegmentConfig[] = [
  {
    id: 'laserToPort',
    label: 'Free-Space Input Beam',
    intensity: 1.0,
    radius: 0.18,
    isCurved: false,
    points: [
      [POSITIONS.laserAperture, OPTICAL_AXIS_Y, 0],
      [POSITIONS.collimator, OPTICAL_AXIS_Y, 0],
      [POSITIONS.polarizer, OPTICAL_AXIS_Y, 0],
      [POSITIONS.inputFiberPort, OPTICAL_AXIS_Y, 0],
    ],
  },
  {
    id: 'inputFiber',
    label: 'Input UHNA3 Fiber',
    intensity: 1.0,
    radius: 0.09,
    isCurved: true,
    points: [
      [POSITIONS.inputPortFiberExit, OPTICAL_AXIS_Y, 0],
      [-8.2, OPTICAL_AXIS_Y, 0.45],
      [-6.8, OPTICAL_AXIS_Y, 1.05],
      [POSITIONS.inputFiberClamp.x, OPTICAL_AXIS_Y, POSITIONS.inputFiberClamp.z],
      [-3.8, OPTICAL_AXIS_Y, 0.85],
      [-2.5, OPTICAL_AXIS_Y, 0.12],
      [-POSITIONS.chipHalfLength, OPTICAL_AXIS_Y, 0],
    ],
  },
  {
    id: 'waveguide',
    label: 'Waveguide Chip',
    intensity: 1.0,
    radius: 0.075,
    isCurved: false,
    points: [
      [-POSITIONS.chipHalfLength, OPTICAL_AXIS_Y, 0],
      [POSITIONS.chipCenter, OPTICAL_AXIS_Y, 0],
      [POSITIONS.chipHalfLength, OPTICAL_AXIS_Y, 0],
    ],
  },
  {
    id: 'outputFiber',
    label: 'Output UHNA3 Fiber',
    intensity: 1.0,
    radius: 0.09,
    isCurved: true,
    points: [
      [POSITIONS.chipHalfLength, OPTICAL_AXIS_Y, 0],
      [2.5, OPTICAL_AXIS_Y, 0.12],
      [3.8, OPTICAL_AXIS_Y, 0.85],
      [POSITIONS.outputFiberClamp.x, OPTICAL_AXIS_Y, POSITIONS.outputFiberClamp.z],
      [6.8, OPTICAL_AXIS_Y, 1.05],
      [8.2, OPTICAL_AXIS_Y, 0.45],
      [POSITIONS.outputPortFiberEntry, OPTICAL_AXIS_Y, 0],
    ],
  },
  {
    id: 'portToDetector',
    label: 'Detector Patch Fiber',
    intensity: 1.0,
    radius: 0.095,
    isCurved: true,
    points: [
      [POSITIONS.outputPortBeamExit, OPTICAL_AXIS_Y, 0],
      [12.7, 7.2, 0.25],
      [13.8, 5.4, 0.85],
      [14.8, 3.4, 1.35],
      [15.8, 3.1, 1.4],
    ],
  },
];
