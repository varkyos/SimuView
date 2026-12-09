import type { ThorlabsCatalogItem } from './schema';
import type { CircuitNode } from '../circuit/circuitSchema';
import type { PhysicsPrimitiveType } from '../physics/primitives';
import { DEFAULT_LASER_PHYSICS } from '../physics/primitives';

export interface CatalogPhysicsPreset {
  primitiveType: PhysicsPrimitiveType;
  defaults: Record<string, number | string | boolean>;
}

const PART_OVERRIDES: Record<string, Partial<CatalogPhysicsPreset>> = {
  // Sources
  S1FC1550: {
    primitiveType: 'laser-source',
    defaults: { ...DEFAULT_LASER_PHYSICS, powerMw: 10, wavelengthNm: 1550 },
  },
  SFL1550P: {
    primitiveType: 'laser-source',
    defaults: { ...DEFAULT_LASER_PHYSICS, powerMw: 15, wavelengthNm: 1550, linewidthMhz: 0.05 },
  },
  HNL050L: {
    primitiveType: 'laser-source',
    defaults: { ...DEFAULT_LASER_PHYSICS, powerMw: 5, wavelengthNm: 632.8 },
  },
  // Lenses
  'LA1131-C': {
    primitiveType: 'thin-lens',
    defaults: { focalLengthMm: 50, glass: 'N-BK7', apertureMm: 22.8, arCoatingReflectivity: 0.0025 },
  },
  'LA1509-C': {
    primitiveType: 'thin-lens',
    defaults: { focalLengthMm: 100, glass: 'N-BK7', apertureMm: 22.8, arCoatingReflectivity: 0.0025 },
  },
  'LA1951-C': {
    primitiveType: 'thin-lens',
    defaults: { focalLengthMm: 25.4, glass: 'N-BK7', apertureMm: 22.8, arCoatingReflectivity: 0.0025 },
  },
  'AC254-050-C': {
    primitiveType: 'thin-lens',
    defaults: { focalLengthMm: 50, glass: 'N-BK7', apertureMm: 22.8, arCoatingReflectivity: 0.0015 },
  },
  // Beamsplitters
  BS016: {
    primitiveType: 'beamsplitter',
    defaults: { splitRatio: 0.5, insertionLossDb: 0.15, isPolarizing: false, portPhaseRad: Math.PI / 2 },
  },
  BS013: {
    primitiveType: 'beamsplitter',
    defaults: { splitRatio: 0.5, insertionLossDb: 0.15, isPolarizing: false, portPhaseRad: Math.PI / 2 },
  },
  PBS254: {
    primitiveType: 'beamsplitter',
    defaults: { splitRatio: 0.5, insertionLossDb: 0.25, isPolarizing: true, portPhaseRad: Math.PI / 2 },
  },
  // Waveplates & Isolators
  'WPH05M-1550': {
    primitiveType: 'waveplate',
    defaults: { retardanceDeg: 180, fastAxisDeg: 0, insertionLossDb: 0.1 },
  },
  'WPQ05M-1550': {
    primitiveType: 'waveplate',
    defaults: { retardanceDeg: 90, fastAxisDeg: 0, insertionLossDb: 0.1 },
  },
  'IO-4-1550-VLP': {
    primitiveType: 'isolator',
    defaults: { isolationDb: 38, insertionLossDb: 0.6 },
  },
  // FiberPorts
  'PAF2-7C': {
    primitiveType: 'fiber-port',
    defaults: { focalLengthMm: 7.5, targetMfdUm: 4.1, arLossDb: 0.15, dxUm: 0, dyUm: 0, dzUm: 0, tiltMrad: 0 },
  },
  'F240FC-1550': {
    primitiveType: 'fiber-port',
    defaults: { focalLengthMm: 8.0, targetMfdUm: 10.4, arLossDb: 0.15, dxUm: 0, dyUm: 0, dzUm: 0, tiltMrad: 0 },
  },
  // PIC Chips
  'PIC-WG-STRAIGHT': {
    primitiveType: 'waveguide',
    defaults: { lengthMm: 10, nEff: 1.62, nGroup: 1.95, lossDbPerCm: 0.3, widthUm: 3.5, phaseShiftRad: 0, pathDiffUm: 0 },
  },
  'PIC-MZI-2X2': {
    primitiveType: 'waveguide',
    defaults: { lengthMm: 12, nEff: 1.62, nGroup: 1.95, lossDbPerCm: 0.35, widthUm: 3.5, phaseShiftRad: 0, pathDiffUm: 120 },
  },
  'PIC-MRR-ADD-DROP': {
    primitiveType: 'waveguide',
    defaults: { lengthMm: 10, nEff: 2.4, nGroup: 4.1, lossDbPerCm: 1.2, widthUm: 3.5, phaseShiftRad: 0, pathDiffUm: 180, couplingKappa: 0.25 },
  },
  'PIC-OPA-1D': {
    primitiveType: 'opa-array',
    defaults: {
      opaTopology: 'linear',
      emitterCountZ: 16,
      emitterCountY: 8,
      emitterPitchUm: 1.55,
      steerAzimuthDeg: 12,
      steerElevationDeg: 0,
      insertionLossDb: 1.5,
      widthUm: 3.5,
    },
  },
  'PIC-MMI-1X2': {
    primitiveType: 'mmi-splitter',
    defaults: {
      mmiWidthUm: 6.0,
      mmiLengthUm: 22.8,
      accessWidthUm: 1.0,
      nCore: 1.794,
      excessLossDb: 0.25,
      imbalanceDb: 0.0,
    },
  },
  'PIC-Y-BRANCH': {
    primitiveType: 'y-junction',
    defaults: {
      branchLengthUm: 28.0,
      bluntGapUm: 0.18,
      splitRatio: 0.5,
      excessLossDb: 0.22,
    },
  },
  'PIC-TFLN-EO': {
    primitiveType: 'eo-phase-shifter',
    defaults: {
      driveVoltageV: 0.0,
      vPiVolts: 10.0,
      lengthMm: 3.6,
      electrodeGapUm: 6.5,
      nEff: 1.965,
      lossDbPerCm: 0.45,
    },
  },
  'PIC-WG-BURIED': {
    primitiveType: 'waveguide',
    defaults: {
      lengthMm: 3.6,
      nEff: 1.662,
      nGroup: 1.88,
      lossDbPerCm: 0.35,
      widthUm: 0.5,
      phaseShiftRad: 0,
    },
  },
  'PIC-EMITTER-4X4': {
    primitiveType: 'opa-array',
    defaults: {
      opaTopology: '2d',
      emitterCountZ: 4,
      emitterCountY: 4,
      emitterPitchUm: 2.0,
      steerAzimuthDeg: 10,
      steerElevationDeg: 0,
      insertionLossDb: 1.4,
      widthUm: 1.2,
    },
  },
  'PIC-TFLN-OPA-4X4': {
    primitiveType: 'opa-array',
    defaults: {
      opaTopology: '2d',
      emitterCountZ: 4,
      emitterCountY: 4,
      emitterPitchUm: 2.0,
      steerAzimuthDeg: 12,
      steerElevationDeg: 0,
      insertionLossDb: 3.1,
      widthUm: 3.5,
    },
  },
};

export function inferPrimitiveType(item: ThorlabsCatalogItem): PhysicsPrimitiveType {
  const override = PART_OVERRIDES[item.partNumber];
  if (override?.primitiveType) return override.primitiveType;

  switch (item.symbol2D) {
    case 'laser':
    case 'hene':
    case 'led':
      return 'laser-source';
    case 'lens':
      return 'thin-lens';
    case 'mirror':
      return 'mirror';
    case 'beamsplitter':
      return 'beamsplitter';
    case 'polarizer':
      return 'polarizer';
    case 'waveplate':
      return 'waveplate';
    case 'isolator':
      return 'isolator';
    case 'fiberport':
    case 'fiber-collimator':
      return 'fiber-port';
    case 'fiber-coupler':
      return 'fiber-coupler';
    case 'fiber-clamp':
    case 'stage':
      return 'stage-alignment';
    case 'opa-chip':
      return 'opa-array';
    case 'wg-chip':
    case 'mzi-chip':
    case 'mrr-chip':
      return 'waveguide';
    case 'camera':
      return 'beam-profiler';
    case 'screen':
      return 'farfield-screen';
    case 'detector-head':
    case 'power-meter':
      return 'detector';
    case 'post-mount':
    case 'breadboard':
    default:
      return item.opticalBehavior === 'passive-mount' ? 'passive-mount' : 'waveguide';
  }
}

export function getCatalogPhysicsDefaults(item: ThorlabsCatalogItem): Record<string, number | string | boolean> {
  const override = PART_OVERRIDES[item.partNumber];
  const primitiveType = inferPrimitiveType(item);

  const base: Record<string, number | string | boolean> =
    primitiveType === 'laser-source'
      ? { ...DEFAULT_LASER_PHYSICS }
      : primitiveType === 'mirror'
        ? { reflectivity: 0.995, phaseShiftRad: Math.PI }
        : primitiveType === 'polarizer'
          ? { polarizerAngleDeg: 0, extinctionRatioDb: 40, insertionLossDb: 0.4 }
          : primitiveType === 'beamsplitter'
            ? { splitRatio: 0.5, insertionLossDb: 0.15, isPolarizing: false, portPhaseRad: Math.PI / 2 }
            : primitiveType === 'fiber-coupler'
              ? { splitRatio: 0.5, excessLossDb: 0.2 }
              : primitiveType === 'stage-alignment'
                ? { dxUm: 0, dyUm: 0, gapZUm: 0, tiltMrad: 0 }
                : primitiveType === 'detector'
                  ? { responsivityAW: 0.95, apertureMm: 5.0, darkPowerNw: 0.5 }
                  : {};

  return {
    ...base,
    ...(item.defaultParams ?? {}),
    ...(override?.defaults ?? {}),
  };
}

export function resolveNodePhysics(
  node: CircuitNode,
  item: ThorlabsCatalogItem
): {
  primitiveType: PhysicsPrimitiveType;
  physics: Record<string, number | string | boolean>;
} {
  const primitiveType = node.primitiveType ?? inferPrimitiveType(item);
  const defaults = getCatalogPhysicsDefaults(item);
  return {
    primitiveType,
    physics: {
      ...defaults,
      ...(node.params ?? {}),
      ...(node.physics ?? {}),
    },
  };
}
