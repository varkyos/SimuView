/**
 * SimuView Optical Hardware Catalog Schema
 * Pure data & type definitions with zero dependencies on scene or UI modules.
 *
 * Coordinate convention on the optical breadboard (millimeters):
 *   +X : right (primary optical propagation axis)
 *   +Z : front (toward viewer in 3D / down on 2D top-down schematic)
 *   +Y : vertical up (breadboard top surface = 0 mm; standard optical axis = 75 mm)
 */

export type CatalogCategory =
  | 'breadboards'
  | 'sources'
  | 'optics'
  | 'fiber'
  | 'optomechanics'
  | 'stages'
  | 'chips'
  | 'detectors';

export type OpticalPortType =
  | 'free-space'
  | 'fiber-fc'
  | 'fiber-edge'
  | 'opa-facet'
  | 'sensor';

export type OpticalPortDirection = 'in' | 'out' | 'bidirectional';

export interface OpticalPortSpec {
  id: string;
  label: string;
  type: OpticalPortType;
  direction: OpticalPortDirection;
  /** Local offset from component center on breadboard plane (mm): +X right, +Z front */
  offsetMm: { x: number; z: number; yOffsetMm?: number };
  /** Unit direction vector in local XZ plane (e.g. { x: 1, z: 0 } for +X) */
  normalXZ: { x: number; z: number };
}

export type Symbol2DKind =
  | 'breadboard'
  | 'laser'
  | 'hene'
  | 'led'
  | 'lens'
  | 'mirror'
  | 'beamsplitter'
  | 'polarizer'
  | 'waveplate'
  | 'isolator'
  | 'filter'
  | 'iris'
  | 'fiberport'
  | 'fiber-collimator'
  | 'fiber-clamp'
  | 'fiber-coupler'
  | 'fiber-paddles'
  | 'voa'
  | 'post-mount'
  | 'stage'
  | 'wg-chip'
  | 'opa-chip'
  | 'mzi-chip'
  | 'mrr-chip'
  | 'detector-head'
  | 'power-meter'
  | 'camera'
  | 'screen';

export type Procedural3DKind = Symbol2DKind;

export type OpticalBehavior =
  | 'source'
  | 'pass-through'
  | 'polarizer'
  | 'mirror-45'
  | 'beamsplitter-50-50'
  | 'fiber-coupler'
  | 'fiber-clamp'
  | 'waveguide'
  | 'opa-emitter'
  | 'detector'
  | 'screen'
  | 'passive-mount';

export interface CatalogParamSpec {
  key: string;
  label: string;
  unit?: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  description?: string;
}

export interface ThorlabsCatalogItem {
  partNumber: string;
  name: string;
  shortName: string;
  category: CatalogCategory;
  subcategory: string;
  description: string;
  thorlabsUrl: string;
  modelPath: string; // `/models/thorlabs/${partNumber}.glb`
  footprintMm: { width: number; depth: number; height: number };
  opticalAxisHeightMm?: number;
  ports: OpticalPortSpec[];
  symbol2D: Symbol2DKind;
  procedural3D: Procedural3DKind;
  opticalBehavior: OpticalBehavior;
  accentColor: string;
  mountParts?: string[]; // e.g. ['BA1S', 'PH3', 'TR3']
  defaultParams?: Record<string, number | string | boolean>;
  isGeneric?: boolean;
  paramSpecs?: CatalogParamSpec[];
}

export interface CategoryMetadata {
  id: CatalogCategory;
  label: string;
  shortLabel: string;
  order: number;
  accentColor: string;
  description: string;
}

export const CATEGORY_METADATA: Record<CatalogCategory, CategoryMetadata> = {
  breadboards: {
    id: 'breadboards',
    label: 'Optical Breadboards',
    shortLabel: 'Breadboards',
    order: 0,
    accentColor: '#64748b',
    description: 'Aluminum and damped steel tapped optical tables and breadboards.',
  },
  sources: {
    id: 'sources',
    label: 'Light Sources',
    shortLabel: 'Sources',
    order: 1,
    accentColor: '#ef4444',
    description: 'Benchtop lasers, butterfly DFB diodes, HeNe tubes, LEDs, and broadband lamps.',
  },
  optics: {
    id: 'optics',
    label: 'Free-Space Optics',
    shortLabel: 'Optics',
    order: 2,
    accentColor: '#38bdf8',
    description: 'Lenses, mirrors, beamsplitters, polarizers, waveplates, isolators, and filters.',
  },
  fiber: {
    id: 'fiber',
    label: 'Fiber Optics',
    shortLabel: 'Fiber',
    order: 3,
    accentColor: '#f59e0b',
    description: 'FiberPorts, collimators, UHNA3/SMF-28/PM patch cables, couplers, and attenuators.',
  },
  optomechanics: {
    id: 'optomechanics',
    label: 'Optomechanics',
    shortLabel: 'Mounts',
    order: 4,
    accentColor: '#94a3b8',
    description: 'Optical posts, post holders, bases, clamping forks, mirror mounts, and fiber clamps.',
  },
  stages: {
    id: 'stages',
    label: 'Translation & Rotation Stages',
    shortLabel: 'Stages',
    order: 5,
    accentColor: '#a855f7',
    description: 'Single-axis, XYZ, NanoMax flexure, rotation, and goniometer positioning stages.',
  },
  chips: {
    id: 'chips',
    label: 'Photonic Integrated Circuits',
    shortLabel: 'PIC Chips',
    order: 6,
    accentColor: '#10b981',
    description: 'Silicon/SiN optical phased arrays, strip waveguides, MZIs, and micro-ring resonators.',
  },
  detectors: {
    id: 'detectors',
    label: 'Detectors & Profilers',
    shortLabel: 'Detectors',
    order: 7,
    accentColor: '#ec4899',
    description: 'Optical power meters, InGaAs photodiodes, far-field screens, and beam profilers.',
  },
};

export const CATALOG_CATEGORY_ORDER: readonly CatalogCategory[] = [
  'breadboards',
  'sources',
  'optics',
  'fiber',
  'optomechanics',
  'stages',
  'chips',
  'detectors',
] as const;

export const STANDARD_OPTICAL_AXIS_MM = 75;

export function thorlabsProductUrl(partNumber: string): string {
  return `https://www.thorlabs.com/thorproduct.cfm?partnumber=${encodeURIComponent(partNumber)}`;
}

export function thorlabsModelPath(partNumber: string): string {
  return `/models/thorlabs/${partNumber}.glb`;
}
