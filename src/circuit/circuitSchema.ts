import type { OpticalPortType, ThorlabsCatalogItem } from '../catalog';
import type {
  FiberLinkConfig,
  PhysicsMode,
  PhysicsPrimitiveType,
} from '../physics/primitives';
import type { OpticalTransitionModel } from '../physics/transitions';
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';
import type { ComponentLabelInfo } from '../types/optics';

/**
 * SimuView Optical Circuit Schema & Compiled Scene Contract.
 *
 * Coordinate & rotation convention (100% shared between 2D Schematic Canvas and 3D WebGPU Scene):
 *   - Millimeters (Circuit space) -> 3D Scene units: 1 scene unit = 10 mm (`MM_TO_SCENE = 0.1`).
 *   - +X : right (primary optical propagation axis)
 *   - +Z : front of optical table in 3D / down on 2D top-down schematic
 *   - +Y : vertical up (breadboard top surface = 0 mm; default optical axis = 75 mm = 7.5 units)
 *   - `rotationDeg`: clockwise rotation in the top-down XZ view (+X -> +Z at +90°).
 *     In Three.js right-handed Y-up coordinates, this equals `object.rotation.y = -degToRad(rotationDeg)`.
 */

export const CIRCUIT_SCHEMA_VERSION = '2.0' as const;

export const MM_TO_SCENE = 0.1;
export const SCENE_TO_MM = 10;

export type ConnectionMedium =
  | 'free-space'
  | 'fiber-uhna3'
  | 'fiber-smf28'
  | 'fiber-pm';

export const CONNECTION_MEDIUMS: readonly ConnectionMedium[] = [
  'free-space',
  'fiber-uhna3',
  'fiber-smf28',
  'fiber-pm',
] as const;

export interface CircuitNode {
  id: string;
  partNumber: string;
  label?: string;
  positionMm: { x: number; z: number };
  rotationDeg: number;
  params?: Record<string, number | string | boolean>;
  primitiveType?: PhysicsPrimitiveType;
  physics?: Record<string, number | string | boolean>;
}

export interface CircuitConnection {
  id: string;
  fromNodeId: string;
  fromPortId: string;
  toNodeId: string;
  toPortId: string;
  medium: ConnectionMedium;
  waypointsMm?: Array<{ x: number; z: number }>;
  extraLengthMm?: number;
  fiberConfig?: FiberLinkConfig;
  transitionStart?: OpticalTransitionModel;
  transitionEnd?: OpticalTransitionModel;
}

export interface SimuViewCircuit {
  schemaVersion: '2.0';
  physicsMode?: PhysicsMode;
  id: string;
  name: string;
  description: string;
  breadboardPart: string;
  opticalAxisHeightMm: number;
  nodes: CircuitNode[];
  connections: CircuitConnection[];
}

export interface CompiledPortWorld {
  nodeId: string;
  portId: string;
  position3D: [number, number, number];
  normal3D: [number, number, number];
  type: OpticalPortType;
}

export interface CompiledCircuitNode {
  node: CircuitNode;
  item: ThorlabsCatalogItem;
  /** World mount position on the breadboard surface [x, 0, z] in 3D scene units (1 unit = 10 mm). */
  position3D: [number, number, number];
  /** Three.js Y-axis rotation in radians (`-degToRad(node.rotationDeg)`). */
  rotationRad: number;
  portsWorld: Record<string, CompiledPortWorld>;
  /** Total lossless optical power arriving at this node (mW). */
  receivedPowerMw?: number;
}

export interface CompiledBeamSegment {
  id: string;
  connectionId: string;
  medium: ConnectionMedium;
  isCurved: boolean;
  radius: number;
  radiusProfile?: number[];
  points: [number, number, number][];
  intensity: number;
  powerMw: number;
  powerDbm: number;
  phaseRad?: number;
  lossDb?: number;
  isFreeSpaceAfterPolarizer?: boolean;
}

export interface CompiledCircuitScene {
  circuit: SimuViewCircuit;
  breadboard: {
    partNumber: string;
    width: number;
    depth: number;
    thickness: number;
    holeSpacing: number;
  };
  opticalAxisY: number;
  nodes: CompiledCircuitNode[];
  segments: CompiledBeamSegment[];
  labels: ComponentLabelInfo[];
  hasOpaChip: boolean;
  opaNode: CompiledCircuitNode | null;
  opaScreenNode: CompiledCircuitNode | null;
  primaryLaserNode: CompiledCircuitNode | null;
  primaryDetectorNode: CompiledCircuitNode | null;
  primaryPolarizerNode: CompiledCircuitNode | null;
  detectedPowerMw: number;
  detectedPowerDbm: number;
  solverResult?: CircuitSolverResult;
  warnings: string[];
}

/**
 * Rotate a local breadboard offset or unit normal in the top-down XZ plane (+X right, +Z front/down)
 * clockwise by `rotationDeg` degrees.
 *
 * Matches Three.js `object.rotation.y = -degToRad(rotationDeg)` identically:
 *   x' = x * cos(theta) - z * sin(theta)
 *   z' = x * sin(theta) + z * cos(theta)
 */
export function rotateLocalXZ(
  vec: { x: number; z: number },
  rotationDeg: number
): { x: number; z: number } {
  const rad = (rotationDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return {
    x: vec.x * c - vec.z * s,
    z: vec.x * s + vec.z * c,
  };
}

/**
 * Convert circuit clockwise top-down `rotationDeg` to Three.js `Object3D.rotation.y` (radians).
 */
export function rotationDegToThreeY(rotationDeg: number): number {
  return (-rotationDeg * Math.PI) / 180;
}
