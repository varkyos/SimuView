import * as THREE from 'three';
import type { MeshBasicNodeMaterial } from 'three/webgpu';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { LIGHT_SEGMENTS } from '../layout';
import type { CompiledBeamSegment } from '../../circuit/circuitSchema';
import type { LightSegmentConfig } from '../../types/optics';
import { createUberBeamMaterial, type UberBeamMaterialHandle } from './beamShader';

export interface SegmentVertexRange {
  connectionId: string;
  startVertex: number;
  vertexCount: number;
}

export interface LightPathAssembly {
  group: THREE.Group;
  coreMesh: THREE.Mesh<THREE.BufferGeometry, MeshBasicNodeMaterial> | null;
  haloMesh: THREE.Mesh<THREE.BufferGeometry, MeshBasicNodeMaterial> | null;
  coreHandle: UberBeamMaterialHandle | null;
  haloHandle: UberBeamMaterialHandle | null;
  totalLength: number;
  segmentCount: number;
  updateSegmentIntensities?: (
    connectionPowerMw: Record<string, number>,
    referencePowerMw: number
  ) => void;
  dispose: () => void;
}

function buildCurveFromPoints(
  points: [number, number, number][],
  isCurved: boolean
): THREE.Curve<THREE.Vector3> | null {
  if (points.length < 2) return null;

  const vectors = points.map(([x, y, z]) => new THREE.Vector3(x, y, z));

  // Filter out consecutive duplicate points
  const cleaned: THREE.Vector3[] = [vectors[0]];
  for (let i = 1; i < vectors.length; i += 1) {
    if (vectors[i].distanceToSquared(cleaned[cleaned.length - 1]) > 1e-6) {
      cleaned.push(vectors[i]);
    }
  }
  if (cleaned.length < 2) return null;

  if (isCurved && cleaned.length >= 2) {
    return new THREE.CatmullRomCurve3(cleaned, false, 'centripetal', 0.5);
  }

  if (cleaned.length === 2) {
    return new THREE.LineCurve3(cleaned[0], cleaned[1]);
  }

  const path = new THREE.CurvePath<THREE.Vector3>();
  for (let i = 0; i < cleaned.length - 1; i += 1) {
    path.add(new THREE.LineCurve3(cleaned[i], cleaned[i + 1]));
  }
  return path;
}

function bakeCircuitBeamAttributes(
  geometry: THREE.BufferGeometry,
  phaseOffset: number,
  segmentLength: number,
  baseIntensity: number,
  polarizerFlag: number,
  freeSpacePolFlag: number
): void {
  const uvAttr = geometry.getAttribute('uv');
  const vertexCount = geometry.getAttribute('position').count;

  const arcPositions = new Float32Array(vertexCount);
  const baseIntensities = new Float32Array(vertexCount);
  const polarizerFlags = new Float32Array(vertexCount);
  const freeSpacePolFlags = new Float32Array(vertexCount);

  for (let i = 0; i < vertexCount; i += 1) {
    const u = uvAttr ? uvAttr.getX(i) : 0;
    arcPositions[i] = phaseOffset + u * segmentLength;
    baseIntensities[i] = baseIntensity;
    polarizerFlags[i] = polarizerFlag;
    freeSpacePolFlags[i] = freeSpacePolFlag;
  }

  geometry.setAttribute('aArcPos', new THREE.BufferAttribute(arcPositions, 1));
  geometry.setAttribute('aBaseIntensity', new THREE.BufferAttribute(baseIntensities, 1));
  geometry.setAttribute('aPolarizerFlag', new THREE.BufferAttribute(polarizerFlags, 1));
  geometry.setAttribute('aFreeSpacePol', new THREE.BufferAttribute(freeSpacePolFlags, 1));
}

function buildVariableRadiusTubeGeometry(
  curve: THREE.Curve<THREE.Vector3>,
  tubularSegments: number,
  radialSegments: number,
  radiiProfile: number[],
  scale = 1.0
): THREE.BufferGeometry {
  const geo = new THREE.TubeGeometry(curve, tubularSegments, 1.0, radialSegments, false);
  const posAttr = geo.getAttribute('position');
  const normAttr = geo.getAttribute('normal');
  const uvAttr = geo.getAttribute('uv');
  const n = radiiProfile.length;

  for (let i = 0; i < posAttr.count; i += 1) {
    const u = uvAttr ? uvAttr.getX(i) : 0;
    const fIdx = Math.max(0, Math.min(n - 1, u * (n - 1)));
    const i0 = Math.floor(fIdx);
    const i1 = Math.min(n - 1, i0 + 1);
    const t = fIdx - i0;
    const r = Math.max(0.02, (radiiProfile[i0] * (1 - t) + radiiProfile[i1] * t) * scale);

    // Centerline point = pos - normal (since base TubeGeometry radius = 1.0)
    const nx = normAttr.getX(i);
    const ny = normAttr.getY(i);
    const nz = normAttr.getZ(i);
    const cx = posAttr.getX(i) - nx;
    const cy = posAttr.getY(i) - ny;
    const cz = posAttr.getZ(i) - nz;
    posAttr.setXYZ(i, cx + nx * r, cy + ny * r, cz + nz * r);
  }
  posAttr.needsUpdate = true;
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Builds a 2-draw-call merged TSL Uber-Beam (`uber-beam-core` + `uber-beam-halo`)
 * from ANY arbitrary compiled optical circuit (`0` to `64+` branched segments across
 * mirrors, beamsplitters, waveguides, and curved fibers).
 */
export function createLightPathFromCompiled(
  segments: CompiledBeamSegment[],
  hasPolarizer = false
): LightPathAssembly {
  const rootGroup = new THREE.Group();
  rootGroup.name = 'light-path-root';

  if (segments.length === 0) {
    return {
      group: rootGroup,
      coreMesh: null,
      haloMesh: null,
      coreHandle: null,
      haloHandle: null,
      totalLength: 0,
      segmentCount: 0,
      dispose: () => {
        // Nothing to dispose on empty breadboard
      },
    };
  }

  const coreGeometries: THREE.BufferGeometry[] = [];
  const haloGeometries: THREE.BufferGeometry[] = [];
  const segmentRanges: SegmentVertexRange[] = [];
  let vertexCursor = 0;

  let cumulativeArcLength = 0;
  let seenPostPolarizer = false;

  for (const seg of segments) {
    const curve = buildCurveFromPoints(seg.points, seg.isCurved);
    if (!curve) continue;

    const segmentLength = curve.getLength();
    if (segmentLength < 0.002) continue;

    const phaseOffset = cumulativeArcLength;
    cumulativeArcLength += segmentLength;

    if (seg.isFreeSpaceAfterPolarizer) {
      seenPostPolarizer = true;
    }

    const baseIntensity = Number.isFinite(seg.intensity) ? Math.max(0, seg.intensity) : 1.0;
    // Solver-driven intensities already include Jones polarizer attenuation;
    // keep polFlag = 0.0 so beamShader.ts does not apply cos^2(theta) a second time.
    const polFlag = 0.0;
    const freeSpacePolFlag = seg.isFreeSpaceAfterPolarizer ? 1.0 : 0.0;

    // Lean tube tessellation: 10 radial segments, <=48 curved / 16 straight tubular segments
    const tubularSegments = seg.isCurved
      ? Math.min(48, Math.max(24, Math.round(segmentLength * 5)))
      : 16;

    const coreRadius = Math.max(seg.radius, 0.02);
    const haloRadius = coreRadius * 2.65;

    const coreGeo =
      seg.radiusProfile && seg.radiusProfile.length >= 2 && !seg.isCurved
        ? buildVariableRadiusTubeGeometry(curve, tubularSegments, 10, seg.radiusProfile, 1.0)
        : new THREE.TubeGeometry(curve, tubularSegments, coreRadius, 10, false);
    const haloGeo =
      seg.radiusProfile && seg.radiusProfile.length >= 2 && !seg.isCurved
        ? buildVariableRadiusTubeGeometry(curve, tubularSegments, 10, seg.radiusProfile, 2.65)
        : new THREE.TubeGeometry(curve, tubularSegments, haloRadius, 10, false);

    bakeCircuitBeamAttributes(
      coreGeo,
      phaseOffset,
      segmentLength,
      baseIntensity,
      polFlag,
      freeSpacePolFlag
    );
    bakeCircuitBeamAttributes(
      haloGeo,
      phaseOffset,
      segmentLength,
      baseIntensity,
      polFlag,
      freeSpacePolFlag
    );

    const vCount = coreGeo.getAttribute('position').count;
    segmentRanges.push({
      connectionId: seg.connectionId,
      startVertex: vertexCursor,
      vertexCount: vCount,
    });
    vertexCursor += vCount;

    coreGeometries.push(coreGeo);
    haloGeometries.push(haloGeo);
  }

  if (coreGeometries.length === 0) {
    return {
      group: rootGroup,
      coreMesh: null,
      haloMesh: null,
      coreHandle: null,
      haloHandle: null,
      totalLength: 0,
      segmentCount: 0,
      dispose: () => {},
    };
  }

  const mergedCoreGeometry = mergeGeometries(coreGeometries, false);
  const mergedHaloGeometry = mergeGeometries(haloGeometries, false);

  for (const g of coreGeometries) g.dispose();
  for (const g of haloGeometries) g.dispose();

  if (!mergedCoreGeometry || !mergedHaloGeometry) {
    throw new Error('Failed to merge uber-beam geometries.');
  }

  const coreHandle = createUberBeamMaterial({ layer: 'core' });
  const haloHandle = createUberBeamMaterial({ layer: 'halo' });

  // Just 2 FrontSide draw calls for the entire arbitrary optical circuit
  const haloMesh = new THREE.Mesh(mergedHaloGeometry, haloHandle.material);
  haloMesh.name = 'uber-beam-halo';
  haloMesh.renderOrder = 10;
  haloMesh.frustumCulled = false;
  haloMesh.matrixAutoUpdate = false;
  haloMesh.updateMatrix();

  const coreMesh = new THREE.Mesh(mergedCoreGeometry, coreHandle.material);
  coreMesh.name = 'uber-beam-core';
  coreMesh.renderOrder = 11;
  coreMesh.frustumCulled = false;
  coreMesh.matrixAutoUpdate = false;
  coreMesh.updateMatrix();

  rootGroup.add(haloMesh);
  rootGroup.add(coreMesh);

  const builtCount = coreGeometries.length;

  const updateSegmentIntensities = (
    connectionPowerMw: Record<string, number>,
    referencePowerMw: number
  ) => {
    const ref = Math.max(referencePowerMw, 0.05);
    for (const mesh of [coreMesh, haloMesh]) {
      const attr = mesh.geometry.getAttribute('aBaseIntensity') as THREE.BufferAttribute | undefined;
      if (!attr) continue;
      const arr = attr.array as Float32Array;
      for (const range of segmentRanges) {
        const pMw = connectionPowerMw[range.connectionId];
        if (pMw === undefined) continue;
        const val = Math.min(1, Math.max(0, pMw / ref));
        arr.fill(val, range.startVertex, range.startVertex + range.vertexCount);
      }
      attr.needsUpdate = true;
    }
  };

  return {
    group: rootGroup,
    coreMesh,
    haloMesh,
    coreHandle,
    haloHandle,
    totalLength: cumulativeArcLength,
    segmentCount: builtCount,
    updateSegmentIntensities,
    dispose: () => {
      mergedCoreGeometry.dispose();
      mergedHaloGeometry.dispose();
      coreHandle.dispose();
      haloHandle.dispose();
    },
  };
}

/**
 * Backward-compatible helper converting legacy `LightSegmentConfig[]` into `CompiledBeamSegment[]`.
 */
export function createLightPath(
  configs: LightSegmentConfig[] = LIGHT_SEGMENTS
): LightPathAssembly {
  const compiled: CompiledBeamSegment[] = configs.map((cfg) => ({
    id: cfg.id,
    connectionId: cfg.id,
    medium: cfg.isCurved ? 'fiber-uhna3' : 'free-space',
    isCurved: cfg.isCurved,
    radius: cfg.radius,
    points: cfg.points,
    intensity: cfg.intensity,
    powerMw: 10 * cfg.intensity,
    powerDbm: 10,
    isFreeSpaceAfterPolarizer: cfg.id === 'laserToPort',
  }));
  return createLightPathFromCompiled(compiled, true);
}
