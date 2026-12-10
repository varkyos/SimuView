import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  abs,
  attribute,
  float,
  pow,
  select,
  sin,
  uniform,
  vec3,
} from 'three/tsl';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  evaluateLayerIndex,
  getMaterialById,
  type ChipMaterialStack,
  type CrystalCut,
} from '../../physics/materials/materialLibrary';
import {
  getFieldOverlay,
  getFieldOverlayVersion,
  subscribeFieldOverlays,
  type FieldOverlay2D,
} from '../../physics/cosim/fieldOverlayStore';
import type {
  FdtdBox3DUm,
  FdtdFitPreset,
  OpticalParams,
  OpticalTelemetry,
} from '../../types/optics';
import { LIGHT_SEGMENTS, OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';
import { createPostAssembly } from './mounting';
import { createOverheadOpaScreenRig } from './opaScreen';

export interface ChipRig {
  group: THREE.Group;
  update: (params: OpticalParams, telemetry: OpticalTelemetry, dt?: number) => boolean;
  updateAnimation?: (timeSec: number) => void;
  dispose?: () => void;
}

const MAX_HEATERS = 64;
const MAX_EMITTERS = 256;

// Physical µm → 3D chip local scene-unit mapping (chip die is 3.6 X × ~0.57 Y × 3.2 Z)
const FDTD_UM_TO_SCENE_XZ = 0.1; // 36 µm ↔ 3.6 scene units
const FDTD_UM_TO_SCENE_Y = 0.09; // 7 µm ↔ 0.63 scene units

/**
 * Computes realistic physical µm coordinates for the 3D FDTD solid geometric box
 * anchored directly onto the 3D photonic chip die (X ∈ [-18,+18] µm, Y ∈ [-3,+4] µm, Z ∈ [-16,+16] µm).
 */
export function computeFdtdBoxFitPreset(
  preset: FdtdFitPreset,
  params?: Partial<OpticalParams>,
): FdtdBox3DUm {
  const isUpward = params?.opaEmissionMode === 'surface-grating';
  switch (preset) {
    case 'core':
      return {
        enabled: true,
        centerXUm: 0,
        centerYUm: 0.35,
        centerZUm: 0,
        sizeXUm: 6.0,
        sizeYUm: 1.6,
        sizeZUm: 2.2,
        fitPreset: 'core',
      };
    case 'core-cladding':
      return {
        enabled: true,
        centerXUm: 0,
        centerYUm: 0.2,
        centerZUm: 0,
        sizeXUm: 10.0,
        sizeYUm: 4.5,
        sizeZUm: 5.0,
        fitPreset: 'core-cladding',
      };
    case 'mmi-cavity':
      return {
        enabled: true,
        centerXUm: -7.5,
        centerYUm: 0.35,
        centerZUm: 0,
        sizeXUm: 11.0,
        sizeYUm: 3.5,
        sizeZUm: 12.0,
        fitPreset: 'mmi-cavity',
      };
    case 'input-facet':
      return {
        enabled: true,
        centerXUm: -16.5,
        centerYUm: 0.35,
        centerZUm: 0,
        sizeXUm: 7.0,
        sizeYUm: 4.5,
        sizeZUm: 6.0,
        fitPreset: 'input-facet',
      };
    case 'emitter-facet':
      return {
        enabled: true,
        centerXUm: isUpward ? 10.8 : 15.0,
        centerYUm: isUpward ? 0.9 : 0.35,
        centerZUm: 0,
        sizeXUm: 8.0,
        sizeYUm: 4.5,
        sizeZUm: 14.0,
        fitPreset: 'emitter-facet',
      };
    case 'eo-electrodes':
      return {
        enabled: true,
        centerXUm: 2.5,
        centerYUm: 0.4,
        centerZUm: 0,
        sizeXUm: 9.0,
        sizeYUm: 3.5,
        sizeZUm: 8.0,
        fitPreset: 'eo-electrodes',
      };
    case 'full-chip':
    default:
      return {
        enabled: true,
        centerXUm: 0,
        centerYUm: -0.6,
        centerZUm: 0,
        sizeXUm: 32.0,
        sizeYUm: 7.0,
        sizeZUm: 28.0,
        fitPreset: 'full-chip',
      };
  }
}

function getSegmentCurve(segmentId: 'inputFiber' | 'outputFiber'): THREE.CatmullRomCurve3 {
  const seg = LIGHT_SEGMENTS.find((s) => s.id === segmentId);
  if (seg && seg.points.length >= 2) {
    const vectors = seg.points.map(([x, y, z]) => new THREE.Vector3(x, y, z));
    return new THREE.CatmullRomCurve3(vectors, false, 'catmullrom', 0.5);
  }

  const sign = segmentId === 'inputFiber' ? -1 : 1;
  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(sign * 9.6, OPTICAL_AXIS_Y, 0),
    new THREE.Vector3(sign * 5.5, OPTICAL_AXIS_Y, 1.2),
    new THREE.Vector3(sign * POSITIONS.chipHalfLength, OPTICAL_AXIS_Y, 0),
  ]);
}

function createSingleUHNA3Fiber(side: 'input' | 'output'): THREE.Group {
  const id = side === 'input' ? 'inputFiber' : 'outputFiber';
  const facetSign = side === 'input' ? -1 : 1;

  return loadThorlabsModelOrFallback('UHNA3', () => {
    const mats = getHardwareMaterials();
    const sub = new THREE.Group();
    sub.name = `uhna3-${id}`;

    const curve = getSegmentCurve(id);

    const jacketGeo = new THREE.TubeGeometry(curve, 56, 0.165, 12, false);
    const jacketMesh = new THREE.Mesh(jacketGeo, mats.fiberTranslucentBuffer);
    jacketMesh.castShadow = false;
    jacketMesh.renderOrder = 2;
    sub.add(jacketMesh);

    const ferruleLength = 0.62;
    const ferruleX = facetSign * (POSITIONS.chipHalfLength + ferruleLength / 2 + 0.02);

    const ferrule = new THREE.Mesh(
      new THREE.CylinderGeometry(0.14, 0.19, ferruleLength, 14),
      mats.fiberFerruleCeramic
    );
    ferrule.rotation.z = facetSign * (Math.PI / 2);
    ferrule.position.set(ferruleX, OPTICAL_AXIS_Y, 0);
    ferrule.castShadow = false;
    sub.add(ferrule);

    const sleeve = new THREE.Mesh(
      new THREE.CylinderGeometry(0.24, 0.24, 0.36, 14),
      mats.stainlessSteel
    );
    sleeve.rotation.z = Math.PI / 2;
    sleeve.position.set(
      facetSign * (POSITIONS.chipHalfLength + ferruleLength + 0.18),
      OPTICAL_AXIS_Y,
      0
    );
    sleeve.castShadow = false;
    sub.add(sleeve);

    const idBand = new THREE.Mesh(
      new THREE.CylinderGeometry(0.255, 0.255, 0.14, 14),
      mats.fiberJacketBlue
    );
    idBand.rotation.z = Math.PI / 2;
    idBand.position.set(
      facetSign * (POSITIONS.chipHalfLength + ferruleLength + 0.22),
      OPTICAL_AXIS_Y,
      0
    );
    idBand.castShadow = false;
    sub.add(idBand);

    return sub;
  });
}

export function createInputUHNA3Fiber(): THREE.Group {
  return createSingleUHNA3Fiber('input');
}

export function createOutputUHNA3Fiber(): THREE.Group {
  return createSingleUHNA3Fiber('output');
}

/**
 * Post-mounted Thorlabs Fiber Clamp (T711-250 style) at x = +/-5.5, z = 1.2,
 * supporting the UHNA3 fiber cleanly at y = OPTICAL_AXIS_Y (7.5).
 */
export function createFiberClamp(side: 'input' | 'output'): THREE.Group {
  const pos = side === 'input' ? POSITIONS.inputFiberClamp : POSITIONS.outputFiberClamp;

  const root = new THREE.Group();
  root.name = `${side}-fiber-clamp-assembly`;
  root.position.set(pos.x, 0, pos.z);

  const postAssembly = createPostAssembly(OPTICAL_AXIS_Y - 0.45, {
    thumbscrewAngle: side === 'input' ? Math.PI * 0.72 : Math.PI * 0.28,
    holderHeight: 2.9,
    postRadius: 0.52,
  });
  root.add(postAssembly);

  const clampHead = loadThorlabsModelOrFallback('T711-250', () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = `T711-250-${side}`;
    group.position.y = OPTICAL_AXIS_Y;

    const baseBlock = new THREE.Mesh(
      new THREE.BoxGeometry(1.55, 0.46, 1.35),
      mats.blackAnodizedSatin
    );
    baseBlock.position.set(0, -0.38, 0);
    baseBlock.castShadow = true;
    baseBlock.receiveShadow = true;
    group.add(baseBlock);

    const wallGeo = new THREE.BoxGeometry(1.5, 0.26, 0.28);
    for (const zSign of [-1, 1]) {
      const wall = new THREE.Mesh(wallGeo, mats.stainlessSteel);
      wall.position.set(0, -0.05, zSign * 0.34);
      wall.castShadow = false;
      group.add(wall);
    }

    const clampArm = new THREE.Mesh(
      new THREE.BoxGeometry(0.92, 0.16, 1.1),
      mats.blackAnodized
    );
    clampArm.position.set(0, 0.24, 0.08);
    clampArm.castShadow = false;
    group.add(clampArm);

    const thumbscrew = new THREE.Mesh(
      new THREE.CylinderGeometry(0.22, 0.22, 0.34, 14),
      mats.knurledBrass
    );
    thumbscrew.position.set(0.35, 0.42, 0.36);
    thumbscrew.castShadow = false;
    group.add(thumbscrew);

    const pivot = new THREE.Mesh(
      new THREE.CylinderGeometry(0.12, 0.12, 0.36, 10),
      mats.stainlessSteel
    );
    pivot.position.set(-0.45, 0.12, -0.42);
    pivot.castShadow = false;
    group.add(pivot);

    return group;
  });

  root.add(clampHead);
  return root;
}

/**
 * Authentic Thorlabs graduated satin-chrome micrometer with vernier sleeve & speeder tip.
 */
function createMicrometerDrive(length = 2.6): THREE.Group {
  const mats = getHardwareMaterials();
  const group = new THREE.Group();

  const collar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.46, 0.48, 0.28, 16),
    mats.blackAnodizedSatin
  );
  collar.rotation.z = Math.PI / 2;
  collar.position.x = 0.14;
  collar.castShadow = false;
  group.add(collar);

  const barrelLen = length * 0.45;
  const barrel = new THREE.Mesh(
    new THREE.CylinderGeometry(0.32, 0.32, barrelLen, 16),
    mats.silverAnodized
  );
  barrel.rotation.z = Math.PI / 2;
  barrel.position.x = 0.28 + barrelLen / 2;
  barrel.castShadow = false;
  group.add(barrel);

  // Vernier graduation sleeve ring
  const vernierRing = new THREE.Mesh(
    new THREE.CylinderGeometry(0.35, 0.35, 0.16, 16),
    mats.blackAnodizedSatin
  );
  vernierRing.rotation.z = Math.PI / 2;
  vernierRing.position.x = 0.28 + barrelLen - 0.08;
  vernierRing.castShadow = false;
  group.add(vernierRing);

  const thimbleLen = length * 0.42;
  const thimble = new THREE.Mesh(
    new THREE.CylinderGeometry(0.39, 0.39, thimbleLen, 16),
    mats.knurledSteel
  );
  thimble.rotation.z = Math.PI / 2;
  thimble.position.x = 0.28 + barrelLen + thimbleLen / 2;
  thimble.castShadow = false;
  group.add(thimble);

  // Speeder tip cap
  const speederTip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.22, 0.26, 0.36, 14),
    mats.stainlessSteel
  );
  speederTip.rotation.z = Math.PI / 2;
  speederTip.position.x = 0.28 + barrelLen + thimbleLen + 0.18;
  speederTip.castShadow = false;
  group.add(speederTip);

  return group;
}

/**
 * Stationary, perfectly aligned Thorlabs PT3 3-axis stacked dovetail stage + AMA010 Chip Clamp
 * (museum-grade CAD replica with silver gib rails, axis lock thumbscrews, and satin-chrome micrometers).
 */
export function createTranslationStageAndClamp(): THREE.Group {
  const root = new THREE.Group();
  root.name = 'pt3-stage-and-ama010-clamp';
  root.position.set(POSITIONS.chipCenter, 0, 0);

  const mats = getHardwareMaterials();

  const stage = loadThorlabsModelOrFallback('PT3', () => {
    const group = new THREE.Group();
    group.name = 'PT3-xyz-translation-stage';

    // 1. Breadboard base mounting plate
    const basePlate = new THREE.Mesh(
      new THREE.BoxGeometry(6.8, 0.55, 6.2),
      mats.blackAnodized
    );
    basePlate.position.y = 0.275;
    basePlate.castShadow = true;
    basePlate.receiveShadow = true;
    group.add(basePlate);

    const screwGeo = new THREE.CylinderGeometry(0.2, 0.2, 0.22, 12);
    for (const sx of [-2.85, 2.85]) {
      for (const sz of [-2.55, 2.55]) {
        const screw = new THREE.Mesh(screwGeo, mats.knurledSteel);
        screw.position.set(sx, 0.66, sz);
        screw.castShadow = false;
        group.add(screw);
      }
    }

    // 2. X-Axis dovetail stage with silver gib rails & lock thumbscrew
    const xLower = new THREE.Mesh(
      new THREE.BoxGeometry(5.6, 0.72, 5.2),
      mats.blackAnodizedSatin
    );
    xLower.position.y = 0.91;
    xLower.castShadow = true;
    xLower.receiveShadow = true;
    group.add(xLower);

    const gibRailXGeo = new THREE.BoxGeometry(5.55, 0.14, 0.22);
    for (const rz of [-2.55, 2.55]) {
      const gib = new THREE.Mesh(gibRailXGeo, mats.silverAnodized);
      gib.position.set(0, 1.32, rz);
      gib.castShadow = false;
      group.add(gib);
    }

    const xUpper = new THREE.Mesh(
      new THREE.BoxGeometry(5.4, 0.72, 5.0),
      mats.blackAnodized
    );
    xUpper.position.y = 1.72;
    xUpper.castShadow = true;
    xUpper.receiveShadow = true;
    group.add(xUpper);

    const xMic = createMicrometerDrive(2.5);
    xMic.rotation.y = Math.PI;
    xMic.position.set(-2.7, 1.35, 1.2);
    group.add(xMic);

    // Axis lock thumbscrew on +Z face
    const xLock = new THREE.Mesh(
      new THREE.CylinderGeometry(0.18, 0.18, 0.36, 12),
      mats.knurledBrass
    );
    xLock.rotation.x = Math.PI / 2;
    xLock.position.set(1.6, 1.35, 2.72);
    xLock.castShadow = false;
    group.add(xLock);

    // 3. Z-Axis dovetail stage with silver gib rails & front micrometer
    const zStage = new THREE.Mesh(
      new THREE.BoxGeometry(5.0, 1.48, 4.8),
      mats.blackAnodizedSatin
    );
    zStage.position.y = 2.82;
    zStage.castShadow = true;
    zStage.receiveShadow = true;
    group.add(zStage);

    const gibRailZGeo = new THREE.BoxGeometry(0.22, 0.14, 4.75);
    for (const rx of [-2.45, 2.45]) {
      const gib = new THREE.Mesh(gibRailZGeo, mats.silverAnodized);
      gib.position.set(rx, 2.82, 0);
      gib.castShadow = false;
      group.add(gib);
    }

    const zMic = createMicrometerDrive(2.6);
    zMic.rotation.y = -Math.PI / 2;
    zMic.position.set(0, 2.82, 2.4);
    group.add(zMic);

    // 4. Vertical Y-Axis elevation stage + top platform (top at y = 6.91)
    const yBase = new THREE.Mesh(
      new THREE.BoxGeometry(4.4, 1.1, 4.2),
      mats.blackAnodized
    );
    yBase.position.y = 4.11;
    yBase.castShadow = true;
    yBase.receiveShadow = true;
    group.add(yBase);

    const yMic = createMicrometerDrive(2.2);
    yMic.rotation.z = Math.PI / 2;
    yMic.position.set(2.35, 3.8, 1.15);
    group.add(yMic);

    const yColumn = new THREE.Mesh(
      new THREE.BoxGeometry(3.8, 1.9, 3.6),
      mats.blackAnodizedSatin
    );
    yColumn.position.y = 5.6;
    yColumn.castShadow = true;
    yColumn.receiveShadow = true;
    group.add(yColumn);

    const topPlatform = new THREE.Mesh(
      new THREE.BoxGeometry(4.4, 0.38, 4.4),
      mats.blackAnodized
    );
    topPlatform.position.y = 6.72;
    topPlatform.castShadow = true;
    topPlatform.receiveShadow = true;
    group.add(topPlatform);

    return group;
  });

  root.add(stage);

  // AMA010 Chip Clamp (sized wide enough to cleanly hold both the 1.8 waveguide chip and 3.2 PIC-OPA die)
  const chipClamp = loadThorlabsModelOrFallback('AMA010', () => {
    const group = new THREE.Group();
    group.name = 'AMA010-chip-clamp';

    const waferBottomY = 6.96;
    const pedestalHeight = waferBottomY - 6.91;

    const pedestal = new THREE.Mesh(
      new THREE.BoxGeometry(3.9, pedestalHeight, 3.6),
      mats.blackAnodizedSatin
    );
    pedestal.position.y = 6.91 + pedestalHeight / 2;
    pedestal.castShadow = true;
    pedestal.receiveShadow = true;
    group.add(pedestal);

    for (const zSign of [-1, 1]) {
      const clampPost = new THREE.Mesh(
        new THREE.CylinderGeometry(0.2, 0.22, 0.85, 14),
        mats.stainlessSteel
      );
      clampPost.position.set(-0.6, 6.91 + 0.425, zSign * 1.92);
      clampPost.castShadow = false;
      group.add(clampPost);

      const nut = new THREE.Mesh(
        new THREE.CylinderGeometry(0.24, 0.24, 0.18, 14),
        mats.knurledBrass
      );
      nut.position.set(-0.6, 6.91 + 0.9, zSign * 1.92);
      nut.castShadow = false;
      group.add(nut);

      // Rest flush on the BOX top deck (y = 7.47) along the outer ±Z rim
      const arm = new THREE.Mesh(
        new THREE.BoxGeometry(0.28, 0.08, 0.72),
        mats.stainlessSteel
      );
      arm.position.set(-0.6, 7.47 + 0.04, zSign * 1.62);
      arm.castShadow = false;
      group.add(arm);
    }

    return group;
  });

  root.add(chipClamp);
  return root;
}

// ---------------------------------------------------------------------------
// Procedural 2D Planar Photonic Waveguide Geometry Builders (Extruded Ribbons)
// ---------------------------------------------------------------------------

function polylineLength2D(points: [number, number][]): number {
  let len = 0;
  for (let i = 1; i < points.length; i++) {
    len += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return len;
}

/**
 * Extrudes a clean, watertight 3D rectangular-profile waveguide strip along a 3D (x, y, z) polyline
 * (where y is the bottom elevation of the waveguide ridge at each point).
 * Emits `aArcPos`, `aChannelIdx`, and `aPartFlag` vertex attributes for the TSL guided-wave shader.
 * Returns a non-indexed BufferGeometry with crisp CAD normals ready for mergeGeometries().
 */
function buildWaveguideRibbon3D(
  points: [number, number, number][],
  width: number,
  height: number,
  arcStart = 0,
  channelIdx = -1,
  partFlag = 0,
): THREE.BufferGeometry {
  const n = points.length;
  const halfW = width * 0.5;

  const leftPts: [number, number, number][] = [];
  const rightPts: [number, number, number][] = [];
  const cumArc: number[] = new Array<number>(n);
  cumArc[0] = arcStart;

  for (let i = 0; i < n; i++) {
    const [x, y, z] = points[i];
    if (i > 0) {
      const [px, py, pz] = points[i - 1];
      cumArc[i] = cumArc[i - 1] + Math.hypot(x - px, y - py, z - pz);
    }
    let dx = 0;
    let dz = 0;
    if (i === 0) {
      dx = points[1][0] - x;
      dz = points[1][2] - z;
    } else if (i === n - 1) {
      dx = x - points[i - 1][0];
      dz = z - points[i - 1][2];
    } else {
      const dx1 = x - points[i - 1][0];
      const dz1 = z - points[i - 1][2];
      const l1 = Math.hypot(dx1, dz1) || 1;
      const dx2 = points[i + 1][0] - x;
      const dz2 = points[i + 1][2] - z;
      const l2 = Math.hypot(dx2, dz2) || 1;
      dx = dx1 / l1 + dx2 / l2;
      dz = dz1 / l1 + dz2 / l2;
    }
    const len = Math.hypot(dx, dz) || 1;
    const nx = -dz / len;
    const nz = dx / len;
    leftPts.push([x + nx * halfW, y, z + nz * halfW]);
    rightPts.push([x - nx * halfW, y, z - nz * halfW]);
  }

  const verts: number[] = [];
  const arcPos: number[] = [];
  const pushQuad = (
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    d: [number, number, number],
    arcA: number,
    arcB: number,
    arcC: number,
    arcD: number,
  ) => {
    verts.push(...a, ...b, ...c, ...a, ...c, ...d);
    arcPos.push(arcA, arcB, arcC, arcA, arcC, arcD);
  };

  for (let i = 0; i < n - 1; i++) {
    const [lx0, y0, lz0] = leftPts[i];
    const [rx0, , rz0] = rightPts[i];
    const [lx1, y1, lz1] = leftPts[i + 1];
    const [rx1, , rz1] = rightPts[i + 1];
    const ty0 = y0 + height;
    const ty1 = y1 + height;
    const s0 = cumArc[i];
    const s1 = cumArc[i + 1];

    // Top face (+Y)
    pushQuad([lx0, ty0, lz0], [lx1, ty1, lz1], [rx1, ty1, rz1], [rx0, ty0, rz0], s0, s1, s1, s0);
    // Bottom face (-Y)
    pushQuad([rx0, y0, rz0], [rx1, y1, rz1], [lx1, y1, lz1], [lx0, y0, lz0], s0, s1, s1, s0);
    // Left wall
    pushQuad([lx0, y0, lz0], [lx1, y1, lz1], [lx1, ty1, lz1], [lx0, ty0, lz0], s0, s1, s1, s0);
    // Right wall
    pushQuad([rx1, y1, rz1], [rx0, y0, rz0], [rx0, ty0, rz0], [rx1, ty1, rz1], s1, s0, s0, s1);
  }

  // Start & end caps
  const [slx, sy, slz] = leftPts[0];
  const [srx, , srz] = rightPts[0];
  const sStart = cumArc[0];
  pushQuad(
    [srx, sy, srz],
    [slx, sy, slz],
    [slx, sy + height, slz],
    [srx, sy + height, srz],
    sStart,
    sStart,
    sStart,
    sStart,
  );

  const [elx, ey, elz] = leftPts[n - 1];
  const [erx, , erz] = rightPts[n - 1];
  const sEnd = cumArc[n - 1];
  pushQuad(
    [elx, ey, elz],
    [erx, ey, erz],
    [erx, ey + height, erz],
    [elx, ey + height, elz],
    sEnd,
    sEnd,
    sEnd,
    sEnd,
  );

  const vertCount = arcPos.length;
  const chanArr = new Float32Array(vertCount);
  chanArr.fill(channelIdx);
  const partArr = new Float32Array(vertCount);
  partArr.fill(partFlag);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  geo.setAttribute('aArcPos', new THREE.Float32BufferAttribute(arcPos, 1));
  geo.setAttribute('aChannelIdx', new THREE.BufferAttribute(chanArr, 1));
  geo.setAttribute('aPartFlag', new THREE.BufferAttribute(partArr, 1));
  geo.computeVertexNormals();
  return geo;
}

/**
 * Convenience wrapper for flat planar 2D waveguides at constant baseY.
 */
function buildWaveguideRibbon(
  points: [number, number][],
  width: number,
  height: number,
  baseY: number,
  arcStart = 0,
  channelIdx = -1,
  partFlag = 0,
): THREE.BufferGeometry {
  return buildWaveguideRibbon3D(
    points.map(([x, z]) => [x, baseY, z]),
    width,
    height,
    arcStart,
    channelIdx,
    partFlag,
  );
}

/**
 * Generates a smooth cosine S-bend polyline from (x0, z0) to (x1, z1).
 */
function sampleCosineSBend(
  x0: number,
  z0: number,
  x1: number,
  z1: number,
  segments = 16,
): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const x = x0 + (x1 - x0) * t;
    const z = z0 + (z1 - z0) * 0.5 * (1 - Math.cos(Math.PI * t));
    pts.push([x, z]);
  }
  return pts;
}

/**
 * Rounds sharp corners of an orthogonal/Manhattan waveguide routing path with smooth arcs.
 */
function sampleRoundedPolyline(
  waypoints: [number, number][],
  radius: number,
  arcSteps = 5,
): [number, number][] {
  if (waypoints.length <= 2) return waypoints;
  const out: [number, number][] = [waypoints[0]];

  for (let i = 1; i < waypoints.length - 1; i++) {
    const pPrev = waypoints[i - 1];
    const pCurr = waypoints[i];
    const pNext = waypoints[i + 1];

    const v1x = pPrev[0] - pCurr[0];
    const v1z = pPrev[1] - pCurr[1];
    const l1 = Math.hypot(v1x, v1z);

    const v2x = pNext[0] - pCurr[0];
    const v2z = pNext[1] - pCurr[1];
    const l2 = Math.hypot(v2x, v2z);

    if (l1 < 1e-4 || l2 < 1e-4) {
      out.push(pCurr);
      continue;
    }

    const r = Math.min(radius, l1 * 0.45, l2 * 0.45);
    const aStart: [number, number] = [pCurr[0] + (v1x / l1) * r, pCurr[1] + (v1z / l1) * r];
    const aEnd: [number, number] = [pCurr[0] + (v2x / l2) * r, pCurr[1] + (v2z / l2) * r];

    for (let s = 0; s <= arcSteps; s++) {
      const t = s / arcSteps;
      const omt = 1 - t;
      const bx = omt * omt * aStart[0] + 2 * omt * t * pCurr[0] + t * t * aEnd[0];
      const bz = omt * omt * aStart[1] + 2 * omt * t * pCurr[1] + t * t * aEnd[1];
      out.push([bx, bz]);
    }
  }

  out.push(waypoints[waypoints.length - 1]);
  return out;
}

/**
 * Helper converting a standard BoxGeometry at (cx, baseY, cz) into a clean non-indexed
 * BufferGeometry matching buildWaveguideRibbon3D's attribute layout for mergeGeometries().
 */
function createBoxRibbonPart(
  lenX: number,
  heightY: number,
  widthZ: number,
  cx: number,
  baseY: number,
  cz: number,
  arcStart = 0,
  channelIdx = -1,
  partFlag = 0,
): THREE.BufferGeometry {
  const box = new THREE.BoxGeometry(lenX, heightY, widthZ);
  box.translate(cx, baseY + heightY * 0.5, cz);
  const nonIdx = box.toNonIndexed();
  box.dispose();
  nonIdx.deleteAttribute('uv');

  const posAttr = nonIdx.getAttribute('position');
  const vertCount = posAttr.count;
  const xMin = cx - lenX * 0.5;
  const arcArr = new Float32Array(vertCount);
  const chanArr = new Float32Array(vertCount);
  const partArr = new Float32Array(vertCount);
  for (let i = 0; i < vertCount; i++) {
    arcArr[i] = arcStart + (posAttr.getX(i) - xMin);
    chanArr[i] = channelIdx;
    partArr[i] = partFlag;
  }
  nonIdx.setAttribute('aArcPos', new THREE.BufferAttribute(arcArr, 1));
  nonIdx.setAttribute('aChannelIdx', new THREE.BufferAttribute(chanArr, 1));
  nonIdx.setAttribute('aPartFlag', new THREE.BufferAttribute(partArr, 1));
  return nonIdx;
}

// ---------------------------------------------------------------------------
// TSL Guided-Wave & Birefringent Phase-Front Material (WebGPU + WebGL2 Safe)
// ---------------------------------------------------------------------------

interface WaveguideWaveMaterialHandle {
  material: MeshStandardNodeMaterial;
  uniforms: {
    uTime: { value: number };
    uNEffTE: { value: number };
    uNEffTM: { value: number };
    uPolarizationMode: { value: number };
    uPhaseStep: { value: number };
    uWaveOpacity: { value: number };
    uBaseEmissive: { value: THREE.Color };
  };
}

function createWaveguideWaveMaterial(): WaveguideWaveMaterialHandle {
  const uTime = uniform(0);
  const uNEffTE = uniform(1.75);
  const uNEffTM = uniform(1.65);
  const uPolarizationMode = uniform(0);
  const uPhaseStep = uniform(0);
  const uWaveOpacity = uniform(0.85);
  const uBaseEmissive = uniform(new THREE.Color(0x6a35a6));

  const aArcPos = attribute('aArcPos', 'float');
  const aChannelIdx = attribute('aChannelIdx', 'float');
  const aPartFlag = attribute('aPartFlag', 'float');

  // Optical wavenumber scaling: higher n_eff visibly compresses guided wavelength (lambda_0 / n_eff)
  const k0 = float(14.0);
  const omega = float(9.0);

  // Apply per-channel steering phase shift downstream of (and across) the phase-shifter zone
  const hasChan = aChannelIdx.greaterThan(float(-0.5));
  const chanPhase = select(hasChan, aChannelIdx.mul(uPhaseStep), float(0.0));

  const phiTE = aArcPos.mul(k0).mul(uNEffTE).sub(uTime.mul(omega)).add(chanPhase);
  const phiTM = aArcPos.mul(k0).mul(uNEffTM).sub(uTime.mul(omega)).add(chanPhase);

  // Crisp luminous traveling phase-front crests
  const waveTE = pow(sin(phiTE).mul(0.5).add(0.5), float(2.5));
  const waveTM = pow(sin(phiTM).mul(0.5).add(0.5), float(2.5));

  // Subtle boost in MMI cavities (partFlag == 1) and emitter tapers (partFlag == 3)
  const isMmi = abs(aPartFlag.sub(float(1.0))).lessThan(float(0.25));
  const isEmitter = aPartFlag.greaterThan(float(2.5));
  const zoneGain = select(isMmi, float(1.18), select(isEmitter, float(1.22), float(1.0)));

  // Distinct polarization colors so dual-mode birefringent walk-off is unmistakable on the die
  const colorTE = vec3(0.18, 0.88, 1.0); // Electric cyan (TE)
  const colorTM = vec3(1.0, 0.24, 0.72); // Vibrant magenta (TM)

  const teEmissive = colorTE.mul(waveTE).mul(1.35);
  const tmEmissive = colorTM.mul(waveTM).mul(1.35);
  const dualEmissive = colorTE.mul(waveTE).add(colorTM.mul(waveTM)).mul(0.95);

  const singleEmissive = select(uPolarizationMode.greaterThan(float(0.5)), tmEmissive, teEmissive);
  const waveEmissive = select(
    uPolarizationMode.greaterThan(float(1.5)),
    dualEmissive,
    singleEmissive,
  );

  const mat = new MeshStandardNodeMaterial({
    color: 0xd09cf8,
    roughness: 0.2,
    metalness: 0.22,
  });
  mat.userData.sharedCachedMaterial = false;
  mat.emissiveNode = uBaseEmissive
    .mul(0.45)
    .add(waveEmissive.mul(zoneGain).mul(uWaveOpacity));

  return {
    material: mat,
    uniforms: {
      uTime,
      uNEffTE,
      uNEffTM,
      uPolarizationMode,
      uPhaseStep,
      uWaveOpacity,
      uBaseEmissive,
    },
  };
}

// ---------------------------------------------------------------------------
// Live Simulation DataTexture Field Colormappers (RGBAFormat + UnsignedByteType)
// ---------------------------------------------------------------------------

function evalInfernoRgb(t: number): [number, number, number] {
  const x = THREE.MathUtils.clamp(t, 0, 1);
  if (x < 0.25) {
    const u = x / 0.25;
    return [Math.round(87 * u), Math.round(16 * u), Math.round(4 + 106 * u)];
  }
  if (x < 0.5) {
    const u = (x - 0.25) / 0.25;
    return [
      Math.round(87 + 101 * u),
      Math.round(16 + 39 * u),
      Math.round(110 - 26 * u),
    ];
  }
  if (x < 0.75) {
    const u = (x - 0.5) / 0.25;
    return [
      Math.round(188 + 61 * u),
      Math.round(55 + 87 * u),
      Math.round(84 - 75 * u),
    ];
  }
  const u = (x - 0.75) / 0.25;
  return [
    Math.round(249 + 3 * u),
    Math.round(142 + 113 * u),
    Math.round(9 + 155 * u),
  ];
}

function updateFieldOverlayDataTexture(
  existing: THREE.DataTexture | null,
  overlay: FieldOverlay2D,
  mode: 'inferno' | 'inferno-phase' | 'bipolar',
): THREE.DataTexture {
  const w = Math.max(1, overlay.width | 0);
  const h = Math.max(1, overlay.height | 0);
  const pixelCount = w * h;

  let tex = existing;
  if (!tex || tex.image.width !== w || tex.image.height !== h) {
    if (tex) tex.dispose();
    const buf = new Uint8Array(pixelCount * 4);
    tex = new THREE.DataTexture(buf, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
  }

  const data = tex.image.data as Uint8Array;
  const intensity = overlay.intensity;
  const signed = overlay.signedFieldOrPhase;

  if (mode === 'bipolar' && signed && signed.length >= pixelCount) {
    for (let i = 0; i < pixelCount; i++) {
      const v = THREE.MathUtils.clamp(signed[i], -1, 1);
      const mag = Math.abs(v);
      const boost = Math.pow(mag, 0.72);
      const off = i * 4;
      if (v >= 0) {
        data[off] = Math.round(255 * Math.min(1, 0.35 + 0.65 * boost));
        data[off + 1] = Math.round(78 * boost + 40 * boost * boost);
        data[off + 2] = Math.round(42 * boost);
      } else {
        data[off] = Math.round(28 * boost);
        data[off + 1] = Math.round(135 * boost + 85 * boost * boost);
        data[off + 2] = Math.round(255 * Math.min(1, 0.38 + 0.62 * boost));
      }
      data[off + 3] = Math.round(THREE.MathUtils.clamp(boost * 1.15, 0, 0.92) * 255);
    }
  } else {
    const usePhaseRipple = mode === 'inferno-phase' && signed && signed.length >= pixelCount;
    for (let i = 0; i < pixelCount; i++) {
      const raw = i < intensity.length ? intensity[i] : 0;
      const val = THREE.MathUtils.clamp(raw, 0, 1);
      const ripple = usePhaseRipple ? 0.84 + 0.16 * Math.cos(signed[i]) : 1.0;
      const [r, g, b] = evalInfernoRgb(val);
      const off = i * 4;
      data[off] = Math.min(255, Math.round(r * ripple));
      data[off + 1] = Math.min(255, Math.round(g * ripple));
      data[off + 2] = Math.min(255, Math.round(b * ripple));
      data[off + 3] = Math.round(THREE.MathUtils.clamp(Math.pow(val, 0.65) * 0.95, 0, 0.95) * 255);
    }
  }

  tex.needsUpdate = true;
  return tex;
}

/**
 * Dual-mode Photonic Chip Rig resting on the PT3 + AMA010 chuck:
 * Preserves the signature Lumerical 3-layer wafer stack (terracotta Si handle + dark-slate
 * BOX with warm rose-oxide top deck + crisp lavender-violet extruded waveguides) across every
 * configuration:
 *  - `opa` mode: full 4-stage 1->2->4->8->16 binary MMI splitter tree with sweeping cosine S-bends,
 *    16 straight parallel phase-shifter channels, and switchable emitter architectures:
 *      - `end-fire` (+X, 1D linear): smooth planar fan-in to longitudinal tapers flush on the +X edge.
 *      - `end-fire` (+X, 2D planar / TFLN 4x4): 3D multi-layer adiabatic escalator waveguides feeding
 *        a vertically stacked 2D end-fire emitter matrix embedded strictly flush on the +X cleaved edge.
 *      - `surface-grating` (+Y): concentric rounded routing into an upward etched grating array +
 *        cantilevered overhead far-field imaging canopy.
 *  - `photodetector` mode: matching 3-layer Lumerical wafer stack with straight edge-coupled waveguide.
 */
export function createChipRig(): ChipRig {
  const root = new THREE.Group();
  root.name = 'dual-mode-photonic-chip-rig';
  root.position.set(POSITIONS.chipCenter, 0, 0);

  const mats = getHardwareMaterials();
  const chipLength = POSITIONS.chipHalfLength * 2; // 3.6
  // Authentic Lumerical XZ/YZ 3-layer wafer proportions sitting on the AMA010 thermal plate (y = 6.96)
  // Handle (0.39) + BOX (0.12) + Waveguide (0.064) = 0.574 total die height; waveguide center = 7.502 (= OPTICAL_AXIS_Y)
  const waferBottomY = 6.96;
  const handleH = 0.39;
  const boxH = 0.12;
  const wgH = 0.064;
  const wgW = 0.025;
  const wgBaseY = waferBottomY + handleH + boxH; // 7.47

  // Clone chip-specific materials so dynamic ChipMaterialStack updates never mutate the shared cache
  const handleMat = mats.picSiliconHandle.clone();
  handleMat.userData.sharedCachedMaterial = false;
  const boxSideMat = mats.picBoxOxide.clone();
  boxSideMat.userData.sharedCachedMaterial = false;
  const boxTopMat = mats.picBoxTopDeck.clone();
  boxTopMat.userData.sharedCachedMaterial = false;
  const eoFilmMat = mats.picEoFilm.clone();
  eoFilmMat.userData.sharedCachedMaterial = false;
  const topCladdingMat = mats.picTopCladding.clone();
  topCladdingMat.userData.sharedCachedMaterial = false;
  const pdCoreMat = mats.picWaveguideCore.clone();
  pdCoreMat.userData.sharedCachedMaterial = false;
  const wgFacetMat = mats.picWaveguideCore.clone();
  wgFacetMat.userData.sharedCachedMaterial = false;
  const heaterMat = mats.tinHeaterInstance.clone();
  heaterMat.userData.sharedCachedMaterial = false;
  const opticAxisMat = mats.opticAxisGizmo.clone();
  opticAxisMat.userData.sharedCachedMaterial = false;
  const opticAxisHaloMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.35,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    toneMapped: false,
  });
  opticAxisHaloMat.userData.sharedCachedMaterial = false;

  // TSL animated traveling-wave & birefringent phase-front material for activeDynamicWgMesh
  const wgWaveMatHandle = createWaveguideWaveMaterial();

  // Multi-material BOX: dark charcoal on XZ/YZ cross-section sides, warm dusty-rose top deck (XY view!)
  const boxSideAndTopMats = [
    boxSideMat,
    boxSideMat,
    boxTopMat,
    boxSideMat,
    boxSideMat,
    boxSideMat,
  ];

  // ---------------------------------------------------------------------------
  // Mode 1: Classic Photodetector Straight Waveguide Chip (matching 3-layer stack)
  // ---------------------------------------------------------------------------
  const pdChipGroup = new THREE.Group();
  pdChipGroup.name = 'classic-waveguide-chip';
  pdChipGroup.userData.dynamic = true;

  const pdHandle = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, handleH, 1.8),
    handleMat
  );
  pdHandle.position.y = waferBottomY + handleH * 0.5;
  pdHandle.castShadow = true;
  pdHandle.receiveShadow = true;
  pdChipGroup.add(pdHandle);

  const pdBox = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, boxH, 1.8),
    boxSideAndTopMats
  );
  pdBox.position.y = waferBottomY + handleH + boxH * 0.5;
  pdBox.castShadow = true;
  pdBox.receiveShadow = true;
  pdChipGroup.add(pdBox);

  const pdWaveguide = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, wgH, 0.12),
    pdCoreMat
  );
  pdWaveguide.position.y = wgBaseY + wgH * 0.5;
  pdChipGroup.add(pdWaveguide);

  const pdTaperGeo = new THREE.BoxGeometry(0.26, wgH, 0.22);
  for (const xSign of [-1, 1]) {
    const taper = new THREE.Mesh(pdTaperGeo, pdCoreMat);
    taper.position.set(xSign * (POSITIONS.chipHalfLength - 0.13), wgBaseY + wgH * 0.5, 0);
    pdChipGroup.add(taper);
  }

  root.add(pdChipGroup);

  // ---------------------------------------------------------------------------
  // Mode 2: Lumerical-Grade 3-Layer Planar PIC-OPA Die (3.6 X × 3.2 Z)
  // ---------------------------------------------------------------------------
  const opaChipGroup = new THREE.Group();
  opaChipGroup.name = 'pic-opa-die';
  opaChipGroup.userData.dynamic = true;

  const opaWidthZ = 3.2;

  // Layer 1 (Bottom): Silicon Handle Substrate (terracotta red wafer cross-section)
  // Unit-height box scaled dynamically so 2D end-fire cleanly allocates a deeper photonic oxide cladding stack
  // above the unbroken terracotta silicon handle without ever cutting into the silicon substrate!
  const handleMesh = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, 1.0, opaWidthZ),
    handleMat
  );
  handleMesh.scale.y = handleH;
  handleMesh.position.y = waferBottomY + handleH * 0.5;
  handleMesh.castShadow = true;
  handleMesh.receiveShadow = true;
  opaChipGroup.add(handleMesh);

  // Layer 2 (Middle): Buried Oxide / Multi-Layer Photonic Cladding (charcoal sides & warm rose-oxide top deck)
  const boxLayerMesh = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, 1.0, opaWidthZ),
    boxSideAndTopMats
  );
  boxLayerMesh.scale.y = boxH;
  boxLayerMesh.position.y = waferBottomY + handleH + boxH * 0.5;
  boxLayerMesh.castShadow = true;
  boxLayerMesh.receiveShadow = true;
  opaChipGroup.add(boxLayerMesh);

  // Optional Layer 2.5: Thin Electro-Optic Film Slab (e.g. TFLN / BTO / AlN) atop the BOX deck
  const eoFilmH = 0.016;
  const eoFilmMesh = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength - 0.01, eoFilmH, opaWidthZ - 0.01),
    eoFilmMat
  );
  eoFilmMesh.name = 'pic-eo-film-slab';
  eoFilmMesh.position.y = wgBaseY + eoFilmH * 0.5;
  eoFilmMesh.castShadow = false;
  eoFilmMesh.receiveShadow = false;
  eoFilmMesh.renderOrder = 3;
  eoFilmMesh.visible = false;
  opaChipGroup.add(eoFilmMesh);

  // Optional Layer 4: Semi-Transparent Top Cladding Film (SiO2 translucent glass vs Air hidden)
  const topCladH = 0.088;
  const topCladdingMesh = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength + 0.006, topCladH, opaWidthZ + 0.006),
    topCladdingMat
  );
  topCladdingMesh.name = 'pic-top-cladding-film';
  topCladdingMesh.position.y = wgBaseY + topCladH * 0.5 + 0.006;
  topCladdingMesh.castShadow = false;
  topCladdingMesh.receiveShadow = false;
  topCladdingMesh.renderOrder = 5;
  topCladdingMesh.visible = false;
  opaChipGroup.add(topCladdingMesh);

  // Toggleable Optic-Axis (c-axis) Gizmo on the front-left die corner
  const opticAxisGroup = new THREE.Group();
  opticAxisGroup.name = 'pic-optic-axis-gizmo';
  opticAxisGroup.position.set(-chipLength * 0.5 + 0.28, wgBaseY + 0.14, opaWidthZ * 0.5 - 0.24);
  opticAxisGroup.visible = false;

  const opticOriginSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.036, 12, 12),
    opticAxisMat
  );
  opticOriginSphere.renderOrder = 14;
  opticAxisGroup.add(opticOriginSphere);

  const opticAxisArrowGroup = new THREE.Group();
  opticAxisArrowGroup.name = 'pic-optic-axis-arrow';

  const opticShaft = new THREE.Mesh(
    new THREE.CylinderGeometry(0.014, 0.014, 0.42, 10),
    opticAxisMat
  );
  opticShaft.position.y = 0.21;
  opticShaft.renderOrder = 14;
  opticAxisArrowGroup.add(opticShaft);

  const opticHead = new THREE.Mesh(
    new THREE.ConeGeometry(0.044, 0.13, 12),
    opticAxisMat
  );
  opticHead.position.y = 0.485;
  opticHead.renderOrder = 14;
  opticAxisArrowGroup.add(opticHead);

  const opticHalo = new THREE.Mesh(
    new THREE.CylinderGeometry(0.032, 0.032, 0.44, 10),
    opticAxisHaloMat
  );
  opticHalo.position.y = 0.22;
  opticHalo.renderOrder = 13;
  opticAxisArrowGroup.add(opticHalo);

  opticAxisGroup.add(opticAxisArrowGroup);
  opaChipGroup.add(opticAxisGroup);

  // Sleek low-profile perimeter micro-bond pads along the outer ±Z rim (outside waveguide mask)
  const padGeo = new THREE.BoxGeometry(0.14, 0.016, 0.12);
  for (const zSign of [-1, 1]) {
    for (let i = 0; i < 8; i++) {
      const pad = new THREE.Mesh(padGeo, mats.goldBondPad);
      pad.position.set(-1.05 + i * 0.3, wgBaseY + 0.008, zSign * (opaWidthZ / 2 - 0.12));
      pad.castShadow = false;
      opaChipGroup.add(pad);
    }
  }

  // ---------------------------------------------------------------------------
  // Dynamic Photonic Mask Builder:
  // Scales the recursive balanced binary MMI splitter tree (N - 1 splitters),
  // N parallel phase-shifter waveguides, and 1-to-1 emitter routing dynamically
  // with the active emitter count (Nz / Ny) and emission architecture.
  // - End-Fire (1D & 2D): Top layer is exposed on the dusty-rose BOX deck and
  //   connects 1-to-1 to the top row of emitters at +X; in 2D mode the remaining
  //   (Ny - 1) waveguide layers are buried inside the dark-slate oxide cladding.
  // - Surface-Grating (+Y): Scales the MMI tree and concentric/column waveguides
  //   1-to-1 to feed every upward grating emitter on the top surface.
  // ---------------------------------------------------------------------------
  const busStartX = -0.11;
  const busEndX = 0.58;
  const surfCenterX = POSITIONS.opaSurfaceCenterOffsetX; // +1.08

  interface DynamicMaskSpec {
    isUpward: boolean;
    is2D: boolean;
    nZ: number;
    nY: number;
    topWgH: number;
    endFireTargetZs: number[];
    endFireTipW: number;
    surfPitch: number;
    surfSpanX: number;
    surfSpanZ: number;
  }

  interface MmiRect {
    x: number;
    z: number;
    len: number;
    w: number;
  }

  interface DynamicMaskResult {
    geometry: THREE.BufferGeometry;
    busZs: number[];
    traceW: number;
    mmiRects: MmiRect[];
  }

  const buildDynamicPicWaveguideGeometry = (spec: DynamicMaskSpec): DynamicMaskResult => {
    const {
      isUpward,
      is2D,
      nZ,
      nY,
      topWgH,
      endFireTargetZs,
      endFireTipW,
      surfPitch,
      surfSpanX,
      surfSpanZ,
    } = spec;

    // Determine exact exposed top-layer channel count
    const useDedicated2DSurface = isUpward && is2D && nZ * nY <= 16;
    const nChannels = useDedicated2DSurface
      ? Math.max(2, nZ * nY)
      : Math.max(2, Math.min(nZ, MAX_HEATERS));

    const busSpanZ =
      nChannels <= 2
        ? 0.52
        : nChannels <= 4
          ? 1.04
          : nChannels <= 8
            ? 1.64
            : nChannels <= 16
              ? 2.16
              : 2.38;

    const busZs: number[] = [];
    for (let k = 0; k < nChannels; k++) {
      busZs.push(nChannels === 1 ? 0 : -busSpanZ * 0.5 + (k / (nChannels - 1)) * busSpanZ);
    }

    const busPitch = busSpanZ / Math.max(nChannels - 1, 1);
    const traceW = THREE.MathUtils.clamp(busPitch * 0.34, 0.0085, 0.026);
    const bendSegs = nChannels > 24 ? 8 : 14;

    const parts: THREE.BufferGeometry[] = [];
    const mmiRects: MmiRect[] = [];
    const busEntryArcs: number[] = new Array<number>(nChannels).fill(1.65);

    // Compute balanced binary MMI splitter tree stage X positions
    const maxDepth = Math.max(1, Math.ceil(Math.log2(nChannels)));
    const mmiLen = THREE.MathUtils.clamp(0.18 - maxDepth * 0.012, 0.082, 0.165);
    const stageXs: number[] = [];
    if (maxDepth === 1) {
      stageXs.push(-0.96);
    } else {
      const firstX = -1.45;
      const lastX = -0.30;
      for (let d = 0; d < maxDepth; d++) {
        stageXs.push(firstX + (d / (maxDepth - 1)) * (lastX - firstX));
      }
    }

    // Input edge coupler taper (-1.80 -> root MMI)
    const rootMmiLeftX = stageXs[0] - mmiLen * 0.5;
    const inputLen = Math.max(0, rootMmiLeftX - -1.80);
    parts.push(createBoxRibbonPart(0.12, topWgH, Math.max(0.044, traceW * 1.8), -1.74, wgBaseY, 0, 0, -1, 3));
    parts.push(
      buildWaveguideRibbon(
        [
          [-1.80, 0],
          [rootMmiLeftX, 0],
        ],
        Math.max(traceW * 1.15, 0.020),
        topWgH,
        wgBaseY,
        0,
        -1,
        0,
      ),
    );

    // Recursive balanced binary 1x2 MMI splitter tree (emits exact N - 1 splitters)
    const emitSplitterTree = (
      startIdx: number,
      count: number,
      depth: number,
      parentOutX: number,
      parentOutZ: number,
      parentArc: number,
    ) => {
      const subCenterZ = 0.5 * (busZs[startIdx] + busZs[startIdx + count - 1]);
      if (count <= 1) {
        const bendPts = sampleCosineSBend(
          parentOutX,
          parentOutZ,
          busStartX,
          busZs[startIdx],
          Math.max(6, bendSegs - 4),
        );
        parts.push(
          buildWaveguideRibbon(
            bendPts,
            traceW,
            topWgH,
            wgBaseY,
            parentArc,
            -1,
            0,
          ),
        );
        busEntryArcs[startIdx] = parentArc + polylineLength2D(bendPts);
        return;
      }

      const stageX = stageXs[Math.min(depth, stageXs.length - 1)];
      const mmiW = THREE.MathUtils.clamp(
        traceW * (3.15 - depth * 0.12),
        traceW * 2.15,
        0.084,
      );
      const mmiInX = stageX - mmiLen * 0.5;
      const mmiOutX = stageX + mmiLen * 0.5;

      let mmiInArc = parentArc;
      if (depth > 0) {
        const bendPts = sampleCosineSBend(parentOutX, parentOutZ, mmiInX, subCenterZ, bendSegs);
        parts.push(
          buildWaveguideRibbon(
            bendPts,
            traceW,
            topWgH,
            wgBaseY,
            parentArc,
            -1,
            0,
          ),
        );
        mmiInArc = parentArc + polylineLength2D(bendPts);
      }

      // 1x2 MMI cavity (partFlag = 1)
      parts.push(createBoxRibbonPart(mmiLen, topWgH, mmiW, stageX, wgBaseY, subCenterZ, mmiInArc, -1, 1));
      mmiRects.push({ x: stageX, z: subCenterZ, len: mmiLen, w: mmiW });

      const mmiOutArc = mmiInArc + mmiLen;
      const leftCount = Math.floor(count / 2);
      const rightCount = count - leftCount;
      const portOff = mmiW * 0.27;

      emitSplitterTree(startIdx, leftCount, depth + 1, mmiOutX, subCenterZ - portOff, mmiOutArc);
      emitSplitterTree(startIdx + leftCount, rightCount, depth + 1, mmiOutX, subCenterZ + portOff, mmiOutArc);
    };

    emitSplitterTree(0, nChannels, 0, rootMmiLeftX, 0, inputLen);

    // Parallel phase-shifter bus waveguides (exact N channels, partFlag = 2)
    const busLen = busEndX - busStartX;
    for (let k = 0; k < nChannels; k++) {
      parts.push(
        buildWaveguideRibbon(
          [
            [busStartX, busZs[k]],
            [busEndX, busZs[k]],
          ],
          traceW,
          topWgH,
          wgBaseY,
          busEntryArcs[k],
          k,
          2,
        ),
      );
    }

    // Output routing: connect every exposed top waveguide 1-to-1 to its emitter(s)
    if (!isUpward) {
      const tipXEnd = POSITIONS.chipHalfLength + (is2D ? 0.005 : 0.0);
      const fanW = is2D
        ? Math.min(traceW, Math.max(0.007, endFireTipW * 0.78))
        : Math.min(traceW, Math.max(0.009, endFireTipW * 0.85));
      const tipW = Math.max(fanW, endFireTipW);
      for (let k = 0; k < nChannels; k++) {
        const z0 = busZs[k];
        const zOut = endFireTargetZs[k] ?? z0;
        const sBend = sampleCosineSBend(busEndX, z0, 1.56, zOut, bendSegs);
        sBend.push([tipXEnd, zOut]);
        const fanStartArc = busEntryArcs[k] + busLen;
        const fanLen = polylineLength2D(sBend);
        parts.push(buildWaveguideRibbon(sBend, fanW, topWgH, wgBaseY, fanStartArc, k, 0));
        // Clean flush waveguide taper widening directly into the emitter facet cross-section (partFlag = 3)
        parts.push(
          createBoxRibbonPart(0.10, topWgH, tipW, tipXEnd - 0.05, wgBaseY, zOut, Math.max(0, fanStartArc + fanLen - 0.10), k, 3),
        );
      }
    } else if (!is2D) {
      // 1D upward surface-grating: connect all Nz waveguides directly into the Nz grating pads
      const colW = Math.min(traceW, Math.max(0.008, surfPitch * 0.45));
      for (let iz = 0; iz < nChannels; iz++) {
        const fracZ = nChannels === 1 ? 0 : iz / (nChannels - 1) - 0.5;
        const tz = fracZ * surfSpanZ;
        const sBend = sampleCosineSBend(busEndX, busZs[iz], surfCenterX - 0.04, tz, bendSegs);
        sBend.push([surfCenterX + 0.02, tz]);
        parts.push(buildWaveguideRibbon(sBend, colW, topWgH, wgBaseY, busEntryArcs[iz] + busLen, iz, 0));
      }
    } else if (useDedicated2DSurface) {
      // Small 2D upward surface-grating (e.g. 4x4 TFLN = 16): dedicated concentric routing to every (ix, iz) emitter
      const halfCount = Math.floor(nChannels / 2);
      const gridTargets: { x: number; z: number }[] = [];
      for (let iz = 0; iz < nZ; iz++) {
        const fracZ = nZ === 1 ? 0 : iz / (nZ - 1) - 0.5;
        const tz = fracZ * surfSpanZ;
        for (let ix = 0; ix < nY; ix++) {
          const fracX = nY === 1 ? 0 : -(ix / (nY - 1) - 0.5);
          const tx = surfCenterX + fracX * surfSpanX;
          gridTargets.push({ x: tx, z: tz });
        }
      }
      // Route inner half direct from left, outer rows wrapping smoothly around the perimeter
      const outerHalfZ = surfSpanZ * 0.5 + 0.14;
      const outerWrapBaseX = surfCenterX + surfSpanX * 0.5 + 0.14;
      for (let k = 0; k < nChannels; k++) {
        const target = gridTargets[k];
        if (!target) continue;
        const zStart = busZs[k];
        const isLowerHalf = k < halfCount;
        const sign = isLowerHalf ? -1 : 1;
        const localIdx = isLowerHalf ? halfCount - 1 - k : k - halfCount;
        const isInner = localIdx < Math.ceil(halfCount / 2);
        const fanStartArc = busEntryArcs[k] + busLen;

        if (isInner) {
          const stepX = busEndX + (Math.ceil(halfCount / 2) - localIdx) * 0.06;
          const pts = sampleRoundedPolyline(
            [
              [busEndX, zStart],
              [stepX, zStart],
              [stepX + 0.065, target.z],
              [target.x, target.z],
            ],
            0.036,
            4,
          );
          parts.push(buildWaveguideRibbon(pts, traceW * 0.92, topWgH, wgBaseY, fanStartArc, k, 0));
        } else {
          const rank = localIdx - Math.ceil(halfCount / 2);
          const wrapZ = sign * (outerHalfZ + rank * 0.095);
          const turnX = Math.min(1.72, outerWrapBaseX + rank * 0.075);
          const pts = sampleRoundedPolyline(
            [
              [busEndX, zStart],
              [0.68 + rank * 0.03, zStart],
              [0.80 + rank * 0.03, wrapZ],
              [turnX, wrapZ],
              [turnX, target.z],
              [target.x, target.z],
            ],
            0.044,
            4,
          );
          parts.push(buildWaveguideRibbon(pts, traceW * 0.92, topWgH, wgBaseY, fanStartArc, k, 0));
        }
      }
    } else {
      // Larger 2D upward surface-grating (> 16 emitters): Nz column waveguides feeding Ny cascaded grating emitters along X
      const colW = Math.min(traceW, Math.max(0.007, surfPitch * 0.45));
      const colStartX = surfCenterX - surfSpanX * 0.5 - 0.04;
      const colEndX = surfCenterX + surfSpanX * 0.5 + 0.04;
      for (let iz = 0; iz < nChannels; iz++) {
        const fracZ = nChannels === 1 ? 0 : iz / (nChannels - 1) - 0.5;
        const tz = fracZ * surfSpanZ;
        const sBend = sampleCosineSBend(busEndX, busZs[iz], colStartX, tz, bendSegs);
        sBend.push([colEndX, tz]);
        parts.push(buildWaveguideRibbon(sBend, colW, topWgH, wgBaseY, busEntryArcs[iz] + busLen, iz, 0));
      }
    }

    const merged = mergeGeometries(parts, false);
    for (const g of parts) g.dispose();
    return {
      geometry: merged ?? new THREE.BufferGeometry(),
      busZs,
      traceW,
      mmiRects,
    };
  };

  // Dynamic container for the exposed top photonic layer: we swap a fresh THREE.Mesh instance
  // on every topology change so three@0.170 WebGPURenderer always binds the updated GPU vertex buffer!
  const dynamicWgContainer = new THREE.Group();
  dynamicWgContainer.name = 'pic-dynamic-mmi-and-waveguides-group';
  dynamicWgContainer.userData.dynamic = true;
  opaChipGroup.add(dynamicWgContainer);
  let activeDynamicWgMesh: THREE.Mesh | null = null;

  // Sleek thin-film TiN/Au phase-shifter electrodes (unit width scaled dynamically to match traceW & nChannels)
  const heaterGeo = new THREE.BoxGeometry(0.48, 0.011, 1.0);
  const heaterInstanced = new THREE.InstancedMesh(
    heaterGeo,
    heaterMat,
    MAX_HEATERS
  );
  heaterInstanced.name = 'tin-phase-shifters';
  heaterInstanced.castShadow = false;
  heaterInstanced.frustumCulled = false;
  opaChipGroup.add(heaterInstanced);

  // ---------------------------------------------------------------------------
  // Layer 3B: Integrated +X Cleaved-Edge Nz × Ny Photonic Waveguide Matrix
  // - Top row (iy = nY - 1): exposed waveguides from dynamicWgMesh terminate
  //   directly on the +X cleaved edge, connected 1-to-1 to the MMI tree.
  // - Buried rows (iy = 0 .. nY - 2): lavender-violet waveguide end-faces
  //   embedded inside the dark-slate oxide cladding strictly ABOVE the handle.
  // - Luminous optical mode apertures centered on ALL (iz, iy) cores.
  //
  // IMPORTANT (three@0.170 WebGPURenderer): InstancedMesh.count stays FIXED at
  // MAX_EMITTERS / MAX_HEATERS from frame 1 (inactive slots zero-scaled).
  // ---------------------------------------------------------------------------
  const endFireEmitGroup = new THREE.Group();
  endFireEmitGroup.name = 'pic-endfire-emitters-wrapper';
  endFireEmitGroup.userData.dynamic = true;

  // Buried-layer waveguide end-faces flush on the +X cleaved oxide edge
  const wgFacetGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
  const wgFacetInstanced = new THREE.InstancedMesh(
    wgFacetGeo,
    wgFacetMat,
    MAX_EMITTERS
  );
  wgFacetInstanced.name = 'opa-2d-buried-waveguide-cores';
  wgFacetInstanced.castShadow = false;
  wgFacetInstanced.frustumCulled = false;
  endFireEmitGroup.add(wgFacetInstanced);

  // Luminous optical mode spots centered inside every waveguide core (exposed top row + all buried rows)
  const emitterGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
  const emitterInstanced = new THREE.InstancedMesh(
    emitterGeo,
    mats.opaEmitterInstance,
    MAX_EMITTERS
  );
  emitterInstanced.name = 'opa-parallel-emitting-facet';
  emitterInstanced.castShadow = false;
  emitterInstanced.frustumCulled = false;
  endFireEmitGroup.add(emitterInstanced);
  opaChipGroup.add(endFireEmitGroup);

  // ---------------------------------------------------------------------------
  // Layer 3C: Upward Surface-Emitting (+Y) Grating Couplers & Bragg Teeth
  // ---------------------------------------------------------------------------
  const surfaceGroup = new THREE.Group();
  surfaceGroup.name = 'pic-surface-grating-emitters';
  surfaceGroup.userData.dynamic = true;
  surfaceGroup.visible = false;

  const gratingPadGeo = new THREE.BoxGeometry(0.082, 0.022, 0.082);
  const surfaceEmitterInstanced = new THREE.InstancedMesh(
    gratingPadGeo,
    mats.opaEmitterInstance,
    MAX_EMITTERS
  );
  surfaceEmitterInstanced.name = 'opa-surface-grating-emitters';
  surfaceEmitterInstanced.castShadow = false;
  surfaceEmitterInstanced.frustumCulled = false;
  surfaceGroup.add(surfaceEmitterInstanced);

  const toothGeo = new THREE.BoxGeometry(0.012, 0.012, 0.086);
  const surfaceTeethInstanced = new THREE.InstancedMesh(
    toothGeo,
    mats.picGratingTeeth,
    MAX_EMITTERS * 3
  );
  surfaceTeethInstanced.name = 'opa-surface-grating-teeth';
  surfaceTeethInstanced.castShadow = false;
  surfaceTeethInstanced.frustumCulled = false;
  surfaceGroup.add(surfaceTeethInstanced);

  opaChipGroup.add(surfaceGroup);

  // ---------------------------------------------------------------------------
  // Layer 4: Live Simulation DataTexture Field Overlays (BPM MMI, FDTD, FDE)
  // ---------------------------------------------------------------------------
  const fieldOverlaysRoot = new THREE.Group();
  fieldOverlaysRoot.name = 'pic-live-field-overlays';
  fieldOverlaysRoot.userData.dynamic = true;
  opaChipGroup.add(fieldOverlaysRoot);

  // 4A. BPM MMI Self-Imaging Overlay Quads (rebuilt per topology to sit atop every MMI cavity)
  const mmiOverlayGroup = new THREE.Group();
  mmiOverlayGroup.name = 'bpm-mmi-field-overlays';
  mmiOverlayGroup.visible = false;
  fieldOverlaysRoot.add(mmiOverlayGroup);

  const mmiOverlayMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.92,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  mmiOverlayMat.userData.sharedCachedMaterial = false;
  let mmiDataTex: THREE.DataTexture | null = null;

  const rebuildMmiOverlayQuads = (rects: MmiRect[], topWgH: number): void => {
    while (mmiOverlayGroup.children.length > 0) {
      const child = mmiOverlayGroup.children[0];
      mmiOverlayGroup.remove(child);
      if (child instanceof THREE.Mesh) {
        child.geometry.dispose();
      }
    }
    const y = wgBaseY + topWgH + 0.004;
    for (const r of rects) {
      const geo = new THREE.PlaneGeometry(r.len * 1.04, r.w * 1.08);
      geo.rotateX(-Math.PI / 2);
      const quad = new THREE.Mesh(geo, mmiOverlayMat);
      quad.position.set(r.x, y, r.z);
      quad.renderOrder = 8;
      quad.frustumCulled = false;
      mmiOverlayGroup.add(quad);
    }
  };

  // 4B. FDTD Emitter-Facet / Top-Grating Field Slice Overlay
  const fdtdFacetMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.88,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  fdtdFacetMat.userData.sharedCachedMaterial = false;
  let fdtdFacetDataTex: THREE.DataTexture | null = null;

  const fdtdFacetGeo = new THREE.PlaneGeometry(1.0, 1.0);
  fdtdFacetGeo.rotateX(-Math.PI / 2);
  const fdtdFacetMesh = new THREE.Mesh(fdtdFacetGeo, fdtdFacetMat);
  fdtdFacetMesh.name = 'fdtd-emitter-facet-field-slice';
  fdtdFacetMesh.renderOrder = 9;
  fdtdFacetMesh.frustumCulled = false;
  fdtdFacetMesh.visible = false;
  fieldOverlaysRoot.add(fdtdFacetMesh);

  // 4C. FDTD Full-Die XY Field Slice Overlay
  const fdtdDieMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.82,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  fdtdDieMat.userData.sharedCachedMaterial = false;
  let fdtdDieDataTex: THREE.DataTexture | null = null;

  const fdtdDieGeo = new THREE.PlaneGeometry(chipLength, opaWidthZ);
  fdtdDieGeo.rotateX(-Math.PI / 2);
  const fdtdDieMesh = new THREE.Mesh(fdtdDieGeo, fdtdDieMat);
  fdtdDieMesh.name = 'fdtd-full-die-xy-field-slice';
  fdtdDieMesh.position.set(0, wgBaseY + wgH + 0.012, 0);
  fdtdDieMesh.renderOrder = 9;
  fdtdDieMesh.frustumCulled = false;
  fdtdDieMesh.visible = false;
  fieldOverlaysRoot.add(fdtdDieMesh);

  // 4D. FDE Cross-Section Mode Profile Quad on the -X Input Fiber-to-Chip Facet (YZ plane)
  const fdeCrossSectionMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  fdeCrossSectionMat.userData.sharedCachedMaterial = false;
  let fdeDataTex: THREE.DataTexture | null = null;

  const fdeCrossSectionGeo = new THREE.PlaneGeometry(0.46, 0.34);
  fdeCrossSectionGeo.rotateY(-Math.PI / 2);
  const fdeCrossSectionMesh = new THREE.Mesh(fdeCrossSectionGeo, fdeCrossSectionMat);
  fdeCrossSectionMesh.name = 'fde-input-facet-mode-profile';
  fdeCrossSectionMesh.position.set(-POSITIONS.chipHalfLength - 0.014, wgBaseY + wgH * 0.5, 0);
  fdeCrossSectionMesh.renderOrder = 10;
  fdeCrossSectionMesh.frustumCulled = false;
  fdeCrossSectionMesh.visible = false;
  fieldOverlaysRoot.add(fdeCrossSectionMesh);

  let lastFieldOverlayVersion = -1;
  let fieldOverlaysDirty = true;
  const unsubscribeFieldOverlays = subscribeFieldOverlays(() => {
    fieldOverlaysDirty = true;
  });

  // Overhead Horizontal Far-Field Imaging Canopy (auto-shown in surface-grating mode)
  const overheadScreenRig = createOverheadOpaScreenRig();
  opaChipGroup.add(overheadScreenRig.group);

  root.add(opaChipGroup);

  // ---------------------------------------------------------------------------
  // 3D FDTD Solid Geometric Simulation Box (mounted directly in chip local frame)
  // ---------------------------------------------------------------------------
  const fdtdBoxGroup = new THREE.Group();
  fdtdBoxGroup.name = 'fdtd-3d-solid-geometric-box';
  fdtdBoxGroup.userData.dynamic = true;
  fdtdBoxGroup.visible = false;

  const fdtdBoxScaledGroup = new THREE.Group();
  fdtdBoxScaledGroup.name = 'fdtd-3d-box-volume';

  const fdtdUnitBoxGeo = new THREE.BoxGeometry(1, 1, 1);
  const fdtdBoxSolidMat = new THREE.MeshBasicMaterial({
    color: 0x06b6d4,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  fdtdBoxSolidMat.userData.sharedCachedMaterial = false;
  const fdtdBoxSolidMesh = new THREE.Mesh(fdtdUnitBoxGeo, fdtdBoxSolidMat);
  fdtdBoxSolidMesh.renderOrder = 11;
  fdtdBoxSolidMesh.frustumCulled = false;
  fdtdBoxScaledGroup.add(fdtdBoxSolidMesh);

  const fdtdBoxEdgesGeo = new THREE.EdgesGeometry(fdtdUnitBoxGeo);
  const fdtdBoxOuterLineMat = new THREE.LineBasicMaterial({
    color: 0x22d3ee,
    transparent: true,
    opacity: 0.95,
    depthWrite: false,
    toneMapped: false,
  });
  fdtdBoxOuterLineMat.userData.sharedCachedMaterial = false;
  const fdtdBoxOuterWire = new THREE.LineSegments(fdtdBoxEdgesGeo, fdtdBoxOuterLineMat);
  fdtdBoxOuterWire.renderOrder = 12;
  fdtdBoxOuterWire.frustumCulled = false;
  fdtdBoxScaledGroup.add(fdtdBoxOuterWire);

  // Subtle amber inner CPML absorbing-boundary wireframe (inset by 15%)
  const fdtdBoxPmlLineMat = new THREE.LineBasicMaterial({
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.65,
    depthWrite: false,
    toneMapped: false,
  });
  fdtdBoxPmlLineMat.userData.sharedCachedMaterial = false;
  const fdtdBoxPmlWire = new THREE.LineSegments(fdtdBoxEdgesGeo, fdtdBoxPmlLineMat);
  fdtdBoxPmlWire.scale.set(0.85, 0.85, 0.85);
  fdtdBoxPmlWire.renderOrder = 12;
  fdtdBoxPmlWire.frustumCulled = false;
  fdtdBoxScaledGroup.add(fdtdBoxPmlWire);

  fdtdBoxGroup.add(fdtdBoxScaledGroup);

  // Crisp un-distorted local axis triad (+X red, +Y green, +Z blue) at box corner
  const fdtdTriadGroup = new THREE.Group();
  fdtdTriadGroup.name = 'fdtd-3d-box-axis-triad';
  const triadLen = 0.28;
  const triadShaftGeo = new THREE.CylinderGeometry(0.008, 0.008, triadLen, 8);
  const triadConeGeo = new THREE.ConeGeometry(0.022, 0.064, 8);
  const triadMatX = new THREE.MeshBasicMaterial({ color: 0xef4444, toneMapped: false });
  triadMatX.userData.sharedCachedMaterial = false;
  const triadMatY = new THREE.MeshBasicMaterial({ color: 0x22c55e, toneMapped: false });
  triadMatY.userData.sharedCachedMaterial = false;
  const triadMatZ = new THREE.MeshBasicMaterial({ color: 0x3b82f6, toneMapped: false });
  triadMatZ.userData.sharedCachedMaterial = false;

  // +X Red
  const triadShaftX = new THREE.Mesh(triadShaftGeo, triadMatX);
  triadShaftX.rotation.z = -Math.PI / 2;
  triadShaftX.position.set(triadLen * 0.5, 0, 0);
  triadShaftX.renderOrder = 13;
  fdtdTriadGroup.add(triadShaftX);
  const triadConeX = new THREE.Mesh(triadConeGeo, triadMatX);
  triadConeX.rotation.z = -Math.PI / 2;
  triadConeX.position.set(triadLen + 0.032, 0, 0);
  triadConeX.renderOrder = 13;
  fdtdTriadGroup.add(triadConeX);

  // +Y Green
  const triadShaftY = new THREE.Mesh(triadShaftGeo, triadMatY);
  triadShaftY.position.set(0, triadLen * 0.5, 0);
  triadShaftY.renderOrder = 13;
  fdtdTriadGroup.add(triadShaftY);
  const triadConeY = new THREE.Mesh(triadConeGeo, triadMatY);
  triadConeY.position.set(0, triadLen + 0.032, 0);
  triadConeY.renderOrder = 13;
  fdtdTriadGroup.add(triadConeY);

  // +Z Blue
  const triadShaftZ = new THREE.Mesh(triadShaftGeo, triadMatZ);
  triadShaftZ.rotation.x = Math.PI / 2;
  triadShaftZ.position.set(0, 0, triadLen * 0.5);
  triadShaftZ.renderOrder = 13;
  fdtdTriadGroup.add(triadShaftZ);
  const triadConeZ = new THREE.Mesh(triadConeGeo, triadMatZ);
  triadConeZ.rotation.x = Math.PI / 2;
  triadConeZ.position.set(0, 0, triadLen + 0.032);
  triadConeZ.renderOrder = 13;
  fdtdTriadGroup.add(triadConeZ);

  fdtdBoxGroup.add(fdtdTriadGroup);
  root.add(fdtdBoxGroup);

  let lastFdtdBoxSignature = '';
  const syncFdtdBox3D = (box: FdtdBox3DUm | undefined): void => {
    const sig = box
      ? `${box.enabled}|${box.centerXUm.toFixed(2)}|${box.centerYUm.toFixed(2)}|${box.centerZUm.toFixed(2)}|${box.sizeXUm.toFixed(2)}|${box.sizeYUm.toFixed(2)}|${box.sizeZUm.toFixed(2)}`
      : 'off';
    if (sig === lastFdtdBoxSignature) return;
    lastFdtdBoxSignature = sig;

    if (!box || !box.enabled) {
      fdtdBoxGroup.visible = false;
      return;
    }

    const sx = Math.max(0.08, box.sizeXUm * FDTD_UM_TO_SCENE_XZ);
    const sy = Math.max(0.05, box.sizeYUm * FDTD_UM_TO_SCENE_Y);
    const sz = Math.max(0.08, box.sizeZUm * FDTD_UM_TO_SCENE_XZ);
    const cx = box.centerXUm * FDTD_UM_TO_SCENE_XZ;
    const cy = wgBaseY + box.centerYUm * FDTD_UM_TO_SCENE_Y;
    const cz = box.centerZUm * FDTD_UM_TO_SCENE_XZ;

    fdtdBoxGroup.visible = true;
    fdtdBoxGroup.position.set(cx, cy, cz);
    fdtdBoxScaledGroup.scale.set(sx, sy, sz);
    fdtdTriadGroup.position.set(-sx * 0.5, -sy * 0.5, sz * 0.5);
  };

  // Scratch objects (zero per-frame GC allocations)
  const dummy = new THREE.Object3D();
  const zeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  const colorScratch = new THREE.Color();
  const defaultColor = new THREE.Color(0xffffff);
  let lastOpaSignature = '';
  let lastTopoSignature = '';
  let lastMaterialSignature = '';
  let cachedBusZs: number[] = [];
  let cachedTraceW = wgW;
  let cachedTopWgH = wgH;
  let cachedSurfSpanX = 0;
  let cachedSurfSpanZ = 1.0;

  const applyChipMaterialStack = (
    stack: ChipMaterialStack | undefined,
    wavelengthNm: number,
    showOpticAxis: boolean,
  ): void => {
    if (!stack) {
      // Restore classic Lumerical default look when no custom stack is set
      handleMat.color.copy(mats.picSiliconHandle.color);
      handleMat.roughness = mats.picSiliconHandle.roughness;
      handleMat.metalness = mats.picSiliconHandle.metalness;

      boxSideMat.color.copy(mats.picBoxOxide.color);
      boxSideMat.roughness = mats.picBoxOxide.roughness;
      boxSideMat.metalness = mats.picBoxOxide.metalness;

      boxTopMat.color.copy(mats.picBoxTopDeck.color);
      boxTopMat.roughness = mats.picBoxTopDeck.roughness;
      boxTopMat.metalness = mats.picBoxTopDeck.metalness;

      wgWaveMatHandle.material.color.copy(mats.picWaveguideCore.color);
      wgWaveMatHandle.material.roughness = mats.picWaveguideCore.roughness;
      wgWaveMatHandle.material.metalness = mats.picWaveguideCore.metalness;
      wgWaveMatHandle.uniforms.uBaseEmissive.value.copy(mats.picWaveguideCore.emissive);
      pdCoreMat.color.copy(mats.picWaveguideCore.color);
      wgFacetMat.color.copy(mats.picWaveguideCore.color);

      eoFilmMesh.visible = false;
      topCladdingMesh.visible = false;
      heaterInstanced.visible = true;
      opticAxisGroup.visible = false;

      wgWaveMatHandle.uniforms.uNEffTE.value = 1.78;
      wgWaveMatHandle.uniforms.uNEffTM.value = 1.68;
      wgWaveMatHandle.uniforms.uPolarizationMode.value = 0;
      return;
    }

    const subSpec = getMaterialById(stack.substrate.materialId);
    if (subSpec) {
      handleMat.color.set(subSpec.visual.colorHex);
      handleMat.roughness = subSpec.visual.roughness;
      handleMat.metalness = subSpec.visual.metalness;
    }

    const boxSpec = getMaterialById(stack.box.materialId);
    if (boxSpec) {
      boxSideMat.color.set(boxSpec.visual.colorHex);
      boxSideMat.roughness = boxSpec.visual.roughness;
      boxSideMat.metalness = boxSpec.visual.metalness;
      boxTopMat.color.set(boxSpec.visual.colorHex).lerp(defaultColor, 0.22);
      boxTopMat.roughness = Math.min(1, boxSpec.visual.roughness + 0.08);
      boxTopMat.metalness = boxSpec.visual.metalness;
    }

    const coreSpec = getMaterialById(stack.core.materialId);
    if (coreSpec) {
      wgWaveMatHandle.material.color.set(coreSpec.visual.colorHex);
      wgWaveMatHandle.material.roughness = coreSpec.visual.roughness;
      wgWaveMatHandle.material.metalness = coreSpec.visual.metalness;
      wgWaveMatHandle.uniforms.uBaseEmissive.value
        .set(coreSpec.visual.colorHex)
        .multiplyScalar(0.52);

      pdCoreMat.color.set(coreSpec.visual.colorHex);
      pdCoreMat.roughness = coreSpec.visual.roughness;
      pdCoreMat.metalness = coreSpec.visual.metalness;
      wgFacetMat.color.set(coreSpec.visual.colorHex);
      wgFacetMat.roughness = coreSpec.visual.roughness;
      wgFacetMat.metalness = coreSpec.visual.metalness;
    }

    // Optional EO Film slab (visible when an active EO/non-oxide film with thickness > 0 is configured)
    const eoSpec = getMaterialById(stack.eoFilm.materialId);
    const eoThickness = stack.eoFilm.thicknessUm ?? 0;
    const hasActiveEoFilm =
      eoThickness > 1e-4 &&
      stack.eoFilm.materialId !== 'air' &&
      stack.eoFilm.materialId !== 'sio2-thermal';
    eoFilmMesh.visible = hasActiveEoFilm;
    if (hasActiveEoFilm && eoSpec) {
      eoFilmMat.color.set(eoSpec.visual.colorHex);
      eoFilmMat.roughness = eoSpec.visual.roughness;
      eoFilmMat.metalness = eoSpec.visual.metalness;
      eoFilmMat.opacity = THREE.MathUtils.clamp(eoSpec.visual.opacity * 0.65, 0.22, 0.62);
    }

    // Optional semi-transparent Top Cladding film (SiO2 translucent glass vs Air hidden)
    const topSpec = getMaterialById(stack.topCladding.materialId);
    const topThickness = stack.topCladding.thicknessUm ?? 1.0;
    const hasTopClad = stack.topCladding.materialId !== 'air' && topThickness > 1e-4;
    topCladdingMesh.visible = hasTopClad;
    if (hasTopClad && topSpec) {
      topCladdingMat.color.set(topSpec.visual.colorHex);
      topCladdingMat.roughness = topSpec.visual.roughness;
      topCladdingMat.metalness = topSpec.visual.metalness;
      topCladdingMat.opacity = THREE.MathUtils.clamp(topSpec.visual.opacity * 0.42, 0.08, 0.24);
    }

    // Electrode finish (Au gold vs TiN vs none)
    heaterInstanced.visible = stack.electrode !== 'none';
    if (stack.electrode === 'au') {
      heaterMat.color.set(0xf5c84c);
      heaterMat.metalness = 0.92;
      heaterMat.roughness = 0.2;
    } else {
      heaterMat.color.copy(mats.tinHeaterInstance.color);
      heaterMat.metalness = mats.tinHeaterInstance.metalness;
      heaterMat.roughness = mats.tinHeaterInstance.roughness;
    }

    // Evaluate per-layer refractive index tensors for guided-wave n_eff & birefringence gizmo
    const coreTensor = evaluateLayerIndex(stack.core, wavelengthNm);
    const boxTensor = evaluateLayerIndex(stack.box, wavelengthNm);
    const eoTensor = hasActiveEoFilm ? evaluateLayerIndex(stack.eoFilm, wavelengthNm) : null;
    const subTensor = evaluateLayerIndex(stack.substrate, wavelengthNm);
    const topTensor = hasTopClad ? evaluateLayerIndex(stack.topCladding, wavelengthNm) : null;

    // Effective index estimate reflecting modal confinement (and hybrid EO film overlap)
    const nCoreTE = eoTensor ? 0.6 * coreTensor.nz + 0.4 * eoTensor.nz : coreTensor.nz;
    const nCoreTM = eoTensor ? 0.6 * coreTensor.ny + 0.4 * eoTensor.ny : coreTensor.ny;
    const lamScale = 1550 / Math.max(400, wavelengthNm);
    const nEffTE = Math.max(
      1.05,
      (boxTensor.nz + 0.72 * Math.max(0.05, nCoreTE - boxTensor.nz)) * lamScale,
    );
    const nEffTM = Math.max(
      1.05,
      (boxTensor.ny + 0.64 * Math.max(0.05, nCoreTM - boxTensor.ny)) * lamScale,
    );
    wgWaveMatHandle.uniforms.uNEffTE.value = nEffTE;
    wgWaveMatHandle.uniforms.uNEffTM.value = nEffTM;
    wgWaveMatHandle.uniforms.uPolarizationMode.value =
      stack.polarization === 'TM' ? 1 : stack.polarization === 'dual' ? 2 : 0;

    // Optic-Axis (c-axis) Gizmo: visible when showOpticAxis is true AND any layer is birefringent
    let primaryBirefCut: CrystalCut | null = null;
    if (eoTensor?.isBirefringent) {
      primaryBirefCut = stack.eoFilm.crystalCut ?? 'x-cut';
    } else if (coreTensor.isBirefringent) {
      primaryBirefCut = stack.core.crystalCut ?? 'x-cut';
    } else if (boxTensor.isBirefringent) {
      primaryBirefCut = stack.box.crystalCut ?? 'x-cut';
    } else if (topTensor?.isBirefringent) {
      primaryBirefCut = stack.topCladding.crystalCut ?? 'x-cut';
    } else if (subTensor.isBirefringent) {
      primaryBirefCut = stack.substrate.crystalCut ?? 'x-cut';
    }

    opticAxisGroup.visible = showOpticAxis && primaryBirefCut !== null;
    if (primaryBirefCut !== null) {
      if (primaryBirefCut === 'z-cut') {
        // Point strictly along +Y (out-of-plane epitaxy axis)
        opticAxisArrowGroup.rotation.set(0, 0, 0);
        opticAxisMat.color.setHex(0xf472b6); // Crisp magenta accent for z-cut (+Y)
        opticAxisHaloMat.color.setHex(0xf472b6);
      } else {
        // Point strictly along +Z (in-plane transverse axis) for x-cut / y-cut
        opticAxisArrowGroup.rotation.set(Math.PI / 2, 0, 0);
        opticAxisMat.color.setHex(0x22d3ee); // Crisp cyan accent for x-cut/y-cut (+Z)
        opticAxisHaloMat.color.setHex(0x38bdf8);
      }
    }
  };

  const syncFieldOverlays = (
    showChipFields: boolean,
    isUpward: boolean,
    topWgH: number,
    surfSpanX: number,
    surfSpanZ: number,
  ): void => {
    fieldOverlaysRoot.visible = showChipFields;
    if (!showChipFields) return;

    const currentVer = getFieldOverlayVersion();
    const needsTexRefresh = fieldOverlaysDirty || currentVer !== lastFieldOverlayVersion;
    if (needsTexRefresh) {
      lastFieldOverlayVersion = currentVer;
      fieldOverlaysDirty = false;

      // 1. BPM MMI Self-Imaging Overlay ('mmi-tree')
      const mmiOverlay = getFieldOverlay('mmi-tree');
      if (mmiOverlay) {
        mmiDataTex = updateFieldOverlayDataTexture(mmiDataTex, mmiOverlay, 'inferno-phase');
        if (mmiOverlayMat.map !== mmiDataTex) {
          mmiOverlayMat.map = mmiDataTex;
          mmiOverlayMat.needsUpdate = true;
        }
        mmiOverlayGroup.visible = true;
      } else {
        mmiOverlayGroup.visible = false;
      }

      // 2. FDTD Emitter-Facet / Surface-Grating Slice ('emitter-facet')
      const facetOverlay = getFieldOverlay('emitter-facet');
      if (facetOverlay) {
        const mode = facetOverlay.signedFieldOrPhase ? 'bipolar' : 'inferno';
        fdtdFacetDataTex = updateFieldOverlayDataTexture(fdtdFacetDataTex, facetOverlay, mode);
        if (fdtdFacetMat.map !== fdtdFacetDataTex) {
          fdtdFacetMat.map = fdtdFacetDataTex;
          fdtdFacetMat.needsUpdate = true;
        }
        fdtdFacetMesh.visible = true;
      } else {
        fdtdFacetMesh.visible = false;
      }

      // 3. FDTD Full-Die XY Slice ('full-die-xy')
      const dieOverlay = getFieldOverlay('full-die-xy');
      if (dieOverlay) {
        const mode = dieOverlay.signedFieldOrPhase ? 'bipolar' : 'inferno';
        fdtdDieDataTex = updateFieldOverlayDataTexture(fdtdDieDataTex, dieOverlay, mode);
        if (fdtdDieMat.map !== fdtdDieDataTex) {
          fdtdDieMat.map = fdtdDieDataTex;
          fdtdDieMat.needsUpdate = true;
        }
        fdtdDieMesh.visible = true;
      } else {
        fdtdDieMesh.visible = false;
      }

      // 4. FDE Cross-Section Mode Profile ('waveguide-cross-section') on -X input facet
      const fdeOverlay = getFieldOverlay('waveguide-cross-section');
      if (fdeOverlay) {
        fdeDataTex = updateFieldOverlayDataTexture(fdeDataTex, fdeOverlay, 'inferno');
        if (fdeCrossSectionMat.map !== fdeDataTex) {
          fdeCrossSectionMat.map = fdeDataTex;
          fdeCrossSectionMat.needsUpdate = true;
        }
        fdeCrossSectionMesh.visible = true;
      } else {
        fdeCrossSectionMesh.visible = false;
      }
    }

    // Keep FDTD emitter-facet slice anchored accurately to +X end-fire facet or +Y grating plane
    if (fdtdFacetMesh.visible) {
      if (isUpward) {
        const wX = Math.max(0.85, surfSpanX + 0.36);
        const wZ = Math.max(1.35, surfSpanZ + 0.36);
        fdtdFacetMesh.scale.set(wX, 1, wZ);
        fdtdFacetMesh.position.set(surfCenterX, wgBaseY + topWgH + 0.042, 0);
      } else {
        fdtdFacetMesh.scale.set(1.4, 1, opaWidthZ * 0.78);
        fdtdFacetMesh.position.set(POSITIONS.chipHalfLength + 0.35, wgBaseY + topWgH * 0.5 + 0.008, 0);
      }
    }
    if (fdtdDieMesh.visible) {
      fdtdDieMesh.position.y = wgBaseY + topWgH + 0.012;
    }
    if (fdeCrossSectionMesh.visible) {
      fdeCrossSectionMesh.position.y = wgBaseY + topWgH * 0.5;
    }
  };

  const updateAnimation = (timeSec: number): void => {
    wgWaveMatHandle.uniforms.uTime.value = timeSec;
  };
  root.userData.updateChipAnimation = updateAnimation;

  // Pre-initialize EVERY slot up to full capacity before frame 1 so WebGPURenderer
  // allocates full-sized instanceMatrix & instanceColor GPU buffers permanently!
  for (let i = 0; i < MAX_HEATERS; i++) {
    heaterInstanced.setMatrixAt(i, zeroMatrix);
    heaterInstanced.setColorAt(i, defaultColor);
  }
  for (let i = 0; i < MAX_EMITTERS; i++) {
    wgFacetInstanced.setMatrixAt(i, zeroMatrix);
    emitterInstanced.setMatrixAt(i, zeroMatrix);
    emitterInstanced.setColorAt(i, defaultColor);
    surfaceEmitterInstanced.setMatrixAt(i, zeroMatrix);
    surfaceEmitterInstanced.setColorAt(i, defaultColor);
  }
  for (let i = 0; i < MAX_EMITTERS * 3; i++) {
    surfaceTeethInstanced.setMatrixAt(i, zeroMatrix);
  }

  return {
    group: root,
    updateAnimation,
    update: (params: OpticalParams, telemetry: OpticalTelemetry, dt = 0): boolean => {
      const isOpa = params.outputMode === 'opa';
      opaChipGroup.visible = isOpa;
      pdChipGroup.visible = !isOpa;

      const overheadChanged = overheadScreenRig.update(params, telemetry, dt);

      // Update live 3D FDTD solid geometric simulation box on the chip die
      syncFdtdBox3D(params.fdtdBox3D);

      // Update per-layer PBR chip materials, EO film, top cladding, and optic-axis gizmo
      const stack = params.chipMaterialStack;
      const showOpticAxis = Boolean(params.showOpticAxis);
      const matSig = stack
        ? `${stack.presetId}|${stack.substrate.materialId}|${stack.box.materialId}|${stack.core.materialId}:${stack.core.crystalCut ?? ''}:${stack.core.customN?.nx ?? ''}:${stack.core.customN?.ny ?? ''}:${stack.core.customN?.nz ?? ''}|${stack.eoFilm.materialId}:${stack.eoFilm.crystalCut ?? ''}:${stack.eoFilm.thicknessUm ?? 0}|${stack.topCladding.materialId}:${stack.topCladding.thicknessUm ?? 0}|${stack.electrode}|${stack.polarization}|${params.wavelengthNm.toFixed(1)}|${showOpticAxis}`
        : `default|${params.wavelengthNm.toFixed(1)}|${showOpticAxis}`;
      if (matSig !== lastMaterialSignature) {
        lastMaterialSignature = matSig;
        applyChipMaterialStack(stack, params.wavelengthNm, showOpticAxis);
      }

      if (!isOpa) return overheadChanged;

      const isUpward = params.opaEmissionMode === 'surface-grating';
      const is2D = params.opaArchitecture === 'tfln-4x4' || params.opaTopology === '2d';
      const is2DEndFire = !isUpward && is2D;

      endFireEmitGroup.visible = !isUpward;
      wgFacetInstanced.visible = is2DEndFire;
      surfaceGroup.visible = isUpward;

      // Update traveling-wave phase-front shader uniforms every update (cheap uniform writes)
      const opa = telemetry.opa;
      const showWaves = params.showChipWaves !== false;
      const powerFactor = THREE.MathUtils.clamp(
        (Math.max(params.laserPowerMw, 0) / 10.0) * Math.max(telemetry.polarizerTransmission, 0),
        0,
        1.25,
      );
      wgWaveMatHandle.uniforms.uPhaseStep.value = opa.phaseStepZRad;
      wgWaveMatHandle.uniforms.uWaveOpacity.value = showWaves
        ? THREE.MathUtils.clamp(0.28 + 0.72 * Math.pow(powerFactor, 0.55), 0.15, 1.0)
        : 0.0;

      // Sync live BPM / FDTD / FDE DataTexture field overlays
      const showChipFields = params.showChipFields !== false;
      syncFieldOverlays(showChipFields, isUpward, cachedTopWgH, cachedSurfSpanX, cachedSurfSpanZ);

      // Dynamically split wafer height between unbroken terracotta Si handle and dark-slate SiO2 oxide stack
      // while keeping waferBottomY (6.96) and BOX top deck (wgBaseY = 7.47) 100% invariant!
      const activeHandleH = is2DEndFire ? 0.14 : handleH;
      const activeBoxH = wgBaseY - waferBottomY - activeHandleH; // 0.37 in 2D end-fire, 0.12 in 1D/upward
      handleMesh.scale.y = activeHandleH;
      handleMesh.position.y = waferBottomY + activeHandleH * 0.5;
      boxLayerMesh.scale.y = activeBoxH;
      boxLayerMesh.position.y = waferBottomY + activeHandleH + activeBoxH * 0.5;

      const sig = `${params.opaEmissionMode}|${params.opaArchitecture}|${params.opaTopology}|${opa.effectiveCountZ}|${opa.effectiveCountY}|${params.emitterPitchUm.toFixed(2)}|${opa.phaseStepZRad.toFixed(3)}|${opa.phaseStepYRad.toFixed(3)}|${params.wavelengthNm.toFixed(1)}|${telemetry.polarizerTransmission.toFixed(2)}`;
      if (sig === lastOpaSignature) return overheadChanged;
      lastOpaSignature = sig;

      const nZ = Math.min(opa.effectiveCountZ, MAX_HEATERS);
      const nY = is2D ? Math.min(opa.effectiveCountY, 16) : 1;

      const pitchNorm = THREE.MathUtils.clamp((params.emitterPitchUm - 0.5) / 4.5, 0, 1);
      const waveShift = THREE.MathUtils.clamp((params.wavelengthNm - 1550) / 30, -1, 1);
      const baseHue = waveShift < 0 ? 0.92 - waveShift * 0.1 : 0.92 + waveShift * 0.07;
      const powerBright = 0.48 + 0.48 * telemetry.polarizerTransmission;

      // Shared emitter geometry metrics (so waveguide tips and emitter apertures align to the exact coordinate!)
      const pitchScale = THREE.MathUtils.lerp(0.84, 1.0, pitchNorm);

      // End-Fire metrics (1D linear vs 2D isotropic exposed-top + buried-lower matrix)
      const endFireTargetZs: number[] = [];
      let topWgH = wgH;
      let cellPitch2D = 0.05;
      let wgCoreSize = 0.04;
      let modeCoreSize = 0.026;
      let coreW1D = 0.04;
      let coreH1D = 0.046;

      if (!isUpward) {
        if (!is2D) {
          const spanZ1D = THREE.MathUtils.lerp(1.16, 2.24, pitchNorm);
          const cellZ = spanZ1D / Math.max(nZ - 1, 1);
          coreW1D = THREE.MathUtils.clamp(cellZ * 0.62, 0.014, 0.068);
          coreH1D = 0.048;
          topWgH = wgH;
          for (let iz = 0; iz < nZ; iz++) {
            const fracZ = nZ === 1 ? 0 : iz / (nZ - 1) - 0.5;
            endFireTargetZs.push(fracZ * spanZ1D);
          }
        } else {
          // 2D Planar End-Fire: top row (iy = nY - 1) is EXPOSED on the top deck (y = wgBaseY..wgBaseY + topWgH),
          // and the remaining (nY - 1) rows are BURIED directly below inside the dark-slate oxide cladding!
          const maxSpanY = 0.35; // keeps bottom buried row safely above terracotta handle (y = 7.10)
          const maxSpanZ = 2.36; // strictly inside the 3.20 chip width
          cellPitch2D =
            Math.min(
              maxSpanZ / Math.max(nZ - 1, 1),
              maxSpanY / Math.max(nY - 1, 1),
              0.125,
            ) * pitchScale;
          wgCoreSize = Math.min(wgH, cellPitch2D * 0.78);
          topWgH = wgCoreSize;
          modeCoreSize = wgCoreSize * 0.66;
          const spanZ2D = (nZ - 1) * cellPitch2D;
          for (let iz = 0; iz < nZ; iz++) {
            const fracZ = nZ === 1 ? 0 : iz / (nZ - 1) - 0.5;
            endFireTargetZs.push(fracZ * spanZ2D);
          }
        }
      }

      // Surface-Grating metrics (true isotropic Nz × Ny matrix on XZ top plane)
      const maxSurfZ = 1.24;
      const maxSurfX = 0.68;
      const surfPitch = is2D
        ? Math.min(maxSurfZ / Math.max(nZ, 1), maxSurfX / Math.max(nY, 1)) *
          THREE.MathUtils.lerp(0.80, 1.0, pitchNorm)
        : (maxSurfZ / Math.max(nZ, 1)) * THREE.MathUtils.lerp(0.80, 1.0, pitchNorm);
      const surfSpanZ = (nZ - 1) * surfPitch;
      const surfSpanX = is2D ? (nY - 1) * surfPitch : 0;

      // Rebuild the merged MMI splitter tree + exposed waveguides ONLY when topology/count/pitch changes!
      const topoSig = `${isUpward}|${is2D}|${nZ}|${nY}|${params.emitterPitchUm.toFixed(2)}`;
      if (topoSig !== lastTopoSignature) {
        lastTopoSignature = topoSig;
        const built = buildDynamicPicWaveguideGeometry({
          isUpward,
          is2D,
          nZ,
          nY,
          topWgH,
          endFireTargetZs,
          endFireTipW: is2D ? wgCoreSize : Math.max(coreW1D * 1.15, 0.022),
          surfPitch,
          surfSpanX,
          surfSpanZ,
        });
        if (activeDynamicWgMesh) {
          dynamicWgContainer.remove(activeDynamicWgMesh);
          activeDynamicWgMesh.geometry.dispose();
        }
        const freshMesh = new THREE.Mesh(built.geometry, wgWaveMatHandle.material);
        freshMesh.name = 'pic-dynamic-mmi-and-waveguides';
        freshMesh.castShadow = false;
        freshMesh.receiveShadow = true;
        freshMesh.frustumCulled = false;
        dynamicWgContainer.add(freshMesh);
        activeDynamicWgMesh = freshMesh;
        cachedBusZs = built.busZs;
        cachedTraceW = built.traceW;
        cachedTopWgH = topWgH;
        cachedSurfSpanX = surfSpanX;
        cachedSurfSpanZ = surfSpanZ;
        rebuildMmiOverlayQuads(built.mmiRects, topWgH);
        syncFieldOverlays(showChipFields, isUpward, topWgH, surfSpanX, surfSpanZ);
      }

      // 1. Update thin-film TiN phase-shifter electrodes aligned 1-to-1 atop the N exposed bus waveguides
      const heaterW = THREE.MathUtils.clamp(cachedTraceW * 0.72, 0.006, 0.018);
      for (let i = 0; i < MAX_HEATERS; i++) {
        if (i < cachedBusZs.length) {
          const z = cachedBusZs[i];
          dummy.position.set(0.24, wgBaseY + topWgH + 0.0055, z);
          dummy.rotation.set(0, 0, 0);
          dummy.scale.set(1, 1, heaterW);
          dummy.updateMatrix();
          heaterInstanced.setMatrixAt(i, dummy.matrix);

          const rawPhase = (i * opa.phaseStepZRad) % (Math.PI * 2);
          const normPhase = ((rawPhase + Math.PI * 2) % (Math.PI * 2)) / (Math.PI * 2);
          colorScratch.setHSL(0.08 + normPhase * 0.09, 0.92, 0.36 + normPhase * 0.34);
          heaterInstanced.setColorAt(i, colorScratch);
        } else {
          heaterInstanced.setMatrixAt(i, zeroMatrix);
        }
      }
      heaterInstanced.instanceMatrix.needsUpdate = true;
      if (heaterInstanced.instanceColor) {
        heaterInstanced.instanceColor.needsUpdate = true;
      }

      if (!isUpward) {
        if (!is2D) {
          // 2A-1. 1D Linear End-Fire Array: every glowing mode spot centered on its connected waveguide tip at +X
          const rowY = wgBaseY + topWgH * 0.5;
          for (let iz = 0; iz < nZ; iz++) {
            const z = endFireTargetZs[iz];
            dummy.position.set(POSITIONS.chipHalfLength + 0.006, rowY, z);
            dummy.rotation.set(0, 0, 0);
            dummy.scale.set(0.014, coreH1D, coreW1D);
            dummy.updateMatrix();
            emitterInstanced.setMatrixAt(iz, dummy.matrix);

            const phase = iz * opa.phaseStepZRad;
            const phaseMod = 0.78 + 0.22 * Math.cos(phase);
            colorScratch.setHSL(
              (baseHue + 1.0) % 1.0,
              0.95,
              THREE.MathUtils.clamp(powerBright * phaseMod, 0.22, 0.92)
            );
            emitterInstanced.setColorAt(iz, colorScratch);
          }
          for (let i = nZ; i < MAX_EMITTERS; i++) {
            emitterInstanced.setMatrixAt(i, zeroMatrix);
          }
        } else {
          // 2A-2. 2D Planar End-Fire Array: TRUE ISOTROPIC Nz × Ny MATRIX
          // - Top row (iy = nY - 1): literally the cleaved faces of the Nz EXPOSED top waveguides!
          // - Lower rows (iy = 0 .. nY - 2): BURIED waveguide layers stacked directly beneath inside the oxide!
          const topRowCenterY = wgBaseY + topWgH * 0.5;

          let emitIdx = 0;
          let buriedIdx = 0;
          for (let iy = 0; iy < nY; iy++) {
            const y = topRowCenterY - (nY - 1 - iy) * cellPitch2D;
            const isExposedTopRow = iy === nY - 1;
            for (let iz = 0; iz < nZ; iz++) {
              if (emitIdx >= MAX_EMITTERS) break;
              const z = endFireTargetZs[iz];

              // Buried rows render their cleaved lavender-violet waveguide end-faces flush on the oxide edge
              // (the exposed top row already has its full waveguide body extending to x = +1.805!)
              if (!isExposedTopRow && buriedIdx < MAX_EMITTERS) {
                dummy.position.set(POSITIONS.chipHalfLength + 0.002, y, z);
                dummy.rotation.set(0, 0, 0);
                dummy.scale.set(0.006, wgCoreSize, wgCoreSize);
                dummy.updateMatrix();
                wgFacetInstanced.setMatrixAt(buriedIdx++, dummy.matrix);
              }

              // Glowing optical mode aperture centered inside every waveguide core (exposed + buried)
              dummy.position.set(POSITIONS.chipHalfLength + 0.008, y, z);
              dummy.rotation.set(0, 0, 0);
              dummy.scale.set(0.005, modeCoreSize, modeCoreSize);
              dummy.updateMatrix();
              emitterInstanced.setMatrixAt(emitIdx, dummy.matrix);

              const phase = iz * opa.phaseStepZRad + iy * opa.phaseStepYRad;
              const phaseMod = 0.78 + 0.22 * Math.cos(phase);
              colorScratch.setHSL(
                (baseHue + 1.0) % 1.0,
                0.95,
                THREE.MathUtils.clamp(powerBright * phaseMod, 0.24, 0.94)
              );
              emitterInstanced.setColorAt(emitIdx, colorScratch);
              emitIdx++;
            }
          }
          for (let i = buriedIdx; i < MAX_EMITTERS; i++) {
            wgFacetInstanced.setMatrixAt(i, zeroMatrix);
          }
          for (let i = emitIdx; i < MAX_EMITTERS; i++) {
            emitterInstanced.setMatrixAt(i, zeroMatrix);
          }
          wgFacetInstanced.instanceMatrix.needsUpdate = true;
        }

        emitterInstanced.instanceMatrix.needsUpdate = true;
        if (emitterInstanced.instanceColor) {
          emitterInstanced.instanceColor.needsUpdate = true;
        }
      } else {
        // 2B. Upward Surface-Emitting Grating Array on Top Surface (connected directly to dynamic top waveguides)
        const padSize = Math.min(surfPitch * 0.74, 0.095);
        const padScaleZ = padSize / 0.082;
        const padScaleX = is2D ? padScaleZ : Math.min(padScaleZ * 1.4, 1.35);

        let idx = 0;
        let toothIdx = 0;
        for (let ix = 0; ix < nY; ix++) {
          const fracX = nY === 1 ? 0 : -(ix / (nY - 1) - 0.5);
          const x = surfCenterX + fracX * surfSpanX;
          for (let iz = 0; iz < nZ; iz++) {
            if (idx >= MAX_EMITTERS) break;
            const fracZ = nZ === 1 ? 0 : iz / (nZ - 1) - 0.5;
            const z = fracZ * surfSpanZ;

            dummy.position.set(x, wgBaseY + topWgH + 0.008, z);
            dummy.rotation.set(0, 0, 0);
            dummy.scale.set(padScaleX, 1, padScaleZ);
            dummy.updateMatrix();
            surfaceEmitterInstanced.setMatrixAt(idx, dummy.matrix);

            const phase = iz * opa.phaseStepZRad + ix * opa.phaseStepYRad;
            const phaseMod = 0.78 + 0.22 * Math.cos(phase);
            colorScratch.setHSL(
              (baseHue + 1.0) % 1.0,
              0.95,
              THREE.MathUtils.clamp(powerBright * phaseMod, 0.22, 0.92)
            );
            surfaceEmitterInstanced.setColorAt(idx, colorScratch);

            for (let t = -1; t <= 1; t++) {
              dummy.position.set(x + t * 0.022 * padScaleX, wgBaseY + topWgH + 0.021, z);
              dummy.scale.set(padScaleX, 1, padScaleZ);
              dummy.updateMatrix();
              surfaceTeethInstanced.setMatrixAt(toothIdx++, dummy.matrix);
            }
            idx++;
          }
        }
        for (let i = idx; i < MAX_EMITTERS; i++) {
          surfaceEmitterInstanced.setMatrixAt(i, zeroMatrix);
        }
        for (let i = toothIdx; i < MAX_EMITTERS * 3; i++) {
          surfaceTeethInstanced.setMatrixAt(i, zeroMatrix);
        }
        surfaceEmitterInstanced.instanceMatrix.needsUpdate = true;
        if (surfaceEmitterInstanced.instanceColor) {
          surfaceEmitterInstanced.instanceColor.needsUpdate = true;
        }
        surfaceTeethInstanced.instanceMatrix.needsUpdate = true;
      }

      return overheadChanged;
    },
    dispose: () => {
      unsubscribeFieldOverlays();
      if (activeDynamicWgMesh) {
        dynamicWgContainer.remove(activeDynamicWgMesh);
        activeDynamicWgMesh.geometry.dispose();
        activeDynamicWgMesh = null;
      }
      while (mmiOverlayGroup.children.length > 0) {
        const child = mmiOverlayGroup.children[0];
        mmiOverlayGroup.remove(child);
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
        }
      }
      mmiDataTex?.dispose();
      mmiDataTex = null;
      fdtdFacetDataTex?.dispose();
      fdtdFacetDataTex = null;
      fdtdDieDataTex?.dispose();
      fdtdDieDataTex = null;
      fdeDataTex?.dispose();
      fdeDataTex = null;

      mmiOverlayMat.dispose();
      fdtdFacetMat.dispose();
      fdtdFacetGeo.dispose();
      fdtdDieMat.dispose();
      fdtdDieGeo.dispose();
      fdeCrossSectionMat.dispose();
      fdeCrossSectionGeo.dispose();

      handleMat.dispose();
      boxSideMat.dispose();
      boxTopMat.dispose();
      eoFilmMat.dispose();
      topCladdingMat.dispose();
      pdCoreMat.dispose();
      wgFacetMat.dispose();
      heaterMat.dispose();
      opticAxisMat.dispose();
      opticAxisHaloMat.dispose();
      wgWaveMatHandle.material.dispose();

      eoFilmMesh.geometry.dispose();
      topCladdingMesh.geometry.dispose();
      opticOriginSphere.geometry.dispose();
      opticShaft.geometry.dispose();
      opticHead.geometry.dispose();
      opticHalo.geometry.dispose();

      fdtdUnitBoxGeo.dispose();
      fdtdBoxEdgesGeo.dispose();
      fdtdBoxSolidMat.dispose();
      fdtdBoxOuterLineMat.dispose();
      fdtdBoxPmlLineMat.dispose();
      triadShaftGeo.dispose();
      triadConeGeo.dispose();
      triadMatX.dispose();
      triadMatY.dispose();
      triadMatZ.dispose();

      overheadScreenRig.dispose();
    },
  };
}
