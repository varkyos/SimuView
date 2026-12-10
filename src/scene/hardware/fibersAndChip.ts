import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';
import { LIGHT_SEGMENTS, OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';
import { createPostAssembly } from './mounting';
import { createOverheadOpaScreenRig } from './opaScreen';

export interface ChipRig {
  group: THREE.Group;
  update: (params: OpticalParams, telemetry: OpticalTelemetry, dt?: number) => boolean;
  dispose?: () => void;
}

const MAX_HEATERS = 64;
const MAX_EMITTERS = 256;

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

/**
 * Extrudes a clean, watertight 3D rectangular-profile waveguide strip along a 3D (x, y, z) polyline
 * (where y is the bottom elevation of the waveguide ridge at each point).
 * Returns a non-indexed BufferGeometry with crisp CAD normals ready for mergeGeometries().
 */
function buildWaveguideRibbon3D(
  points: [number, number, number][],
  width: number,
  height: number,
): THREE.BufferGeometry {
  const n = points.length;
  const halfW = width * 0.5;

  const leftPts: [number, number, number][] = [];
  const rightPts: [number, number, number][] = [];

  for (let i = 0; i < n; i++) {
    const [x, y, z] = points[i];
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
  const pushQuad = (
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    d: [number, number, number],
  ) => {
    verts.push(...a, ...b, ...c, ...a, ...c, ...d);
  };

  for (let i = 0; i < n - 1; i++) {
    const [lx0, y0, lz0] = leftPts[i];
    const [rx0, , rz0] = rightPts[i];
    const [lx1, y1, lz1] = leftPts[i + 1];
    const [rx1, , rz1] = rightPts[i + 1];
    const ty0 = y0 + height;
    const ty1 = y1 + height;

    // Top face (+Y)
    pushQuad([lx0, ty0, lz0], [lx1, ty1, lz1], [rx1, ty1, rz1], [rx0, ty0, rz0]);
    // Bottom face (-Y)
    pushQuad([rx0, y0, rz0], [rx1, y1, rz1], [lx1, y1, lz1], [lx0, y0, lz0]);
    // Left wall
    pushQuad([lx0, y0, lz0], [lx1, y1, lz1], [lx1, ty1, lz1], [lx0, ty0, lz0]);
    // Right wall
    pushQuad([rx1, y1, rz1], [rx0, y0, rz0], [rx0, ty0, rz0], [rx1, ty1, rz1]);
  }

  // Start & end caps
  const [slx, sy, slz] = leftPts[0];
  const [srx, , srz] = rightPts[0];
  pushQuad([srx, sy, srz], [slx, sy, slz], [slx, sy + height, slz], [srx, sy + height, srz]);

  const [elx, ey, elz] = leftPts[n - 1];
  const [erx, , erz] = rightPts[n - 1];
  pushQuad([elx, ey, elz], [erx, ey, erz], [erx, ey + height, erz], [elx, ey + height, elz]);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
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
): THREE.BufferGeometry {
  return buildWaveguideRibbon3D(
    points.map(([x, z]) => [x, baseY, z]),
    width,
    height,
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
): THREE.BufferGeometry {
  const box = new THREE.BoxGeometry(lenX, heightY, widthZ);
  box.translate(cx, baseY + heightY * 0.5, cz);
  const nonIdx = box.toNonIndexed();
  box.dispose();
  nonIdx.deleteAttribute('uv');
  return nonIdx;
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

  // Multi-material BOX: dark charcoal on XZ/YZ cross-section sides, warm dusty-rose top deck (XY view!)
  const boxSideAndTopMats = [
    mats.picBoxOxide,
    mats.picBoxOxide,
    mats.picBoxTopDeck,
    mats.picBoxOxide,
    mats.picBoxOxide,
    mats.picBoxOxide,
  ];

  // ---------------------------------------------------------------------------
  // Mode 1: Classic Photodetector Straight Waveguide Chip (matching 3-layer stack)
  // ---------------------------------------------------------------------------
  const pdChipGroup = new THREE.Group();
  pdChipGroup.name = 'classic-waveguide-chip';
  pdChipGroup.userData.dynamic = true;

  const pdHandle = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, handleH, 1.8),
    mats.picSiliconHandle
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
    mats.picWaveguideCore
  );
  pdWaveguide.position.y = wgBaseY + wgH * 0.5;
  pdChipGroup.add(pdWaveguide);

  const pdTaperGeo = new THREE.BoxGeometry(0.26, wgH, 0.22);
  for (const xSign of [-1, 1]) {
    const taper = new THREE.Mesh(pdTaperGeo, mats.picWaveguideCore);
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
    mats.picSiliconHandle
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

  interface DynamicMaskResult {
    geometry: THREE.BufferGeometry;
    busZs: number[];
    traceW: number;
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
    parts.push(createBoxRibbonPart(0.12, topWgH, Math.max(0.044, traceW * 1.8), -1.74, wgBaseY, 0));
    parts.push(
      buildWaveguideRibbon(
        [
          [-1.80, 0],
          [rootMmiLeftX, 0],
        ],
        Math.max(traceW * 1.15, 0.020),
        topWgH,
        wgBaseY,
      ),
    );

    // Recursive balanced binary 1x2 MMI splitter tree (emits exact N - 1 splitters)
    const emitSplitterTree = (
      startIdx: number,
      count: number,
      depth: number,
      parentOutX: number,
      parentOutZ: number,
    ) => {
      const subCenterZ = 0.5 * (busZs[startIdx] + busZs[startIdx + count - 1]);
      if (count <= 1) {
        parts.push(
          buildWaveguideRibbon(
            sampleCosineSBend(parentOutX, parentOutZ, busStartX, busZs[startIdx], Math.max(6, bendSegs - 4)),
            traceW,
            topWgH,
            wgBaseY,
          ),
        );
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

      if (depth > 0) {
        parts.push(
          buildWaveguideRibbon(
            sampleCosineSBend(parentOutX, parentOutZ, mmiInX, subCenterZ, bendSegs),
            traceW,
            topWgH,
            wgBaseY,
          ),
        );
      }

      // 1x2 MMI cavity
      parts.push(createBoxRibbonPart(mmiLen, topWgH, mmiW, stageX, wgBaseY, subCenterZ));

      const leftCount = Math.floor(count / 2);
      const rightCount = count - leftCount;
      const portOff = mmiW * 0.27;

      emitSplitterTree(startIdx, leftCount, depth + 1, mmiOutX, subCenterZ - portOff);
      emitSplitterTree(startIdx + leftCount, rightCount, depth + 1, mmiOutX, subCenterZ + portOff);
    };

    emitSplitterTree(0, nChannels, 0, rootMmiLeftX, 0);

    // Parallel phase-shifter bus waveguides (exact N channels)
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
        parts.push(buildWaveguideRibbon(sBend, fanW, topWgH, wgBaseY));
        // Clean flush waveguide taper widening directly into the emitter facet cross-section
        parts.push(
          createBoxRibbonPart(0.10, topWgH, tipW, tipXEnd - 0.05, wgBaseY, zOut),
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
        parts.push(buildWaveguideRibbon(sBend, colW, topWgH, wgBaseY));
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
          parts.push(buildWaveguideRibbon(pts, traceW * 0.92, topWgH, wgBaseY));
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
          parts.push(buildWaveguideRibbon(pts, traceW * 0.92, topWgH, wgBaseY));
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
        parts.push(buildWaveguideRibbon(sBend, colW, topWgH, wgBaseY));
      }
    }

    const merged = mergeGeometries(parts, false);
    for (const g of parts) g.dispose();
    return {
      geometry: merged ?? new THREE.BufferGeometry(),
      busZs,
      traceW,
    };
  };

  // Dynamic container for the exposed top photonic layer: we swap a fresh THREE.Mesh instance
  // on every topology change so three@0.170 WebGPURenderer always binds the updated GPU vertex buffer!
  const dynamicWgContainer = new THREE.Group();
  dynamicWgContainer.name = 'pic-dynamic-mmi-and-waveguides-group';
  dynamicWgContainer.userData.dynamic = true;
  opaChipGroup.add(dynamicWgContainer);
  let activeDynamicWgMesh: THREE.Mesh | null = null;

  // Sleek thin-film TiN phase-shifter electrodes (unit width scaled dynamically to match traceW & nChannels)
  const heaterGeo = new THREE.BoxGeometry(0.48, 0.011, 1.0);
  const heaterInstanced = new THREE.InstancedMesh(
    heaterGeo,
    mats.tinHeaterInstance,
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

  // Buried-layer lavender-violet waveguide end-faces flush on the +X cleaved oxide edge
  const wgFacetGeo = new THREE.BoxGeometry(1.0, 1.0, 1.0);
  const wgFacetInstanced = new THREE.InstancedMesh(
    wgFacetGeo,
    mats.picWaveguideCore,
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

  // Overhead Horizontal Far-Field Imaging Canopy (auto-shown in surface-grating mode)
  const overheadScreenRig = createOverheadOpaScreenRig();
  opaChipGroup.add(overheadScreenRig.group);

  root.add(opaChipGroup);

  // Scratch objects (zero per-frame GC allocations)
  const dummy = new THREE.Object3D();
  const zeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
  const colorScratch = new THREE.Color();
  const defaultColor = new THREE.Color(0xffffff);
  let lastOpaSignature = '';
  let lastTopoSignature = '';
  let cachedBusZs: number[] = [];
  let cachedTraceW = wgW;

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
    update: (params: OpticalParams, telemetry: OpticalTelemetry, dt = 0): boolean => {
      const isOpa = params.outputMode === 'opa';
      opaChipGroup.visible = isOpa;
      pdChipGroup.visible = !isOpa;

      const overheadChanged = overheadScreenRig.update(params, telemetry, dt);

      if (!isOpa) return overheadChanged;

      const isUpward = params.opaEmissionMode === 'surface-grating';
      const is2D = params.opaArchitecture === 'tfln-4x4' || params.opaTopology === '2d';
      const is2DEndFire = !isUpward && is2D;

      endFireEmitGroup.visible = !isUpward;
      wgFacetInstanced.visible = is2DEndFire;
      surfaceGroup.visible = isUpward;

      // Dynamically split wafer height between unbroken terracotta Si handle and dark-slate SiO2 oxide stack
      // while keeping waferBottomY (6.96) and BOX top deck (wgBaseY = 7.47) 100% invariant!
      const activeHandleH = is2DEndFire ? 0.14 : handleH;
      const activeBoxH = wgBaseY - waferBottomY - activeHandleH; // 0.37 in 2D end-fire, 0.12 in 1D/upward
      handleMesh.scale.y = activeHandleH;
      handleMesh.position.y = waferBottomY + activeHandleH * 0.5;
      boxLayerMesh.scale.y = activeBoxH;
      boxLayerMesh.position.y = waferBottomY + activeHandleH + activeBoxH * 0.5;

      const opa = telemetry.opa;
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
        const freshMesh = new THREE.Mesh(built.geometry, mats.picWaveguideCore);
        freshMesh.name = 'pic-dynamic-mmi-and-waveguides';
        freshMesh.castShadow = false;
        freshMesh.receiveShadow = true;
        freshMesh.frustumCulled = false;
        dynamicWgContainer.add(freshMesh);
        activeDynamicWgMesh = freshMesh;
        cachedBusZs = built.busZs;
        cachedTraceW = built.traceW;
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
      if (activeDynamicWgMesh) {
        dynamicWgContainer.remove(activeDynamicWgMesh);
        activeDynamicWgMesh.geometry.dispose();
        activeDynamicWgMesh = null;
      }
      overheadScreenRig.dispose();
    },
  };
}
