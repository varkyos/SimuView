import * as THREE from 'three';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';
import { LIGHT_SEGMENTS, OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';
import { createPostAssembly } from './mounting';

export interface ChipRig {
  group: THREE.Group;
  update: (params: OpticalParams, telemetry: OpticalTelemetry) => void;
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

    const substrateThickness = 0.28;
    const claddingThickness = 0.17;
    const chipBottomY = OPTICAL_AXIS_Y - substrateThickness;
    const pedestalHeight = chipBottomY - 6.91;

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

      const arm = new THREE.Mesh(
        new THREE.BoxGeometry(0.28, 0.08, 0.72),
        mats.stainlessSteel
      );
      arm.position.set(-0.6, OPTICAL_AXIS_Y + claddingThickness + 0.06, zSign * 1.62);
      arm.castShadow = false;
      group.add(arm);
    }

    return group;
  });

  root.add(chipClamp);
  return root;
}

/**
 * Dual-mode Photonic Chip Rig resting on the PT3 + AMA010 chuck:
 *  - `photodetector` mode: classic single straight Silicon/SiO2 waveguide + edge couplers.
 *  - `opa` mode: Silicon-Nitride / Silicon PIC-OPA Die with gold wirebond pads,
 *    glowing 1xN binary MMI splitter tree, InstancedMesh TiN phase-shifter heaters
 *    colored by live per-channel phase, and an InstancedMesh (up to 256) parallel
 *    end-fire emitter aperture array on the +X emitting facet (strictly parallel to -X entry).
 */
export function createChipRig(): ChipRig {
  const root = new THREE.Group();
  root.name = 'dual-mode-photonic-chip-rig';
  root.position.set(POSITIONS.chipCenter, 0, 0);

  const mats = getHardwareMaterials();
  const chipLength = POSITIONS.chipHalfLength * 2; // 3.6
  const substrateThickness = 0.28;
  const claddingThickness = 0.17;

  // ---------------------------------------------------------------------------
  // Mode 1: Classic Photodetector Straight Waveguide Chip
  // ---------------------------------------------------------------------------
  const pdChipGroup = new THREE.Group();
  pdChipGroup.name = 'classic-waveguide-chip';
  pdChipGroup.userData.dynamic = true;

  const pdSubstrate = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, substrateThickness, 1.8),
    mats.siliconSubstrate
  );
  pdSubstrate.position.y = OPTICAL_AXIS_Y - substrateThickness / 2;
  pdSubstrate.castShadow = true;
  pdSubstrate.receiveShadow = true;
  pdChipGroup.add(pdSubstrate);

  const pdWaveguide = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, 0.055, 0.16),
    mats.waveguideCore
  );
  pdWaveguide.position.y = OPTICAL_AXIS_Y;
  pdChipGroup.add(pdWaveguide);

  const pdTaperGeo = new THREE.BoxGeometry(0.28, 0.06, 0.28);
  for (const xSign of [-1, 1]) {
    const taper = new THREE.Mesh(pdTaperGeo, mats.waveguideCore);
    taper.position.set(xSign * (POSITIONS.chipHalfLength - 0.14), OPTICAL_AXIS_Y, 0);
    pdChipGroup.add(taper);
  }

  const pdCladding = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, claddingThickness, 1.8),
    mats.sio2Cladding
  );
  pdCladding.position.y = OPTICAL_AXIS_Y + claddingThickness / 2;
  pdCladding.castShadow = false;
  pdCladding.renderOrder = 2;
  pdChipGroup.add(pdCladding);

  root.add(pdChipGroup);

  // ---------------------------------------------------------------------------
  // Mode 2: Silicon-Nitride / Silicon PIC-OPA Die (width 3.2 along Z)
  // ---------------------------------------------------------------------------
  const opaChipGroup = new THREE.Group();
  opaChipGroup.name = 'pic-opa-die';
  opaChipGroup.userData.dynamic = true;

  const opaWidthZ = 3.2;

  const opaSubstrate = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, substrateThickness, opaWidthZ),
    mats.siliconSubstrate
  );
  opaSubstrate.position.y = OPTICAL_AXIS_Y - substrateThickness / 2;
  opaSubstrate.castShadow = true;
  opaSubstrate.receiveShadow = true;
  opaChipGroup.add(opaSubstrate);

  // Gold metallic wirebond pads lining both +/-Z edges
  const padGeo = new THREE.BoxGeometry(0.2, 0.03, 0.22);
  for (const zSign of [-1, 1]) {
    for (let i = 0; i < 10; i++) {
      const pad = new THREE.Mesh(padGeo, mats.goldBondPad);
      pad.position.set(-1.35 + i * 0.3, OPTICAL_AXIS_Y + 0.015, zSign * (opaWidthZ / 2 - 0.18));
      pad.castShadow = false;
      opaChipGroup.add(pad);
    }
  }

  // Input edge coupler at x = -1.8, y = 7.5, z = 0 (YZ entry plane)
  const inputTrunk = new THREE.Mesh(
    new THREE.BoxGeometry(0.32, 0.05, 0.16),
    mats.opaSplitterGlow
  );
  inputTrunk.position.set(-1.64, OPTICAL_AXIS_Y + 0.01, 0);
  inputTrunk.castShadow = false;
  opaChipGroup.add(inputTrunk);

  // Glowing 1xN Binary MMI / Y-Junction Optical Splitter Tree (x = -1.55 -> -0.15)
  const stageXs = [-1.52, -1.18, -0.84, -0.5, -0.18];
  const stageCounts = [1, 2, 4, 8, 16];
  const maxSpanZ = 2.24;

  for (let s = 0; s < stageXs.length - 1; s++) {
    const x0 = stageXs[s];
    const x1 = stageXs[s + 1];
    const n0 = stageCounts[s];
    const n1 = stageCounts[s + 1];
    const dx = x1 - x0;

    for (let k = 0; k < n1; k++) {
      const parentIdx = Math.floor(k / 2);
      const z0 = n0 === 1 ? 0 : ((parentIdx / (n0 - 1)) - 0.5) * maxSpanZ * (n0 / 16);
      const z1 = ((k / (n1 - 1)) - 0.5) * maxSpanZ * (n1 / 16);
      const dz = z1 - z0;
      const len = Math.hypot(dx, dz);
      const branch = new THREE.Mesh(
        new THREE.BoxGeometry(len, 0.032, 0.042),
        mats.opaSplitterGlow
      );
      branch.position.set((x0 + x1) * 0.5, OPTICAL_AXIS_Y + 0.012, (z0 + z1) * 0.5);
      branch.rotation.y = -Math.atan2(dz, dx);
      branch.castShadow = false;
      opaChipGroup.add(branch);
    }
  }

  // Thermo-Optic TiN Phase Shifter Heater Array (x = -0.1 -> +1.2, 1 draw call InstancedMesh)
  const heaterGeo = new THREE.BoxGeometry(1.18, 0.04, 0.055);
  const heaterInstanced = new THREE.InstancedMesh(
    heaterGeo,
    mats.tinHeaterInstance,
    MAX_HEATERS
  );
  heaterInstanced.name = 'tin-phase-shifters';
  heaterInstanced.castShadow = false;
  heaterInstanced.frustumCulled = false;
  opaChipGroup.add(heaterInstanced);

  // Parallel End-Fire Emitting Facet (x = +1.8, YZ plane — strictly parallel to -X entry plane!)
  // Dynamic InstancedMesh supporting up to 256 emitters (1D linear or 2D planar grid) in 1 draw call
  const emitterGeo = new THREE.BoxGeometry(0.14, 0.075, 0.075);
  const emitterInstanced = new THREE.InstancedMesh(
    emitterGeo,
    mats.opaEmitterInstance,
    MAX_EMITTERS
  );
  emitterInstanced.name = 'opa-parallel-emitting-facet';
  emitterInstanced.castShadow = false;
  emitterInstanced.frustumCulled = false;
  opaChipGroup.add(emitterInstanced);

  // Subtle metallic facet frame rim around the +X emitting aperture
  const facetRim = new THREE.Mesh(
    new THREE.BoxGeometry(0.04, 0.24, opaWidthZ - 0.25),
    mats.blackAnodizedSatin
  );
  facetRim.position.set(POSITIONS.chipHalfLength - 0.01, OPTICAL_AXIS_Y, 0);
  facetRim.castShadow = false;
  opaChipGroup.add(facetRim);

  // Translucent SiO2 upper cladding
  const opaCladding = new THREE.Mesh(
    new THREE.BoxGeometry(chipLength, claddingThickness, opaWidthZ),
    mats.sio2Cladding
  );
  opaCladding.position.y = OPTICAL_AXIS_Y + claddingThickness / 2;
  opaCladding.castShadow = false;
  opaCladding.renderOrder = 2;
  opaChipGroup.add(opaCladding);

  root.add(opaChipGroup);

  // Scratch objects (zero per-frame GC allocations)
  const dummy = new THREE.Object3D();
  const colorScratch = new THREE.Color();
  let lastOpaSignature = '';

  return {
    group: root,
    update: (params: OpticalParams, telemetry: OpticalTelemetry) => {
      const isOpa = params.outputMode === 'opa';
      opaChipGroup.visible = isOpa;
      pdChipGroup.visible = !isOpa;

      if (!isOpa) return;

      const opa = telemetry.opa;
      const sig = `${params.opaTopology}|${opa.effectiveCountZ}|${opa.effectiveCountY}|${params.emitterPitchUm.toFixed(2)}|${opa.phaseStepZRad.toFixed(3)}|${opa.phaseStepYRad.toFixed(3)}|${params.wavelengthNm.toFixed(1)}|${telemetry.polarizerTransmission.toFixed(2)}`;
      if (sig === lastOpaSignature) return;
      lastOpaSignature = sig;

      const nZ = Math.min(opa.effectiveCountZ, MAX_HEATERS);
      const nY = params.opaTopology === '2d' ? Math.min(opa.effectiveCountY, 16) : 1;

      // Visual aperture span scales proportionally with emitterPitchUm while fitting on the 3.2-wide die
      const pitchNorm = THREE.MathUtils.clamp((params.emitterPitchUm - 0.5) / 4.5, 0, 1);
      const spanZ = THREE.MathUtils.lerp(1.15, 2.52, pitchNorm);
      const spanY = params.opaTopology === '2d' ? THREE.MathUtils.lerp(0.38, 0.92, pitchNorm) : 0;

      // Update TiN Phase Shifter Heater InstancedMesh (horizontal channels along Z)
      const heaterCount = Math.min(nZ, MAX_HEATERS);
      heaterInstanced.count = heaterCount;
      const heaterScaleZ = THREE.MathUtils.clamp(14 / Math.max(heaterCount, 4), 0.32, 1.35);

      for (let i = 0; i < heaterCount; i++) {
        const fracZ = heaterCount === 1 ? 0 : i / (heaterCount - 1) - 0.5;
        const z = fracZ * spanZ;
        dummy.position.set(0.55, OPTICAL_AXIS_Y + 0.025, z);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(1, 1, heaterScaleZ);
        dummy.updateMatrix();
        heaterInstanced.setMatrixAt(i, dummy.matrix);

        // Phase-mapped thermo-optic glow: wrap (i * phaseStepZ) into [0, 1)
        const rawPhase = (i * opa.phaseStepZRad) % (Math.PI * 2);
        const normPhase = ((rawPhase + Math.PI * 2) % (Math.PI * 2)) / (Math.PI * 2);
        // Smooth thermal-gold -> amber -> glowing rose-orange ramp
        colorScratch.setHSL(0.08 + normPhase * 0.09, 0.92, 0.36 + normPhase * 0.34);
        heaterInstanced.setColorAt(i, colorScratch);
      }
      heaterInstanced.instanceMatrix.needsUpdate = true;
      if (heaterInstanced.instanceColor) {
        heaterInstanced.instanceColor.needsUpdate = true;
      }

      // Update Parallel End-Fire Emitting Facet InstancedMesh at x = +1.82 (strictly YZ plane)
      const totalEmit = Math.min(nZ * nY, MAX_EMITTERS);
      emitterInstanced.count = totalEmit;

      const tipScaleZ = THREE.MathUtils.clamp(12 / Math.max(nZ, 4), 0.28, 1.2);
      const tipScaleY = params.opaTopology === '2d'
        ? THREE.MathUtils.clamp(6 / Math.max(nY, 2), 0.32, 1.1)
        : 1.05;

      const waveShift = THREE.MathUtils.clamp((params.wavelengthNm - 1550) / 30, -1, 1);
      const baseHue = waveShift < 0 ? 0.92 - waveShift * 0.1 : 0.92 + waveShift * 0.07;
      const powerBright = 0.45 + 0.5 * telemetry.polarizerTransmission;

      let idx = 0;
      for (let iy = 0; iy < nY; iy++) {
        const fracY = nY === 1 ? 0 : iy / (nY - 1) - 0.5;
        const y = OPTICAL_AXIS_Y + fracY * spanY;
        for (let iz = 0; iz < nZ; iz++) {
          if (idx >= MAX_EMITTERS) break;
          const fracZ = nZ === 1 ? 0 : iz / (nZ - 1) - 0.5;
          const z = fracZ * spanZ;

          dummy.position.set(POSITIONS.chipHalfLength + 0.02, y, z);
          dummy.rotation.set(0, 0, 0);
          dummy.scale.set(1, tipScaleY, tipScaleZ);
          dummy.updateMatrix();
          emitterInstanced.setMatrixAt(idx, dummy.matrix);

          const phase = iz * opa.phaseStepZRad + iy * opa.phaseStepYRad;
          const phaseMod = 0.78 + 0.22 * Math.cos(phase);
          colorScratch.setHSL(
            (baseHue + 1.0) % 1.0,
            0.95,
            THREE.MathUtils.clamp(powerBright * phaseMod, 0.15, 0.92)
          );
          emitterInstanced.setColorAt(idx, colorScratch);
          idx++;
        }
      }
      emitterInstanced.instanceMatrix.needsUpdate = true;
      if (emitterInstanced.instanceColor) {
        emitterInstanced.instanceColor.needsUpdate = true;
      }
    },
  };
}
