import * as THREE from 'three';
import type { CompiledCircuitNode } from '../../circuit/circuitSchema';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';
import { OPTICAL_AXIS_Y } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';
import { createChipRig, createFiberClamp, createTranslationStageAndClamp } from './fibersAndChip';
import { createMountingBase, createPostAssembly } from './mounting';
import { createOpaFarFieldScreenRig } from './opaScreen';
import {
  createCollimatorLens,
  createFiberPort,
  createLaserSourceRig,
  createPolarizerRig,
  createTabletopPhotodetectorRig,
} from './optics';

export interface BuiltPart3D {
  group: THREE.Group;
  update?: (params: OpticalParams, telemetry: OpticalTelemetry, dt: number) => boolean | void;
  dispose?: () => void;
}

/**
 * Resets a legacy rig's root XZ position to (0, 0, 0) so `circuitBenchBuilder`
 * can position & rotate it anywhere on any custom breadboard cleanly.
 */
function recenterAtOrigin(group: THREE.Group): THREE.Group {
  group.position.set(0, 0, 0);
  return group;
}

/**
 * KM100 kinematic mirror mount + 45° reflective mirror (PF10-03-P01 / BB1-E04 / PF10-03-G01).
 * Angled so an incoming -X beam reflects cleanly along +Z (matching catalog port normals).
 */
function createKinematicMirror3D(partNumber: string, axisY: number): THREE.Group {
  const root = new THREE.Group();
  root.name = `mirror-${partNumber}`;

  const post = createPostAssembly(axisY - 1.55, {
    thumbscrewAngle: Math.PI * 0.3,
    holderHeight: 3.1,
  });
  root.add(post);

  const head = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;
    // Rotate +45° around Y so mirror normal points toward (-X, +Z) bisecting -X and +Z
    g.rotation.y = Math.PI / 4;

    const isGold = partNumber.includes('G01');
    const mirrorMat = isGold ? mats.anodizedGold : mats.stainlessSteel;

    // KM100 L-shaped rear plate
    const backPlate = new THREE.Mesh(new THREE.BoxGeometry(0.42, 2.8, 2.8), mats.blackAnodized);
    backPlate.position.x = 0.55;
    backPlate.castShadow = true;
    backPlate.receiveShadow = true;
    g.add(backPlate);

    // Front kinematic mirror holder plate
    const frontPlate = new THREE.Mesh(
      new THREE.BoxGeometry(0.44, 2.7, 2.7),
      mats.blackAnodizedSatin
    );
    frontPlate.position.x = 0.0;
    frontPlate.castShadow = true;
    g.add(frontPlate);

    // Reflective Ø1" mirror disc facing -X in local rotated frame
    const mirrorDisc = new THREE.Mesh(
      new THREE.CylinderGeometry(1.18, 1.18, 0.22, 24),
      mirrorMat
    );
    mirrorDisc.rotation.z = Math.PI / 2;
    mirrorDisc.position.x = -0.18;
    mirrorDisc.castShadow = false;
    g.add(mirrorDisc);

    // 2 knurled brass fine-thread kinematic adjusters on the back corners
    for (const [ay, az] of [
      [0.95, 0.95],
      [-0.95, 0.95],
    ]) {
      const adj = new THREE.Mesh(
        new THREE.CylinderGeometry(0.24, 0.24, 0.85, 14),
        mats.knurledBrass
      );
      adj.rotation.z = Math.PI / 2;
      adj.position.set(0.95, ay, az);
      adj.castShadow = false;
      g.add(adj);
    }

    return g;
  });

  root.add(head);
  return root;
}

/**
 * Mounted 50:50 / Polarizing Beamsplitter Cube (BS016 / PBS254 / BSW29R) on kinematic platform
 * with crisp internal 45° dielectric splitting plane.
 */
function createBeamsplitter3D(partNumber: string, axisY: number): THREE.Group {
  const root = new THREE.Group();
  root.name = `beamsplitter-${partNumber}`;

  const post = createPostAssembly(axisY - 1.32, {
    thumbscrewAngle: -Math.PI * 0.25,
    holderHeight: 3.0,
  });
  root.add(post);

  const head = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;

    // Kinematic platform base beneath cube
    const platform = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.34, 2.4), mats.blackAnodized);
    platform.position.y = -1.18;
    platform.castShadow = true;
    platform.receiveShadow = true;
    g.add(platform);

    // Optical glass cube (single-pass transparent, zero transmission pass!)
    const cube = new THREE.Mesh(new THREE.BoxGeometry(2.0, 2.0, 2.0), mats.arOpticalGlass);
    cube.castShadow = false;
    cube.renderOrder = 2;
    g.add(cube);

    // Crisp internal 45° dielectric beamsplitter coating plane
    const diagPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(2.75, 1.94),
      mats.polarizerGlass
    );
    diagPlane.rotation.y = Math.PI / 4;
    diagPlane.castShadow = false;
    diagPlane.renderOrder = 3;
    g.add(diagPlane);

    // Top clamping arm & knurled nylon-tipped lock screw
    const postArm = new THREE.Mesh(
      new THREE.CylinderGeometry(0.14, 0.14, 2.35, 10),
      mats.stainlessSteel
    );
    postArm.position.set(0.95, 0, -0.95);
    postArm.castShadow = false;
    g.add(postArm);

    const topClamp = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.16, 0.36), mats.blackAnodizedSatin);
    topClamp.position.set(0.35, 1.12, -0.35);
    topClamp.rotation.y = -Math.PI / 4;
    topClamp.castShadow = false;
    g.add(topClamp);

    return g;
  });

  root.add(head);
  return root;
}

/**
 * Waveplate, Faraday Isolator, ND Filter, or Iris Diaphragm on post.
 */
function createInlineOptic3D(
  partNumber: string,
  kind: 'waveplate' | 'isolator' | 'filter' | 'iris',
  axisY: number
): THREE.Group {
  const root = new THREE.Group();
  root.name = `${kind}-${partNumber}`;

  const post = createPostAssembly(axisY - 1.5, {
    thumbscrewAngle: Math.PI * 0.25,
    holderHeight: 3.0,
  });
  root.add(post);

  const head = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;

    if (kind === 'isolator') {
      const barrel = new THREE.Mesh(
        new THREE.CylinderGeometry(1.38, 1.38, 2.6, 22),
        mats.blackAnodized
      );
      barrel.rotation.z = Math.PI / 2;
      barrel.castShadow = true;
      barrel.receiveShadow = true;
      g.add(barrel);

      // Signature red & gold Faraday direction bands
      const goldBand = new THREE.Mesh(
        new THREE.CylinderGeometry(1.41, 1.41, 0.28, 22),
        mats.anodizedGold
      );
      goldBand.rotation.z = Math.PI / 2;
      goldBand.position.x = 0.55;
      goldBand.castShadow = false;
      g.add(goldBand);

      const redBand = new THREE.Mesh(
        new THREE.CylinderGeometry(1.41, 1.41, 0.18, 22),
        mats.anodizedRed
      );
      redBand.rotation.z = Math.PI / 2;
      redBand.position.x = -0.65;
      redBand.castShadow = false;
      g.add(redBand);
    } else if (kind === 'iris') {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(1.42, 0.26, 12, 26),
        mats.blackAnodized
      );
      ring.rotation.y = Math.PI / 2;
      ring.castShadow = true;
      g.add(ring);

      // Shutter blade annulus
      const blades = new THREE.Mesh(
        new THREE.RingGeometry(0.45, 1.25, 16),
        mats.blackAnodizedDark
      );
      blades.rotation.y = Math.PI / 2;
      blades.castShadow = false;
      g.add(blades);

      // Knurled aperture lever pin
      const pin = new THREE.Mesh(
        new THREE.CylinderGeometry(0.11, 0.11, 0.72, 10),
        mats.stainlessSteel
      );
      pin.position.set(0, 1.75, 0.4);
      pin.rotation.x = 0.25;
      pin.castShadow = false;
      g.add(pin);
    } else {
      // waveplate or ND filter in LMR1-style mount
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(1.42, 0.28, 12, 26),
        kind === 'waveplate' ? mats.blackAnodizedSatin : mats.blackAnodized
      );
      ring.rotation.y = Math.PI / 2;
      ring.castShadow = true;
      g.add(ring);

      const optic = new THREE.Mesh(
        new THREE.CylinderGeometry(1.18, 1.18, 0.16, 22),
        kind === 'waveplate' ? mats.arOpticalGlass : mats.polarizerGlass
      );
      optic.rotation.z = Math.PI / 2;
      optic.castShadow = false;
      g.add(optic);

      if (kind === 'waveplate') {
        const goldRing = new THREE.Mesh(
          new THREE.TorusGeometry(1.22, 0.06, 8, 24),
          mats.anodizedGold
        );
        goldRing.rotation.y = Math.PI / 2;
        goldRing.position.x = 0.18;
        goldRing.castShadow = false;
        g.add(goldRing);
      }
    }

    return g;
  });

  root.add(head);
  return root;
}

/**
 * Classic black cylindrical HeNe Laser Tube (HNL050LB) on dual V-clamp posts.
 */
function createHeNeLaser3D(partNumber: string, axisY: number): THREE.Group {
  const root = new THREE.Group();
  root.name = `hene-${partNumber}`;

  for (const xPos of [-4.5, 4.5]) {
    const post = createPostAssembly(axisY - 1.1, {
      thumbscrewAngle: Math.PI * 0.3,
      holderHeight: 3.1,
    });
    post.position.x = xPos;
    root.add(post);
  }

  const tube = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;

    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(1.05, 1.05, 15.0, 24),
      mats.blackAnodized
    );
    body.rotation.z = Math.PI / 2;
    body.castShadow = true;
    body.receiveShadow = true;
    g.add(body);

    const redRing = new THREE.Mesh(
      new THREE.CylinderGeometry(1.08, 1.08, 0.32, 22),
      mats.anodizedRed
    );
    redRing.rotation.z = Math.PI / 2;
    redRing.position.x = 7.1;
    redRing.castShadow = false;
    g.add(redRing);

    const brassNose = new THREE.Mesh(
      new THREE.CylinderGeometry(0.62, 0.72, 0.6, 18),
      mats.knurledBrass
    );
    brassNose.rotation.z = Math.PI / 2;
    brassNose.position.x = 7.75;
    brassNose.castShadow = false;
    g.add(brassNose);

    return g;
  });

  root.add(tube);
  return root;
}

/**
 * Finned black-anodized LED / Broadband Source (M530L4 / M1550L3 / SLS201L) on post.
 */
function createLedSource3D(partNumber: string, axisY: number): THREE.Group {
  const root = new THREE.Group();
  root.name = `led-${partNumber}`;

  const post = createPostAssembly(axisY - 1.45, {
    thumbscrewAngle: Math.PI * 0.3,
    holderHeight: 3.0,
  });
  root.add(post);

  const head = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;

    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(1.4, 1.4, 2.8, 22),
      mats.blackAnodized
    );
    body.rotation.z = Math.PI / 2;
    body.castShadow = true;
    g.add(body);

    for (const fx of [-0.9, -0.45, 0, 0.45]) {
      const fin = new THREE.Mesh(
        new THREE.TorusGeometry(1.44, 0.07, 8, 22),
        mats.blackAnodizedSatin
      );
      fin.rotation.y = Math.PI / 2;
      fin.position.x = fx;
      fin.castShadow = false;
      g.add(fin);
    }

    const lens = new THREE.Mesh(
      new THREE.CylinderGeometry(0.75, 0.75, 0.14, 18),
      mats.arOpticalGlass
    );
    lens.rotation.z = Math.PI / 2;
    lens.position.x = 1.45;
    lens.castShadow = false;
    g.add(lens);

    return g;
  });

  root.add(head);
  return root;
}

/**
 * Post-mounted InGaAs Photodiode Head (DET01CFC / DET10C2 / PDA10CS2 / S122C)
 * with active sensor window, cooling fins, and coaxial SMA/BNC jack.
 */
function createDetectorHead3D(partNumber: string, axisY: number): THREE.Group {
  const root = new THREE.Group();
  root.name = `detector-head-${partNumber}`;

  const post = createPostAssembly(axisY - 1.65, {
    thumbscrewAngle: Math.PI * 0.65,
    holderHeight: 3.0,
  });
  root.add(post);

  const head = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;

    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(1.65, 1.65, 2.4, 24),
      mats.blackAnodized
    );
    body.rotation.z = Math.PI / 2;
    body.castShadow = true;
    body.receiveShadow = true;
    g.add(body);

    for (const fx of [-0.4, 0.1, 0.6]) {
      const fin = new THREE.Mesh(
        new THREE.TorusGeometry(1.68, 0.055, 8, 24),
        mats.blackAnodizedSatin
      );
      fin.rotation.y = Math.PI / 2;
      fin.position.x = fx;
      fin.castShadow = false;
      g.add(fin);
    }

    const goldRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.88, 0.06, 8, 22),
      mats.anodizedGold
    );
    goldRing.rotation.y = Math.PI / 2;
    goldRing.position.x = -1.2;
    goldRing.castShadow = false;
    g.add(goldRing);

    const sensor = new THREE.Mesh(
      new THREE.CylinderGeometry(0.84, 0.84, 0.08, 20),
      mats.detectorWindow
    );
    sensor.rotation.z = Math.PI / 2;
    sensor.position.x = -1.21;
    sensor.castShadow = false;
    g.add(sensor);

    const smaJack = new THREE.Mesh(
      new THREE.CylinderGeometry(0.24, 0.24, 0.52, 12),
      mats.anodizedGold
    );
    smaJack.rotation.z = Math.PI / 2;
    smaJack.position.set(1.42, -0.35, 0);
    smaJack.castShadow = false;
    g.add(smaJack);

    return g;
  });

  root.add(head);
  return root;
}

/**
 * Compact Thorlabs Zelux CMOS Camera / Beam Profiler (CS165MU / BP209-IR2) on post.
 */
function createCamera3D(partNumber: string, axisY: number): THREE.Group {
  const root = new THREE.Group();
  root.name = `camera-${partNumber}`;

  const post = createPostAssembly(axisY - 1.55, {
    thumbscrewAngle: Math.PI * 0.6,
    holderHeight: 3.0,
  });
  root.add(post);

  const head = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;

    const cube = new THREE.Mesh(new THREE.BoxGeometry(2.6, 2.9, 2.9), mats.blackAnodized);
    cube.castShadow = true;
    cube.receiveShadow = true;
    g.add(cube);

    const blueBand = new THREE.Mesh(new THREE.BoxGeometry(2.64, 0.2, 2.94), mats.thorlabsBlue);
    blueBand.position.y = 1.05;
    blueBand.castShadow = false;
    g.add(blueBand);

    const cMount = new THREE.Mesh(
      new THREE.CylinderGeometry(1.12, 1.18, 0.75, 22),
      mats.blackAnodizedSatin
    );
    cMount.rotation.z = Math.PI / 2;
    cMount.position.x = -1.62;
    cMount.castShadow = true;
    g.add(cMount);

    const sensor = new THREE.Mesh(
      new THREE.CylinderGeometry(0.86, 0.86, 0.08, 18),
      mats.detectorWindow
    );
    sensor.rotation.z = Math.PI / 2;
    sensor.position.x = -1.96;
    sensor.castShadow = false;
    g.add(sensor);

    return g;
  });

  root.add(head);
  return root;
}

/**
 * Fiber-optic auxiliary hardware: Fiber Collimator, 2x2 Fiber Coupler, 3-Paddle FPC030, or VOA.
 */
function createFiberComponent3D(
  partNumber: string,
  kind: 'fiber-collimator' | 'fiber-coupler' | 'fiber-paddles' | 'voa',
  axisY: number
): THREE.Group {
  const root = new THREE.Group();
  root.name = `${kind}-${partNumber}`;

  if (kind === 'fiber-paddles') {
    const base = loadThorlabsModelOrFallback(partNumber, () => {
      const mats = getHardwareMaterials();
      const g = new THREE.Group();
      const rail = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.65, 2.2), mats.blackAnodized);
      rail.position.y = 0.325;
      rail.castShadow = true;
      rail.receiveShadow = true;
      g.add(rail);

      for (const px of [-2.0, 0, 2.0]) {
        const paddle = new THREE.Mesh(
          new THREE.TorusGeometry(1.45, 0.2, 10, 24),
          mats.blackAnodizedSatin
        );
        paddle.position.set(px, 2.25, 0);
        paddle.rotation.y = Math.PI * 0.18;
        paddle.castShadow = true;
        g.add(paddle);
      }
      return g;
    });
    root.add(base);
    return root;
  }

  const post = createPostAssembly(axisY - 0.85, {
    thumbscrewAngle: Math.PI * 0.3,
    holderHeight: 3.0,
    postRadius: 0.52,
  });
  root.add(post);

  const head = loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const g = new THREE.Group();
    g.position.y = axisY;

    if (kind === 'fiber-collimator') {
      const barrel = new THREE.Mesh(
        new THREE.CylinderGeometry(0.62, 0.62, 2.0, 20),
        mats.stainlessSteel
      );
      barrel.rotation.z = Math.PI / 2;
      barrel.castShadow = true;
      g.add(barrel);

      const collar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.95, 0.95, 0.72, 20),
        mats.blackAnodized
      );
      collar.rotation.z = Math.PI / 2;
      collar.castShadow = true;
      g.add(collar);
    } else if (kind === 'fiber-coupler') {
      const box = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.85, 1.35), mats.silverAnodized);
      box.castShadow = true;
      g.add(box);
      for (const [bx, bz] of [
        [-1.85, 0],
        [1.85, -0.32],
        [1.85, 0.32],
      ]) {
        const boot = new THREE.Mesh(
          new THREE.CylinderGeometry(0.16, 0.22, 0.45, 10),
          mats.fiberJacketYellow
        );
        boot.rotation.z = Math.PI / 2;
        boot.position.set(bx, 0, bz);
        boot.castShadow = false;
        g.add(boot);
      }
    } else {
      // VOA50-FC
      const block = new THREE.Mesh(new THREE.BoxGeometry(2.6, 1.35, 1.6), mats.blackAnodized);
      block.castShadow = true;
      g.add(block);
      const dial = new THREE.Mesh(
        new THREE.CylinderGeometry(0.45, 0.45, 0.85, 16),
        mats.knurledBrass
      );
      dial.position.y = 1.05;
      dial.castShadow = false;
      g.add(dial);
    }

    return g;
  });

  root.add(head);
  return root;
}

/**
 * Adds distinct MZI or Micro-Ring Resonator gold photonic traces on top of a standard waveguide chip.
 */
function createSpecialtyPicChip3D(
  partNumber: string,
  kind: 'mzi-chip' | 'mrr-chip',
  axisY: number
): THREE.Group {
  const root = new THREE.Group();
  root.name = `${kind}-${partNumber}`;

  const stage = createTranslationStageAndClamp();
  recenterAtOrigin(stage);
  root.add(stage);

  const mats = getHardwareMaterials();
  const chipLen = 3.6;
  const chipW = 2.4;

  const substrate = new THREE.Mesh(
    new THREE.BoxGeometry(chipLen, 0.28, chipW),
    mats.siliconSubstrate
  );
  substrate.position.y = axisY - 0.14;
  substrate.castShadow = true;
  substrate.receiveShadow = true;
  root.add(substrate);

  // Main bus waveguide
  const bus = new THREE.Mesh(new THREE.BoxGeometry(chipLen, 0.05, 0.14), mats.waveguideCore);
  bus.position.y = axisY;
  root.add(bus);

  if (kind === 'mzi-chip') {
    for (const zSign of [-1, 1]) {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.055, 0.12), mats.goldBondPad);
      arm.position.set(0, axisY + 0.02, zSign * 0.45);
      arm.castShadow = false;
      root.add(arm);
    }
  } else {
    // Micro-ring resonator torus beside the bus waveguide
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.48, 0.045, 10, 28),
      mats.goldBondPad
    );
    ring.rotation.x = Math.PI / 2;
    ring.position.set(0, axisY + 0.02, 0.58);
    ring.castShadow = false;
    root.add(ring);
  }

  const cladding = new THREE.Mesh(new THREE.BoxGeometry(chipLen, 0.17, chipW), mats.sio2Cladding);
  cladding.position.y = axisY + 0.085;
  cladding.castShadow = false;
  cladding.renderOrder = 2;
  root.add(cladding);

  return root;
}

/**
 * Factory dispatching ANY of the 82 Thorlabs catalog parts to its museum-grade 3D assembly
 * centered at local origin (0, 0, 0), ready to be placed & rotated by `circuitBenchBuilder`.
 */
export function createCatalogPart3D(
  compiledNode: CompiledCircuitNode,
  opticalAxisY = OPTICAL_AXIS_Y
): BuiltPart3D {
  const { item } = compiledNode;
  const kind = item.procedural3D;

  switch (kind) {
    case 'laser': {
      const rig = createLaserSourceRig();
      recenterAtOrigin(rig.group);
      let lastPower = -1;
      let lastWave = -1;
      return {
        group: rig.group,
        update: (params) => {
          if (
            Math.abs(params.laserPowerMw - lastPower) > 0.01 ||
            Math.abs(params.wavelengthNm - lastWave) > 0.01
          ) {
            lastPower = params.laserPowerMw;
            lastWave = params.wavelengthNm;
            rig.updateDisplay(params.laserPowerMw, params.wavelengthNm);
          }
        },
        dispose: rig.dispose,
      };
    }

    case 'lens':
      return { group: recenterAtOrigin(createCollimatorLens()) };

    case 'polarizer': {
      const rig = createPolarizerRig();
      recenterAtOrigin(rig.group);
      let lastAngle = Number.NaN;
      return {
        group: rig.group,
        update: (params) => {
          if (params.polarizerAngleDeg !== lastAngle) {
            lastAngle = params.polarizerAngleDeg;
            rig.setAngleDeg(params.polarizerAngleDeg);
            return true;
          }
          return false;
        },
      };
    }

    case 'fiberport':
      return { group: recenterAtOrigin(createFiberPort('input')) };

    case 'fiber-clamp':
      return { group: recenterAtOrigin(createFiberClamp('input')) };

    case 'opa-chip': {
      const group = new THREE.Group();
      group.name = `opa-chip-node-${item.partNumber}`;
      const stage = recenterAtOrigin(createTranslationStageAndClamp());
      const chipRig = createChipRig();
      recenterAtOrigin(chipRig.group);
      group.add(stage);
      group.add(chipRig.group);

      return {
        group,
        update: (params, telemetry, dt) => {
          const opaParams =
            params.outputMode === 'opa' ? params : { ...params, outputMode: 'opa' as const };
          return chipRig.update(opaParams, telemetry, dt);
        },
        dispose: () => chipRig.dispose?.(),
      };
    }

    case 'wg-chip': {
      const group = new THREE.Group();
      group.name = `wg-chip-node-${item.partNumber}`;
      const stage = recenterAtOrigin(createTranslationStageAndClamp());
      const chipRig = createChipRig();
      recenterAtOrigin(chipRig.group);
      group.add(stage);
      group.add(chipRig.group);

      return {
        group,
        update: (params, telemetry) => {
          const pdParams =
            params.outputMode === 'photodetector'
              ? params
              : { ...params, outputMode: 'photodetector' as const };
          chipRig.update(pdParams, telemetry);
        },
      };
    }

    case 'mzi-chip':
    case 'mrr-chip':
      return { group: createSpecialtyPicChip3D(item.partNumber, kind, opticalAxisY) };

    case 'power-meter': {
      const rig = createTabletopPhotodetectorRig();
      recenterAtOrigin(rig.group);
      let traceElapsed = 0;
      const nodeReceivedMw = compiledNode.receivedPowerMw;
      return {
        group: rig.group,
        update: (params, telemetry, dt) => {
          const effectiveTelemetry =
            nodeReceivedMw !== undefined
              ? {
                  ...telemetry,
                  detectedPowerMw: nodeReceivedMw * telemetry.polarizerTransmission,
                  detectedPowerDbm:
                    10 * Math.log10(Math.max(1e-5, nodeReceivedMw * telemetry.polarizerTransmission)),
                }
              : telemetry;
          rig.updateDisplay(params, effectiveTelemetry);
          traceElapsed += dt;
          if (traceElapsed >= 0.1) {
            traceElapsed = 0;
            rig.pushTraceSample(effectiveTelemetry.detectedPowerDbm);
          }
        },
        dispose: rig.dispose,
      };
    }

    case 'screen': {
      const rig = createOpaFarFieldScreenRig();
      recenterAtOrigin(rig.group);
      return {
        group: rig.group,
        update: (params, telemetry, dt) => {
          return rig.update(params, telemetry, dt);
        },
        dispose: rig.dispose,
      };
    }

    case 'mirror':
      return { group: createKinematicMirror3D(item.partNumber, opticalAxisY) };

    case 'beamsplitter':
      return { group: createBeamsplitter3D(item.partNumber, opticalAxisY) };

    case 'waveplate':
    case 'isolator':
    case 'filter':
    case 'iris':
      return { group: createInlineOptic3D(item.partNumber, kind, opticalAxisY) };

    case 'hene':
      return { group: createHeNeLaser3D(item.partNumber, opticalAxisY) };

    case 'led':
      return { group: createLedSource3D(item.partNumber, opticalAxisY) };

    case 'detector-head':
      return { group: createDetectorHead3D(item.partNumber, opticalAxisY) };

    case 'camera':
      return { group: createCamera3D(item.partNumber, opticalAxisY) };

    case 'fiber-collimator':
    case 'fiber-coupler':
    case 'fiber-paddles':
    case 'voa':
      return { group: createFiberComponent3D(item.partNumber, kind, opticalAxisY) };

    case 'stage':
      return { group: recenterAtOrigin(createTranslationStageAndClamp()) };

    case 'post-mount':
      return {
        group: createPostAssembly(opticalAxisY - 1.5, {
          thumbscrewAngle: Math.PI * 0.28,
          holderHeight: 3.0,
        }),
      };

    case 'breadboard':
    default:
      return { group: createMountingBase(item.partNumber) };
  }
}
