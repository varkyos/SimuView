import * as THREE from 'three';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';
import { LIGHT_SEGMENTS, OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';
import { createPostAssembly } from './mounting';

export interface LaserRig {
  group: THREE.Group;
  updateDisplay: (powerMw: number, wavelengthNm: number) => void;
  dispose: () => void;
}

export interface PolarizerRig {
  group: THREE.Group;
  setAngleDeg: (angleDeg: number) => void;
}

export interface TabletopDetectorRig {
  group: THREE.Group;
  updateDisplay: (params: OpticalParams, telemetry: OpticalTelemetry) => void;
  pushTraceSample: (detectedPowerDbm: number) => void;
  dispose: () => void;
}

function wavelengthToHex(wavelengthNm: number): string {
  const t = THREE.MathUtils.clamp((wavelengthNm - 1520) / 60, 0, 1);
  if (t < 0.5) {
    return t < 0.25 ? '#c084fc' : '#f472b6';
  }
  return t < 0.75 ? '#ff4f8b' : '#fb7185';
}

function createDynamicCanvasDisplay(width: number, height: number) {
  const canvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
  if (canvas) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas ? canvas.getContext('2d') : null;
  const texture = canvas ? new THREE.CanvasTexture(canvas) : null;
  if (texture) {
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
  }
  const material = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: texture ?? undefined,
    emissive: 0xffffff,
    emissiveMap: texture ?? undefined,
    emissiveIntensity: 0.85,
    roughness: 0.14,
    metalness: 0.08,
  });
  return { canvas, ctx, texture, material };
}

/**
 * 1. 1550 nm Benchtop Laser Source (Thorlabs S1FC1550 CAD-replica).
 * Features authentic sloped silver-gray aluminum top/sides, matte-black front panel,
 * signature Thorlabs blue horizontal accent stripe, silver keyswitch, tactile buttons,
 * and live dynamic OLED display.
 */
export function createLaserSourceRig(): LaserRig {
  const root = new THREE.Group();
  root.name = 'laser-source-assembly';
  root.position.set(POSITIONS.laser, 0, 0);

  const display = createDynamicCanvasDisplay(256, 128);

  const drawDisplay = (powerMw: number, wavelengthNm: number) => {
    const { ctx, texture } = display;
    if (!ctx || !texture) return;

    ctx.fillStyle = '#070b12';
    ctx.fillRect(0, 0, 256, 128);

    ctx.strokeStyle = '#1e2c42';
    ctx.lineWidth = 4;
    ctx.strokeRect(4, 4, 248, 120);

    ctx.fillStyle = '#122036';
    ctx.fillRect(8, 8, 240, 26);

    ctx.fillStyle = '#7db3ff';
    ctx.font = 'bold 13px monospace';
    ctx.fillText('S1FC1550  BENCHTOP LASER', 14, 25);

    ctx.fillStyle = wavelengthToHex(wavelengthNm);
    ctx.font = 'bold 34px monospace';
    ctx.fillText(`${wavelengthNm.toFixed(1)} nm`, 16, 75);

    ctx.fillStyle = '#5eead4';
    ctx.font = 'bold 15px monospace';
    ctx.fillText(`CW ${powerMw.toFixed(1)} mW`, 16, 108);

    ctx.fillStyle = '#22c55e';
    ctx.font = 'bold 14px monospace';
    ctx.fillText('LASER ON', 164, 108);

    texture.needsUpdate = true;
  };

  drawDisplay(10.0, 1550.0);

  const chassis = loadThorlabsModelOrFallback('S1FC1550', () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = 'S1FC1550-chassis';

    // 4 rubber feet sitting at y = 0
    const footGeo = new THREE.CylinderGeometry(0.32, 0.36, 0.35, 12);
    const footPositions: [number, number][] = [
      [-2.1, -2.5],
      [1.3, -2.5],
      [-2.1, 2.5],
      [1.3, 2.5],
    ];
    for (const [fx, fz] of footPositions) {
      const foot = new THREE.Mesh(footGeo, mats.blackAnodizedDark);
      foot.position.set(fx, 0.175, fz);
      foot.castShadow = false;
      group.add(foot);
    }

    const bodyWidth = 5.0;
    const bodyHeight = 8.4;
    const bodyDepth = 6.4;
    const bodyCenterX = -0.4;
    const bodyBottomY = 0.35;

    // Authentic Thorlabs brushed silver-gray aluminum outer enclosure shell
    const mainBox = new THREE.Mesh(
      new THREE.BoxGeometry(bodyWidth, bodyHeight, bodyDepth),
      mats.silverAnodized
    );
    mainBox.position.set(bodyCenterX, bodyBottomY + bodyHeight / 2, 0);
    mainBox.castShadow = true;
    mainBox.receiveShadow = true;
    group.add(mainBox);

    // Top dark anodized ventilation shroud & angled front top lip
    const topCover = new THREE.Mesh(
      new THREE.BoxGeometry(bodyWidth - 0.36, 0.24, bodyDepth - 0.36),
      mats.blackAnodized
    );
    topCover.position.set(bodyCenterX, bodyBottomY + bodyHeight + 0.12, 0);
    topCover.castShadow = true;
    group.add(topCover);

    // Matte-black recessed front control panel facing +Z
    const frontBezel = new THREE.Mesh(
      new THREE.BoxGeometry(bodyWidth - 0.34, bodyHeight - 0.56, 0.22),
      mats.laserBezel
    );
    frontBezel.position.set(bodyCenterX, bodyBottomY + bodyHeight / 2, bodyDepth / 2 + 0.05);
    frontBezel.castShadow = false;
    group.add(frontBezel);

    // Signature Thorlabs blue horizontal accent stripe across the front bezel
    const blueStripe = new THREE.Mesh(
      new THREE.BoxGeometry(bodyWidth - 0.38, 0.22, 0.08),
      mats.thorlabsBlue
    );
    blueStripe.position.set(bodyCenterX, bodyBottomY + bodyHeight - 0.72, bodyDepth / 2 + 0.16);
    blueStripe.castShadow = false;
    group.add(blueStripe);

    // Live OLED display panel on front face (tagged dynamic so staticBatcher leaves it untouched)
    const displayMesh = new THREE.Mesh(new THREE.PlaneGeometry(3.8, 1.9), display.material);
    displayMesh.position.set(bodyCenterX, bodyBottomY + bodyHeight - 2.25, bodyDepth / 2 + 0.17);
    displayMesh.castShadow = false;
    displayMesh.userData.dynamic = true;
    group.add(displayMesh);

    // Row of 3 tactile control buttons below OLED
    const tactileGeo = new THREE.BoxGeometry(0.9, 0.34, 0.12);
    for (let i = 0; i < 3; i++) {
      const btn = new THREE.Mesh(tactileGeo, mats.consoleButton);
      btn.position.set(bodyCenterX - 1.2 + i * 1.2, bodyBottomY + 4.05, bodyDepth / 2 + 0.18);
      btn.castShadow = false;
      group.add(btn);
    }

    // Silver keyswitch on front lower-left
    const keyCollar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.42, 0.46, 0.24, 16),
      mats.stainlessSteel
    );
    keyCollar.rotation.x = Math.PI / 2;
    keyCollar.position.set(bodyCenterX - 1.3, bodyBottomY + 2.0, bodyDepth / 2 + 0.18);
    keyCollar.castShadow = false;
    group.add(keyCollar);

    const keySlot = new THREE.Mesh(
      new THREE.BoxGeometry(0.08, 0.45, 0.08),
      mats.blackAnodizedDark
    );
    keySlot.position.set(bodyCenterX - 1.3, bodyBottomY + 2.0, bodyDepth / 2 + 0.31);
    keySlot.castShadow = false;
    group.add(keySlot);

    // Knurled stainless power dial on front lower-right
    const powerKnob = new THREE.Mesh(
      new THREE.CylinderGeometry(0.45, 0.45, 0.36, 16),
      mats.knurledSteel
    );
    powerKnob.rotation.x = Math.PI / 2;
    powerKnob.position.set(bodyCenterX + 1.25, bodyBottomY + 2.0, bodyDepth / 2 + 0.24);
    powerKnob.castShadow = false;
    group.add(powerKnob);

    // Emission indicator LED (anodized red bezel + bright green ready LED)
    const ledRing = new THREE.Mesh(
      new THREE.CylinderGeometry(0.2, 0.2, 0.12, 12),
      mats.anodizedRed
    );
    ledRing.rotation.x = Math.PI / 2;
    ledRing.position.set(bodyCenterX, bodyBottomY + 2.0, bodyDepth / 2 + 0.16);
    ledRing.castShadow = false;
    group.add(ledRing);

    const readyLed = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.11, 0.08, 10),
      mats.ledGreen
    );
    readyLed.rotation.x = Math.PI / 2;
    readyLed.position.set(bodyCenterX, bodyBottomY + 2.65, bodyDepth / 2 + 0.16);
    readyLed.castShadow = false;
    group.add(readyLed);

    // Output collimator barrel on +X face aligned to OPTICAL_AXIS_Y (7.5), z = 0
    const barrelStartX = bodyCenterX + bodyWidth / 2;
    const apertureLocalX = POSITIONS.laserAperture - POSITIONS.laser;
    const barrelLen = apertureLocalX - barrelStartX;

    const flange = new THREE.Mesh(
      new THREE.CylinderGeometry(0.95, 1.0, 0.22, 20),
      mats.blackAnodizedSatin
    );
    flange.rotation.z = Math.PI / 2;
    flange.position.set(barrelStartX + 0.11, OPTICAL_AXIS_Y, 0);
    group.add(flange);

    const snout = new THREE.Mesh(
      new THREE.CylinderGeometry(0.58, 0.65, barrelLen, 20),
      mats.blackAnodized
    );
    snout.rotation.z = Math.PI / 2;
    snout.position.set(barrelStartX + barrelLen / 2, OPTICAL_AXIS_Y, 0);
    snout.castShadow = true;
    group.add(snout);

    const safetyRing = new THREE.Mesh(
      new THREE.CylinderGeometry(0.61, 0.61, 0.14, 20),
      mats.anodizedRed
    );
    safetyRing.rotation.z = Math.PI / 2;
    safetyRing.position.set(apertureLocalX - 0.14, OPTICAL_AXIS_Y, 0);
    safetyRing.castShadow = false;
    group.add(safetyRing);

    const apertureRecess = new THREE.Mesh(
      new THREE.CylinderGeometry(0.32, 0.32, 0.06, 16),
      mats.arOpticalGlass
    );
    apertureRecess.rotation.z = Math.PI / 2;
    apertureRecess.position.set(apertureLocalX - 0.02, OPTICAL_AXIS_Y, 0);
    apertureRecess.castShadow = false;
    group.add(apertureRecess);

    return group;
  });

  root.add(chassis);

  return {
    group: root,
    updateDisplay: drawDisplay,
    dispose: () => {
      display.texture?.dispose();
      display.material.dispose();
    },
  };
}

export function createLaserSource(): THREE.Group {
  return createLaserSourceRig().group;
}

/**
 * 2. Post-mounted Collimator Lens (Thorlabs LMR1 CAD-replica + LA1131-C convex AR-coated lens).
 * Features authentic SM1 dual external threading rings & slotted retaining ring with spanner notches.
 */
export function createCollimatorLens(): THREE.Group {
  const root = new THREE.Group();
  root.name = 'collimator-lens-assembly';
  root.position.set(POSITIONS.collimator, 0, 0);

  const outerRadius = 1.68;
  const innerRadius = 1.27;

  const postAssembly = createPostAssembly(OPTICAL_AXIS_Y - outerRadius + 0.12, {
    thumbscrewAngle: Math.PI * 0.32,
    holderHeight: 3.1,
  });
  root.add(postAssembly);

  const lensMount = loadThorlabsModelOrFallback('LMR1', () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = 'LMR1-collimator-mount';
    group.position.y = OPTICAL_AXIS_Y;

    const ringShape = new THREE.Shape();
    ringShape.absarc(0, 0, outerRadius, 0, Math.PI * 2, false);
    const holePath = new THREE.Path();
    holePath.absarc(0, 0, innerRadius, 0, Math.PI * 2, true);
    ringShape.holes.push(holePath);

    const ringDepth = 0.72;
    const ringGeo = new THREE.ExtrudeGeometry(ringShape, {
      depth: ringDepth,
      bevelEnabled: true,
      bevelThickness: 0.06,
      bevelSize: 0.05,
      bevelSegments: 2,
      curveSegments: 28,
    });
    ringGeo.rotateY(Math.PI / 2);
    ringGeo.translate(-ringDepth / 2, 0, 0);

    const ringMesh = new THREE.Mesh(ringGeo, mats.blackAnodized);
    ringMesh.castShadow = true;
    ringMesh.receiveShadow = true;
    group.add(ringMesh);

    // Authentic SM1 dual external threading rings on -X and +X faces
    const threadRingGeo = new THREE.TorusGeometry(innerRadius + 0.14, 0.045, 8, 28);
    for (const xSign of [-1, 1]) {
      const tRing = new THREE.Mesh(threadRingGeo, mats.blackAnodizedSatin);
      tRing.rotation.y = Math.PI / 2;
      tRing.position.x = xSign * 0.38;
      tRing.castShadow = false;
      group.add(tRing);
    }

    // Slotted SM1 retaining ring with 2 spanner wrench notches
    const retainingRing = new THREE.Mesh(
      new THREE.TorusGeometry(innerRadius - 0.04, 0.055, 10, 28),
      mats.knurledBrass
    );
    retainingRing.rotation.y = Math.PI / 2;
    retainingRing.position.x = 0.24;
    retainingRing.castShadow = false;
    group.add(retainingRing);

    const notchGeo = new THREE.BoxGeometry(0.08, 0.18, 0.1);
    for (const ySign of [-1, 1]) {
      const notch = new THREE.Mesh(notchGeo, mats.blackAnodizedDark);
      notch.position.set(0.28, ySign * (innerRadius - 0.04), 0);
      notch.castShadow = false;
      group.add(notch);
    }

    const bottomBoss = new THREE.Mesh(
      new THREE.BoxGeometry(0.95, 0.45, 1.1),
      mats.blackAnodizedSatin
    );
    bottomBoss.position.set(0, -outerRadius + 0.05, 0);
    group.add(bottomBoss);

    // Biconvex AR-coated optical glass lens (LA1131-C, single-pass transparent)
    const lensGeo = new THREE.SphereGeometry(1.26, 24, 16);
    lensGeo.scale(0.22, 1.0, 1.0);
    const lensMesh = new THREE.Mesh(lensGeo, mats.arOpticalGlass);
    lensMesh.castShadow = false;
    group.add(lensMesh);

    return group;
  });

  root.add(lensMount);
  return root;
}

/**
 * 3. Post-mounted Polarizer in Rotation Mount (Thorlabs LCRM1 / LPNIR050 CAD-replica).
 * Authentic 360° degree scale (0°, 90°, 180°, 270°), vernier knob, and knurled thumb lock.
 */
export function createPolarizerRig(): PolarizerRig {
  const root = new THREE.Group();
  root.name = 'polarizer-assembly';
  root.position.set(POSITIONS.polarizer, 0, 0);

  const housingRadius = 1.82;
  const innerRadius = 1.12;

  const postAssembly = createPostAssembly(OPTICAL_AXIS_Y - housingRadius + 0.15, {
    thumbscrewAngle: -Math.PI * 0.25,
    holderHeight: 3.0,
  });
  root.add(postAssembly);

  const rotatingRingGroup = new THREE.Group();
  rotatingRingGroup.name = 'LCRM1-rotating-ring';
  rotatingRingGroup.userData.dynamic = true;

  const mount = loadThorlabsModelOrFallback('LCRM1', () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = 'LCRM1-polarizer-rotation-mount';
    group.position.y = OPTICAL_AXIS_Y;

    const outerShape = new THREE.Shape();
    outerShape.absarc(0, 0, housingRadius, 0, Math.PI * 2, false);
    const outerHole = new THREE.Path();
    outerHole.absarc(0, 0, innerRadius + 0.36, 0, Math.PI * 2, true);
    outerShape.holes.push(outerHole);

    const bodyGeo = new THREE.ExtrudeGeometry(outerShape, {
      depth: 0.78,
      bevelEnabled: true,
      bevelThickness: 0.05,
      bevelSize: 0.05,
      bevelSegments: 2,
      curveSegments: 28,
    });
    bodyGeo.rotateY(Math.PI / 2);
    bodyGeo.translate(-0.39, 0, 0);

    const bodyMesh = new THREE.Mesh(bodyGeo, mats.blackAnodized);
    bodyMesh.castShadow = true;
    bodyMesh.receiveShadow = true;
    group.add(bodyMesh);

    // 360° graduated rotating barrel with readable 0°/90°/180°/270° markings
    const gradBarrel = new THREE.Mesh(
      new THREE.CylinderGeometry(innerRadius + 0.35, innerRadius + 0.35, 0.94, 32, 1, true),
      mats.graduatedRing
    );
    gradBarrel.rotation.z = Math.PI / 2;
    gradBarrel.castShadow = false;
    rotatingRingGroup.add(gradBarrel);

    const knurlRing = new THREE.Mesh(
      new THREE.TorusGeometry(innerRadius + 0.18, 0.14, 10, 28),
      mats.knurledSteel
    );
    knurlRing.rotation.y = Math.PI / 2;
    knurlRing.position.x = 0.42;
    knurlRing.castShadow = false;
    rotatingRingGroup.add(knurlRing);

    // Red polarization axis alignment indicator pin
    const axisTick = new THREE.Mesh(
      new THREE.BoxGeometry(0.14, 0.34, 0.1),
      mats.anodizedRed
    );
    axisTick.position.set(0.46, innerRadius + 0.22, 0);
    axisTick.castShadow = false;
    rotatingRingGroup.add(axisTick);

    // Vernier rotation knob attached to the rotating collar
    const vernierGroup = new THREE.Group();
    vernierGroup.rotation.x = -Math.PI * 0.24;
    const vernierStem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.14, 0.14, 0.55, 12),
      mats.stainlessSteel
    );
    vernierStem.position.y = housingRadius + 0.22;
    vernierStem.castShadow = false;
    vernierGroup.add(vernierStem);

    const vernierKnob = new THREE.Mesh(
      new THREE.CylinderGeometry(0.3, 0.3, 0.48, 16),
      mats.knurledBrass
    );
    vernierKnob.position.y = housingRadius + 0.62;
    vernierKnob.castShadow = false;
    vernierGroup.add(vernierKnob);
    rotatingRingGroup.add(vernierGroup);

    const optic = new THREE.Mesh(
      new THREE.CylinderGeometry(innerRadius, innerRadius, 0.18, 28),
      mats.polarizerGlass
    );
    optic.rotation.z = Math.PI / 2;
    optic.castShadow = false;
    rotatingRingGroup.add(optic);

    group.add(rotatingRingGroup);

    // Fixed knurled thumb lock on top-back of outer housing
    const lockScrew = new THREE.Mesh(
      new THREE.CylinderGeometry(0.22, 0.22, 0.44, 14),
      mats.knurledSteel
    );
    lockScrew.position.set(0, housingRadius + 0.15, -0.52);
    lockScrew.rotation.x = -0.32;
    lockScrew.castShadow = false;
    group.add(lockScrew);

    const lockCap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.15, 0.15, 0.08, 12),
      mats.anodizedRed
    );
    lockCap.position.set(0, housingRadius + 0.37, -0.59);
    lockCap.rotation.x = -0.32;
    lockCap.castShadow = false;
    group.add(lockCap);

    const bottomBoss = new THREE.Mesh(
      new THREE.BoxGeometry(1.0, 0.48, 1.2),
      mats.blackAnodizedSatin
    );
    bottomBoss.position.set(0, -housingRadius + 0.02, 0);
    group.add(bottomBoss);

    return group;
  });

  root.add(mount);

  return {
    group: root,
    setAngleDeg: (angleDeg: number) => {
      rotatingRingGroup.rotation.x = THREE.MathUtils.degToRad(angleDeg);
    },
  };
}

export function createPolarizer(): THREE.Group {
  return createPolarizerRig().group;
}

/**
 * 4. Post-mounted Input & Output Thorlabs FiberPorts (PAF2-7C CAD-replica).
 * Authentic chamfered square FiberPort body, gold alignment collar, 3 front hex-socket
 * Z/tip/tilt adjusters, 2 side X/Y hex adjusters, and stainless FC/PC bulkhead.
 */
export function createFiberPort(side: 'input' | 'output'): THREE.Group {
  const isInput = side === 'input';
  const posX = isInput ? POSITIONS.inputFiberPort : POSITIONS.outputFiberPort;
  const fiberDir = isInput ? 1 : -1;

  const root = new THREE.Group();
  root.name = `${side}-fiberport-assembly`;
  root.position.set(posX, 0, 0);

  const postAssembly = createPostAssembly(OPTICAL_AXIS_Y - 1.48, {
    thumbscrewAngle: isInput ? Math.PI * 0.35 : Math.PI * 0.65,
    holderHeight: 3.1,
  });
  root.add(postAssembly);

  const fiberPort = loadThorlabsModelOrFallback('PAF2-7C', () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = `PAF2-7C-${side}`;
    group.position.y = OPTICAL_AXIS_Y;

    // Authentic chamfered square PAF2-7C aluminum housing
    const squareBody = new THREE.Mesh(
      new THREE.BoxGeometry(1.32, 2.55, 2.55),
      mats.blackAnodizedSatin
    );
    squareBody.castShadow = true;
    squareBody.receiveShadow = true;
    group.add(squareBody);

    // Gold precision lens alignment collar ring
    const goldCollar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.92, 0.92, 1.38, 22),
      mats.anodizedGold
    );
    goldCollar.rotation.z = Math.PI / 2;
    goldCollar.castShadow = false;
    group.add(goldCollar);

    // Lower post-adapter bracket block
    const mountBracket = new THREE.Mesh(
      new THREE.BoxGeometry(1.2, 0.52, 1.5),
      mats.blackAnodized
    );
    mountBracket.position.set(0, -1.42, 0);
    mountBracket.castShadow = true;
    group.add(mountBracket);

    if (isInput) {
      const apertureSnout = new THREE.Mesh(
        new THREE.CylinderGeometry(0.76, 0.86, 0.32, 20),
        mats.blackAnodized
      );
      apertureSnout.rotation.z = Math.PI / 2;
      apertureSnout.position.x = -0.78;
      group.add(apertureSnout);

      const couplingLens = new THREE.Mesh(
        new THREE.CylinderGeometry(0.45, 0.45, 0.08, 16),
        mats.arOpticalGlass
      );
      couplingLens.rotation.z = Math.PI / 2;
      couplingLens.position.x = -0.9;
      couplingLens.castShadow = false;
      group.add(couplingLens);
    } else {
      const outFlange = new THREE.Mesh(
        new THREE.CylinderGeometry(0.54, 0.62, 0.18, 18),
        mats.stainlessSteel
      );
      outFlange.rotation.z = Math.PI / 2;
      outFlange.position.x = 0.72;
      group.add(outFlange);

      const outBarrel = new THREE.Mesh(
        new THREE.CylinderGeometry(0.32, 0.32, 0.34, 16),
        mats.knurledSteel
      );
      outBarrel.rotation.z = Math.PI / 2;
      outBarrel.position.x = 0.88;
      outBarrel.castShadow = false;
      group.add(outBarrel);

      const outBoot = new THREE.Mesh(
        new THREE.CylinderGeometry(0.18, 0.25, 0.36, 14),
        mats.fiberJacketBlue
      );
      outBoot.rotation.z = Math.PI / 2;
      outBoot.position.x = 1.12;
      outBoot.castShadow = false;
      group.add(outBoot);
    }

    // 3 front hex-socket Z/tip/tilt fine adjusters around the corners
    const frontCorners: [number, number][] = [
      [0.92, 0.92],
      [0.92, -0.92],
      [-0.92, 0.92],
    ];
    for (const [cy, cz] of frontCorners) {
      const screw = new THREE.Mesh(
        new THREE.CylinderGeometry(0.18, 0.18, 0.36, 12),
        mats.knurledBrass
      );
      screw.rotation.z = Math.PI / 2;
      screw.position.set(-fiberDir * 0.72, cy, cz);
      screw.castShadow = false;
      group.add(screw);

      const hexSocket = new THREE.Mesh(
        new THREE.CylinderGeometry(0.1, 0.1, 0.04, 6),
        mats.blackAnodizedDark
      );
      hexSocket.rotation.z = Math.PI / 2;
      hexSocket.position.set(-fiberDir * 0.91, cy, cz);
      hexSocket.castShadow = false;
      group.add(hexSocket);
    }

    // 2 side X/Y precision hex adjusters (top + front face)
    const topAdj = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.16, 0.34, 12),
      mats.stainlessSteel
    );
    topAdj.position.set(0, 1.42, 0);
    topAdj.castShadow = false;
    group.add(topAdj);

    const sideAdj = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.16, 0.34, 12),
      mats.stainlessSteel
    );
    sideAdj.rotation.x = Math.PI / 2;
    sideAdj.position.set(0, 0, 1.42);
    sideAdj.castShadow = false;
    group.add(sideAdj);

    // FC/PC stainless bulkhead on the UHNA3 fiber side (x = +/-9.6)
    const bulkheadFlange = new THREE.Mesh(
      new THREE.CylinderGeometry(0.54, 0.62, 0.18, 18),
      mats.stainlessSteel
    );
    bulkheadFlange.rotation.z = Math.PI / 2;
    bulkheadFlange.position.x = fiberDir * 0.72;
    group.add(bulkheadFlange);

    const threadedBarrel = new THREE.Mesh(
      new THREE.CylinderGeometry(0.32, 0.32, 0.34, 16),
      mats.knurledSteel
    );
    threadedBarrel.rotation.z = Math.PI / 2;
    threadedBarrel.position.x = fiberDir * 0.88;
    threadedBarrel.castShadow = false;
    group.add(threadedBarrel);

    const boot = new THREE.Mesh(
      new THREE.CylinderGeometry(0.17, 0.26, 0.32, 14),
      mats.fiberJacketYellow
    );
    boot.rotation.z = Math.PI / 2;
    boot.position.x = fiberDir * 1.12;
    boot.castShadow = false;
    group.add(boot);

    return group;
  });

  root.add(fiberPort);
  return root;
}

/**
 * Translucent yellow/amber Detector Patch Fiber (SMF-28 / FC) connecting the
 * Output FiberPort at [11.4, 7.5, 0] directly into the Tabletop Photodetector
 * FC/APC Optical Input Bulkhead at [15.8, 3.1, 1.4].
 */
export function createDetectorPatchFiber(): THREE.Group {
  return loadThorlabsModelOrFallback('P1-SMF28E-FC-1', () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = 'detector-patch-fiber';

    const seg = LIGHT_SEGMENTS.find((s) => s.id === 'portToDetector');
    const points =
      seg && seg.points.length >= 2
        ? seg.points.map(([x, y, z]) => new THREE.Vector3(x, y, z))
        : [
            new THREE.Vector3(POSITIONS.outputPortBeamExit, OPTICAL_AXIS_Y, 0),
            new THREE.Vector3(12.7, 7.2, 0.25),
            new THREE.Vector3(13.8, 5.4, 0.85),
            new THREE.Vector3(14.8, 3.4, 1.35),
            new THREE.Vector3(15.8, 3.1, 1.4),
          ];

    const curve = new THREE.CatmullRomCurve3(points, false, 'catmullrom', 0.5);

    const jacketGeo = new THREE.TubeGeometry(curve, 48, 0.165, 12, false);
    const jacketMesh = new THREE.Mesh(jacketGeo, mats.detectorPatchJacket);
    jacketMesh.castShadow = false;
    jacketMesh.renderOrder = 2;
    group.add(jacketMesh);

    const endPoint = points[points.length - 1];
    const detectorBoot = new THREE.Mesh(
      new THREE.CylinderGeometry(0.18, 0.26, 0.42, 14),
      mats.fiberJacketBlue
    );
    detectorBoot.rotation.z = Math.PI / 2;
    detectorBoot.position.set(endPoint.x - 0.22, endPoint.y, endPoint.z);
    detectorBoot.castShadow = false;
    group.add(detectorBoot);

    return group;
  });
}

/**
 * 5. Thorlabs PM400 Tabletop Optical Power Meter & Photodetector Console (CAD-replica)
 * sitting directly on the breadboard (y = 0) at POSITIONS.tabletopDetector (x = 20.5, z = 1.4),
 * with sloped silver-aluminum & dark-bezel housing, bottom tilt bail, recessed FC/APC bulkhead,
 * and a zero-idle-upload hybrid GPU OLED screen.
 */
export function createTabletopPhotodetectorRig(): TabletopDetectorRig {
  const root = new THREE.Group();
  root.name = 'tabletop-photodetector-assembly';

  const detectorPos = POSITIONS.tabletopDetector;
  const opticalInputWorld = POSITIONS.detectorOpticalInput;

  root.position.set(detectorPos.x, 0, detectorPos.z);

  // Lean 384x240 CanvasTexture for dirty-only OLED rendering (zero idle texImage2D, 100% WebGPU + WebGL2!)
  const oledCanvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
  if (oledCanvas) {
    oledCanvas.width = 384;
    oledCanvas.height = 240;
  }
  const oledCtx = oledCanvas ? oledCanvas.getContext('2d') : null;
  const oledTexture = oledCanvas ? new THREE.CanvasTexture(oledCanvas) : null;
  if (oledTexture) {
    oledTexture.colorSpace = THREE.SRGBColorSpace;
    oledTexture.minFilter = THREE.LinearFilter;
    oledTexture.magFilter = THREE.LinearFilter;
  }

  const oledMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: oledTexture ?? undefined,
    emissive: 0xffffff,
    emissiveMap: oledTexture ?? undefined,
    emissiveIntensity: 0.9,
    roughness: 0.14,
    metalness: 0.08,
  });

  const TRACE_LEN = 64;
  const traceBuffer = new Float32Array(TRACE_LEN);
  traceBuffer.fill(0.84);

  let lastDirtyKey = '';
  let lastTraceDbm = Number.NaN;
  let cachedParams: OpticalParams | null = null;
  let cachedTelemetry: OpticalTelemetry | null = null;

  const redrawOledCanvas = (params: OpticalParams, telemetry: OpticalTelemetry) => {
    if (!oledCtx || !oledTexture) return;

    const polPct = (telemetry.polarizerTransmission * 100).toFixed(1);

    // Background
    oledCtx.fillStyle = '#060a11';
    oledCtx.fillRect(0, 0, 384, 240);

    oledCtx.strokeStyle = '#1f2e45';
    oledCtx.lineWidth = 3;
    oledCtx.strokeRect(3, 3, 378, 234);

    // Top header bar
    oledCtx.fillStyle = '#101d32';
    oledCtx.fillRect(6, 6, 372, 28);

    oledCtx.fillStyle = '#93c5fd';
    oledCtx.font = 'bold 12px monospace';
    oledCtx.fillText(
      `THORLABS PM400 · InGaAs · ${params.wavelengthNm.toFixed(1)} nm`,
      12,
      24
    );

    oledCtx.fillStyle = '#134e4a';
    oledCtx.fillRect(306, 10, 68, 20);
    oledCtx.fillStyle = '#5eead4';
    oledCtx.font = 'bold 10px monospace';
    oledCtx.fillText('IDEAL', 322, 24);

    // Main live power readout (dBm + mW/uW)
    const signalGood = telemetry.detectedPowerDbm > -12;
    const signalMid = telemetry.detectedPowerDbm > -25;
    oledCtx.fillStyle = signalGood ? '#34d399' : signalMid ? '#38bdf8' : '#fb7185';
    oledCtx.font = 'bold 40px monospace';
    oledCtx.fillText(`${telemetry.detectedPowerDbm.toFixed(2)} dBm`, 14, 78);

    const powerText =
      telemetry.detectedPowerMw >= 1
        ? `${telemetry.detectedPowerMw.toFixed(2)} mW`
        : `${(telemetry.detectedPowerMw * 1000).toFixed(1)} µW`;
    oledCtx.fillStyle = '#e2e8f0';
    oledCtx.font = 'bold 18px monospace';
    oledCtx.fillText(powerText, 266, 76);

    // Metrics strip
    oledCtx.fillStyle = '#0c1422';
    oledCtx.fillRect(11, 90, 362, 32);
    oledCtx.strokeStyle = '#1c2a40';
    oledCtx.lineWidth = 1.5;
    oledCtx.strokeRect(11, 90, 362, 32);

    oledCtx.font = 'bold 12px monospace';
    oledCtx.fillStyle = '#94a3b8';
    oledCtx.fillText('MODE:', 18, 110);
    oledCtx.fillStyle = '#5eead4';
    oledCtx.fillText('100% LOSSLESS', 60, 110);

    oledCtx.fillStyle = '#94a3b8';
    oledCtx.fillText('POL cos²θ:', 212, 110);
    oledCtx.fillStyle = '#38bdf8';
    oledCtx.fillText(`${polPct}%`, 296, 110);

    // 64-point phosphor oscilloscope sparkline
    const gx = 14;
    const gy = 134;
    const gw = 356;
    const gh = 92;

    oledCtx.fillStyle = '#070d18';
    oledCtx.fillRect(gx, gy, gw, gh);
    oledCtx.strokeStyle = '#1e2c42';
    oledCtx.lineWidth = 1.5;
    oledCtx.strokeRect(gx, gy, gw, gh);

    oledCtx.strokeStyle = '#132033';
    oledCtx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const yLine = gy + (gh / 4) * i;
      oledCtx.beginPath();
      oledCtx.moveTo(gx, yLine);
      oledCtx.lineTo(gx + gw, yLine);
      oledCtx.stroke();
    }

    const grad = oledCtx.createLinearGradient(0, gy, 0, gy + gh);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.34)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');

    oledCtx.beginPath();
    for (let i = 0; i < TRACE_LEN; i++) {
      const px = gx + (i / (TRACE_LEN - 1)) * gw;
      const py = gy + gh - traceBuffer[i] * gh;
      if (i === 0) oledCtx.moveTo(px, py);
      else oledCtx.lineTo(px, py);
    }
    oledCtx.strokeStyle = '#38bdf8';
    oledCtx.lineWidth = 2.5;
    oledCtx.stroke();

    const lastX = gx + gw;
    const lastY = gy + gh - traceBuffer[TRACE_LEN - 1] * gh;
    oledCtx.lineTo(lastX, gy + gh);
    oledCtx.lineTo(gx, gy + gh);
    oledCtx.closePath();
    oledCtx.fillStyle = grad;
    oledCtx.fill();

    // Glowing scan dot
    oledCtx.beginPath();
    oledCtx.arc(lastX - 3, lastY, 4, 0, Math.PI * 2);
    oledCtx.fillStyle = '#ff4f8b';
    oledCtx.fill();

    oledCtx.fillStyle = '#64748b';
    oledCtx.font = '10px monospace';
    oledCtx.fillText('REAL-TIME TRACE (dBm)', gx + 8, gy + 14);

    oledTexture.needsUpdate = true;
  };

  const pushTraceSample = (detectedPowerDbm: number) => {
    const minDbm = -40;
    const maxDbm = 15;
    const norm = THREE.MathUtils.clamp((detectedPowerDbm - minDbm) / (maxDbm - minDbm), 0.06, 0.94);

    // Zero idle texImage2D uploads when power is steady and buffer is already flat
    const isSteady =
      Number.isFinite(lastTraceDbm) &&
      Math.abs(detectedPowerDbm - lastTraceDbm) < 0.01 &&
      Math.abs(traceBuffer[0] - norm) < 0.002 &&
      Math.abs(traceBuffer[TRACE_LEN - 1] - norm) < 0.002;
    if (isSteady) return;

    lastTraceDbm = detectedPowerDbm;
    for (let i = 0; i < TRACE_LEN - 1; i++) {
      traceBuffer[i] = traceBuffer[i + 1];
    }
    traceBuffer[TRACE_LEN - 1] = norm;

    if (cachedParams && cachedTelemetry) {
      redrawOledCanvas(cachedParams, cachedTelemetry);
    }
  };

  const drawTextIfDirty = (params: OpticalParams, telemetry: OpticalTelemetry) => {
    cachedParams = params;
    cachedTelemetry = telemetry;

    const polPct = (telemetry.polarizerTransmission * 100).toFixed(1);
    const dirtyKey = `${params.wavelengthNm.toFixed(1)}|${telemetry.detectedPowerDbm.toFixed(2)}|${telemetry.detectedPowerMw.toFixed(3)}|${polPct}`;
    if (dirtyKey === lastDirtyKey) {
      return;
    }
    lastDirtyKey = dirtyKey;
    redrawOledCanvas(params, telemetry);
  };

  const consoleMesh = loadThorlabsModelOrFallback('PM400', () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = 'PM400-tabletop-console';

    const width = 9.4;
    const height = 5.1;
    const depth = 7.4;
    const footH = 0.28;

    // 4 rubber isolation feet resting on breadboard y = 0
    const footGeo = new THREE.CylinderGeometry(0.42, 0.48, footH, 12);
    for (const fx of [-width / 2 + 1.0, width / 2 - 1.0]) {
      for (const fz of [-depth / 2 + 1.0, depth / 2 - 1.0]) {
        const foot = new THREE.Mesh(footGeo, mats.blackAnodizedDark);
        foot.position.set(fx, footH / 2, fz);
        foot.castShadow = false;
        group.add(foot);
      }
    }

    // Authentic stainless bottom tilt bail beneath front edge
    const bailRod = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.11, width - 2.4, 10),
      mats.stainlessSteel
    );
    bailRod.rotation.z = Math.PI / 2;
    bailRod.position.set(0, 0.14, depth / 2 - 0.55);
    bailRod.castShadow = false;
    group.add(bailRod);

    // Authentic silver-aluminum & dark-bezel Thorlabs PM400 enclosure
    const mainChassis = new THREE.Mesh(
      new THREE.BoxGeometry(width, height, depth),
      mats.silverAnodized
    );
    mainChassis.position.y = footH + height / 2;
    mainChassis.castShadow = true;
    mainChassis.receiveShadow = true;
    group.add(mainChassis);

    const topTrim = new THREE.Mesh(
      new THREE.BoxGeometry(width + 0.12, 0.22, depth + 0.12),
      mats.blackAnodized
    );
    topTrim.position.y = footH + height + 0.05;
    topTrim.castShadow = false;
    group.add(topTrim);

    const baseTrim = new THREE.Mesh(
      new THREE.BoxGeometry(width + 0.12, 0.22, depth + 0.12),
      mats.blackAnodized
    );
    baseTrim.position.y = footH + 0.11;
    baseTrim.castShadow = false;
    group.add(baseTrim);

    // Ergonomic angled dark-bezel front console facing +Z
    const frontBezelGroup = new THREE.Group();
    frontBezelGroup.position.set(0, footH + height / 2, depth / 2 + 0.18);
    frontBezelGroup.rotation.x = -0.22;

    const bezelFrame = new THREE.Mesh(
      new THREE.BoxGeometry(width - 0.35, height - 0.35, 0.45),
      mats.laserBezel
    );
    bezelFrame.castShadow = true;
    frontBezelGroup.add(bezelFrame);

    // Live 3D OLED Display Screen (100% WebGPU + WebGL2 native MeshStandardMaterial)
    const oledMesh = new THREE.Mesh(new THREE.PlaneGeometry(5.6, 3.5), oledMaterial);
    oledMesh.name = 'PM400-oled-screen';
    oledMesh.position.set(-1.05, 0.28, 0.24);
    oledMesh.castShadow = false;
    oledMesh.userData.dynamic = true;
    frontBezelGroup.add(oledMesh);

    const screenBorder = new THREE.Mesh(
      new THREE.BoxGeometry(5.82, 3.72, 0.06),
      mats.blackAnodizedSatin
    );
    screenBorder.position.set(-1.05, 0.28, 0.2);
    screenBorder.castShadow = false;
    frontBezelGroup.add(screenBorder);

    const btnGeo = new THREE.BoxGeometry(0.86, 0.34, 0.14);
    for (let i = 0; i < 5; i++) {
      const btn = new THREE.Mesh(btnGeo, mats.consoleButton);
      btn.position.set(-3.2 + i * 1.08, -1.88, 0.24);
      btn.castShadow = false;
      frontBezelGroup.add(btn);
    }

    const encoderKnob = new THREE.Mesh(
      new THREE.CylinderGeometry(0.62, 0.68, 0.42, 18),
      mats.knurledSteel
    );
    encoderKnob.rotation.x = Math.PI / 2;
    encoderKnob.position.set(3.05, 0.5, 0.36);
    encoderKnob.castShadow = false;
    frontBezelGroup.add(encoderKnob);

    const powerBtn = new THREE.Mesh(
      new THREE.CylinderGeometry(0.32, 0.32, 0.16, 14),
      mats.blackAnodizedSatin
    );
    powerBtn.rotation.x = Math.PI / 2;
    powerBtn.position.set(3.05, -1.5, 0.25);
    powerBtn.castShadow = false;
    frontBezelGroup.add(powerBtn);

    const powerLed = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.11, 0.08, 10),
      mats.ledGreen
    );
    powerLed.rotation.x = Math.PI / 2;
    powerLed.position.set(3.05, -1.0, 0.25);
    powerLed.castShadow = false;
    frontBezelGroup.add(powerLed);

    // Signature Thorlabs blue accent bar on upper-right bezel
    const accentBar = new THREE.Mesh(
      new THREE.BoxGeometry(1.6, 0.14, 0.08),
      mats.thorlabsBlue
    );
    accentBar.position.set(3.05, 1.75, 0.24);
    accentBar.castShadow = false;
    frontBezelGroup.add(accentBar);

    group.add(frontBezelGroup);

    const ventGeo = new THREE.BoxGeometry(0.08, 0.16, 3.8);
    for (let i = 0; i < 6; i++) {
      const vent = new THREE.Mesh(ventGeo, mats.blackAnodizedDark);
      vent.position.set(width / 2 + 0.02, footH + 1.4 + i * 0.48, -0.4);
      vent.castShadow = false;
      group.add(vent);
    }

    const bncJack = new THREE.Mesh(
      new THREE.CylinderGeometry(0.24, 0.24, 0.45, 12),
      mats.anodizedGold
    );
    bncJack.rotation.z = Math.PI / 2;
    bncJack.position.set(width / 2 + 0.22, footH + 1.1, 2.2);
    bncJack.castShadow = false;
    group.add(bncJack);

    // Recessed FC/APC Optical Input Bulkhead at POSITIONS.detectorOpticalInput ([15.8, 3.1, 1.4])
    const inputLocalX = opticalInputWorld[0] - detectorPos.x;
    const inputLocalY = opticalInputWorld[1];
    const inputLocalZ = opticalInputWorld[2] - detectorPos.z;

    const inputPlate = new THREE.Mesh(
      new THREE.BoxGeometry(0.16, 1.6, 1.6),
      mats.blackAnodized
    );
    inputPlate.position.set(inputLocalX + 0.04, inputLocalY, inputLocalZ);
    inputPlate.castShadow = false;
    group.add(inputPlate);

    const inputFlange = new THREE.Mesh(
      new THREE.CylinderGeometry(0.52, 0.58, 0.22, 16),
      mats.stainlessSteel
    );
    inputFlange.rotation.z = Math.PI / 2;
    inputFlange.position.set(inputLocalX - 0.08, inputLocalY, inputLocalZ);
    inputFlange.castShadow = false;
    group.add(inputFlange);

    const inputBulkhead = new THREE.Mesh(
      new THREE.CylinderGeometry(0.3, 0.3, 0.36, 14),
      mats.knurledSteel
    );
    inputBulkhead.rotation.z = Math.PI / 2;
    inputBulkhead.position.set(inputLocalX - 0.24, inputLocalY, inputLocalZ);
    inputBulkhead.castShadow = false;
    group.add(inputBulkhead);

    const inputRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.42, 0.045, 8, 20),
      mats.anodizedGold
    );
    inputRing.rotation.y = Math.PI / 2;
    inputRing.position.set(inputLocalX - 0.18, inputLocalY, inputLocalZ);
    inputRing.castShadow = false;
    group.add(inputRing);

    return group;
  });

  root.add(consoleMesh);

  return {
    group: root,
    updateDisplay: drawTextIfDirty,
    pushTraceSample,
    dispose: () => {
      oledTexture?.dispose();
      oledMaterial.dispose();
    },
  };
}

export function createPhotodetector(): THREE.Group {
  return createTabletopPhotodetectorRig().group;
}
