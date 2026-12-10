import * as THREE from 'three';
import { evaluateTflnFarFieldGrid } from '../../physics/tflnOpa4x4';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';
import { sampleColormapRgb } from '../../utils/farFieldRenderer';
import { OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';
import { createPostAssembly } from './mounting';

export interface OpaScreenRig {
  group: THREE.Group;
  update: (params: OpticalParams, telemetry: OpticalTelemetry, dt: number) => boolean;
  dispose: () => void;
}

const TWO_PI = Math.PI * 2;
const DEG_TO_RAD = Math.PI / 180;
const AZIMUTH_SPAN_DEG = 100.0; // [-50°, +50°] — matches HUD & Standalone Far-Field Monitor
const ELEVATION_SPAN_DEG = 80.0; // [-40°, +40°] — matches HUD & Standalone Far-Field Monitor
const TEX_W = 384;
const TEX_H = 288;

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function evalAf1DJS(n: number, psi: number): number {
  const half = psi * 0.5;
  const denom = Math.sin(half);
  if (Math.abs(denom) < 1e-4) return 1.0;
  const ratio = Math.sin(n * half) / (n * denom);
  return ratio * ratio;
}

interface FarFieldTextureSurface {
  texture: THREE.CanvasTexture | null;
  update: (params: OpticalParams, telemetry: OpticalTelemetry) => void;
  dispose: () => void;
}

/**
 * Shared dirty-checked 2x-supersampled far-field diffraction CanvasTexture generator.
 * Calibrated 1-to-1 to [-50°, +50°] azimuth × [-40°, +40°] elevation with angular reticle.
 * Zero CPU work when optical state is unchanged.
 */
function createFarFieldTextureSurface(): FarFieldTextureSurface {
  const canvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
  if (canvas) {
    canvas.width = TEX_W;
    canvas.height = TEX_H;
  }
  const ctx = canvas ? canvas.getContext('2d') : null;
  const imageData = ctx ? ctx.createImageData(TEX_W, TEX_H) : null;
  const screenTexture = canvas ? new THREE.CanvasTexture(canvas) : null;
  if (screenTexture) {
    screenTexture.colorSpace = THREE.SRGBColorSpace;
    screenTexture.minFilter = THREE.LinearFilter;
    screenTexture.magFilter = THREE.LinearFilter;
  }

  const sinThetaZ = new Float32Array(TEX_W * 2);
  const cosThetaZ = new Float32Array(TEX_W * 2);
  for (let i = 0; i < TEX_W * 2; i++) {
    const u = (i + 0.5) / (TEX_W * 2);
    const thZ = (u - 0.5) * AZIMUTH_SPAN_DEG * DEG_TO_RAD;
    sinThetaZ[i] = Math.sin(thZ);
    cosThetaZ[i] = Math.cos(thZ);
  }

  const sinThetaY = new Float32Array(TEX_H * 2);
  const cosThetaY = new Float32Array(TEX_H * 2);
  const afY1DTable = new Float32Array(TEX_H * 2);
  for (let j = 0; j < TEX_H * 2; j++) {
    const v = 0.5 - (j + 0.5) / (TEX_H * 2);
    const thY = v * ELEVATION_SPAN_DEG * DEG_TO_RAD;
    sinThetaY[j] = Math.sin(thY);
    cosThetaY[j] = Math.cos(thY);
    afY1DTable[j] = Math.exp(-1.8 * thY * thY);
  }

  const reticleMix = new Float32Array(TEX_W * TEX_H);
  const isBorder = new Uint8Array(TEX_W * TEX_H);
  for (let py = 0; py < TEX_H; py++) {
    const v = 1 - (py + 0.5) / TEX_H;
    const thetaYDeg = (v - 0.5) * ELEVATION_SPAN_DEG;

    for (let px = 0; px < TEX_W; px++) {
      const idx = py * TEX_W + px;
      const u = (px + 0.5) / TEX_W;
      const edge = Math.min(Math.min(u, 1 - u), Math.min(v, 1 - v));
      if (edge < 0.008) {
        isBorder[idx] = 1;
        continue;
      }

      const thetaZDeg = (u - 0.5) * AZIMUTH_SPAN_DEG;

      const crossH = 1.0 - smoothstepJS(0.28, 0.65, Math.abs(thetaYDeg));
      const crossV = 1.0 - smoothstepJS(0.32, 0.72, Math.abs(thetaZDeg));
      const crosshair = Math.max(crossH, crossV) * 0.28;

      const radialDeg = Math.hypot(thetaZDeg, thetaYDeg);
      const ring15 = 1.0 - smoothstepJS(0.28, 0.72, Math.abs(radialDeg - 15.0));
      const ring30 = 1.0 - smoothstepJS(0.28, 0.72, Math.abs(radialDeg - 30.0));
      const ring45 = 1.0 - smoothstepJS(0.28, 0.72, Math.abs(radialDeg - 45.0));
      const dashAngle = Math.atan2(thetaYDeg, thetaZDeg);
      const dashMask = Math.sin(dashAngle * 24.0) >= 0 ? 1.0 : 0.0;
      const rings = Math.max(ring15, ring30, ring45) * dashMask * 0.30;

      const grid15 = 1.0 - smoothstepJS(0.22, 0.55, Math.abs(Math.abs(thetaZDeg) - 15.0));
      const grid30 = 1.0 - smoothstepJS(0.22, 0.55, Math.abs(Math.abs(thetaZDeg) - 30.0));
      const grid45 = 1.0 - smoothstepJS(0.22, 0.55, Math.abs(Math.abs(thetaZDeg) - 45.0));
      const gridY15 = 1.0 - smoothstepJS(0.22, 0.55, Math.abs(Math.abs(thetaYDeg) - 15.0));
      const gridY30 = 1.0 - smoothstepJS(0.22, 0.55, Math.abs(Math.abs(thetaYDeg) - 30.0));
      const gridDash = Math.sin((thetaYDeg + thetaZDeg) * 1.1) >= 0 ? 1.0 : 0.0;
      const grids = Math.max(grid15, grid30, grid45, gridY15, gridY30) * gridDash * 0.16;

      reticleMix[idx] = Math.min(0.55, crosshair + rings + grids);
    }
  }

  const afZPeakBuf = new Float32Array(TEX_W);
  const afZAvgBuf = new Float32Array(TEX_W);
  const afYPeakBuf = new Float32Array(TEX_H);
  const afYAvgBuf = new Float32Array(TEX_H);
  const tflnGridBuf = new Float32Array(TEX_W * TEX_H);
  const lutR = new Uint8Array(256);
  const lutG = new Uint8Array(256);
  const lutB = new Uint8Array(256);
  const rgbScratch: [number, number, number] = [0, 0, 0];
  let lastRenderKey = '';

  return {
    texture: screenTexture,
    update: (params: OpticalParams, telemetry: OpticalTelemetry) => {
      if (!ctx || !imageData || !screenTexture) return;

      const opa = telemetry.opa;
      const countZ = opa.effectiveCountZ;
      const countY = opa.effectiveCountY;
      const pitchUm = params.emitterPitchUm;
      const wavelengthUm = Math.max(params.wavelengthNm / 1000.0, 0.5);
      const phaseStepZ = opa.phaseStepZRad;
      const phaseStepY = opa.phaseStepYRad;
      const is2D = params.opaTopology === '2d';
      const rawPower =
        (Math.max(params.laserPowerMw, 0) / 10.0) * Math.max(telemetry.polarizerTransmission, 0);
      const powerNorm =
        rawPower > 0 ? THREE.MathUtils.clamp(Math.pow(rawPower, 0.45), 0.0, 1.25) : 0.0;
      const wavelengthShift = THREE.MathUtils.clamp(
        (params.wavelengthNm - 1550.0) / 30.0,
        -1.0,
        1.0
      );

      const tfln = opa.tfln;
      const pat2dSig = tfln?.fdtdElementPattern2D
        ? `${tfln.fdtdElementPattern2D.azCount}x${tfln.fdtdElementPattern2D.elCount}:${(tfln.fdtdElementPattern2D.data[0] ?? 0).toFixed(3)}:${(tfln.fdtdElementPattern2D.data[Math.floor(tfln.fdtdElementPattern2D.data.length / 2)] ?? 0).toFixed(3)}`
        : 'none';
      const tflnKey = tfln
        ? `|TFLN|${tfln.emitterWidthUm.toFixed(2)}|${tfln.fdtdElementLabel ?? 'analytic'}|${pat2dSig}|${(tfln.fdtdInsertionLossDb ?? 0).toFixed(2)}|${tfln.rmsPhaseErrorRad.toFixed(4)}|${tfln.strehlRatio.toFixed(4)}|${tfln.totalChipInsertionLossDb.toFixed(3)}|${tfln.channels.map((c) => `${c.enabled ? 1 : 0}:${c.actualPhaseRad.toFixed(3)}:${c.amplitude.toFixed(3)}`).join(',')}`
        : '';

      const key = `${countZ}|${countY}|${pitchUm.toFixed(3)}|${wavelengthUm.toFixed(4)}|${phaseStepZ.toFixed(4)}|${phaseStepY.toFixed(4)}|${is2D ? 1 : 0}|${powerNorm.toFixed(3)}|${wavelengthShift.toFixed(3)}${tflnKey}`;
      if (key === lastRenderKey) return;
      lastRenderKey = key;

      for (let i = 0; i < 256; i++) {
        sampleColormapRgb(i / 255, 'ir-phosphor', wavelengthShift, rgbScratch);
        lutR[i] = Math.round(rgbScratch[0] * 255);
        lutG[i] = Math.round(rgbScratch[1] * 255);
        lutB[i] = Math.round(rgbScratch[2] * 255);
      }

      const data = imageData.data;

      if (tfln) {
        evaluateTflnFarFieldGrid(
          tfln,
          params.wavelengthNm,
          AZIMUTH_SPAN_DEG,
          ELEVATION_SPAN_DEG,
          TEX_W,
          TEX_H,
          tflnGridBuf,
        );
        for (let idx = 0; idx < TEX_W * TEX_H; idx++) {
          const p = idx * 4;
          if (isBorder[idx] === 1) {
            data[p] = 38;
            data[p + 1] = 56;
            data[p + 2] = 82;
            data[p + 3] = 255;
            continue;
          }
          const scaled = Math.min(1.35, Math.max(0.0, tflnGridBuf[idx] * powerNorm));
          const perceptual = scaled > 1e-6 ? Math.min(1.0, Math.pow(scaled, 0.42)) : 0.0;
          const lutIdx = Math.round(perceptual * 255);
          let r = lutR[lutIdx];
          let g = lutG[lutIdx];
          let b = lutB[lutIdx];
          const rm = reticleMix[idx];
          if (rm > 0) {
            r = Math.round(r + (107 - r) * rm);
            g = Math.round(g + (168 - g) * rm);
            b = Math.round(b + (222 - b) * rm);
          }
          data[p] = r;
          data[p + 1] = g;
          data[p + 2] = b;
          data[p + 3] = 255;
        }
      } else {
        const kPitch = (TWO_PI / wavelengthUm) * pitchUm;

        for (let px = 0; px < TEX_W; px++) {
          const i0 = px * 2;
          const i1 = i0 + 1;
          const a0 =
            evalAf1DJS(countZ, kPitch * sinThetaZ[i0] - phaseStepZ) * Math.max(0, cosThetaZ[i0]);
          const a1 =
            evalAf1DJS(countZ, kPitch * sinThetaZ[i1] - phaseStepZ) * Math.max(0, cosThetaZ[i1]);
          afZPeakBuf[px] = Math.max(a0, a1);
          afZAvgBuf[px] = 0.5 * (a0 + a1);
        }

        for (let py = 0; py < TEX_H; py++) {
          const j0 = py * 2;
          const j1 = j0 + 1;
          const y0 = is2D
            ? evalAf1DJS(countY, kPitch * sinThetaY[j0] - phaseStepY) * Math.max(0, cosThetaY[j0])
            : afY1DTable[j0];
          const y1 = is2D
            ? evalAf1DJS(countY, kPitch * sinThetaY[j1] - phaseStepY) * Math.max(0, cosThetaY[j1])
            : afY1DTable[j1];
          afYPeakBuf[py] = Math.max(y0, y1);
          afYAvgBuf[py] = 0.5 * (y0 + y1);
        }

        for (let py = 0; py < TEX_H; py++) {
          const fyPeak = afYPeakBuf[py];
          const fyAvg = afYAvgBuf[py];
          const rowOffset = py * TEX_W;
          for (let px = 0; px < TEX_W; px++) {
            const idx = rowOffset + px;
            const p = idx * 4;
            if (isBorder[idx] === 1) {
              data[p] = 38;
              data[p + 1] = 56;
              data[p + 2] = 82;
              data[p + 3] = 255;
              continue;
            }

            const raw = 0.55 * (afZPeakBuf[px] * fyPeak) + 0.45 * (afZAvgBuf[px] * fyAvg);
            const scaled = Math.min(1.35, Math.max(0.0, raw * powerNorm));
            const perceptual = scaled > 1e-6 ? Math.min(1.0, Math.pow(scaled, 0.42)) : 0.0;
            const lutIdx = Math.round(perceptual * 255);

            let r = lutR[lutIdx];
            let g = lutG[lutIdx];
            let b = lutB[lutIdx];

            const rm = reticleMix[idx];
            if (rm > 0) {
              r = Math.round(r + (107 - r) * rm);
              g = Math.round(g + (168 - g) * rm);
              b = Math.round(b + (222 - b) * rm);
            }

            data[p] = r;
            data[p + 1] = g;
            data[p + 2] = b;
            data[p + 3] = 255;
          }
        }
      }

      ctx.putImageData(imageData, 0, 0);
      screenTexture.needsUpdate = true;
    },
    dispose: () => {
      screenTexture?.dispose();
    },
  };
}

/**
 * Vertical Thorlabs Post-Mounted Far-Field Projection Screen (VRC4 / CF125 style)
 * for Longitudinal End-Fire (+X) OPA emission. Automatically hides when upward
 * surface-grating (+Y) mode is active.
 */
export function createOpaFarFieldScreenRig(): OpaScreenRig {
  const root = new THREE.Group();
  root.name = 'opa-farfield-screen-assembly';
  root.position.set(POSITIONS.opaScreenX, 0, 0);
  root.userData.dynamic = true;

  const mats = getHardwareMaterials();
  const frameW = POSITIONS.opaScreenWidth; // 15.0 along Z
  const frameH = POSITIONS.opaScreenHeight; // 11.0 along Y
  const screenW = frameW - 0.6; // 14.4 along Z
  const screenH = frameH - 0.6; // 10.4 along Y

  const frameBottomY = OPTICAL_AXIS_Y - frameH / 2;
  for (const zSign of [-1, 1]) {
    const postStack = createPostAssembly(frameBottomY + 0.15, {
      thumbscrewAngle: zSign > 0 ? Math.PI * 0.25 : -Math.PI * 0.25,
      holderHeight: 1.5,
      postRadius: 0.58,
    });
    postStack.position.set(0, 0, zSign * 5.5);
    root.add(postStack);

    const clamp = loadThorlabsModelOrFallback('CF125', () => {
      const cg = new THREE.Group();
      cg.name = 'CF125-screen-clamp';
      const block = new THREE.Mesh(
        new THREE.BoxGeometry(1.15, 0.72, 1.35),
        mats.blackAnodizedSatin
      );
      block.castShadow = true;
      block.receiveShadow = true;
      cg.add(block);

      const screw = new THREE.Mesh(
        new THREE.CylinderGeometry(0.18, 0.18, 0.34, 12),
        mats.knurledSteel
      );
      screw.rotation.z = Math.PI / 2;
      screw.position.set(-0.68, 0, 0);
      screw.castShadow = false;
      cg.add(screw);
      return cg;
    });
    clamp.position.set(0, frameBottomY + 0.05, zSign * 5.5);
    root.add(clamp);
  }

  const frameGroup = new THREE.Group();
  frameGroup.name = 'opa-screen-frame';
  frameGroup.position.set(0, OPTICAL_AXIS_Y, 0);

  const barDepth = 0.42;
  const barThickness = 0.36;

  const horizBarGeo = new THREE.BoxGeometry(barDepth, barThickness, frameW);
  const topBar = new THREE.Mesh(horizBarGeo, mats.blackAnodized);
  topBar.position.y = frameH / 2 - barThickness / 2;
  topBar.castShadow = true;
  topBar.receiveShadow = true;
  frameGroup.add(topBar);

  const bottomBar = new THREE.Mesh(horizBarGeo, mats.blackAnodized);
  bottomBar.position.y = -frameH / 2 + barThickness / 2;
  bottomBar.castShadow = true;
  bottomBar.receiveShadow = true;
  frameGroup.add(bottomBar);

  const vertBarGeo = new THREE.BoxGeometry(barDepth, frameH - barThickness * 2, barThickness);
  for (const zSign of [-1, 1]) {
    const vBar = new THREE.Mesh(vertBarGeo, mats.blackAnodized);
    vBar.position.z = zSign * (frameW / 2 - barThickness / 2);
    vBar.castShadow = true;
    vBar.receiveShadow = true;
    frameGroup.add(vBar);
  }

  const backingPlate = new THREE.Mesh(
    new THREE.BoxGeometry(0.16, screenH, screenW),
    mats.blackAnodizedDark
  );
  backingPlate.position.x = 0.1;
  backingPlate.castShadow = true;
  backingPlate.receiveShadow = true;
  frameGroup.add(backingPlate);

  const plaque = new THREE.Mesh(new THREE.PlaneGeometry(8.2, 0.72), mats.opaScreenBadge);
  plaque.rotation.y = -Math.PI / 2;
  plaque.position.set(-barDepth / 2 - 0.015, frameH / 2 + 0.38, 0);
  plaque.castShadow = false;
  frameGroup.add(plaque);

  const plaqueBack = new THREE.Mesh(
    new THREE.BoxGeometry(0.18, 0.78, 8.35),
    mats.blackAnodized
  );
  plaqueBack.position.set(-0.12, frameH / 2 + 0.38, 0);
  plaqueBack.castShadow = false;
  frameGroup.add(plaqueBack);

  root.add(frameGroup);

  const surface = createFarFieldTextureSurface();
  const screenMaterial = new THREE.MeshBasicMaterial({
    map: surface.texture ?? undefined,
    toneMapped: false,
  });

  const screenMesh = new THREE.Mesh(new THREE.PlaneGeometry(screenW, screenH), screenMaterial);
  screenMesh.name = 'opa-farfield-projection-surface';
  screenMesh.rotation.y = -Math.PI / 2;
  screenMesh.position.set(-0.04, OPTICAL_AXIS_Y, 0);
  screenMesh.castShadow = false;
  screenMesh.receiveShadow = false;
  screenMesh.userData.dynamic = true;
  root.add(screenMesh);

  let lastVisible = true;

  return {
    group: root,
    update: (params: OpticalParams, telemetry: OpticalTelemetry, _dt: number): boolean => {
      const shouldBeVisible = params.opaEmissionMode !== 'surface-grating';
      const visChanged = shouldBeVisible !== lastVisible;
      if (visChanged) {
        lastVisible = shouldBeVisible;
        root.visible = shouldBeVisible;
      }
      if (!shouldBeVisible) return visChanged;

      surface.update(params, telemetry);
      return visChanged;
    },
    dispose: () => {
      surface.dispose();
      screenMaterial.dispose();
    },
  };
}

/**
 * Overhead Horizontal Far-Field Imaging Canopy (frosted double-sided IR viewing screen)
 * suspended directly above the PIC-OPA surface grating emitter array on a rear Thorlabs
 * cantilevered gantry post so it never obstructs the front optical bench view.
 *
 * Local coordinates align directly with the chip rig's local frame (origin at chip center, y = 0 on breadboard).
 */
export function createOverheadOpaScreenRig(): OpaScreenRig {
  const root = new THREE.Group();
  root.name = 'opa-overhead-farfield-canopy';
  root.userData.dynamic = true;
  root.visible = false;

  const mats = getHardwareMaterials();
  const centerX = POSITIONS.opaSurfaceCenterOffsetX;
  const screenY = OPTICAL_AXIS_Y + 0.06 + POSITIONS.opaOverheadScreenHeightY; // 18.96
  const frameW = POSITIONS.opaOverheadScreenWidth; // 13.0 along Z
  const frameD = POSITIONS.opaOverheadScreenDepth; // 9.6 along X
  const screenW = frameW - 0.5; // 12.5 along Z
  const screenD = frameD - 0.5; // 9.1 along X

  // 1. Rear Cantilever Gantry Support (grounded on breadboard behind stage at z = -8.6)
  const gantryZ = -(frameW / 2) - 2.1; // -8.6 (clears chip stage & front view completely)
  for (const xOff of [-3.2, 3.2]) {
    const postX = centerX + xOff;
    const baseFlange = new THREE.Mesh(
      new THREE.CylinderGeometry(0.95, 1.05, 0.42, 18),
      mats.blackAnodized
    );
    baseFlange.position.set(postX, 0.21, gantryZ);
    baseFlange.castShadow = true;
    baseFlange.receiveShadow = true;
    root.add(baseFlange);

    const riserPost = new THREE.Mesh(
      new THREE.CylinderGeometry(0.36, 0.36, screenY, 16),
      mats.stainlessSteel
    );
    riserPost.position.set(postX, screenY / 2, gantryZ);
    riserPost.castShadow = true;
    riserPost.receiveShadow = true;
    root.add(riserPost);

    // Top 90-degree right-angle clamp block (RA90 style)
    const elbow = new THREE.Mesh(
      new THREE.BoxGeometry(1.0, 0.95, 1.15),
      mats.blackAnodizedSatin
    );
    elbow.position.set(postX, screenY, gantryZ);
    elbow.castShadow = true;
    root.add(elbow);

    // Cantilever arm reaching forward to frame rear rail
    const armLen = Math.abs(gantryZ) - frameW / 2 + 0.2;
    const arm = new THREE.Mesh(
      new THREE.CylinderGeometry(0.24, 0.24, armLen, 14),
      mats.stainlessSteel
    );
    arm.rotation.x = Math.PI / 2;
    arm.position.set(postX, screenY, gantryZ + armLen / 2);
    arm.castShadow = false;
    root.add(arm);
  }

  // Horizontal rear cross-brace for gantry rigidity
  const crossBrace = new THREE.Mesh(
    new THREE.CylinderGeometry(0.22, 0.22, 6.4, 12),
    mats.blackAnodizedSatin
  );
  crossBrace.rotation.z = Math.PI / 2;
  crossBrace.position.set(centerX, screenY * 0.62, gantryZ);
  crossBrace.castShadow = false;
  root.add(crossBrace);

  // 2. Slim Horizontal Perimeter Frame centered above the surface grating aperture
  const frameGroup = new THREE.Group();
  frameGroup.name = 'opa-overhead-frame';
  frameGroup.position.set(centerX, screenY, 0);

  const barH = 0.28;
  const barT = 0.28;

  const railZGeo = new THREE.BoxGeometry(barT, barH, frameW);
  for (const xSign of [-1, 1]) {
    const rail = new THREE.Mesh(railZGeo, mats.blackAnodized);
    rail.position.x = xSign * (frameD / 2 - barT / 2);
    rail.castShadow = true;
    frameGroup.add(rail);
  }

  const railXGeo = new THREE.BoxGeometry(frameD - barT * 2, barH, barT);
  for (const zSign of [-1, 1]) {
    const rail = new THREE.Mesh(railXGeo, mats.blackAnodized);
    rail.position.z = zSign * (frameW / 2 - barT / 2);
    rail.castShadow = true;
    frameGroup.add(rail);
  }

  // Front identification plaque facing the viewer (+Z)
  const plaque = new THREE.Mesh(new THREE.PlaneGeometry(6.8, 0.56), mats.opaScreenBadge);
  plaque.position.set(0, 0.02, frameW / 2 + 0.02);
  plaque.castShadow = false;
  frameGroup.add(plaque);

  root.add(frameGroup);

  // 3. Double-Sided Luminous Frosted IR Viewing Surface
  // Geometry uses exact rotateY(-pi/2) -> rotateZ(+pi/2) matching OpaBeamSystem's +Y rotation!
  const surface = createFarFieldTextureSurface();
  const screenMaterial = new THREE.MeshBasicMaterial({
    map: surface.texture ?? undefined,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.92,
    toneMapped: false,
  });

  const screenGeo = new THREE.PlaneGeometry(screenW, screenD);
  screenGeo.rotateY(-Math.PI / 2);
  screenGeo.rotateZ(Math.PI / 2);

  const screenMesh = new THREE.Mesh(screenGeo, screenMaterial);
  screenMesh.name = 'opa-overhead-projection-surface';
  screenMesh.position.set(centerX, screenY - 0.02, 0);
  screenMesh.castShadow = false;
  screenMesh.receiveShadow = false;
  screenMesh.renderOrder = 6;
  screenMesh.userData.dynamic = true;
  root.add(screenMesh);

  let lastVisible = false;

  return {
    group: root,
    update: (params: OpticalParams, telemetry: OpticalTelemetry, _dt: number): boolean => {
      const shouldBeVisible =
        params.outputMode === 'opa' && params.opaEmissionMode === 'surface-grating';
      const visChanged = shouldBeVisible !== lastVisible;
      if (visChanged) {
        lastVisible = shouldBeVisible;
        root.visible = shouldBeVisible;
      }
      if (!shouldBeVisible) return visChanged;

      surface.update(params, telemetry);
      return visChanged;
    },
    dispose: () => {
      surface.dispose();
      screenMaterial.dispose();
      screenGeo.dispose();
    },
  };
}
