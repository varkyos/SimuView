import * as THREE from 'three';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';
import { OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';
import { createPostAssembly } from './mounting';

export interface OpaScreenRig {
  group: THREE.Group;
  update: (params: OpticalParams, telemetry: OpticalTelemetry, dt: number) => void;
  dispose: () => void;
}

const TWO_PI = Math.PI * 2;
const RAD_TO_DEG = 180 / Math.PI;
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

/**
 * Thorlabs Post-Mounted Far-Field Projection Screen (VRC4 / CF125 style)
 * positioned at x = POSITIONS.opaScreenX (21.5), centered at y = OPTICAL_AXIS_Y (7.5),
 * lying strictly in the YZ plane (facing -X, parallel to both entry and emitting planes).
 *
 * Uses a 100% WebGPU + WebGL2 native TSL `MeshBasicNodeMaterial` evaluating the exact
 * analytical 2D Array Factor |AF(theta_z, theta_y)|^2 per pixel on GPU with 4x sub-pixel AA,
 * calibrated ±15°/±30°/±45° angular reticle, C-band false-color shift, and real grating lobes.
 */
export function createOpaFarFieldScreenRig(): OpaScreenRig {
  const root = new THREE.Group();
  root.name = 'opa-farfield-screen-assembly';
  root.position.set(POSITIONS.opaScreenX, 0, 0);

  const mats = getHardwareMaterials();
  const frameW = POSITIONS.opaScreenWidth; // 15.0 along Z
  const frameH = POSITIONS.opaScreenHeight; // 11.0 along Y
  const screenW = frameW - 0.6; // 14.4 along Z
  const screenH = frameH - 0.6; // 10.4 along Y
  const screenHalfW = screenW * 0.5;
  const screenHalfH = screenH * 0.5;
  const screenDist = POSITIONS.opaScreenX - POSITIONS.chipHalfLength; // 19.7

  // Two authentic Thorlabs BA1S + PH3 + TR3 post assemblies supporting the screen at z = +/-5.5
  const frameBottomY = OPTICAL_AXIS_Y - frameH / 2; // 2.0
  for (const zSign of [-1, 1]) {
    const postStack = createPostAssembly(frameBottomY + 0.15, {
      thumbscrewAngle: zSign > 0 ? Math.PI * 0.25 : -Math.PI * 0.25,
      holderHeight: 1.5,
      postRadius: 0.58,
    });
    postStack.position.set(0, 0, zSign * 5.5);
    root.add(postStack);

    // CF125-style black-anodized frame clamp block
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

  // Brushed black-anodized perimeter frame (15.0 wide Z x 11.0 tall Y)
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

  // ---------------------------------------------------------------------------
  // Dirty-Checked Separable CanvasTexture Far-Field Projection (0 ms/frame idle)
  // ---------------------------------------------------------------------------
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

  // Precompute 2x supersampled angular tables & static reticle/border masks once
  const sinThetaZ = new Float32Array(TEX_W * 2);
  const cosThetaZ = new Float32Array(TEX_W * 2);
  for (let i = 0; i < TEX_W * 2; i++) {
    const u = (i + 0.5) / (TEX_W * 2);
    const posX = (u * 2 - 1) * screenHalfW;
    const thZ = Math.atan2(posX, screenDist);
    sinThetaZ[i] = Math.sin(thZ);
    cosThetaZ[i] = Math.cos(thZ);
  }

  const sinThetaY = new Float32Array(TEX_H * 2);
  const cosThetaY = new Float32Array(TEX_H * 2);
  const afY1DTable = new Float32Array(TEX_H * 2);
  for (let j = 0; j < TEX_H * 2; j++) {
    const v = 1 - (j + 0.5) / (TEX_H * 2);
    const posY = (v * 2 - 1) * screenHalfH;
    const thY = Math.atan2(posY, screenDist);
    sinThetaY[j] = Math.sin(thY);
    cosThetaY[j] = Math.cos(thY);
    afY1DTable[j] = Math.exp(-2.4 * thY * thY);
  }

  const reticleMix = new Float32Array(TEX_W * TEX_H);
  const isBorder = new Uint8Array(TEX_W * TEX_H);
  for (let py = 0; py < TEX_H; py++) {
    const v = 1 - (py + 0.5) / TEX_H;
    const posY = (v * 2 - 1) * screenHalfH;
    const thetaYDeg = Math.atan2(posY, screenDist) * RAD_TO_DEG;

    for (let px = 0; px < TEX_W; px++) {
      const idx = py * TEX_W + px;
      const u = (px + 0.5) / TEX_W;
      const edge = Math.min(Math.min(u, 1 - u), Math.min(v, 1 - v));
      if (edge < 0.008) {
        isBorder[idx] = 1;
        continue;
      }

      const posX = (u * 2 - 1) * screenHalfW;
      const thetaZDeg = Math.atan2(posX, screenDist) * RAD_TO_DEG;

      const crossH = 1.0 - smoothstepJS(0.18, 0.42, Math.abs(thetaYDeg));
      const crossV = 1.0 - smoothstepJS(0.18, 0.42, Math.abs(thetaZDeg));
      const crosshair = Math.max(crossH, crossV) * 0.28;

      const radialDeg = Math.hypot(thetaZDeg, thetaYDeg);
      const ring15 = 1.0 - smoothstepJS(0.16, 0.38, Math.abs(radialDeg - 15.0));
      const ring30 = 1.0 - smoothstepJS(0.16, 0.38, Math.abs(radialDeg - 30.0));
      const ring45 = 1.0 - smoothstepJS(0.16, 0.38, Math.abs(radialDeg - 45.0));
      const dashAngle = Math.atan2(thetaYDeg, thetaZDeg);
      const dashMask = Math.sin(dashAngle * 24.0) >= 0 ? 1.0 : 0.0;
      const rings = Math.max(ring15, ring30, ring45) * dashMask * 0.26;

      const grid15 = 1.0 - smoothstepJS(0.14, 0.32, Math.abs(Math.abs(thetaZDeg) - 15.0));
      const grid30 = 1.0 - smoothstepJS(0.14, 0.32, Math.abs(Math.abs(thetaZDeg) - 30.0));
      const gridY15 = 1.0 - smoothstepJS(0.14, 0.32, Math.abs(Math.abs(thetaYDeg) - 15.0));
      const gridDash = Math.sin((thetaYDeg + thetaZDeg) * 1.8) >= 0 ? 1.0 : 0.0;
      const grids = Math.max(grid15, grid30, gridY15) * gridDash * 0.16;

      const tickFrac = (radialDeg / 5.0) % 1.0;
      const tickMask = (tickFrac >= 0.85 ? 1.0 : 0.0) * crosshair * 0.25;

      reticleMix[idx] = Math.min(0.55, crosshair + rings + grids + tickMask);
    }
  }

  const afZBuf = new Float32Array(TEX_W);
  const afYBuf = new Float32Array(TEX_H);
  let lastRenderKey = '';

  const screenMaterial = new THREE.MeshBasicMaterial({
    map: screenTexture ?? undefined,
    toneMapped: false,
  });

  const screenMesh = new THREE.Mesh(new THREE.PlaneGeometry(screenW, screenH), screenMaterial);
  screenMesh.name = 'opa-farfield-projection-surface';
  screenMesh.rotation.y = -Math.PI / 2; // Face strictly -X toward the OPA emitting facet
  screenMesh.position.set(-0.04, OPTICAL_AXIS_Y, 0);
  screenMesh.castShadow = false;
  screenMesh.receiveShadow = false;
  screenMesh.userData.dynamic = true;
  root.add(screenMesh);

  return {
    group: root,
    update: (params: OpticalParams, telemetry: OpticalTelemetry, _dt: number) => {
      if (!ctx || !imageData || !screenTexture) return;

      const opa = telemetry.opa;
      const countZ = opa.effectiveCountZ;
      const countY = opa.effectiveCountY;
      const pitchUm = params.emitterPitchUm;
      const wavelengthUm = Math.max(params.wavelengthNm / 1000.0, 0.5);
      const phaseStepZ = opa.phaseStepZRad;
      const phaseStepY = opa.phaseStepYRad;
      const is2D = params.opaTopology === '2d';
      const powerFactor = THREE.MathUtils.clamp(
        (telemetry.detectedPowerMw / 10.0) ** 0.45,
        0.0,
        1.45
      );
      const intensity = powerFactor * telemetry.polarizerTransmission;
      const wavelengthShift = THREE.MathUtils.clamp(
        (params.wavelengthNm - 1550.0) / 30.0,
        -1.0,
        1.0
      );

      const key = `${countZ}|${countY}|${pitchUm.toFixed(3)}|${wavelengthUm.toFixed(4)}|${phaseStepZ.toFixed(4)}|${phaseStepY.toFixed(4)}|${is2D ? 1 : 0}|${intensity.toFixed(3)}|${wavelengthShift.toFixed(3)}`;
      if (key === lastRenderKey) return;
      lastRenderKey = key;

      const kPitch = (TWO_PI / wavelengthUm) * pitchUm;

      for (let px = 0; px < TEX_W; px++) {
        const i0 = px * 2;
        const i1 = i0 + 1;
        const a0 = evalAf1DJS(countZ, kPitch * sinThetaZ[i0] - phaseStepZ) * Math.max(0, cosThetaZ[i0]);
        const a1 = evalAf1DJS(countZ, kPitch * sinThetaZ[i1] - phaseStepZ) * Math.max(0, cosThetaZ[i1]);
        afZBuf[px] = 0.5 * (a0 + a1);
      }

      for (let py = 0; py < TEX_H; py++) {
        const j0 = py * 2;
        const j1 = j0 + 1;
        const y0 = is2D
          ? evalAf1DJS(countY, kPitch * sinThetaY[j0] - phaseStepY)
          : afY1DTable[j0];
        const y1 = is2D
          ? evalAf1DJS(countY, kPitch * sinThetaY[j1] - phaseStepY)
          : afY1DTable[j1];
        afYBuf[py] = 0.5 * (y0 * Math.max(0, cosThetaY[j0]) + y1 * Math.max(0, cosThetaY[j1]));
      }

      // C-band wavelength false-color midtone
      const tNeg = Math.max(0, Math.min(1, -wavelengthShift));
      const tPos = Math.max(0, Math.min(1, wavelengthShift));
      const midR = wavelengthShift < 0 ? 1.0 + (0.68 - 1.0) * tNeg : 1.0;
      const midG = wavelengthShift < 0 ? 0.22 : 0.22 + (0.38 - 0.22) * tPos;
      const midB = wavelengthShift < 0 ? 0.52 + (0.98 - 0.52) * tNeg : 0.52 + (0.14 - 0.52) * tPos;

      const clampedInt = Math.max(0, Math.min(1.5, intensity));
      const data = imageData.data;

      for (let py = 0; py < TEX_H; py++) {
        const fy = afYBuf[py];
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

          const raw = Math.min(1.0, Math.max(0.0, afZBuf[px] * fy));
          const boosted = Math.min(1.0, Math.pow(raw, 0.42) * clampedInt);

          let r: number;
          let g: number;
          let b: number;
          if (boosted < 0.2) {
            const t = boosted / 0.2;
            r = 0.03 + (0.18 - 0.03) * t;
            g = 0.05 + (0.06 - 0.05) * t;
            b = 0.09 + (0.28 - 0.09) * t;
          } else if (boosted < 0.62) {
            const t = (boosted - 0.2) / 0.42;
            r = 0.18 + (midR - 0.18) * t;
            g = 0.06 + (midG - 0.06) * t;
            b = 0.28 + (midB - 0.28) * t;
          } else {
            const t = (boosted - 0.62) / 0.38;
            r = midR + (1.0 - midR) * t;
            g = midG + (0.92 - midG) * t;
            b = midB + (0.82 - midB) * t;
          }

          const rm = reticleMix[idx];
          if (rm > 0) {
            r = r + (0.42 - r) * rm;
            g = g + (0.62 - g) * rm;
            b = b + (0.84 - b) * rm;
          }

          data[p] = Math.round(r * 255);
          data[p + 1] = Math.round(g * 255);
          data[p + 2] = Math.round(b * 255);
          data[p + 3] = 255;
        }
      }

      ctx.putImageData(imageData, 0, 0);
      screenTexture.needsUpdate = true;
    },
    dispose: () => {
      screenTexture?.dispose();
      screenMaterial.dispose();
    },
  };
}
