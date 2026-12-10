import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  abs,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  fract,
  length,
  max,
  min,
  mix,
  normalView,
  normalize,
  positionLocal,
  positionViewDirection,
  pow,
  select,
  sin,
  smoothstep,
  tan,
  uniform,
  uv,
  varying,
  vec3,
} from 'three/tsl';
import { OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import type { GpuQualityMode, OpticalParams, OpticalTelemetry } from '../../types/optics';

const LOBE_POOL_SIZE = 9;
const DEG2RAD = Math.PI / 180;

interface SteeredBeamHandle {
  mesh: THREE.Mesh<THREE.BufferGeometry, MeshBasicNodeMaterial>;
  material: MeshBasicNodeMaterial;
  uTime: { value: number };
  uEndPoint: { value: THREE.Vector3 };
  uSpreadZ: { value: number };
  uSpreadY: { value: number };
  uRelativePower: { value: number };
  uIsGratingLobe: { value: number };
  uWavelengthShift: { value: number };
  uPowerScale: { value: number };
  uPolarizerTransmission: { value: number };
  uClipScreenX: { value: number };
}

interface LobeShellHandle {
  mesh: THREE.Mesh<THREE.BufferGeometry, MeshBasicNodeMaterial>;
  material: MeshBasicNodeMaterial;
  uTime: { value: number };
  uCountZ: { value: number };
  uCountY: { value: number };
  uIs2D: { value: number };
  uPitchOverLambda: { value: number };
  uPhaseStepZ: { value: number };
  uPhaseStepY: { value: number };
  uWavelengthShift: { value: number };
  uPowerScale: { value: number };
  uOpacity: { value: number };
}

interface PhaseFrontHandle {
  mesh: THREE.Mesh<THREE.PlaneGeometry, MeshBasicNodeMaterial>;
  material: MeshBasicNodeMaterial;
  uTime: { value: number };
  uSteerAzRad: { value: number };
  uEmitterCount: { value: number };
  uWavelengthShift: { value: number };
  uPowerScale: { value: number };
  uOpacity: { value: number };
}

function createUnitBeamGeometry(): THREE.BufferGeometry {
  const radialSegs = 12;
  const lengthSegs = 8;
  const vertCount = (lengthSegs + 1) * (radialSegs + 1);
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  let ptr = 0;
  for (let i = 0; i <= lengthSegs; i += 1) {
    const u = i / lengthSegs;
    for (let j = 0; j <= radialSegs; j += 1) {
      const phi = (j / radialSegs) * Math.PI * 2;
      const sinP = Math.sin(phi);
      const cosP = Math.cos(phi);
      positions[ptr] = u;
      positions[ptr + 1] = sinP;
      positions[ptr + 2] = cosP;

      normals[ptr] = 0;
      normals[ptr + 1] = sinP;
      normals[ptr + 2] = cosP;
      ptr += 3;
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < lengthSegs; i += 1) {
    for (let j = 0; j < radialSegs; j += 1) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setIndex(indices);
  return geo;
}

function createLobeShellGeometry(): THREE.BufferGeometry {
  const segsAz = 36;
  const segsEl = 28;
  const maxAzRad = 65 * DEG2RAD;
  const maxElRad = 50 * DEG2RAD;

  const vertCount = (segsAz + 1) * (segsEl + 1);
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  let pPtr = 0;
  let uvPtr = 0;

  for (let iy = 0; iy <= segsEl; iy += 1) {
    const v = iy / segsEl;
    const el = (v * 2 - 1) * maxElRad;
    const cosEl = Math.cos(el);
    const sinEl = Math.sin(el);

    for (let ix = 0; ix <= segsAz; ix += 1) {
      const u = ix / segsAz;
      const az = (u * 2 - 1) * maxAzRad;
      const nx = cosEl * Math.cos(az);
      const ny = sinEl;
      const nz = cosEl * Math.sin(az);

      positions[pPtr] = nx;
      positions[pPtr + 1] = ny;
      positions[pPtr + 2] = nz;

      normals[pPtr] = nx;
      normals[pPtr + 1] = ny;
      normals[pPtr + 2] = nz;
      pPtr += 3;

      uvs[uvPtr++] = az;
      uvs[uvPtr++] = el;
    }
  }

  const stride = segsAz + 1;
  for (let iy = 0; iy < segsEl; iy += 1) {
    for (let ix = 0; ix < segsAz; ix += 1) {
      const a = iy * stride + ix;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

// ---------------------------------------------------------------------------
// 1. Volumetric Steered Main Lobe + Grating Lobe Beam (TSL NodeMaterial)
// ---------------------------------------------------------------------------
function createSteeredBeamHandle(
  sharedGeo: THREE.BufferGeometry,
  index: number,
  screenDistance: number
): SteeredBeamHandle {
  const uTime = uniform(0);
  const uSpeed = uniform(11.5);
  const uEndPoint = uniform(new THREE.Vector3(screenDistance, 0, 0));
  const uSpreadZ = uniform(0.6);
  const uSpreadY = uniform(4.5);
  const uRelativePower = uniform(index === 0 ? 1.0 : 0.0);
  const uIsGratingLobe = uniform(index === 0 ? 0.0 : 1.0);
  const uWavelengthShift = uniform(0.0);
  const uPowerScale = uniform(1.0);
  const uPolarizerTransmission = uniform(1.0);
  const uClipScreenX = uniform(screenDistance);

  // Vertex displacement: positionLocal encodes (u, sinPhi, cosPhi)
  const uCoord = positionLocal.x;
  const sinPhi = positionLocal.y;
  const cosPhi = positionLocal.z;

  const totalLen = max(length(uEndPoint), 0.001);
  const dir = uEndPoint.div(totalLen);
  const right = normalize(cross(vec3(0.0, 1.0, 0.0), dir));
  const up = normalize(cross(dir, right));

  const rz = mix(0.09, uSpreadZ, uCoord);
  const ry = mix(0.055, uSpreadY, uCoord);

  const displacedPos = uEndPoint
    .mul(uCoord)
    .add(right.mul(cosPhi.mul(rz)))
    .add(up.mul(sinPhi.mul(ry)));

  const vU = varying(uCoord);
  const vDist = varying(uCoord.mul(totalLen));
  const vLocalX = varying(displacedPos.x);

  // Fragment shading
  const effPower = uRelativePower.mul(uPolarizerTransmission);
  const ndotv = abs(dot(normalize(normalView), normalize(positionViewDirection)));
  const radial = pow(ndotv, 1.65);

  const travel = vDist.sub(uTime.mul(uSpeed));
  const cell = fract(travel.div(3.6)).sub(0.5);
  const pulse = exp(cell.mul(cell).mul(-22.0));
  const fineWave = sin(travel.mul(4.8)).mul(0.5).add(0.5);

  const entryFade = smoothstep(0.0, 0.45, vDist);
  const screenClip = float(1.0).sub(
    smoothstep(uClipScreenX.sub(0.45), uClipScreenX.add(0.06), vLocalX)
  );
  const rangeFalloff = mix(1.0, 0.52, vU);

  const wl = clamp(uWavelengthShift, -1.0, 1.0);
  const absWl = abs(wl);
  const isCool = wl.lessThan(0.0);

  const baseMain = vec3(1.0, 0.18, 0.48);
  const coolMain = vec3(0.72, 0.22, 1.0);
  const warmMain = vec3(1.0, 0.28, 0.1);
  const mainGlow = select(
    isCool,
    mix(baseMain, coolMain, absWl),
    mix(baseMain, warmMain, absWl)
  );
  const hotCore = vec3(1.0, 0.88, 0.95);
  const gratingTint = select(isCool, vec3(0.32, 0.82, 1.0), vec3(0.95, 0.42, 0.88));
  const baseColor = mix(mainGlow, gratingTint, uIsGratingLobe.mul(0.52));

  const waveMod = float(0.42).add(pulse.mul(0.5)).add(fineWave.mul(0.1));
  const energy = radial
    .mul(waveMod)
    .mul(entryFade)
    .mul(screenClip)
    .mul(rangeFalloff)
    .mul(effPower)
    .mul(uPowerScale);

  const coreMix = clamp(radial.mul(0.55).add(pulse.mul(0.35)), 0.0, 1.0).mul(
    float(1.0).sub(uIsGratingLobe.mul(0.55))
  );
  const color = mix(baseColor, hotCore, coreMix);
  const intensityScale = mix(0.62, 0.42, uIsGratingLobe);
  const finalIntensity = energy.mul(intensityScale);

  const material = new MeshBasicNodeMaterial();
  material.transparent = true;
  material.depthWrite = false;
  material.blending = THREE.AdditiveBlending;
  material.side = THREE.FrontSide;
  material.toneMapped = false;
  material.positionNode = displacedPos;
  material.colorNode = color.mul(finalIntensity);
  material.opacityNode = select(finalIntensity.lessThan(0.002), float(0.0), float(1.0));

  const mesh = new THREE.Mesh(sharedGeo, material);
  mesh.name = `opa-steered-lobe-${index}`;
  mesh.visible = index === 0;
  mesh.renderOrder = index === 0 ? 14 : 13;
  mesh.frustumCulled = false;
  mesh.matrixAutoUpdate = false;
  mesh.updateMatrix();

  return {
    mesh,
    material,
    uTime,
    uEndPoint,
    uSpreadZ,
    uSpreadY,
    uRelativePower,
    uIsGratingLobe,
    uWavelengthShift,
    uPowerScale,
    uPolarizerTransmission,
    uClipScreenX,
  };
}

// ---------------------------------------------------------------------------
// 2. 3D Holographic Far-Field Radiation Lobe Shell (100% GPU Vertex Shader TSL!)
// ---------------------------------------------------------------------------
function createLobeShellHandle(): LobeShellHandle {
  const uTime = uniform(0);
  const uCountZ = uniform(16);
  const uCountY = uniform(1);
  const uIs2D = uniform(0);
  const uPitchOverLambda = uniform(1.0);
  const uPhaseStepZ = uniform(0);
  const uPhaseStepY = uniform(0);
  const uWavelengthShift = uniform(0);
  const uPowerScale = uniform(1.0);
  const uOpacity = uniform(0.85);

  const vUv = uv();
  const az = vUv.x;
  const el = vUv.y;

  const sinAz = sin(az);
  const sinEl = sin(el);
  const cosAz = cos(az);
  const cosEl = cos(el);

  // Analytical 1D Array Factor along Z
  const halfPsiZ = float(3.14159265)
    .mul(uPitchOverLambda)
    .mul(sinAz)
    .sub(uPhaseStepZ.mul(0.5));
  const denomZ = sin(halfPsiZ);
  const safeDenomZ = select(abs(denomZ).lessThan(0.0002), float(1.0), denomZ);
  const afZ = select(
    abs(denomZ).lessThan(0.0002),
    float(1.0),
    abs(sin(uCountZ.mul(halfPsiZ)).div(uCountZ.mul(safeDenomZ)))
  );

  // Analytical 1D Array Factor along Y (or wide vertical diffraction envelope in 1D mode)
  const halfPsiY = float(3.14159265)
    .mul(uPitchOverLambda)
    .mul(sinEl)
    .sub(uPhaseStepY.mul(0.5));
  const denomY = sin(halfPsiY);
  const safeDenomY = select(abs(denomY).lessThan(0.0002), float(1.0), denomY);
  const afY2D = select(
    abs(denomY).lessThan(0.0002),
    float(1.0),
    abs(sin(uCountY.mul(halfPsiY)).div(uCountY.mul(safeDenomY)))
  );
  const afY1D = max(cos(el.mul(0.85)), 0.0);
  const afY = select(uIs2D.greaterThan(0.5), afY2D, afY1D);

  const envelope = max(cos(az.mul(0.45)).mul(cos(el.mul(0.45))), 0.0);
  const af = clamp(afZ.mul(afY).mul(envelope), 0.0, 1.0);
  const r = float(0.65).add(pow(af, 0.65).mul(4.4));

  const dir = vec3(cosEl.mul(cosAz), sinEl, cosEl.mul(sinAz));
  const displacedPos = dir.mul(r);

  const vAf = varying(af);
  const vAz = varying(az);
  const vEl = varying(el);

  // Holographic contour isolines + Fresnel rim glow
  const ndotv = abs(dot(normalize(normalView), normalize(positionViewDirection)));
  const fresnel = pow(float(1.0).sub(ndotv), 1.8);

  const contour = smoothstep(0.84, 0.98, abs(sin(vAf.mul(25.1327))));
  const azGrid = smoothstep(0.94, 0.995, abs(cos(vAz.mul(6.0))));
  const elGrid = smoothstep(0.94, 0.995, abs(cos(vEl.mul(6.0))));
  const grid = max(azGrid, elGrid).mul(0.25);

  const scan = sin(vAf.mul(18.0).sub(uTime.mul(4.5))).mul(0.1).add(0.9);

  const wl = clamp(uWavelengthShift, -1.0, 1.0);
  const absWl = abs(wl);
  const isCool = wl.lessThan(0.0);
  const cyanBase = vec3(0.14, 0.78, 0.98);
  const peakBase = select(
    isCool,
    mix(vec3(1.0, 0.24, 0.62), vec3(0.75, 0.3, 1.0), absWl),
    mix(vec3(1.0, 0.24, 0.62), vec3(1.0, 0.38, 0.14), absWl)
  );
  const hotTip = vec3(1.0, 0.92, 0.98);

  const col1 = mix(cyanBase, peakBase, smoothstep(0.12, 0.72, vAf));
  const color = mix(col1, hotTip, smoothstep(0.72, 0.98, vAf));

  const edgeAz = float(1.0).sub(smoothstep(0.92, 1.13, abs(vAz)));
  const edgeEl = float(1.0).sub(smoothstep(0.7, 0.87, abs(vEl)));
  const boundaryFade = edgeAz.mul(edgeEl);

  const baseFill = float(0.05).add(pow(vAf, 0.95).mul(0.36));
  const energy = baseFill
    .add(contour.mul(0.24))
    .add(fresnel.mul(0.28))
    .add(grid)
    .mul(scan)
    .mul(boundaryFade)
    .mul(uOpacity)
    .mul(min(uPowerScale, 1.35));

  const material = new MeshBasicNodeMaterial();
  material.transparent = true;
  material.depthWrite = false;
  material.blending = THREE.AdditiveBlending;
  material.side = THREE.DoubleSide;
  material.toneMapped = false;
  material.positionNode = displacedPos;
  material.colorNode = color.mul(energy);
  material.opacityNode = select(energy.lessThan(0.002), float(0.0), float(1.0));

  const geo = createLobeShellGeometry();
  const mesh = new THREE.Mesh(geo, material);
  mesh.name = 'opa-radiation-lobe-shell';
  mesh.renderOrder = 12;
  mesh.frustumCulled = false;
  mesh.matrixAutoUpdate = false;
  mesh.updateMatrix();

  return {
    mesh,
    material,
    uTime,
    uCountZ,
    uCountY,
    uIs2D,
    uPitchOverLambda,
    uPhaseStepZ,
    uPhaseStepY,
    uWavelengthShift,
    uPowerScale,
    uOpacity,
  };
}

// ---------------------------------------------------------------------------
// 3. Near-Field Coherent Huygens Phase Wavefronts (TSL NodeMaterial)
// ---------------------------------------------------------------------------
function createPhaseFrontHandle(): PhaseFrontHandle {
  const uTime = uniform(0);
  const uSpeed = uniform(11.5);
  const uSteerAzRad = uniform(0);
  const uEmitterCount = uniform(16);
  const uWavelengthShift = uniform(0);
  const uPowerScale = uniform(1.0);
  const uOpacity = uniform(1.0);

  const vUv = uv();
  const x = mix(0.05, 3.8, vUv.x);
  const z = mix(-2.2, 2.2, vUv.y);

  const k = float(11.5);
  const omegaT = uTime.mul(uSpeed).mul(1.15);

  const cosAz = cos(uSteerAzRad);
  const sinAz = sin(uSteerAzRad);

  // Coherent steered planar wavefront tilted to uSteerAzRad
  const planePhase = k.mul(x.mul(cosAz).add(z.mul(sinAz))).sub(omegaT);
  const planeCrest = pow(max(cos(planePhase).mul(0.5).add(0.5), 0.0), 3.8);

  // Near-field discrete emitter wavelet interference modulation right in front of the +X facet
  const emitterFreq = clamp(uEmitterCount, 2.0, 24.0).mul(1.45);
  const nearRipple = cos(z.mul(emitterFreq)).mul(0.35).add(0.65);
  const rApprox = length(vec3(x, float(0.0), z));
  const huygensArc = pow(
    max(cos(k.mul(rApprox).add(k.mul(z).mul(sinAz)).sub(omegaT)).mul(0.5).add(0.5), 0.0),
    3.2
  );
  const farBlend = smoothstep(0.25, 1.55, x);
  const waveField = mix(huygensArc.mul(nearRipple), planeCrest, farBlend);

  // Smooth elliptical + steered-beam envelope (zero hard box edges)
  const envX = smoothstep(0.05, 0.3, x).mul(float(1.0).sub(smoothstep(2.3, 3.8, x)));
  const steeredCenterZ = x.mul(tan(uSteerAzRad));
  const zDelta = z.sub(steeredCenterZ).div(float(0.85).add(x.mul(0.45)));
  const beamEnvelopeZ = exp(zDelta.mul(zDelta).negate());
  const edgeZ = float(1.0).sub(smoothstep(1.65, 2.2, abs(z)));

  const wl = clamp(uWavelengthShift, -1.0, 1.0);
  const absWl = abs(wl);
  const isCool = wl.lessThan(0.0);
  const waveCyan = vec3(0.22, 0.88, 1.0);
  const waveIr = select(
    isCool,
    mix(vec3(1.0, 0.28, 0.65), vec3(0.75, 0.3, 1.0), absWl),
    mix(vec3(1.0, 0.28, 0.65), vec3(1.0, 0.38, 0.14), absWl)
  );

  const color = mix(waveCyan, waveIr, clamp(waveField.mul(0.85), 0.0, 1.0));
  const alpha = waveField
    .mul(envX)
    .mul(edgeZ)
    .mul(float(0.28).add(beamEnvelopeZ.mul(0.72)))
    .mul(0.65)
    .mul(uOpacity)
    .mul(min(uPowerScale, 1.3));

  const material = new MeshBasicNodeMaterial();
  material.transparent = true;
  material.depthWrite = false;
  material.blending = THREE.AdditiveBlending;
  material.side = THREE.DoubleSide;
  material.toneMapped = false;
  material.colorNode = color.mul(alpha);
  material.opacityNode = select(alpha.lessThan(0.004), float(0.0), float(1.0));

  const phaseGeo = new THREE.PlaneGeometry(3.75, 4.4, 1, 1);
  phaseGeo.rotateX(-Math.PI / 2);
  phaseGeo.translate(1.925, 0, 0);

  const mesh = new THREE.Mesh(phaseGeo, material);
  mesh.name = 'opa-nearfield-phase-fronts';
  mesh.renderOrder = 15;
  mesh.frustumCulled = false;

  return {
    mesh,
    material,
    uTime,
    uSteerAzRad,
    uEmitterCount,
    uWavelengthShift,
    uPowerScale,
    uOpacity,
  };
}

export class OpaBeamSystem {
  public readonly group: THREE.Group;

  private readonly sharedBeamGeo: THREE.BufferGeometry;
  private readonly beamHandles: SteeredBeamHandle[] = [];
  private readonly lobeShell: LobeShellHandle;
  private readonly phaseFront: PhaseFrontHandle;

  private screenDistance: number;
  private endFireOrigin: THREE.Vector3;
  private chipCenter: THREE.Vector3;
  private anchorRotationY = 0;
  private lastEmissionMode: string | null = null;
  private enabledForCircuit = true;
  private maxActiveLobes = LOBE_POOL_SIZE;

  private elapsedTime = 0;
  private isPlaying = true;
  private flowSpeed = 1.0;

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'opa-beam-system';
    this.endFireOrigin = new THREE.Vector3(POSITIONS.chipHalfLength, OPTICAL_AXIS_Y, 0);
    this.chipCenter = new THREE.Vector3(POSITIONS.chipCenter, OPTICAL_AXIS_Y, 0);
    // Default anchor at the PIC-OPA's +X emitting facet (parallel to -X entry plane)
    this.group.position.copy(this.endFireOrigin);
    this.group.rotation.order = 'YXZ';

    this.screenDistance = POSITIONS.opaScreenX - POSITIONS.chipHalfLength;

    // 1. Pre-allocated pool of 9 volumetric steered main + grating lobe beams
    this.sharedBeamGeo = createUnitBeamGeometry();
    for (let i = 0; i < LOBE_POOL_SIZE; i += 1) {
      const handle = createSteeredBeamHandle(this.sharedBeamGeo, i, this.screenDistance);
      this.beamHandles.push(handle);
      this.group.add(handle.mesh);
    }

    // 2. 3D Holographic Far-Field Radiation Lobe Shell (1 draw call, GPU vertex shader!)
    this.lobeShell = createLobeShellHandle();
    this.group.add(this.lobeShell.mesh);

    // 3. Near-Field Coherent Phase Wavefronts (1 draw call, x in [1.85, 5.6])
    this.phaseFront = createPhaseFrontHandle();
    this.group.add(this.phaseFront.mesh);
  }

  /**
   * Dynamically repositions & orients the entire OPA radiation system to any
   * imported PIC-OPA chip's emitting facet (or upward surface grating center) and clips at screenDistance.
   */
  public setAnchor(
    origin: THREE.Vector3,
    rotationY: number,
    screenDistance: number,
    chipCenter?: THREE.Vector3,
  ): void {
    this.endFireOrigin.copy(origin);
    this.anchorRotationY = rotationY;
    this.screenDistance = Math.max(screenDistance, 2.0);
    if (chipCenter) {
      this.chipCenter.copy(chipCenter);
    } else {
      const cosR = Math.cos(rotationY);
      const sinR = Math.sin(rotationY);
      this.chipCenter.set(
        origin.x - cosR * POSITIONS.chipHalfLength,
        origin.y,
        origin.z + sinR * POSITIONS.chipHalfLength,
      );
    }
    this.lastEmissionMode = null;
    this.group.position.copy(origin);
    this.group.rotation.set(0, rotationY, 0, 'YXZ');

    for (let i = 0; i < LOBE_POOL_SIZE; i += 1) {
      this.beamHandles[i].uClipScreenX.value = this.screenDistance;
    }
  }

  public setEnabledForCircuit(enabled: boolean): void {
    this.enabledForCircuit = enabled;
    if (!enabled) {
      this.group.visible = false;
    }
  }

  public setVisible(visible: boolean): void {
    this.group.visible = visible && this.enabledForCircuit;
  }

  public setPlaying(playing: boolean): void {
    this.isPlaying = playing;
  }

  public setFlowSpeed(speed: number): void {
    this.flowSpeed = Math.max(0, speed);
  }

  public setQualityMode(mode: GpuQualityMode): void {
    this.maxActiveLobes = mode === 'low' ? 3 : LOBE_POOL_SIZE;
    for (let i = this.maxActiveLobes; i < LOBE_POOL_SIZE; i += 1) {
      this.beamHandles[i].mesh.visible = false;
    }
  }

  public applyOpticalState(params: OpticalParams, telemetry: OpticalTelemetry): void {
    const isOpa = this.enabledForCircuit && params.outputMode === 'opa';
    this.group.visible = isOpa;
    if (!isOpa) {
      return;
    }

    const isUpward = params.opaEmissionMode === 'surface-grating';
    const is2D = params.opaArchitecture === 'tfln-4x4' || params.opaTopology === '2d';
    const activeScreenDist = isUpward
      ? POSITIONS.opaOverheadScreenHeightY
      : this.screenDistance;
    const endFireYOffset = !isUpward && is2D ? -0.185 : 0;

    const anchorKey = `${params.opaEmissionMode}|${is2D ? '2d' : '1d'}`;
    if (anchorKey !== this.lastEmissionMode) {
      this.lastEmissionMode = anchorKey;
      if (isUpward) {
        const cosR = Math.cos(this.anchorRotationY);
        const sinR = Math.sin(this.anchorRotationY);
        this.group.position.set(
          this.chipCenter.x + cosR * POSITIONS.opaSurfaceCenterOffsetX,
          this.chipCenter.y + 0.06,
          this.chipCenter.z - sinR * POSITIONS.opaSurfaceCenterOffsetX,
        );
        // Rotate local +X boresight straight up (+Y), preserving chip yaw around world Y
        this.group.rotation.set(0, this.anchorRotationY, Math.PI / 2, 'YXZ');
      } else {
        this.group.position.set(
          this.endFireOrigin.x,
          this.endFireOrigin.y + endFireYOffset,
          this.endFireOrigin.z,
        );
        this.group.rotation.set(0, this.anchorRotationY, 0, 'YXZ');
      }
      for (let i = 0; i < LOBE_POOL_SIZE; i += 1) {
        this.beamHandles[i].uClipScreenX.value = activeScreenDist;
      }
    }

    const opa = telemetry.opa;
    const wavelengthShift = THREE.MathUtils.clamp((params.wavelengthNm - 1550) / 30, -1, 1);
    const powerScale = THREE.MathUtils.clamp(
      0.35 + Math.sqrt(Math.max(params.laserPowerMw, 0.1) / 10) * 0.65,
      0.35,
      1.6
    );
    const polTx = THREE.MathUtils.clamp(telemetry.polarizerTransmission, 0, 1);

    const fwhmAzRad = Math.max(opa.fwhmAzimuthDeg, 0.4) * DEG2RAD;
    const fwhmElRad = Math.max(opa.fwhmElevationDeg, 0.4) * DEG2RAD;
    const spreadZ = THREE.MathUtils.clamp(
      activeScreenDist * Math.tan(fwhmAzRad * 0.68),
      0.16,
      isUpward ? 3.8 : 4.6
    );
    const spreadY = is2D
      ? THREE.MathUtils.clamp(activeScreenDist * Math.tan(fwhmElRad * 0.68), 0.16, isUpward ? 3.6 : 4.4)
      : isUpward
        ? 3.85
        : 4.75;

    const halfW = isUpward
      ? (POSITIONS.opaOverheadScreenWidth - 0.5) * 0.5
      : (POSITIONS.opaScreenWidth - 0.6) * 0.5;
    const halfH = isUpward
      ? (POSITIONS.opaOverheadScreenDepth - 0.5) * 0.5
      : (POSITIONS.opaScreenHeight - 0.6) * 0.5;
    const lobes = opa.gratingLobes;

    // 1. Update pre-allocated pool of 9 steered main + grating lobe beams
    for (let i = 0; i < LOBE_POOL_SIZE; i += 1) {
      const h = this.beamHandles[i];
      if (i >= lobes.length || i >= this.maxActiveLobes || polTx <= 0.002) {
        h.mesh.visible = false;
        continue;
      }

      const lobe = lobes[i];
      const isMain = lobe.orderZ === 0 && lobe.orderY === 0;

      // Match the calibrated ±50° Azimuth × ±40° Elevation mapping of the 3D Far-Field Screen
      const hitZ = THREE.MathUtils.clamp((lobe.azimuthDeg / 50.0) * halfW, -halfW, halfW);
      const hitY = THREE.MathUtils.clamp((lobe.elevationDeg / 40.0) * halfH, -halfH, halfH);

      h.mesh.visible = true;
      h.uEndPoint.value.set(activeScreenDist, hitY - endFireYOffset, hitZ);
      h.uSpreadZ.value = spreadZ;
      h.uSpreadY.value = spreadY;
      h.uRelativePower.value = isMain
        ? 1.0
        : THREE.MathUtils.clamp(lobe.relativePower * 0.78, 0.12, 0.85);
      h.uIsGratingLobe.value = isMain ? 0.0 : 1.0;
      h.uWavelengthShift.value = wavelengthShift;
      h.uPowerScale.value = powerScale;
      h.uPolarizerTransmission.value = polTx;
    }

    // 2. Update 3D Holographic Far-Field Radiation Lobe Shell
    this.lobeShell.mesh.visible = params.showLobeShell && polTx > 0.002;
    if (this.lobeShell.mesh.visible) {
      this.lobeShell.uCountZ.value = opa.effectiveCountZ;
      this.lobeShell.uCountY.value = opa.effectiveCountY;
      this.lobeShell.uIs2D.value = is2D ? 1.0 : 0.0;
      this.lobeShell.uPitchOverLambda.value = opa.pitchLambdaRatio;
      this.lobeShell.uPhaseStepZ.value = opa.phaseStepZRad;
      this.lobeShell.uPhaseStepY.value = opa.phaseStepYRad;
      this.lobeShell.uWavelengthShift.value = wavelengthShift;
      this.lobeShell.uPowerScale.value = powerScale;
      this.lobeShell.uOpacity.value = 0.88 * polTx;
    }

    // 3. Update Near-Field Coherent Phase Wavefronts
    this.phaseFront.mesh.visible = params.showPhaseFronts && polTx > 0.002;
    if (this.phaseFront.mesh.visible) {
      this.phaseFront.uSteerAzRad.value = params.steerAzimuthDeg * DEG2RAD;
      this.phaseFront.uEmitterCount.value = opa.effectiveCountZ;
      this.phaseFront.uWavelengthShift.value = wavelengthShift;
      this.phaseFront.uPowerScale.value = powerScale;
      this.phaseFront.uOpacity.value = polTx;
      this.phaseFront.mesh.rotation.z = is2D ? params.steerElevationDeg * DEG2RAD : 0;
    }
  }

  public update(deltaSeconds: number): void {
    if (!this.group.visible || !this.isPlaying) {
      return;
    }

    const clampedDelta = Math.min(Math.max(deltaSeconds, 0), 0.1);
    this.elapsedTime += clampedDelta * this.flowSpeed;

    for (let i = 0; i < LOBE_POOL_SIZE; i += 1) {
      if (this.beamHandles[i].mesh.visible) {
        this.beamHandles[i].uTime.value = this.elapsedTime;
      }
    }

    if (this.lobeShell.mesh.visible) {
      this.lobeShell.uTime.value = this.elapsedTime;
    }

    if (this.phaseFront.mesh.visible) {
      this.phaseFront.uTime.value = this.elapsedTime;
    }
  }

  public dispose(): void {
    this.sharedBeamGeo.dispose();
    for (const h of this.beamHandles) {
      h.material.dispose();
    }
    this.lobeShell.mesh.geometry.dispose();
    this.lobeShell.material.dispose();
    this.phaseFront.mesh.geometry.dispose();
    this.phaseFront.material.dispose();
  }
}
