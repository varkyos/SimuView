import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  abs,
  attribute,
  clamp,
  cos,
  dot,
  exp,
  float,
  fract,
  max,
  mix,
  normalView,
  normalize,
  positionViewDirection,
  pow,
  select,
  sin,
  uniform,
  uv,
  vec3,
} from 'three/tsl';

export interface BeamMaterialOptions {
  /** 'core' for tight bright center, 'halo' for soft outer infrared corona */
  layer: 'core' | 'halo';
  /** Base wavefront propagation speed in world units per second */
  speed?: number;
  /** Spatial period between traveling wavefront pulses (world units) */
  wavelengthSpacing?: number;
  /** Hot IR core color */
  colorCore?: THREE.ColorRepresentation;
  /** 1550 nm infrared glow color */
  colorGlow?: THREE.ColorRepresentation;
}

export interface UberBeamUniforms {
  uTime: { value: number };
  uSpeed: { value: number };
  uPolarizerTrans: { value: number };
  uWavelengthShift: { value: number };
  uPowerScale: { value: number };
  uPolarizationAngle: { value: number };
}

export interface UberBeamMaterialHandle {
  material: MeshBasicNodeMaterial;
  uniforms: UberBeamUniforms;
  dispose: () => void;
}

export function createUberBeamMaterial(options: BeamMaterialOptions): UberBeamMaterialHandle {
  const {
    layer,
    speed = 11.5,
    wavelengthSpacing = 3.6,
    colorCore = 0xffe6f4,
    colorGlow = 0xff2b7a,
  } = options;

  const uTime = uniform(0);
  const uSpeed = uniform(speed);
  const uPolarizerTrans = uniform(1.0);
  const uWavelengthShift = uniform(0.0);
  const uPowerScale = uniform(1.0);
  const uPolarizationAngle = uniform(0.0);

  const uColorCore = uniform(new THREE.Color(colorCore));
  const uColorGlow = uniform(new THREE.Color(colorGlow));
  const isHalo = layer === 'halo';

  // Baked per-vertex attributes supporting arbitrary 0..64+ branched circuit segments
  const aArcPos = attribute('aArcPos', 'float');
  const aBaseIntensity = attribute('aBaseIntensity', 'float');
  const aPolarizerFlag = attribute('aPolarizerFlag', 'float');
  const aFreeSpacePol = attribute('aFreeSpacePol', 'float');
  const vUv = uv();

  // Dynamic GPU-side Malus modulation for segments downstream of a polarizer
  const segIntensity = aBaseIntensity.mul(
    select(aPolarizerFlag.greaterThan(0.5), uPolarizerTrans, float(1.0))
  );

  // Traveling wavefront phase moving along optical propagation direction (increasing arcPos)
  const travelPos = aArcPos.sub(uTime.mul(uSpeed));
  const phase = travelPos.div(float(wavelengthSpacing));

  // Primary Gaussian light pulse train
  const cellPrimary = fract(phase).sub(0.5);
  const pulsePrimary = exp(cellPrimary.mul(cellPrimary).mul(-28.0));

  // Secondary harmonic pulse for continuous luminous flow feel
  const cellSecondary = fract(phase.mul(2.0).add(0.35)).sub(0.5);
  const pulseSecondary = exp(cellSecondary.mul(cellSecondary).mul(-20.0)).mul(0.42);

  // Fine optical carrier shimmer
  const carrier = sin(travelPos.mul(5.2)).mul(0.5).add(0.5);

  // View-dependent cylindrical Fresnel glow (FrontSide tube reads as volumetric beam)
  const ndotv = max(dot(normalize(normalView), normalize(positionViewDirection)), 0.0);

  // C-band wavelength false-color shift:
  // -1.0 (1520 nm) cool crimson-violet -> 0.0 (1550 nm) IR magenta -> +1.0 (1580 nm) fiery red-orange
  const wl = clamp(uWavelengthShift, -1.0, 1.0);
  const absWl = abs(wl);
  const isCool = wl.lessThan(0.0);

  const coolGlow = vec3(0.74, 0.2, 1.0);
  const warmGlow = vec3(1.0, 0.25, 0.1);
  const coolCore = vec3(0.95, 0.8, 1.0);
  const warmCore = vec3(1.0, 0.9, 0.78);
  const baseFringe = vec3(1.0, 0.3, 0.22);
  const coolFringe = vec3(0.55, 0.26, 1.0);
  const warmFringe = vec3(1.0, 0.48, 0.08);

  const activeGlow = select(
    isCool,
    mix(uColorGlow, coolGlow, absWl),
    mix(uColorGlow, warmGlow, absWl)
  );
  const activeCore = select(
    isCool,
    mix(uColorCore, coolCore, absWl),
    mix(uColorCore, warmCore, absWl)
  );
  const activeFringe = select(
    isCool,
    mix(baseFringe, coolFringe, absWl),
    mix(baseFringe, warmFringe, absWl)
  );

  // Subtle polarization angle azimuthal shimmer on free-space post-polarizer beams
  const polWave = cos(vUv.y.mul(6.2831853).sub(uPolarizationAngle).mul(2.0)).mul(0.07).add(1.0);
  const polShimmer = select(aFreeSpacePol.greaterThan(0.5), polWave, float(1.0));

  // Power-scaled contrast boost
  const pulseBoost = mix(0.85, 1.25, clamp(uPowerScale.sub(0.35).div(1.25), 0.0, 1.0));

  const pulseCombined = pulsePrimary.mul(0.48).add(pulseSecondary.mul(0.16)).mul(pulseBoost);

  let energyNode;
  let colorNode;

  if (!isHalo) {
    const radialCore = pow(ndotv, 1.25);
    const waveMod = float(0.72).add(pulseCombined).add(carrier.mul(0.05));
    energyNode = radialCore.mul(waveMod).mul(polShimmer);

    const hotMix = clamp(radialCore.mul(0.65).add(pulsePrimary.mul(0.55)), 0.0, 1.0);
    colorNode = mix(activeGlow, activeCore, hotMix);
  } else {
    const radialHalo = pow(ndotv, 2.25);
    const haloWaveMod = float(0.28).add(
      pulsePrimary.mul(0.38).add(pulseSecondary.mul(0.14)).mul(pulseBoost)
    );
    energyNode = radialHalo.mul(haloWaveMod).mul(polShimmer);

    const fringeMix = clamp(float(1.0).sub(radialHalo.mul(1.15)), 0.0, 0.55);
    const baseHaloCol = mix(activeGlow, activeFringe, fringeMix);
    colorNode = mix(baseHaloCol, activeCore, pulsePrimary.mul(0.25));
  }

  const finalEnergy = energyNode.mul(segIntensity).mul(uPowerScale);

  const material = new MeshBasicNodeMaterial();
  material.transparent = true;
  material.depthWrite = false;
  material.blending = THREE.AdditiveBlending;
  material.side = THREE.FrontSide;
  material.toneMapped = false;
  material.colorNode = colorNode.mul(finalEnergy);
  material.opacityNode = select(finalEnergy.lessThan(0.002), float(0.0), float(1.0));

  const uniforms: UberBeamUniforms = {
    uTime,
    uSpeed,
    uPolarizerTrans,
    uWavelengthShift,
    uPowerScale,
    uPolarizationAngle,
  };

  return {
    material,
    uniforms,
    dispose: () => {
      material.dispose();
    },
  };
}
