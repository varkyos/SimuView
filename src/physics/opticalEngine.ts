import type { CircuitSolverResult } from './solver/circuitSolver';
import {
  createDefaultTflnOpaConfig,
  evaluateTflnFarField2D,
  solveTflnOpa4x4,
} from './tflnOpa4x4';
import type {
  GratingLobeInfo,
  LightSegmentId,
  OpaMetrics,
  OpticalParams,
  OpticalTelemetry,
} from '../types/optics';

/** Minimum polarizer transmission floor for finite dBm math (-50 dB extinction). */
const POLARIZER_TRANSMISSION_FLOOR = 1e-5;

/** Linear power floor (mW) when converting to dBm (-120 dBm). */
const POWER_MW_DBM_FLOOR = 1e-12;

/** Maximum number of radiated lobes (main lobe + grating lobes) returned for 3D rendering. */
const MAX_VISIBLE_LOBES = 9;

/** Projection cone limit in direction-cosine space: sin^2(az) + sin^2(el) < 0.72 (~58°). */
const PROJECTION_CONE_SIN2_LIMIT = 0.72;

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

export const DEFAULT_OPTICAL_PARAMS: OpticalParams = {
  outputMode: 'opa',
  physicsMode: 'realistic',
  laserPowerMw: 10.0,
  wavelengthNm: 1550.0,
  laserMode: 'TEM00',
  laserLinewidthMhz: 0.1,
  polarizerAngleDeg: 0,
  alignmentDxUm: 0,
  alignmentDyUm: 0,
  alignmentGapZUm: 0,
  phaseShiftRad: 0,
  opaTopology: 'linear',
  opaArchitecture: 'generic-ula',
  opaEmissionMode: 'end-fire',
  tflnConfig: createDefaultTflnOpaConfig(),
  emitterCountZ: 16,
  emitterCountY: 8,
  emitterPitchUm: 1.55,
  steerAzimuthDeg: 12,
  steerElevationDeg: 0,
  scanMode: 'manual',
  showLobeShell: true,
  showPhaseFronts: true,
};

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function clampInt(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, Math.round(value)));
}

function deg2rad(deg: number): number {
  return deg * DEG_TO_RAD;
}

function rad2deg(rad: number): number {
  return rad * RAD_TO_DEG;
}

export function mwToDbm(powerMw: number): number {
  return 10 * Math.log10(Math.max(powerMw, POWER_MW_DBM_FLOOR));
}

/**
 * Exact normalized 1D Uniform Linear Array (ULA) analytical array factor:
 *   |AF(theta)| = |sin(N * psi / 2) / (N * sin(psi / 2))|
 * where psi = (2 * pi * d / lambda) * sin(theta) - phaseStepRad.
 * Returns 1.0 cleanly at the L'Hopital singularity |sin(psi / 2)| < 1e-6.
 */
export function evaluateArrayFactor1D(
  n: number,
  pitchUm: number,
  wavelengthUm: number,
  sinTheta: number,
  phaseStepRad: number,
): number {
  const count = Math.max(1, Math.round(n));
  if (count <= 1) return 1.0;

  const safeWavelength = Math.max(wavelengthUm, 1e-6);
  const psi = ((2 * Math.PI * pitchUm) / safeWavelength) * sinTheta - phaseStepRad;
  const halfPsi = 0.5 * psi;
  const denom = Math.sin(halfPsi);

  if (Math.abs(denom) < 1e-6) {
    return 1.0;
  }

  const af = Math.abs(Math.sin(count * halfPsi) / (count * denom));
  return clamp(af, 0, 1);
}

/**
 * Evaluates the normalized theoretical far-field intensity |AF_z(thetaZ) * AF_y(thetaY)|^2 * elementEnvelope
 * in [0, 1] for the configured 1D Linear or 2D Planar Optical Phased Array.
 */
export function evaluateOpaFarField(
  params: OpticalParams,
  thetaZRad: number,
  thetaYRad: number,
): number {
  if (params.opaArchitecture === 'tfln-4x4') {
    const tfln = solveTflnOpa4x4(params, Math.max(0.01, params.laserPowerMw));
    return evaluateTflnFarField2D(tfln, params.wavelengthNm, thetaZRad, thetaYRad);
  }
  const is2D = params.opaTopology === '2d';
  const effectiveCountZ = clampInt(params.emitterCountZ, 2, is2D ? 16 : 64);
  const effectiveCountY = is2D ? clampInt(params.emitterCountY, 2, 16) : 1;
  const wavelengthUm = clamp(params.wavelengthNm, 1000, 2000) / 1000;
  const pitchUm = clamp(params.emitterPitchUm, 0.5, 5.0);

  const steerAzRad = deg2rad(clamp(params.steerAzimuthDeg, -45, 45));
  const steerElRad = is2D ? deg2rad(clamp(params.steerElevationDeg, -35, 35)) : 0;

  const kPitch = (2 * Math.PI * pitchUm) / wavelengthUm;
  const phaseStepZRad = kPitch * Math.sin(steerAzRad);
  const phaseStepYRad = is2D ? kPitch * Math.sin(steerElRad) : 0;

  const afZ = evaluateArrayFactor1D(
    effectiveCountZ,
    pitchUm,
    wavelengthUm,
    Math.sin(thetaZRad),
    phaseStepZRad,
  );

  const afY = is2D
    ? evaluateArrayFactor1D(
        effectiveCountY,
        pitchUm,
        wavelengthUm,
        Math.sin(thetaYRad),
        phaseStepYRad,
      )
    : 1.0;

  const cosZ = Math.max(0, Math.cos(thetaZRad));
  let elementEnvelope: number;
  if (is2D) {
    const cosY = Math.max(0, Math.cos(thetaYRad));
    elementEnvelope = cosZ * cosY;
  } else {
    // Realistic wide vertical diffraction envelope for 1D end-fire linear array
    const verticalArg = clamp(thetaYRad * 0.85, -Math.PI * 0.5, Math.PI * 0.5);
    const cosVert = Math.cos(verticalArg);
    elementEnvelope = cosZ * cosVert * cosVert;
  }

  const afProd = afZ * afY;
  return clamp(afProd * afProd * elementEnvelope, 0, 1);
}

function computeOpaMetrics(params: OpticalParams, chipInputPowerMw: number): OpaMetrics {
  const isTfln = params.opaArchitecture === 'tfln-4x4';
  const is2D = isTfln || params.opaTopology === '2d';
  const effectiveCountZ = isTfln ? 4 : clampInt(params.emitterCountZ, 2, is2D ? 16 : 64);
  const effectiveCountY = isTfln ? 4 : is2D ? clampInt(params.emitterCountY, 2, 16) : 1;
  const totalEmitters = effectiveCountZ * effectiveCountY;

  const wavelengthUm = clamp(params.wavelengthNm, 1000, 2000) / 1000;
  const pitchUm = clamp(params.emitterPitchUm, 0.5, 5.0);
  const pitchLambdaRatio = pitchUm / wavelengthUm;

  const steerAzDeg = clamp(params.steerAzimuthDeg, -45, 45);
  const steerElDeg = is2D ? clamp(params.steerElevationDeg, -35, 35) : 0;
  const steerAzRad = deg2rad(steerAzDeg);
  const steerElRad = deg2rad(steerElDeg);

  const sinSteerAz = Math.sin(steerAzRad);
  const sinSteerEl = is2D ? Math.sin(steerElRad) : 0;

  const phaseStepZRad = (2 * Math.PI * pitchLambdaRatio) * sinSteerAz;
  const phaseStepYRad = is2D ? (2 * Math.PI * pitchLambdaRatio) * sinSteerEl : 0;

  // Aliasing-free condition: no grating lobes enter visible space across steering angle
  const maxAbsSinSteer = is2D
    ? Math.max(Math.abs(sinSteerAz), Math.abs(sinSteerEl))
    : Math.abs(sinSteerAz);
  const isAliasingFree = pitchUm <= wavelengthUm / (1 + maxAbsSinSteer);

  // Theoretical diffraction-limited FWHM beamwidths (0.886 * lambda / (N * d * cos(theta)))
  const fwhmAzimuthDeg = rad2deg(
    (0.886 * wavelengthUm) /
      Math.max(effectiveCountZ * pitchUm * Math.cos(steerAzRad), 0.1),
  );
  const fwhmElevationDeg = is2D
    ? rad2deg(
        (0.886 * wavelengthUm) /
          Math.max(effectiveCountY * pitchUm * Math.cos(steerElRad), 0.1),
      )
    : 65.0;

  // Grating-lobe-free field of view: 2 * arcsin(lambda / (2 * d))
  const fovArg = wavelengthUm / (2 * pitchUm);
  const gratingLobeFreeFovDeg =
    fovArg >= 1 ? 180.0 : 2 * rad2deg(Math.asin(fovArg));

  // Ideal theoretical array directivity (dBi)
  const directivityDbi =
    10 * Math.log10(totalEmitters * Math.min(2 * pitchLambdaRatio, 2));

  // Enumerate main lobe (0, 0) + visible grating lobes within projection cone sin^2(az) + sin^2(el) < 0.72
  const lambdaOverPitch = wavelengthUm / pitchUm;
  const maxOrderZ = Math.max(2, Math.ceil((1 + Math.abs(sinSteerAz)) * pitchLambdaRatio));
  const minOrderY = is2D ? -2 : 0;
  const maxOrderY = is2D ? 2 : 0;

  const gratingLobes: GratingLobeInfo[] = [];
  for (let mZ = -maxOrderZ; mZ <= maxOrderZ; mZ += 1) {
    const sinAz = sinSteerAz + mZ * lambdaOverPitch;
    const sinAzSq = sinAz * sinAz;
    if (sinAzSq >= PROJECTION_CONE_SIN2_LIMIT) continue;

    for (let mY = minOrderY; mY <= maxOrderY; mY += 1) {
      const sinEl = is2D ? sinSteerEl + mY * lambdaOverPitch : 0;
      if (sinAzSq + sinEl * sinEl >= PROJECTION_CONE_SIN2_LIMIT) continue;

      const azRad = Math.asin(sinAz);
      const elRad = Math.asin(sinEl);
      gratingLobes.push({
        orderZ: mZ === 0 ? 0 : mZ,
        orderY: mY === 0 ? 0 : mY,
        azimuthDeg: rad2deg(azRad),
        elevationDeg: rad2deg(elRad),
        relativePower: Math.max(0, Math.cos(azRad) * Math.cos(elRad)),
      });
    }
  }

  gratingLobes.sort((a, b) => {
    const aMain = a.orderZ === 0 && a.orderY === 0 ? 1 : 0;
    const bMain = b.orderZ === 0 && b.orderY === 0 ? 1 : 0;
    if (aMain !== bMain) return bMain - aMain;
    if (Math.abs(b.relativePower - a.relativePower) > 1e-6) {
      return b.relativePower - a.relativePower;
    }
    return (
      Math.abs(a.orderZ) +
      Math.abs(a.orderY) -
      (Math.abs(b.orderZ) + Math.abs(b.orderY))
    );
  });

  const tfln = isTfln ? solveTflnOpa4x4(params, chipInputPowerMw) : undefined;

  return {
    effectiveCountZ,
    effectiveCountY,
    totalEmitters,
    pitchLambdaRatio,
    isAliasingFree,
    phaseStepZRad,
    phaseStepYRad,
    fwhmAzimuthDeg,
    fwhmElevationDeg,
    gratingLobeFreeFovDeg,
    directivityDbi: tfln
      ? directivityDbi + 10 * Math.log10(Math.max(0.05, tfln.strehlRatio))
      : directivityDbi,
    gratingLobes: gratingLobes.slice(0, MAX_VISIBLE_LOBES),
    tfln,
  };
}

/**
 * Purely theoretically perfect, 100% lossless optical propagation & PIC-OPA physics engine.
 * - 0 dB insertion loss across all waveguide/coupling stages.
 * - Ideal Malus's law polarization transmission: cos^2(polarizerAngleDeg).
 * - Exact analytical 1D/2D Optical Phased Array far-field metrics & grating lobe solver.
 */
export function computeOpticalTelemetry(
  params: OpticalParams,
  solverResult?: CircuitSolverResult
): OpticalTelemetry {
  const laserPowerMw = Math.max(
    0,
    Number.isFinite(params.laserPowerMw)
      ? params.laserPowerMw
      : DEFAULT_OPTICAL_PARAMS.laserPowerMw,
  );

  const polRad = deg2rad(params.polarizerAngleDeg);
  const cosPol = Math.cos(polRad);
  const rawMalus = cosPol * cosPol;
  const isExtinguished = rawMalus <= POLARIZER_TRANSMISSION_FLOOR;
  const polarizerTransmission =
    solverResult?.polarizerTransmission ?? Math.max(POLARIZER_TRANSMISSION_FLOOR, rawMalus);

  const isOpaMode = params.outputMode === 'opa';
  const laserOff = laserPowerMw <= 0;

  const pLaser = laserPowerMw;
  const pAfterPolarizer = pLaser * polarizerTransmission;
  const pOutputBranch = isOpaMode ? 0 : pAfterPolarizer;

  const segmentPowerMw: Record<LightSegmentId, number> = {
    laserToPort: pLaser,
    inputFiber: pAfterPolarizer,
    waveguide: pAfterPolarizer,
    outputFiber: pOutputBranch,
    portToDetector: pOutputBranch,
  };

  const segmentPowerDbm: Record<LightSegmentId, number> = {
    laserToPort: mwToDbm(segmentPowerMw.laserToPort),
    inputFiber: mwToDbm(segmentPowerMw.inputFiber),
    waveguide: mwToDbm(segmentPowerMw.waveguide),
    outputFiber: mwToDbm(segmentPowerMw.outputFiber),
    portToDetector: mwToDbm(segmentPowerMw.portToDetector),
  };

  const downstreamIntensity =
    laserOff || isExtinguished ? 0 : clamp(polarizerTransmission, 0, 1);

  const segmentIntensities: Record<LightSegmentId, number> = {
    laserToPort: laserOff ? 0 : 1.0,
    inputFiber: downstreamIntensity,
    waveguide: downstreamIntensity,
    outputFiber: isOpaMode ? 0 : downstreamIntensity,
    portToDetector: isOpaMode ? 0 : downstreamIntensity,
  };

  const detectedPowerMw = solverResult ? solverResult.primaryDetectorPowerMw : pAfterPolarizer;
  const detectedPowerDbm = solverResult ? solverResult.primaryDetectorPowerDbm : mwToDbm(detectedPowerMw);
  const opa = computeOpaMetrics(params, detectedPowerMw);

  return {
    segmentIntensities,
    segmentPowerMw,
    segmentPowerDbm,
    polarizerTransmission,
    detectedPowerMw,
    detectedPowerDbm,
    opa,
    solverResult,
    waterfall: solverResult?.waterfall,
  };
}
