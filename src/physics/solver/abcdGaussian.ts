import type { OpticalGlassType, SpatialModeType } from '../primitives';
import { c, cDiv, cMul, type Complex } from './complex';

export type ABCDMatrix = [[number, number], [number, number]];

export function refractiveIndex(glass: OpticalGlassType, wavelengthNm: number): number {
  const lamUm = Math.max(0.4, wavelengthNm / 1000);
  const l2 = lamUm * lamUm;
  switch (glass) {
    case 'N-BK7': {
      const n2 =
        1 +
        (1.03961212 * l2) / (l2 - 0.00600069867) +
        (0.231792344 * l2) / (l2 - 0.0200179144) +
        (1.01046945 * l2) / (l2 - 103.560653);
      return Math.sqrt(Math.max(1, n2));
    }
    case 'FusedSilica': {
      const n2 =
        1 +
        (0.6961663 * l2) / (l2 - 0.0684043 * 0.0684043) +
        (0.4079426 * l2) / (l2 - 0.1162414 * 0.1162414) +
        (0.8974794 * l2) / (l2 - 9.896161 * 9.896161);
      return Math.sqrt(Math.max(1, n2));
    }
    case 'Si':
      return 3.476 - 0.04 * (lamUm - 1.55);
    case 'SiN':
      return 1.985 - 0.015 * (lamUm - 1.55);
    case 'Air':
    default:
      return 1.00027;
  }
}

export function abcdFreeSpace(distanceMm: number): ABCDMatrix {
  return [
    [1, distanceMm],
    [0, 1],
  ];
}

export function abcdThinLens(focalLengthMm: number): ABCDMatrix {
  const safeF = Math.abs(focalLengthMm) < 1e-3 ? 1e-3 : focalLengthMm;
  return [
    [1, 0],
    [-1 / safeF, 1],
  ];
}

export function abcdMul(A: ABCDMatrix, B: ABCDMatrix): ABCDMatrix {
  return [
    [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
    [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
  ];
}

export function abcdApplyQ(M: ABCDMatrix, q: Complex): Complex {
  const num = c(M[0][0] * q.re + M[0][1], M[0][0] * q.im);
  const den = c(M[1][0] * q.re + M[1][1], M[1][0] * q.im);
  return cDiv(num, den);
}

export function createWaistQ(waistMm: number, wavelengthNm: number, m2 = 1.0): Complex {
  const lamMm = Math.max(1e-5, wavelengthNm * 1e-6);
  const zR = (Math.PI * waistMm * waistMm) / (Math.max(1, m2) * lamMm);
  return c(0, zR);
}

export function beamRadiusFromQ(q: Complex, wavelengthNm: number, m2 = 1.0): number {
  const lamMm = Math.max(1e-5, wavelengthNm * 1e-6);
  const invQ = cDiv(c(1, 0), q);
  const imagNeg = Math.max(1e-12, -invQ.im);
  return Math.sqrt((Math.max(1, m2) * lamMm) / (Math.PI * imagNeg));
}

export function sampleGaussianProfileMm(
  qStart: Complex,
  lengthMm: number,
  wavelengthNm: number,
  m2 = 1.0,
  steps = 12
): number[] {
  const out: number[] = [];
  const count = Math.max(2, steps);
  for (let i = 0; i < count; i += 1) {
    const z = (i / (count - 1)) * lengthMm;
    const qz = abcdApplyQ(abcdFreeSpace(z), qStart);
    out.push(beamRadiusFromQ(qz, wavelengthNm, m2));
  }
  return out;
}

export function apertureClippingTransmission(beamRadiusMm: number, apertureMm: number): number {
  if (apertureMm <= 0 || beamRadiusMm <= 0) return 1.0;
  const a = apertureMm * 0.5;
  return Math.max(1e-6, Math.min(1, 1 - Math.exp((-2 * a * a) / (beamRadiusMm * beamRadiusMm))));
}

/**
 * Analytic 2D Gaussian mode-overlap coupling efficiency with lateral offset (dx, dy),
 * axial gap (gapZ), angular tilt (tiltMrad), mode mismatch, and Fresnel reflection.
 */
export function analyticGaussianCouplingEfficiency(params: {
  w1Um: number;
  w2Um: number;
  wavelengthNm: number;
  dxUm?: number;
  dyUm?: number;
  gapZUm?: number;
  tiltMrad?: number;
  nMedium?: number;
  nFacet?: number;
  arCoated?: boolean;
}): { efficiency: number; lossDb: number; fresnelReflectivity: number } {
  const w1 = Math.max(0.2, params.w1Um);
  const w2 = Math.max(0.2, params.w2Um);
  const lamUm = Math.max(0.4, params.wavelengthNm / 1000);
  const dx = params.dxUm ?? 0;
  const dy = params.dyUm ?? 0;
  const dz = Math.max(0, params.gapZUm ?? 0);
  const tiltRad = (params.tiltMrad ?? 0) * 1e-3;
  const nMed = Math.max(1.0, params.nMedium ?? 1.0);
  const nFac = Math.max(1.0, params.nFacet ?? 1.46);

  const wSum2 = w1 * w1 + w2 * w2;
  const diffTerm = (lamUm * dz) / (Math.PI * nMed);
  const overlapBase = (4 * w1 * w1 * w2 * w2) / (wSum2 * wSum2 + diffTerm * diffTerm);
  const lateralFactor = Math.exp((-2 * (dx * dx + dy * dy)) / wSum2);
  const tiltArg = (Math.PI * nMed * w1 * w2 * tiltRad) / lamUm;
  const tiltFactor = Math.exp((-2 * tiltArg * tiltArg) / wSum2);

  const rFresnel = params.arCoated
    ? 0.002
    : Math.pow((nFac - nMed) / (nFac + nMed), 2);
  const eff = Math.max(1e-6, Math.min(1, overlapBase * lateralFactor * tiltFactor * (1 - rFresnel)));
  return {
    efficiency: eff,
    lossDb: -10 * Math.log10(eff),
    fresnelReflectivity: rFresnel,
  };
}

/**
 * Evaluate normalized transverse intensity |E(x,y)|^2 in [0, 1] for 2D Beam Profiler.
 */
export function evaluateTransverseModeIntensity(
  mode: SpatialModeType,
  xMm: number,
  yMm: number,
  wMm: number
): number {
  const w = Math.max(0.02, wMm);
  const u = (Math.SQRT2 * xMm) / w;
  const v = (Math.SQRT2 * yMm) / w;
  const gauss = Math.exp(-(u * u + v * v));

  switch (mode) {
    case 'HG10': {
      const h1 = 2 * u;
      return Math.min(1, (h1 * h1 * gauss) / 1.4715);
    }
    case 'HG01': {
      const h1 = 2 * v;
      return Math.min(1, (h1 * h1 * gauss) / 1.4715);
    }
    case 'HG11': {
      const h1 = 2 * u * (2 * v);
      return Math.min(1, (h1 * h1 * gauss) / 2.165);
    }
    case 'LG01': {
      const r2 = u * u + v * v;
      return Math.min(1, r2 * gauss * Math.E);
    }
    case 'TEM00':
    default:
      return gauss;
  }
}

export function complexQMultiply(a: Complex, b: Complex): Complex {
  return cMul(a, b);
}
