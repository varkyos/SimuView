import {
  C_ONE,
  C_ZERO,
  c,
  cAbs2,
  cAdd,
  cConj,
  cExpI,
  cMul,
  cScale,
  type Complex,
} from './complex';

export type JonesVector = [Complex, Complex];
export type JonesMatrix = [[Complex, Complex], [Complex, Complex]];

export interface StokesParameters {
  s0: number;
  s1: number;
  s2: number;
  s3: number;
  dop: number;
  azimuthDeg: number;
  ellipticityDeg: number;
}

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

export function jonesIdentity(): JonesMatrix {
  return [
    [C_ONE, C_ZERO],
    [C_ZERO, C_ONE],
  ];
}

export function jonesScalar(scalar: Complex): JonesMatrix {
  return [
    [scalar, C_ZERO],
    [C_ZERO, scalar],
  ];
}

export function jonesRotation(angleDeg: number): JonesMatrix {
  const rad = angleDeg * DEG2RAD;
  const cs = c(Math.cos(rad));
  const sn = c(Math.sin(rad));
  const msn = c(-Math.sin(rad));
  return [
    [cs, sn],
    [msn, cs],
  ];
}

export function jonesMulMat(A: JonesMatrix, B: JonesMatrix): JonesMatrix {
  return [
    [
      cAdd(cMul(A[0][0], B[0][0]), cMul(A[0][1], B[1][0])),
      cAdd(cMul(A[0][0], B[0][1]), cMul(A[0][1], B[1][1])),
    ],
    [
      cAdd(cMul(A[1][0], B[0][0]), cMul(A[1][1], B[1][0])),
      cAdd(cMul(A[1][0], B[0][1]), cMul(A[1][1], B[1][1])),
    ],
  ];
}

export function jonesApply(M: JonesMatrix, v: JonesVector): JonesVector {
  return [
    cAdd(cMul(M[0][0], v[0]), cMul(M[0][1], v[1])),
    cAdd(cMul(M[1][0], v[0]), cMul(M[1][1], v[1])),
  ];
}

export function jonesPower(v: JonesVector): number {
  return cAbs2(v[0]) + cAbs2(v[1]);
}

export function jonesFromLaser(
  sopAngleDeg: number,
  ellipticityDeg: number,
  _perDb = 30
): JonesVector {
  const az = sopAngleDeg * DEG2RAD;
  const el = Math.max(-45, Math.min(45, ellipticityDeg)) * DEG2RAD;
  const cosAz = Math.cos(az);
  const sinAz = Math.sin(az);
  const cosEl = Math.cos(el);
  const sinEl = Math.sin(el);
  const ex = c(cosAz * cosEl, -sinAz * sinEl);
  const ey = c(sinAz * cosEl, cosAz * sinEl);
  return [ex, ey];
}

export function jonesPolarizer(
  angleDeg: number,
  extinctionRatioDb = 40,
  insertionLossDb = 0
): JonesMatrix {
  const ampLoss = Math.pow(10, -Math.max(0, insertionLossDb) / 20);
  const leakAmp = Math.pow(10, -Math.max(0, extinctionRatioDb) / 20);
  const rad = angleDeg * DEG2RAD;
  const cs = Math.cos(rad);
  const sn = Math.sin(rad);
  const c2 = cs * cs;
  const s2 = sn * sn;
  const sc = cs * sn;
  return [
    [c(ampLoss * (c2 + leakAmp * s2)), c(ampLoss * sc * (1 - leakAmp))],
    [c(ampLoss * sc * (1 - leakAmp)), c(ampLoss * (s2 + leakAmp * c2))],
  ];
}

export function jonesWaveplate(
  retardanceDeg: number,
  fastAxisDeg: number,
  insertionLossDb = 0
): JonesMatrix {
  const ampLoss = Math.pow(10, -Math.max(0, insertionLossDb) / 20);
  const gamma = retardanceDeg * DEG2RAD;
  const retarder: JonesMatrix = [
    [c(ampLoss), C_ZERO],
    [C_ZERO, cScale(cExpI(-gamma), ampLoss)],
  ];
  const rPos = jonesRotation(fastAxisDeg);
  const rNeg = jonesRotation(-fastAxisDeg);
  return jonesMulMat(rNeg, jonesMulMat(retarder, rPos));
}

export function jonesMirror(reflectivity = 0.995, phaseShiftRad = Math.PI): JonesMatrix {
  const r = Math.sqrt(Math.max(0, Math.min(1, reflectivity)));
  const e = cExpI(phaseShiftRad);
  return [
    [cScale(e, r), C_ZERO],
    [C_ZERO, cScale(e, -r)],
  ];
}

export function jonesPbsTransmitted(insertionLossDb = 0.25): JonesMatrix {
  const amp = Math.pow(10, -Math.max(0, insertionLossDb) / 20);
  return [
    [c(amp), C_ZERO],
    [C_ZERO, c(amp * 0.01)],
  ];
}

export function jonesPbsReflected(insertionLossDb = 0.25): JonesMatrix {
  const amp = Math.pow(10, -Math.max(0, insertionLossDb) / 20);
  return [
    [c(amp * 0.01), C_ZERO],
    [C_ZERO, c(0, amp)],
  ];
}

export function jonesStokes(v: JonesVector): StokesParameters {
  const [ex, ey] = v;
  const s0 = cAbs2(ex) + cAbs2(ey);
  const s1 = cAbs2(ex) - cAbs2(ey);
  const cross = cMul(ex, cConj(ey));
  const s2 = 2 * cross.re;
  const s3 = -2 * cross.im;
  const safeS0 = Math.max(s0, 1e-18);
  const dop = Math.min(1, Math.hypot(s1, s2, s3) / safeS0);
  const azimuthDeg = 0.5 * Math.atan2(s2, s1) * RAD2DEG;
  const ellipticityDeg = 0.5 * Math.atan2(s3, Math.hypot(s1, s2)) * RAD2DEG;
  return { s0, s1, s2, s3, dop, azimuthDeg, ellipticityDeg };
}
