/**
 * Canonical Photonic Compact Model Schema — SimuView Universal Physics Contract.
 *
 * Bridges Tier-1 wave-optics solvers (SimuView FDE/BPM/FDTD, Ansys Lumerical MODE/FDTD/INTERCONNECT,
 * Flexcompute Tidy3D, Touchstone .sNp) with Tier-2 system-level circuit & optical bench simulation
 * (`circuitSolver.ts` + `tflnOpa4x4.ts` + 3D VRC4 Far-Field screen).
 *
 * Every photonic simulation—regardless of whether it came from an in-browser solver or an external
 * 3D FDTD cluster—reduces to one of four canonical compact-model primitives:
 *   1. `s-matrix`       : Multi-port complex scattering matrix S_ij(lambda) (MMI, Y-branch, coupler)
 *   2. `mode-fde`       : Waveguide eigenmode dispersion n_eff(lambda), n_g, alpha, V_pi*L (WG, EO)
 *   3. `far-field`      : Emitter angular radiation pattern E_elem(theta) + upward efficiency + S11
 *   4. `coupling-sweep` : Multi-axis fiber-to-chip / transition loss table eta(dx, dy, gap_z, lambda)
 */
import { cAbs2, type Complex } from '../solver/complex';

export type CompactModelKind = 's-matrix' | 'mode-fde' | 'far-field' | 'coupling-sweep';

export type CompactModelSource =
  | 'simuview-fde'
  | 'simuview-bpm'
  | 'simuview-fdtd'
  | 'lumerical'
  | 'tidy3d'
  | 'touchstone'
  | 'csv'
  | 'canonical-json';

export type TflnBindingRole =
  | 'none'
  | 'mmi-1x2'
  | 'tfln-eo'
  | 'upper-wg'
  | 'buried-wg'
  | 'emitter-farfield';

export interface CompactModelDiagnostics {
  /** Max column power sum max_j sum_i |S_ij|^2 (passive devices satisfy <= 1.0 + tol). */
  maxPassivity?: number;
  isPassive?: boolean;
  /** Max reciprocity asymmetry max |S_ij - S_ji|. */
  maxReciprocityErr?: number;
  isReciprocal?: boolean;
  /** Insertion / excess loss at reference wavelength (1550 nm or band center) in dB. */
  lossAt1550Db?: number;
  /** Return loss -20*log10(|S11|) at reference wavelength in dB. */
  returnLossAt1550Db?: number;
  /** Split imbalance between output ports (for 3+ port splitters) in dB. */
  splitImbalanceDb?: number;
  /** 3-dB optical bandwidth (nm) or far-field 3-dB beamwidth (deg). */
  bandwidth3dB?: number;
  /** Peak emission angle (deg) for far-field patterns. */
  peakAngleDeg?: number;
  /** Optional parser/QA warnings displayed to the user. */
  warnings: string[];
}

export interface CompactModelBase {
  id: string;
  name: string;
  kind: CompactModelKind;
  source: CompactModelSource;
  /** Deterministic geometry+stack fingerprint for Tier-1 cache invalidation. */
  geometryHash?: string;
  /** Optional original filename or solver description. */
  originDetail?: string;
  wavelengthRangeNm: [number, number];
  diagnostics: CompactModelDiagnostics;
  createdAt: number;
}

/**
 * Multi-port complex scattering matrix at a single wavelength.
 * `matrix[row][col]` = S_{row+1, col+1} (output port `row` due to excitation on input port `col`).
 */
export interface SMatrixSample {
  wavelengthNm: number;
  matrix: Complex[][];
}

export interface SMatrixCompactModel extends CompactModelBase {
  kind: 's-matrix';
  portCount: number;
  /** Canonical port labels matching SimuView node ports, e.g. ['in', 'out-top', 'out-bot']. */
  portNames: string[];
  samples: SMatrixSample[];
}

export interface ModeFdeSample {
  wavelengthNm: number;
  nEff: number;
  nGroup?: number;
  dispersionPsNmKm?: number;
  lossDbPerCm?: number;
  teFraction?: number;
  effectiveAreaUm2?: number;
}

export interface ModeFdeCompactModel extends CompactModelBase {
  kind: 'mode-fde';
  polarization: 'TE' | 'TM' | 'hybrid';
  samples: ModeFdeSample[];
  /** Optional electro-optic metrics (from Laplace solver or external CHARGE/MODE/Tidy3D run). */
  eo?: {
    vPiL_Vcm: number;
    vPiVolts: number;
    shifterLengthMm: number;
    electrodeGapUm: number;
    gammaEo?: number;
    tflnConfinementPct?: number;
  };
  /** Optional fiber-to-chip overlap metrics at nominal alignment. */
  fiberOverlap?: {
    couplingLossDb: number;
    overlapPct: number;
    returnLossDb: number;
    fpMinLossDb: number;
    fpMaxLossDb: number;
    mfdUm: number;
  };
}

export interface FarFieldCompactModel extends CompactModelBase {
  kind: 'far-field';
  wavelengthNm: number;
  /** Raw angular samples in degrees (sorted ascending). */
  anglesDeg: number[];
  /** Normalized linear intensity |E(theta)|^2 in [0, 1] at each angle. */
  intensityLinear: number[];
  /** Resampled 121-point normalized intensity grid over [-60 deg, +60 deg] at 1 deg step. */
  pattern121: number[];
  /** Upward/forward emitter transmission efficiency (0..1) if provided. */
  transmissionLinear?: number;
  /** Emitter return loss |S11| in dB if provided. */
  returnLossDb?: number;
  /** Optional 2D emitter aperture width metadata (um). */
  emitterWidthUm?: number;
}

export interface CouplingSweepCompactModel extends CompactModelBase {
  kind: 'coupling-sweep';
  headers: string[];
  rows: number[][];
  axisColumns: string[];
  lossColumns: string[];
  /** Optional scalar nominal loss at zero offset (dB). */
  nominalLossDb?: number;
}

export type CanonicalCompactModel =
  | SMatrixCompactModel
  | ModeFdeCompactModel
  | FarFieldCompactModel
  | CouplingSweepCompactModel;

export type NodePhysicsBacking =
  | 'external-import'
  | 'maxwell-cached'
  | 'stale'
  | 'analytic';

export const CANONICAL_JSON_SCHEMA = 'simuview-compact-model/v1' as const;

/**
 * Resample an arbitrary angular far-field intensity curve (anglesDeg, intensityLinear)
 * onto SimuView's canonical 121-point [-60 deg, +60 deg] grid (1 deg spacing),
 * normalized to peak = 1.0.
 */
export function resampleFarFieldTo121(
  anglesDeg: number[],
  intensityLinear: number[],
): number[] {
  const out = new Array<number>(121).fill(0);
  if (anglesDeg.length === 0 || intensityLinear.length === 0) {
    // Fallback smooth cosine pattern
    for (let i = 0; i < 121; i += 1) {
      const rad = ((i - 60) * Math.PI) / 180;
      out[i] = Math.max(0.01, Math.cos(rad) ** 2);
    }
    return out;
  }

  const pairs = anglesDeg
    .map((deg, idx) => ({
      deg,
      val: Math.max(0, Number.isFinite(intensityLinear[idx]) ? intensityLinear[idx] : 0),
    }))
    .filter((p) => Number.isFinite(p.deg))
    .sort((a, b) => a.deg - b.deg);

  if (pairs.length === 0) return out.fill(1);

  let peak = 1e-12;
  for (let i = 0; i < 121; i += 1) {
    const targetDeg = -60 + i;
    let val = 0;
    if (targetDeg <= pairs[0].deg) {
      val = pairs[0].val;
    } else if (targetDeg >= pairs[pairs.length - 1].deg) {
      val = pairs[pairs.length - 1].val;
    } else {
      // Binary search bracketing interval
      let lo = 0;
      let hi = pairs.length - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (pairs[mid].deg <= targetDeg) lo = mid;
        else hi = mid;
      }
      const span = Math.max(1e-9, pairs[hi].deg - pairs[lo].deg);
      const t = (targetDeg - pairs[lo].deg) / span;
      val = pairs[lo].val * (1 - t) + pairs[hi].val * t;
    }
    out[i] = Math.max(0, val);
    if (out[i] > peak) peak = out[i];
  }

  for (let i = 0; i < 121; i += 1) {
    out[i] = out[i] / peak;
  }
  return out;
}

/**
 * Evaluate a multi-port S-matrix compact model at an arbitrary wavelength using
 * smooth phase-aware polar interpolation (magnitude + unwrapped phase) to avoid
 * destructive linear interpolation artifacts when phase wraps rapidly across wavelength.
 */
export function evaluateSMatrixAtWavelength(
  model: SMatrixCompactModel,
  wavelengthNm: number,
): Complex[][] {
  const n = model.portCount;
  const zeroMat = (): Complex[][] =>
    Array.from({ length: n }, () => Array.from({ length: n }, () => ({ re: 0, im: 0 })));

  const samples = model.samples;
  if (samples.length === 0) return zeroMat();
  if (samples.length === 1 || wavelengthNm <= samples[0].wavelengthNm) {
    return samples[0].matrix.map((row) => row.map((v) => ({ re: v.re, im: v.im })));
  }
  if (wavelengthNm >= samples[samples.length - 1].wavelengthNm) {
    return samples[samples.length - 1].matrix.map((row) => row.map((v) => ({ re: v.re, im: v.im })));
  }

  let lo = 0;
  let hi = samples.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].wavelengthNm <= wavelengthNm) lo = mid;
    else hi = mid;
  }

  const s0 = samples[lo];
  const s1 = samples[hi];
  const t = (wavelengthNm - s0.wavelengthNm) / Math.max(1e-9, s1.wavelengthNm - s0.wavelengthNm);

  const out = zeroMat();
  for (let r = 0; r < n; r += 1) {
    for (let c = 0; c < n; c += 1) {
      const a = s0.matrix[r]?.[c] ?? { re: 0, im: 0 };
      const b = s1.matrix[r]?.[c] ?? { re: 0, im: 0 };
      const magA = Math.hypot(a.re, a.im);
      const magB = Math.hypot(b.re, b.im);
      if (magA < 1e-7 || magB < 1e-7) {
        out[r][c] = {
          re: a.re * (1 - t) + b.re * t,
          im: a.im * (1 - t) + b.im * t,
        };
      } else {
        const angA = Math.atan2(a.im, a.re);
        let dAng = Math.atan2(b.im, b.re) - angA;
        if (dAng > Math.PI) dAng -= 2 * Math.PI;
        if (dAng < -Math.PI) dAng += 2 * Math.PI;
        const mag = magA * (1 - t) + magB * t;
        const ang = angA + dAng * t;
        out[r][c] = { re: mag * Math.cos(ang), im: mag * Math.sin(ang) };
      }
    }
  }
  return out;
}

/**
 * Evaluate a waveguide FDE compact model at any wavelength (linear interpolation across samples,
 * with automatic group-index first-order extrapolation when only a single wavelength was stored).
 */
export function evaluateModeFdeAtWavelength(
  model: ModeFdeCompactModel,
  wavelengthNm: number,
): {
  nEff: number;
  nGroup: number;
  lossDbPerCm: number;
  dispersionPsNmKm: number;
  vPiVolts?: number;
  vPiL_Vcm?: number;
} {
  const samples = model.samples;
  if (samples.length === 0) {
    return { nEff: 1.6, nGroup: 1.9, lossDbPerCm: 0.3, dispersionPsNmKm: 0 };
  }

  let nEff = samples[0].nEff;
  let nGroup = samples[0].nGroup ?? samples[0].nEff * 1.15;
  let lossDbPerCm = samples[0].lossDbPerCm ?? 0.3;
  let dispersionPsNmKm = samples[0].dispersionPsNmKm ?? 0;

  if (samples.length === 1) {
    // First-order Taylor expansion using group index: n_eff(lam) = n_eff0 - (n_g - n_eff0)*(lam - lam0)/lam0
    const s0 = samples[0];
    const dnDlam = -(nGroup - s0.nEff) / Math.max(200, s0.wavelengthNm);
    nEff = s0.nEff + dnDlam * (wavelengthNm - s0.wavelengthNm);
  } else if (wavelengthNm <= samples[0].wavelengthNm) {
    const s0 = samples[0];
    nEff = s0.nEff;
    nGroup = s0.nGroup ?? nEff * 1.15;
    lossDbPerCm = s0.lossDbPerCm ?? 0.3;
    dispersionPsNmKm = s0.dispersionPsNmKm ?? 0;
  } else if (wavelengthNm >= samples[samples.length - 1].wavelengthNm) {
    const sLast = samples[samples.length - 1];
    nEff = sLast.nEff;
    nGroup = sLast.nGroup ?? nEff * 1.15;
    lossDbPerCm = sLast.lossDbPerCm ?? 0.3;
    dispersionPsNmKm = sLast.dispersionPsNmKm ?? 0;
  } else {
    let lo = 0;
    let hi = samples.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (samples[mid].wavelengthNm <= wavelengthNm) lo = mid;
      else hi = mid;
    }
    const a = samples[lo];
    const b = samples[hi];
    const t = (wavelengthNm - a.wavelengthNm) / Math.max(1e-9, b.wavelengthNm - a.wavelengthNm);
    nEff = a.nEff * (1 - t) + b.nEff * t;
    const ngA = a.nGroup ?? nEff - wavelengthNm * ((b.nEff - a.nEff) / Math.max(1e-6, b.wavelengthNm - a.wavelengthNm));
    const ngB = b.nGroup ?? ngA;
    nGroup = ngA * (1 - t) + ngB * t;
    lossDbPerCm = (a.lossDbPerCm ?? 0.3) * (1 - t) + (b.lossDbPerCm ?? 0.3) * t;
    dispersionPsNmKm = (a.dispersionPsNmKm ?? 0) * (1 - t) + (b.dispersionPsNmKm ?? 0) * t;
  }

  return {
    nEff,
    nGroup,
    lossDbPerCm,
    dispersionPsNmKm,
    vPiVolts: model.eo?.vPiVolts,
    vPiL_Vcm: model.eo?.vPiL_Vcm,
  };
}

/**
 * Compute comprehensive QA diagnostics (passivity, reciprocity, loss, return loss,
 * split imbalance, and 3-dB bandwidth) for an S-matrix compact model.
 */
export function computeSMatrixDiagnostics(
  portCount: number,
  samples: SMatrixSample[],
  extraWarnings: string[] = [],
): CompactModelDiagnostics {
  const warnings = [...extraWarnings];
  if (samples.length === 0) {
    warnings.push('No valid wavelength samples found.');
    return { warnings };
  }

  let maxPassivity = 0;
  let maxReciprocityErr = 0;

  for (const s of samples) {
    for (let col = 0; col < portCount; col += 1) {
      let colPower = 0;
      for (let row = 0; row < portCount; row += 1) {
        const entry = s.matrix[row]?.[col] ?? { re: 0, im: 0 };
        colPower += cAbs2(entry);
        const trans = s.matrix[col]?.[row] ?? { re: 0, im: 0 };
        const diff = Math.hypot(entry.re - trans.re, entry.im - trans.im);
        if (diff > maxReciprocityErr) maxReciprocityErr = diff;
      }
      if (colPower > maxPassivity) maxPassivity = colPower;
    }
  }

  const isPassive = maxPassivity <= 1.02;
  const isReciprocal = maxReciprocityErr <= 0.03;
  if (!isPassive) {
    warnings.push(
      `Passivity check exceeded (max Σ|S_ij|² = ${maxPassivity.toFixed(3)} > 1.02). Check port normalization.`,
    );
  }

  // Reference sample closest to 1550 nm (or band center)
  const refTarget =
    samples[0].wavelengthNm <= 1550 && samples[samples.length - 1].wavelengthNm >= 1550
      ? 1550
      : 0.5 * (samples[0].wavelengthNm + samples[samples.length - 1].wavelengthNm);
  let refSample = samples[0];
  let bestDist = Infinity;
  for (const s of samples) {
    const d = Math.abs(s.wavelengthNm - refTarget);
    if (d < bestDist) {
      bestDist = d;
      refSample = s;
    }
  }

  // Compute total forward transmission from port 0 -> ports 1..N-1
  let totalThru = 0;
  for (let r = 1; r < portCount; r += 1) {
    totalThru += cAbs2(refSample.matrix[r]?.[0] ?? { re: 0, im: 0 });
  }
  if (portCount === 1) {
    totalThru = cAbs2(refSample.matrix[0]?.[0] ?? { re: 0, im: 0 });
  }
  const lossAt1550Db = -10 * Math.log10(Math.max(1e-6, totalThru));

  const s11Pow = cAbs2(refSample.matrix[0]?.[0] ?? { re: 0, im: 0 });
  const returnLossAt1550Db = s11Pow > 1e-9 ? -10 * Math.log10(s11Pow) : 60;

  let splitImbalanceDb: number | undefined;
  if (portCount >= 3) {
    const pTop = cAbs2(refSample.matrix[1]?.[0] ?? { re: 0, im: 0 });
    const pBot = cAbs2(refSample.matrix[2]?.[0] ?? { re: 0, im: 0 });
    if (pTop > 1e-8 && pBot > 1e-8) {
      splitImbalanceDb = Math.abs(10 * Math.log10(pTop / pBot));
    }
  }

  // Estimate 3-dB optical bandwidth if multi-wavelength
  let bandwidth3dB: number | undefined;
  if (samples.length >= 3) {
    const thrus = samples.map((s) => {
      let t = 0;
      for (let r = 1; r < portCount; r += 1) {
        t += cAbs2(s.matrix[r]?.[0] ?? { re: 0, im: 0 });
      }
      return t;
    });
    const peakThru = Math.max(...thrus);
    const halfPeak = peakThru * 0.5;
    let minLam = Infinity;
    let maxLam = -Infinity;
    for (let i = 0; i < samples.length; i += 1) {
      if (thrus[i] >= halfPeak) {
        minLam = Math.min(minLam, samples[i].wavelengthNm);
        maxLam = Math.max(maxLam, samples[i].wavelengthNm);
      }
    }
    if (maxLam > minLam) {
      bandwidth3dB = maxLam - minLam;
    }
  }

  return {
    maxPassivity,
    isPassive,
    maxReciprocityErr,
    isReciprocal,
    lossAt1550Db,
    returnLossAt1550Db,
    splitImbalanceDb,
    bandwidth3dB,
    warnings,
  };
}

/**
 * Compute QA diagnostics for a Far-Field angular radiation pattern.
 */
export function computeFarFieldDiagnostics(
  pattern121: number[],
  transmissionLinear?: number,
  returnLossDb?: number,
  extraWarnings: string[] = [],
): CompactModelDiagnostics {
  let peakIdx = 60;
  let peakVal = -1;
  for (let i = 0; i < pattern121.length; i += 1) {
    if (pattern121[i] > peakVal) {
      peakVal = pattern121[i];
      peakIdx = i;
    }
  }
  const peakAngleDeg = peakIdx - 60;
  let left = peakIdx;
  while (left > 0 && pattern121[left] >= 0.5) left -= 1;
  let right = peakIdx;
  while (right < pattern121.length - 1 && pattern121[right] >= 0.5) right += 1;
  const bw3dB = Math.max(1, right - left);

  return {
    peakAngleDeg,
    bandwidth3dB: bw3dB,
    lossAt1550Db:
      transmissionLinear !== undefined
        ? -10 * Math.log10(Math.max(1e-5, transmissionLinear))
        : undefined,
    returnLossAt1550Db: returnLossDb,
    warnings: [...extraWarnings],
  };
}
