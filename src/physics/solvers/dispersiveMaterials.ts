/**
 * Dispersive Drude-Lorentz Auxiliary Differential Equation (ADE) Optical Models
 * for CMOS Refractory TiN Heaters and Gold (Au) Coplanar Electrodes.
 *
 * Implements the single-Drude + single-Lorentz complex relative permittivity:
 *
 *   eps_r(omega) = eps_inf
 *                - omega_p^2 / (omega^2 + i * gamma_D * omega)
 *                + delta_eps_L * omega_L^2 / (omega_L^2 - omega^2 - i * Gamma_L * omega)
 *
 * And derives the unconditionally stable semi-implicit (trapezoidal/bilinear)
 * ADE FDTD time-domain update coefficients in normalized Maxwell units
 * (H_tilde = eta_0 * H, J_hat = (dt / eps_0) * J, P_hat = P / eps_0):
 *
 *   E^{n+1} = Ca * E^n + Cb * (curl H_tilde - kD * JD^{n-1/2} - aL * JL^{n-1/2} + cL * PL^n)
 *   JD^{n+1/2} = kD * JD^{n-1/2} + betaD * (E^{n+1} + E^n)
 *   JL^{n+1/2} = aL * JL^{n-1/2} - cL * PL^n + betaL * (E^{n+1} + E^n)
 *   PL^{n+1}   = PL^n + JL^{n+1/2}
 *
 * References:
 *  - Gold (Au): Rakic et al., Appl. Opt. 37, 5271 (1998) / Johnson & Christy, PRB 6, 4370 (1972)
 *  - TiN: Naik et al., Opt. Mater. Express 2, 478 (2012) / Patsalas et al., Mater. Sci. Eng. R (2018)
 */

export type DispersiveMetalKind = 'none' | 'tin-heater' | 'au-electrodes' | 'tin-and-au';

export type DispersiveMaterialId = 0 | 1 | 2; // 0 = dielectric, 1 = TiN, 2 = Au

export const MAT_ID_DIELECTRIC: DispersiveMaterialId = 0;
export const MAT_ID_TIN: DispersiveMaterialId = 1;
export const MAT_ID_AU: DispersiveMaterialId = 2;

export interface DrudeLorentzParams {
  id: 1 | 2;
  name: string;
  shortLabel: string;
  citation: string;
  /** High-frequency background permittivity eps_inf */
  epsInf: number;
  /** Drude plasma angular frequency omega_p (rad/s) */
  omegaP: number;
  /** Drude collision/damping rate gamma_D (rad/s) */
  gammaD: number;
  /** Interband Lorentz oscillator strength delta_eps_L */
  deltaEpsL: number;
  /** Lorentz resonant angular frequency omega_L (rad/s) */
  omegaL: number;
  /** Lorentz damping linewidth Gamma_L (rad/s) */
  gammaL: number;
}

/**
 * Published NIR / C-band Drude + 1-Pole Lorentz parameters.
 * At lambda = 1550 nm:
 *  - TiN: eps ~ -26.9 + 28.3i  -> n ~ 2.46, k ~ 5.75  (sputtered CMOS refractory TiN heater)
 *  - Au:  eps ~ -111.4 + 9.82i -> n ~ 0.46, k ~ 10.57 (evaporated Au traveling-wave electrodes)
 */
export const DISPERSIVE_METALS: Record<'tin' | 'au', DrudeLorentzParams> = {
  tin: {
    id: MAT_ID_TIN,
    name: 'Titanium Nitride (TiN Heater)',
    shortLabel: 'TiN',
    citation: 'Naik et al. (2012) / Patsalas Drude-Lorentz',
    epsInf: 3.85,
    omegaP: 9.2e15,
    gammaD: 9.5e14,
    deltaEpsL: 4.6,
    omegaL: 5.45e15,
    gammaL: 2.4e15,
  },
  au: {
    id: MAT_ID_AU,
    name: 'Gold (Au Coplanar Electrodes)',
    shortLabel: 'Au',
    citation: 'Johnson & Christy (1972) / Rakic Drude-Lorentz',
    epsInf: 5.9673,
    omegaP: 1.328e16,
    gammaD: 1.0e14,
    deltaEpsL: 1.09,
    omegaL: 4.084e15,
    gammaL: 6.58e14,
  },
};

export interface ComplexOpticalConstants {
  wavelengthNm: number;
  epsReal: number;
  epsImag: number;
  n: number;
  k: number;
  /** Normal-incidence air-to-metal Fresnel power reflectance |r|^2 in [0, 1] */
  normalReflectanceAir: number;
  /** Optical skin depth delta = lambda / (4 * pi * k) in nanometers */
  skinDepthNm: number;
}

const C0_M_PER_S = 2.99792458e8;

/**
 * Evaluates exact complex permittivity eps(lambda) = eps' + i*eps'' and
 * complex refractive index n_tilde = n + i*k from the Drude-Lorentz dispersion equation.
 */
export function evaluateDrudeLorentz(
  metal: DrudeLorentzParams,
  wavelengthNm: number,
): ComplexOpticalConstants {
  const lamM = Math.max(200e-9, wavelengthNm * 1e-9);
  const omega = (2 * Math.PI * C0_M_PER_S) / lamM;

  // Drude term: -omega_p^2 / (omega^2 + i * gamma_D * omega)
  //           = -omega_p^2 * (omega^2 - i * gamma_D * omega) / (omega^4 + gamma_D^2 * omega^2)
  const w2 = omega * omega;
  const dDenom = w2 * w2 + metal.gammaD * metal.gammaD * w2;
  const wp2 = metal.omegaP * metal.omegaP;
  const drudeRe = -(wp2 * w2) / dDenom;
  const drudeIm = (wp2 * metal.gammaD * omega) / dDenom;

  // Lorentz term: delta_eps_L * omega_L^2 / ((omega_L^2 - omega^2) - i * Gamma_L * omega)
  const wl2 = metal.omegaL * metal.omegaL;
  const diff = wl2 - w2;
  const damp = metal.gammaL * omega;
  const lDenom = diff * diff + damp * damp;
  const lNum = metal.deltaEpsL * wl2;
  const lorRe = (lNum * diff) / lDenom;
  const lorIm = (lNum * damp) / lDenom;

  const epsReal = metal.epsInf + drudeRe + lorRe;
  const epsImag = drudeIm + lorIm;

  const epsAbs = Math.hypot(epsReal, epsImag);
  const n = Math.sqrt(Math.max(0, 0.5 * (epsAbs + epsReal)));
  const k = Math.sqrt(Math.max(0, 0.5 * (epsAbs - epsReal)));

  // Normal incidence reflectance from air (n0 = 1): R = ((1-n)^2 + k^2) / ((1+n)^2 + k^2)
  const rNum = (1 - n) * (1 - n) + k * k;
  const rDen = (1 + n) * (1 + n) + k * k;
  const normalReflectanceAir = rDen > 1e-12 ? rNum / rDen : 0;

  const skinDepthNm = k > 1e-6 ? wavelengthNm / (4 * Math.PI * k) : 1e6;

  return {
    wavelengthNm,
    epsReal,
    epsImag,
    n,
    k,
    normalReflectanceAir,
    skinDepthNm,
  };
}

export interface AdeTimeCoeffs {
  epsInf: number;
  kD: number;
  betaD: number;
  aL: number;
  cL: number;
  betaL: number;
  /** Effective denominator eps_inf + betaD + betaL for fillFraction = 1 */
  epsEff: number;
  ca: number;
  cb: number;
}

/**
 * Computes unconditionally stable semi-implicit Drude-Lorentz ADE FDTD coefficients
 * for a given timestep `dtSec` and subpixel metal fill fraction `fillFraction` in (0, 1].
 */
export function computeAdeCoefficients(
  metal: DrudeLorentzParams,
  dtSec: number,
  fillFraction = 1.0,
  hostEpsR = 2.085,
): AdeTimeCoeffs {
  const f = Math.max(0, Math.min(1, fillFraction));
  const wpDt = metal.omegaP * dtSec;
  const gDDt = metal.gammaD * dtSec;
  const wLDt = metal.omegaL * dtSec;
  const gLDt = metal.gammaL * dtSec;

  // Semi-implicit Drude
  const dDrude = 1 + 0.5 * gDDt;
  const kD = (1 - 0.5 * gDDt) / dDrude;
  const betaD = f * ((0.5 * wpDt * wpDt) / dDrude);

  // Bilinear / trapezoidal semi-implicit Lorentz
  const wLDt2 = wLDt * wLDt;
  const dLor = 1 + 0.5 * gLDt + 0.25 * wLDt2;
  const nLor = 1 - 0.5 * gLDt + 0.25 * wLDt2;
  const aL = nLor / dLor;
  const cL = wLDt2 / dLor;
  const betaL = f * ((0.5 * metal.deltaEpsL * wLDt2) / dLor);

  // Subpixel-mixed background permittivity
  const epsInf = (1 - f) * hostEpsR + f * metal.epsInf;
  const epsEff = epsInf + betaD + betaL;
  const ca = (epsInf - betaD - betaL) / epsEff;
  const cb = 1.0 / epsEff;

  return {
    epsInf,
    kD,
    betaD,
    aL,
    cL,
    betaL,
    epsEff,
    ca,
    cb,
  };
}

/**
 * Computes the uniform wavelength array across a C-band sweep window.
 */
export function buildCbandWavelengths(
  minNm = 1520,
  maxNm = 1580,
  count = 13,
): number[] {
  const n = Math.max(3, Math.min(31, Math.round(count)));
  const lo = Math.min(minNm, maxNm);
  const hi = Math.max(minNm, maxNm);
  const out: number[] = [];
  for (let i = 0; i < n; i += 1) {
    const lam = lo + ((hi - lo) * i) / (n - 1);
    out.push(Number(lam.toFixed(2)));
  }
  return out;
}

export interface BroadbandPulseParams {
  centerWavelengthNm: number;
  minWavelengthNm: number;
  maxWavelengthNm: number;
  /** Normalized angular frequency omega0 * dt */
  omega0Dt: number;
  /** Gaussian pulse temporal width tau in FDTD time steps */
  tauSteps: number;
  /** Gaussian pulse peak delay t0 in FDTD time steps */
  t0Steps: number;
  /** Physical pulse width tau in femtoseconds */
  tauFs: number;
  /** Recommended total FDTD steps for full C-band pulse transit & ringdown */
  recommendedSteps: number;
}

/**
 * Designs a clean Gaussian-modulated C-band wavepacket:
 *   s(t) = exp(-0.5 * ((t - t0)/tau)^2) * sin(omega0 * (t - t0))
 *
 * Uses tau ~ 8.5 fs so spectral amplitude at 1520 nm and 1580 nm stays >97%
 * of the 1550 nm center peak while staying strictly band-limited for dx <= 80 nm.
 */
export function designBroadbandCbandPulse(
  dtSec: number,
  minWavelengthNm = 1520,
  maxWavelengthNm = 1580,
): BroadbandPulseParams {
  const centerWavelengthNm = 0.5 * (minWavelengthNm + maxWavelengthNm);
  const lamCenterM = centerWavelengthNm * 1e-9;
  const omega0 = (2 * Math.PI * C0_M_PER_S) / lamCenterM;
  const omega0Dt = omega0 * dtSec;

  // Target tau = 8.5 fs -> spectral edge amplitude exp(-0.5*(dw*tau)^2) ~ 0.975 across 60 nm C-band
  const spanNm = Math.max(20, Math.abs(maxWavelengthNm - minWavelengthNm));
  const tauFs = Math.max(6.0, Math.min(14.0, (8.5 * 60) / spanNm));
  const tauSec = tauFs * 1e-15;
  const tauSteps = Math.max(18, tauSec / Math.max(1e-18, dtSec));
  const t0Steps = Math.max(60, 3.2 * tauSteps);
  const recommendedSteps = Math.max(620, Math.round(t0Steps * 2.7 + 220));

  return {
    centerWavelengthNm,
    minWavelengthNm,
    maxWavelengthNm,
    omega0Dt,
    tauSteps,
    t0Steps,
    tauFs,
    recommendedSteps,
  };
}

/** Evaluates Gaussian-modulated pulse waveform at integer step `step`. */
export function sampleBroadbandPulse(step: number, pulse: BroadbandPulseParams): number {
  const dt = step - pulse.t0Steps;
  const u = dt / Math.max(1, pulse.tauSteps);
  if (u * u > 36) return 0; // < 1.5e-8 envelope tail
  return Math.exp(-0.5 * u * u) * Math.sin(pulse.omega0Dt * dt);
}
