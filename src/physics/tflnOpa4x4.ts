import type {
  EmitterChannelState,
  OpticalParams,
  TflnOpaConfig,
  TflnOpaSolution,
} from '../types/optics';

const DEG_TO_RAD = Math.PI / 180;
const TWO_PI = Math.PI * 2;
const POWER_FLOOR_MW = 1e-12;

export function createDefaultTflnOpaConfig(): TflnOpaConfig {
  return {
    mmiExcessLossDbPerStage: 0.25,
    mmiSplitImbalanceDb: 0.0,
    mmiDesignWavelengthNm: 1550.0,
    eoShifterLengthMm: 3.6,
    eoVpiVolts: 10.0,
    eoElectrodePitchUm: 30.0,
    eoPropagationLossDbPerCm: 0.45,
    eoDacBits: 0,
    eoCrosstalkPct: 0.0,
    upperWaveguideWidthUm: 1.0,
    buriedWaveguideWidthUm: 0.5,
    buriedExtraLossDb: 0.65,
    buriedPhaseCalibrated: true,
    emitterWidthUm: 1.2,
    phaseNoiseStdRad: 0.0,
    phaseNoiseSeed: 42,
    channelVoltageOffsetsV: new Array(16).fill(0),
    channelEnabled: new Array(16).fill(true),
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function wrapToTwoPi(rad: number): number {
  const m = rad % TWO_PI;
  return m < 0 ? m + TWO_PI : m;
}

function wrapToPi(rad: number): number {
  let m = (rad + Math.PI) % TWO_PI;
  if (m < 0) m += TWO_PI;
  return m - Math.PI;
}

function sincNorm(x: number): number {
  const px = Math.PI * x;
  if (Math.abs(px) < 1e-5) return 1.0;
  return Math.sin(px) / px;
}

/** Deterministic Box-Muller pseudo-random Gaussian sample for channel index & seed. */
function seededGaussian(seed: number, idx: number): number {
  const s1 = Math.sin((seed + 1) * 12.9898 + (idx + 1) * 78.233) * 43758.5453;
  const s2 = Math.sin((seed + 1) * 39.3467 + (idx + 1) * 11.135) * 24634.6345;
  const u1 = Math.max(1e-6, s1 - Math.floor(s1));
  const u2 = s2 - Math.floor(s2);
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(TWO_PI * u2);
}

/**
 * Material refractive indices around 1550 nm C-band (Sellmeier fits).
 * - Si3N4 (LPCVD stoichiometric silicon nitride)
 * - SiO2 cladding
 * - Extraordinary Thin-Film LiNbO3 (x-cut TFLN, TE polarization aligned to z-axis r33)
 */
function computeMaterialIndices(wavelengthUm: number): {
  nSi3N4: number;
  nSiO2: number;
  nTflnE: number;
} {
  const lam2 = wavelengthUm * wavelengthUm;
  // Si3N4 Sellmeier (Luke et al., Opt. Lett. 2015)
  const nSi3N4 = Math.sqrt(1 + (3.0249 * lam2) / (lam2 - 0.1353406 * 0.1353406) + (40314 * lam2) / (lam2 - 1239.842 * 1239.842));
  // SiO2 Sellmeier (Malitson 1965)
  const nSiO2 = Math.sqrt(
    1 +
      (0.6961663 * lam2) / (lam2 - 0.0684043 * 0.0684043) +
      (0.4079426 * lam2) / (lam2 - 0.1162414 * 0.1162414) +
      (0.8974794 * lam2) / (lam2 - 9.896161 * 9.896161),
  );
  // Congruent LiNbO3 extraordinary index n_e (Zelmon et al., 1997)
  const nTflnE = Math.sqrt(
    1 +
      (2.9804 * lam2) / (lam2 - 0.02047) +
      (0.5981 * lam2) / (lam2 - 0.0666) +
      (8.9543 * lam2) / (lam2 - 416.08),
  );
  return { nSi3N4, nSiO2, nTflnE };
}

/**
 * Fast Effective Index Method (EIM) estimate for rectangular Si3N4 strip waveguides
 * (height ~300 nm) and Si3N4-loaded unetched TFLN hybrid electro-optic waveguide.
 */
function computeWaveguideEffectiveIndices(
  wavelengthUm: number,
  upperWidthUm: number,
  buriedWidthUm: number,
): { nEffUpper: number; nEffBuried: number; nEffHybridEo: number } {
  const { nSi3N4, nSiO2, nTflnE } = computeMaterialIndices(wavelengthUm);
  const deltaSiN = nSi3N4 - nSiO2;

  // Confinement factor proxy as a smooth function of normalized width W / lambda
  const confUpper = 1.0 - Math.exp(-1.55 * (upperWidthUm / wavelengthUm));
  const confBuried = 1.0 - Math.exp(-1.55 * (buriedWidthUm / wavelengthUm));

  const nEffUpper = nSiO2 + deltaSiN * (0.28 + 0.56 * confUpper);
  const nEffBuried = nSiO2 + deltaSiN * (0.28 + 0.56 * confBuried);

  // Hybrid unetched TFLN slab (~300 nm) loaded by Si3N4 strip: mode sits strongly in TFLN + Si3N4
  const nEffHybridEo = nSiO2 + (nTflnE - nSiO2) * 0.72 + (nSi3N4 - nSiO2) * 0.04;

  return { nEffUpper, nEffBuried, nEffHybridEo };
}

/**
 * Interpolates a 121-point (-60 deg to +60 deg, 1 deg step) FDTD-extracted NTFF
 * normalized element radiation power table |E_elem(theta)|^2.
 */
function sampleFdtdPattern1D(pattern121: number[], thetaRad: number): number {
  const deg = (thetaRad * 180) / Math.PI;
  const idxF = clamp(deg + 60, 0, 120);
  const i0 = Math.floor(idxF);
  const i1 = Math.min(120, i0 + 1);
  const t = idxF - i0;
  const p0 = pattern121[i0] ?? 0;
  const p1 = pattern121[i1] ?? 0;
  return Math.max(0, p0 + (p1 - p0) * t);
}

/**
 * Bilinearly interpolates a 3D FDTD full 2D angular NTFF normalized power pattern
 * |E_elem(theta_AZ, theta_EL)|^2 over [-azSpan/2, +azSpan/2] × [-elSpan/2, +elSpan/2].
 */
function sampleFdtdPattern2D(
  pat: NonNullable<TflnOpaConfig['fdtdElementPattern2D']>,
  thetaZRad: number,
  thetaYRad: number,
): number {
  const azDeg = (thetaZRad * 180) / Math.PI;
  const elDeg = (thetaYRad * 180) / Math.PI;
  const uF = clamp(((azDeg / Math.max(1, pat.azSpanDeg)) + 0.5) * (pat.azCount - 1), 0, pat.azCount - 1);
  const vF = clamp(((elDeg / Math.max(1, pat.elSpanDeg)) + 0.5) * (pat.elCount - 1), 0, pat.elCount - 1);
  const i0 = Math.floor(uF);
  const j0 = Math.floor(vF);
  const i1 = Math.min(pat.azCount - 1, i0 + 1);
  const j1 = Math.min(pat.elCount - 1, j0 + 1);
  const tu = uF - i0;
  const tv = vF - j0;
  const p00 = pat.data[j0 * pat.azCount + i0] ?? 0;
  const p10 = pat.data[j0 * pat.azCount + i1] ?? 0;
  const p01 = pat.data[j1 * pat.azCount + i0] ?? 0;
  const p11 = pat.data[j1 * pat.azCount + i1] ?? 0;
  const p0 = p00 + (p10 - p00) * tu;
  const p1 = p01 + (p11 - p01) * tu;
  return Math.max(0, p0 + (p1 - p0) * tv);
}

/**
 * Evaluates the element radiation amplitude pattern of a single broad-acceptance
 * square aperture emitter of width `w_e` along both axes (nominal 1.2 um × 1.2 um),
 * or uses the Maxwell 3D/2D FDTD-extracted NTFF angular pattern when provided.
 */
export function evaluateEmitterElementFactor(
  emitterWidthUm: number,
  wavelengthUm: number,
  thetaZRad: number,
  thetaYRad: number,
  fdtdPattern121?: number[],
  fdtdPattern2D?: TflnOpaConfig['fdtdElementPattern2D'],
): number {
  if (fdtdPattern2D && fdtdPattern2D.data.length >= fdtdPattern2D.azCount * fdtdPattern2D.elCount) {
    const p2d = sampleFdtdPattern2D(fdtdPattern2D, thetaZRad, thetaYRad);
    return Math.sqrt(Math.max(0, p2d));
  }
  if (fdtdPattern121 && fdtdPattern121.length >= 121) {
    const pz = sampleFdtdPattern1D(fdtdPattern121, thetaZRad);
    const py = sampleFdtdPattern1D(fdtdPattern121, thetaYRad);
    return Math.sqrt(Math.max(0, pz * py));
  }
  const cosZ = Math.max(0, Math.cos(thetaZRad));
  const cosY = Math.max(0, Math.cos(thetaYRad));
  const ratio = emitterWidthUm / Math.max(wavelengthUm, 0.5);
  const sincZ = sincNorm(ratio * Math.sin(thetaZRad));
  const sincY = sincNorm(ratio * Math.sin(thetaYRad));
  // Obliquity factor × 2D aperture Fraunhofer Fourier transform
  return cosZ * cosY * Math.abs(sincZ * sincY);
}

/**
 * Solves the complete Heterogeneous Si3N4 / Thin-Film LiNbO3 4×4 2D Optical Phased Array:
 *  1. 4-stage balanced 1×16 binary MMI splitter tree (2^4 = 16)
 *  2. 16 dedicated 3.6 mm Si3N4-loaded unetched TFLN EO phase shifters (30 um pitch, V_pi = 10 V)
 *  3. Bi-level 2D fan-out: 12 peripheral (upper 1.0 um) + 4 interior (buried 0.5 um)
 *  4. 4×4 periodic emitting lattice (1.2 um emitters, 2.0 um pitch, 8×8 um aperture, 0.36 fill factor)
 */
export function solveTflnOpa4x4(
  params: OpticalParams,
  inputPowerMw: number,
): TflnOpaSolution {
  const cfg = params.tflnConfig ?? createDefaultTflnOpaConfig();
  const wavelengthNm = clamp(params.wavelengthNm, 1500, 1600);
  const wavelengthUm = wavelengthNm * 0.001;
  const pitchUm = clamp(params.emitterPitchUm, 0.8, 5.0);
  const emitterWidthUm = clamp(cfg.emitterWidthUm, 0.4, Math.min(pitchUm * 0.95, 2.4));

  const eimIndices = computeWaveguideEffectiveIndices(
    wavelengthUm,
    cfg.upperWaveguideWidthUm,
    cfg.buriedWaveguideWidthUm,
  );
  const nEffUpper = cfg.fdeNEffUpperOverride ?? eimIndices.nEffUpper;
  const nEffBuried = cfg.fdeNEffBuriedOverride ?? eimIndices.nEffBuried;
  const nEffHybridEo = cfg.fdeNEffHybridEoOverride ?? eimIndices.nEffHybridEo;

  // 1. 4-Stage Balanced 1×16 MMI Tree Physics
  // Beat-length detuning rolloff as wavelength moves away from design lambda_0 (quadratic MMI passband)
  const dLamNorm = (wavelengthNm - cfg.mmiDesignWavelengthNm) / 40.0;
  const detuningLossPerStageDb = 0.22 * dLamNorm * dLamNorm;
  const baseStageExcessLossDb = Math.max(0, cfg.mmiExcessLossDbPerStage) + detuningLossPerStageDb;
  const mmiTreeTotalLossDb = 4 * baseStageExcessLossDb;
  const idealSplitLossDb = 10 * Math.log10(16); // 12.0412 dB

  // 2. EO Phase Shifter Stage Physics (3.6 mm Si3N4-on-TFLN, V_pi = 10 V at 1550 nm)
  const vPiAtLambda = Math.max(1.0, cfg.eoVpiVolts) * (wavelengthNm / 1550.0);
  const maxDriveV = 2.0 * cfg.eoVpiVolts; // 20 V full 2*pi rail
  const eoStageLossDb =
    Math.max(0, cfg.eoPropagationLossDbPerCm) * (Math.max(0.5, cfg.eoShifterLengthMm) / 10.0);

  // Ideal steering wavevector steps across 4×4 lattice
  const steerAzRad = clamp(params.steerAzimuthDeg, -45, 45) * DEG_TO_RAD;
  const steerElRad = clamp(params.steerElevationDeg, -35, 35) * DEG_TO_RAD;
  const kPitch = (TWO_PI * pitchUm) / wavelengthUm;
  const phaseStepZ = kPitch * Math.sin(steerAzRad);
  const phaseStepY = kPitch * Math.sin(steerElRad);

  // Static routing phase offset of the 4 buried 0.5 um interior channels if uncalibrated
  // Interior corridors travel ~0.22 mm through narrowed 0.5 um buried Si3N4 (delta n_eff ~ 0.15)
  const buriedCorridorLengthUm = 220.0;
  const uncalibratedBuriedPhaseRad =
    (TWO_PI / wavelengthUm) * (nEffBuried - nEffUpper) * buriedCorridorLengthUm;

  // First pass: compute target phase and DAC voltage per channel (16 channels, row-major iy*4 + iz)
  const rawVoltages = new Float64Array(16);
  const targetPhases = new Float64Array(16);

  for (let iy = 0; iy < 4; iy += 1) {
    for (let iz = 0; iz < 4; iz += 1) {
      const k = iy * 4 + iz;
      const targetPhase = (iz - 1.5) * phaseStepZ + (iy - 1.5) * phaseStepY;
      targetPhases[k] = targetPhase;

      // Wrap desired Pockels phase into [0, 2*pi) -> drive voltage in [0, 20 V]
      const wrappedPhase = wrapToTwoPi(targetPhase);
      let vIdeal = (wrappedPhase / Math.PI) * cfg.eoVpiVolts;

      // Add manual per-channel trim offset
      const manualOffset = cfg.channelVoltageOffsetsV?.[k] ?? 0;
      vIdeal = clamp(vIdeal + manualOffset, 0, maxDriveV);

      // Optional DAC bit quantization across [0, 20 V]
      if (cfg.eoDacBits > 0) {
        const levels = (1 << cfg.eoDacBits) - 1;
        vIdeal = (Math.round((vIdeal / maxDriveV) * levels) / levels) * maxDriveV;
      }

      rawVoltages[k] = vIdeal;
    }
  }

  // Second pass: apply adjacent-electrode crosstalk at 30 um pitch, MMI imbalance, buried routing, & noise
  const channels: EmitterChannelState[] = [];
  const crosstalkFrac = clamp(cfg.eoCrosstalkPct, 0, 25) * 0.01;
  const imbalanceDb = Math.max(0, cfg.mmiSplitImbalanceDb);

  let sumPowerMw = 0;
  let periphPowerSum = 0;
  let periphCount = 0;
  let interiorPowerSum = 0;
  let interiorCount = 0;
  let routingLossSum = 0;
  let maxVoltageV = 0;
  let voltageSum = 0;
  let phaseErrSqSum = 0;
  let enabledCount = 0;

  for (let iy = 0; iy < 4; iy += 1) {
    for (let iz = 0; iz < 4; iz += 1) {
      const k = iy * 4 + iz;
      const isInterior = (iz === 1 || iz === 2) && (iy === 1 || iy === 2);
      const routingLevel = isInterior ? 'buried-interior' : 'upper-peripheral';
      const wgWidthUm = isInterior ? cfg.buriedWaveguideWidthUm : cfg.upperWaveguideWidthUm;
      const enabled = cfg.channelEnabled?.[k] ?? true;

      // 4-bit binary tree path for MMI stage imbalance (0 = upper arm, 1 = lower arm)
      const pathBits = k.toString(2).padStart(4, '0');
      let mmiArmImbalanceDb = 0;
      let mmiArmPhaseErrRad = 0;
      for (let s = 0; s < 4; s += 1) {
        const armSign = pathBits[s] === '0' ? -0.5 : 0.5;
        mmiArmImbalanceDb += armSign * imbalanceDb;
        // Slight wavelength-dependent quadrature phase drift when imbalanced
        mmiArmPhaseErrRad += armSign * imbalanceDb * 0.09 * (1 + Math.abs(dLamNorm));
      }

      const mmiLossDb = Math.max(0, mmiTreeTotalLossDb + mmiArmImbalanceDb);

      // Routing fan-out loss: upper peripheral (~0.18 dB passive bends) vs lower buried 0.5 um corridor
      // Plus optional FDTD-extracted emitter facet/grating radiation insertion loss
      const basePeripheralRoutingLossDb = 0.18 + Math.max(0, cfg.fdtdInsertionLossDb ?? 0);
      const routingLossDb = isInterior
        ? basePeripheralRoutingLossDb + Math.max(0, cfg.buriedExtraLossDb)
        : basePeripheralRoutingLossDb;

      const totalOnChipLossDb = mmiLossDb + eoStageLossDb + routingLossDb;

      // Actual channel optical power (includes 1/16 split = -12.04 dB + on-chip losses)
      const totalChannelAttenDb = idealSplitLossDb + totalOnChipLossDb;
      const powerMw = enabled ? inputPowerMw * Math.pow(10, -totalChannelAttenDb / 10) : 0;
      const powerDbm = 10 * Math.log10(Math.max(powerMw, POWER_FLOOR_MW));

      // Normalized complex amplitude relative to ideal lossless equal-split emitter (1/sqrt(16) scale -> 1.0 ideal)
      const amplitude = enabled ? Math.pow(10, -totalOnChipLossDb / 20) : 0;

      // Effective voltage including nearest-neighbor coplanar electrode crosstalk (30 um pitch)
      const vSelf = rawVoltages[k];
      const vLeft = k > 0 ? rawVoltages[k - 1] : vSelf;
      const vRight = k < 15 ? rawVoltages[k + 1] : vSelf;
      const vEffective = vSelf + crosstalkFrac * 0.5 * ((vLeft - vSelf) + (vRight - vSelf));

      // Actual Pockels phase shift at active wavelength
      const eoPhaseRad = Math.PI * (vEffective / vPiAtLambda);
      const buriedStaticPhase = isInterior && !cfg.buriedPhaseCalibrated ? uncalibratedBuriedPhaseRad : 0;
      const noisePhaseRad =
        cfg.phaseNoiseStdRad > 1e-4
          ? cfg.phaseNoiseStdRad * seededGaussian(cfg.phaseNoiseSeed, k)
          : 0;

      const actualPhaseRad = eoPhaseRad + mmiArmPhaseErrRad + buriedStaticPhase + noisePhaseRad;
      const phaseErrorRad = wrapToPi(actualPhaseRad - targetPhases[k]);

      if (enabled) {
        sumPowerMw += powerMw;
        routingLossSum += routingLossDb;
        maxVoltageV = Math.max(maxVoltageV, vSelf);
        voltageSum += vSelf;
        phaseErrSqSum += phaseErrorRad * phaseErrorRad;
        enabledCount += 1;

        if (isInterior) {
          interiorPowerSum += powerMw;
          interiorCount += 1;
        } else {
          periphPowerSum += powerMw;
          periphCount += 1;
        }
      }

      channels.push({
        index: k,
        iz,
        iy,
        posZUm: (iz - 1.5) * pitchUm,
        posYUm: (iy - 1.5) * pitchUm,
        routingLevel,
        waveguideWidthUm: wgWidthUm,
        mmiPathBits: pathBits,
        mmiLossDb,
        eoLossDb: eoStageLossDb,
        routingLossDb,
        totalOnChipLossDb,
        powerMw,
        powerDbm,
        amplitude,
        driveVoltageV: vSelf,
        targetPhaseRad: targetPhases[k],
        actualPhaseRad,
        phaseErrorRad,
        enabled,
      });
    }
  }

  const safeEnabled = Math.max(1, enabledCount);
  const peripheralAvgMw = periphCount > 0 ? periphPowerSum / periphCount : POWER_FLOOR_MW;
  const interiorAvgMw = interiorCount > 0 ? interiorPowerSum / interiorCount : POWER_FLOOR_MW;
  const peripheralAvgPowerDbm = 10 * Math.log10(Math.max(peripheralAvgMw, POWER_FLOOR_MW));
  const interiorAvgPowerDbm = 10 * Math.log10(Math.max(interiorAvgMw, POWER_FLOOR_MW));

  const totalRadiatedPowerDbm = 10 * Math.log10(Math.max(sumPowerMw, POWER_FLOOR_MW));
  const totalChipInsertionLossDb =
    inputPowerMw > POWER_FLOOR_MW && sumPowerMw > POWER_FLOOR_MW
      ? Math.max(0, 10 * Math.log10(inputPowerMw / sumPowerMw))
      : 40;

  // Compute Strehl ratio (coherent peak at target steer direction vs ideal equal-amplitude coherent sum)
  let sumRe = 0;
  let sumIm = 0;
  let sumAmp = 0;
  for (const ch of channels) {
    if (!ch.enabled) continue;
    const dPhi = ch.actualPhaseRad - ch.targetPhaseRad;
    sumRe += ch.amplitude * Math.cos(dPhi);
    sumIm += ch.amplitude * Math.sin(dPhi);
    sumAmp += ch.amplitude;
  }
  const coherentPeak = sumAmp > 1e-6 ? (sumRe * sumRe + sumIm * sumIm) / (sumAmp * sumAmp) : 0;
  const strehlRatio = clamp(coherentPeak * (enabledCount / 16), 0, 1);

  // Estimate azimuth-cut sidelobe suppression ratio (SLSR in dB) around the steered main lobe
  const mainPeakVal = Math.max(
    1e-6,
    evaluateTflnFarField2DDirect(
      channels,
      emitterWidthUm,
      wavelengthUm,
      steerAzRad,
      steerElRad,
      cfg.fdtdElementPattern121,
      cfg.fdtdElementPattern2D,
    ),
  );
  let maxSidelobe = 1e-5;
  const fwhmGuardDeg = Math.max(6.0, (0.886 * wavelengthUm) / (4 * pitchUm) * (180 / Math.PI) * 1.4);
  for (let deg = -50; deg <= 50; deg += 1.0) {
    // Exclude main lobe core and grating lobe cores (within ±fwhmGuardDeg)
    const sinDiff = Math.sin(deg * DEG_TO_RAD) - Math.sin(steerAzRad);
    const gratingPhase = Math.abs((sinDiff * pitchUm) / wavelengthUm);
    const distToOrder = Math.abs(gratingPhase - Math.round(gratingPhase));
    if (distToOrder < 0.19 && Math.abs(deg - params.steerAzimuthDeg) < fwhmGuardDeg * 1.5) {
      continue;
    }
    if (distToOrder < 0.14) continue; // ignore true grating lobes when measuring sidelobe suppression
    const v = evaluateTflnFarField2DDirect(
      channels,
      emitterWidthUm,
      wavelengthUm,
      deg * DEG_TO_RAD,
      steerElRad,
      cfg.fdtdElementPattern121,
      cfg.fdtdElementPattern2D,
    );
    if (v > maxSidelobe) maxSidelobe = v;
  }
  const sidelobeSuppressionDb = clamp(10 * Math.log10(mainPeakVal / maxSidelobe), 0, 35);

  const apertureSizeUm = 4 * pitchUm;
  const fillFactor = (emitterWidthUm * emitterWidthUm) / (pitchUm * pitchUm);

  return {
    channels,
    emitterWidthUm,
    pitchUm,
    apertureSizeUm,
    fillFactor,
    mmiTreeTotalLossDb,
    eoStageLossDb,
    avgRoutingLossDb: routingLossSum / safeEnabled,
    totalChipInsertionLossDb,
    totalRadiatedPowerMw: sumPowerMw,
    totalRadiatedPowerDbm,
    peripheralAvgPowerDbm,
    interiorAvgPowerDbm,
    interiorPowerPenaltyDb: Math.max(0, peripheralAvgPowerDbm - interiorAvgPowerDbm),
    maxVoltageV,
    avgVoltageV: voltageSum / safeEnabled,
    rmsPhaseErrorRad: Math.sqrt(phaseErrSqSum / safeEnabled),
    nEffUpper,
    nEffBuried,
    nEffHybridEo,
    strehlRatio,
    sidelobeSuppressionDb,
    fdtdElementPattern121: cfg.fdtdElementPattern121,
    fdtdElementPattern2D: cfg.fdtdElementPattern2D,
    fdtdInsertionLossDb: cfg.fdtdInsertionLossDb,
    fdtdElementLabel: cfg.fdtdElementLabel,
  };
}

function evaluateTflnFarField2DDirect(
  channels: EmitterChannelState[],
  emitterWidthUm: number,
  wavelengthUm: number,
  thetaZRad: number,
  thetaYRad: number,
  fdtdPattern121?: number[],
  fdtdPattern2D?: TflnOpaConfig['fdtdElementPattern2D'],
): number {
  const k0 = TWO_PI / Math.max(wavelengthUm, 0.5);
  const sZ = Math.sin(thetaZRad);
  const sY = Math.sin(thetaYRad);

  let re = 0;
  let im = 0;
  let normAmp = 0;

  for (let i = 0; i < channels.length; i += 1) {
    const ch = channels[i];
    if (!ch.enabled) continue;
    const phi = ch.actualPhaseRad - k0 * (ch.posZUm * sZ + ch.posYUm * sY);
    re += ch.amplitude * Math.cos(phi);
    im += ch.amplitude * Math.sin(phi);
    normAmp += ch.amplitude;
  }

  if (normAmp <= 1e-6) return 0;
  // Normalize against ideal 16-emitter lossless coherent sum (scaled by channel amplitudes' peak)
  const afPower = (re * re + im * im) / (normAmp * normAmp);
  const elem = evaluateEmitterElementFactor(
    emitterWidthUm,
    wavelengthUm,
    thetaZRad,
    thetaYRad,
    fdtdPattern121,
    fdtdPattern2D,
  );
  return clamp(afPower * elem * elem, 0, 1);
}

/**
 * Evaluates normalized far-field intensity |E_FF(theta_z, theta_y)|^2 in [0, 1]
 * via exact coherent complex summation over all 16 TFLN/Si3N4 emitters.
 */
export function evaluateTflnFarField2D(
  tfln: TflnOpaSolution,
  wavelengthNm: number,
  thetaZRad: number,
  thetaYRad: number,
): number {
  return evaluateTflnFarField2DDirect(
    tfln.channels,
    tfln.emitterWidthUm,
    Math.max(wavelengthNm * 0.001, 0.5),
    thetaZRad,
    thetaYRad,
    tfln.fdtdElementPattern121,
    tfln.fdtdElementPattern2D,
  );
}

/**
 * High-speed 2D grid evaluator for the 16-emitter complex TFLN 4×4 far-field pattern.
 * Precomputes per-column and per-row complex phase factors exp(-j*k0*pos*sin(theta))
 * for all 4 z-positions and 4 y-positions so rendering a full 512×384 frame runs in ~5 ms!
 */
export function evaluateTflnFarFieldGrid(
  tfln: TflnOpaSolution,
  wavelengthNm: number,
  azSpanDeg: number,
  elSpanDeg: number,
  width: number,
  height: number,
  outGrid?: Float32Array,
): Float32Array {
  const grid = outGrid && outGrid.length === width * height ? outGrid : new Float32Array(width * height);
  const wavelengthUm = Math.max(wavelengthNm * 0.001, 0.5);
  const k0 = TWO_PI / wavelengthUm;
  const ratio = tfln.emitterWidthUm / wavelengthUm;
  const pitchUm = tfln.pitchUm;

  // Precompute complex weights w[iy][iz] = amplitude * exp(j * actualPhaseRad)
  const wRe = new Float32Array(16);
  const wIm = new Float32Array(16);
  let normAmp = 0;
  for (let i = 0; i < 16; i += 1) {
    const ch = tfln.channels[i];
    if (ch && ch.enabled) {
      wRe[i] = ch.amplitude * Math.cos(ch.actualPhaseRad);
      wIm[i] = ch.amplitude * Math.sin(ch.actualPhaseRad);
      normAmp += ch.amplitude;
    }
  }
  if (normAmp <= 1e-6) {
    grid.fill(0);
    return grid;
  }
  const invNormSq = 1.0 / (normAmp * normAmp);

  // Precompute 4-column phase phasors & element factor along X (azimuth)
  const zCoords = [-1.5 * pitchUm, -0.5 * pitchUm, 0.5 * pitchUm, 1.5 * pitchUm];
  const zCos = new Float32Array(width * 4);
  const zSin = new Float32Array(width * 4);
  const elemZSq = new Float32Array(width);

  const fdtdPat = tfln.fdtdElementPattern121;
  const fdtdPat2D = tfln.fdtdElementPattern2D;
  const hasFdtdPat2D = Boolean(
    fdtdPat2D && fdtdPat2D.data.length >= fdtdPat2D.azCount * fdtdPat2D.elCount,
  );
  const hasFdtdPat = Boolean(fdtdPat && fdtdPat.length >= 121);
  const thZArr = new Float32Array(width);

  for (let px = 0; px < width; px += 1) {
    const thZ = (((px + 0.5) / width - 0.5) * azSpanDeg) * DEG_TO_RAD;
    thZArr[px] = thZ;
    const sZ = Math.sin(thZ);
    if (!hasFdtdPat2D) {
      if (hasFdtdPat && fdtdPat) {
        elemZSq[px] = sampleFdtdPattern1D(fdtdPat, thZ);
      } else {
        const cZ = Math.max(0, Math.cos(thZ));
        const ez = cZ * sincNorm(ratio * sZ);
        elemZSq[px] = ez * ez;
      }
    }
    const base = px * 4;
    for (let iz = 0; iz < 4; iz += 1) {
      const ang = -k0 * zCoords[iz] * sZ;
      zCos[base + iz] = Math.cos(ang);
      zSin[base + iz] = Math.sin(ang);
    }
  }

  // Row-by-row: first contract over iy (4 rows -> 4 complex column sums per pixel-row),
  // then inner loop over px only does a 4-term complex dot product! (4x faster!)
  const yCoords = [-1.5 * pitchUm, -0.5 * pitchUm, 0.5 * pitchUm, 1.5 * pitchUm];
  const colRe = new Float32Array(4);
  const colIm = new Float32Array(4);

  for (let py = 0; py < height; py += 1) {
    const thY = ((0.5 - (py + 0.5) / height) * elSpanDeg) * DEG_TO_RAD;
    const sY = Math.sin(thY);
    let elemYSq = 1.0;
    if (!hasFdtdPat2D) {
      if (hasFdtdPat && fdtdPat) {
        elemYSq = sampleFdtdPattern1D(fdtdPat, thY);
      } else {
        const cY = Math.max(0, Math.cos(thY));
        const ey = cY * sincNorm(ratio * sY);
        elemYSq = ey * ey;
      }
    }

    // Contract the 4 rows iy=0..3 for each column iz=0..3 at this thetaY
    for (let iz = 0; iz < 4; iz += 1) {
      let cr = 0;
      let ci = 0;
      for (let iy = 0; iy < 4; iy += 1) {
        const k = iy * 4 + iz;
        const angY = -k0 * yCoords[iy] * sY;
        const cy = Math.cos(angY);
        const sy = Math.sin(angY);
        const wr = wRe[k];
        const wi = wIm[k];
        cr += wr * cy - wi * sy;
        ci += wr * sy + wi * cy;
      }
      colRe[iz] = cr;
      colIm[iz] = ci;
    }

    const rowOffset = py * width;
    for (let px = 0; px < width; px += 1) {
      const base = px * 4;
      let re = 0;
      let im = 0;
      for (let iz = 0; iz < 4; iz += 1) {
        const cz = zCos[base + iz];
        const sz = zSin[base + iz];
        const cr = colRe[iz];
        const ci = colIm[iz];
        re += cr * cz - ci * sz;
        im += cr * sz + ci * cz;
      }
      const elemPower =
        hasFdtdPat2D && fdtdPat2D
          ? sampleFdtdPattern2D(fdtdPat2D, thZArr[px], thY)
          : elemZSq[px] * elemYSq;
      const val = (re * re + im * im) * invNormSq * elemPower;
      grid[rowOffset + px] = val > 1 ? 1 : val;
    }
  }

  return grid;
}
