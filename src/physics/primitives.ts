import type { ConnectionMedium } from '../circuit/circuitSchema';

export type PhysicsMode = 'realistic' | 'ideal-lossless';

export type SpatialModeType = 'TEM00' | 'HG10' | 'HG01' | 'HG11' | 'LG01';

export type OpticalGlassType = 'N-BK7' | 'FusedSilica' | 'Si' | 'SiN' | 'Air';

export type FiberPresetType = 'uhna3' | 'smf28' | 'pm1550' | 'custom';

export type FiberConnectorType = 'fc-apc' | 'fc-pc' | 'bare-cleaved';

export type PhysicsPrimitiveType =
  | 'laser-source'
  | 'thin-lens'
  | 'mirror'
  | 'beamsplitter'
  | 'polarizer'
  | 'waveplate'
  | 'isolator'
  | 'fiber-segment'
  | 'fiber-port'
  | 'fiber-coupler'
  | 'stage-alignment'
  | 'waveguide'
  | 'mmi-splitter'
  | 'y-junction'
  | 'eo-phase-shifter'
  | 'phase-shifter'
  | 'opa-array'
  | 'smatrix-blackbox'
  | 'detector'
  | 'beam-profiler'
  | 'farfield-screen'
  | 'passive-mount';

export interface LaserPhysicsParams {
  powerMw: number;
  wavelengthNm: number;
  linewidthMhz: number;
  sopAngleDeg: number;
  ellipticityDeg: number;
  perDb: number;
  spatialMode: SpatialModeType;
  waistMm: number;
  m2: number;
}

export interface FiberLinkConfig {
  preset: FiberPresetType;
  mfdUm: number;
  na: number;
  lengthM: number;
  attenuationDbPerM: number;
  dispersionPsPerNmKm: number;
  bendRadiusMm: number;
  connector: FiberConnectorType;
}

export interface PrimitiveParamSpec {
  key: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
}

export interface PrimitiveMetadata {
  type: PhysicsPrimitiveType;
  title: string;
  category: string;
  summary: string;
  equations: string[];
  parameters: PrimitiveParamSpec[];
}

export const DEFAULT_LASER_PHYSICS: LaserPhysicsParams = {
  powerMw: 10.0,
  wavelengthNm: 1550.0,
  linewidthMhz: 0.1,
  sopAngleDeg: 0,
  ellipticityDeg: 0,
  perDb: 30,
  spatialMode: 'TEM00',
  waistMm: 0.45,
  m2: 1.05,
};

export function createFiberLinkConfig(medium: ConnectionMedium): FiberLinkConfig {
  switch (medium) {
    case 'fiber-uhna3':
      return {
        preset: 'uhna3',
        mfdUm: 4.1,
        na: 0.35,
        lengthM: 1.0,
        attenuationDbPerM: 0.02,
        dispersionPsPerNmKm: -18,
        bendRadiusMm: 25,
        connector: 'fc-apc',
      };
    case 'fiber-pm':
      return {
        preset: 'pm1550',
        mfdUm: 10.1,
        na: 0.125,
        lengthM: 1.0,
        attenuationDbPerM: 0.0005,
        dispersionPsPerNmKm: 17,
        bendRadiusMm: 30,
        connector: 'fc-apc',
      };
    case 'fiber-smf28':
    default:
      return {
        preset: 'smf28',
        mfdUm: 10.4,
        na: 0.14,
        lengthM: 1.0,
        attenuationDbPerM: 0.0002,
        dispersionPsPerNmKm: 17,
        bendRadiusMm: 30,
        connector: 'fc-apc',
      };
  }
}

export function getConnectorLossAndReturnLoss(connector: FiberConnectorType): {
  insertionLossDb: number;
  returnLossDb: number;
} {
  switch (connector) {
    case 'fc-apc':
      return { insertionLossDb: 0.15, returnLossDb: 60 };
    case 'fc-pc':
      return { insertionLossDb: 0.2, returnLossDb: 45 };
    case 'bare-cleaved':
      return { insertionLossDb: 0.17, returnLossDb: 14.7 };
  }
}

export const PRIMITIVE_SPECS: Record<PhysicsPrimitiveType, PrimitiveMetadata> = {
  'laser-source': {
    type: 'laser-source',
    title: 'CW Coherent Laser Source',
    category: 'Sources',
    summary:
      'Polarized continuous-wave Gaussian/Hermite-Gaussian laser source with finite linewidth coherence length and Jones SOP.',
    equations: [
      'L_c = \\frac{c}{\\pi \\Delta\\nu}',
      '\\mathbf{E}_0 = \\sqrt{P_{\\text{mW}}} \\begin{pmatrix} \\cos\\theta \\\\ \\sin\\theta\\, e^{i\\phi} \\end{pmatrix}',
      'q_0 = \\frac{i\\pi w_0^2}{M^2 \\lambda}',
    ],
    parameters: [
      { key: 'laserPowerMw', label: 'Output Power', unit: 'mW', min: 0.1, max: 50, step: 0.1, defaultValue: 10 },
      { key: 'wavelengthNm', label: 'Wavelength', unit: 'nm', min: 1520, max: 1580, step: 0.5, defaultValue: 1550 },
      { key: 'linewidthMhz', label: 'Linewidth', unit: 'MHz', min: 0.01, max: 500, step: 0.05, defaultValue: 0.1 },
      { key: 'sopAngleDeg', label: 'SOP Azimuth', unit: 'deg', min: -90, max: 90, step: 1, defaultValue: 0 },
      { key: 'waistMm', label: 'Beam Waist w0', unit: 'mm', min: 0.1, max: 3.0, step: 0.05, defaultValue: 0.45 },
      { key: 'm2', label: 'Beam Quality M^2', unit: '', min: 1.0, max: 3.0, step: 0.05, defaultValue: 1.05 },
    ],
  },
  'thin-lens': {
    type: 'thin-lens',
    title: 'Refractive Thin Lens',
    category: 'Free-Space Optics',
    summary:
      'ABCD Gaussian q-parameter focusing/collimating lens with Sellmeier glass dispersion, AR coating loss, and aperture clipping.',
    equations: [
      '\\mathbf{M} = \\begin{pmatrix} 1 & 0 \\\\ -1/f & 1 \\end{pmatrix}, \\quad q_{\\text{out}} = \\frac{A q_{\\text{in}} + B}{C q_{\\text{in}} + D}',
      'T_{\\text{ap}} = 1 - \\exp\\!\\left(-\\frac{2a^2}{w^2}\\right)',
    ],
    parameters: [
      { key: 'focalLengthMm', label: 'Focal Length f', unit: 'mm', min: 5, max: 500, step: 1, defaultValue: 50 },
      { key: 'apertureMm', label: 'Clear Aperture', unit: 'mm', min: 2, max: 50, step: 0.5, defaultValue: 22.8 },
      { key: 'arCoatingReflectivity', label: 'AR Reflectivity', unit: '', min: 0, max: 0.08, step: 0.0005, defaultValue: 0.0025 },
    ],
  },
  mirror: {
    type: 'mirror',
    title: 'Dielectric / Metallic Mirror',
    category: 'Free-Space Optics',
    summary: '45-degree kinematic turning mirror with broadband reflectivity and pi phase shift.',
    equations: ['R = |r|^2, \\quad \\mathbf{J}_{\\text{mirror}} = \\sqrt{R}\\begin{pmatrix} -1 & 0 \\\\ 0 & 1 \\end{pmatrix}'],
    parameters: [
      { key: 'reflectivity', label: 'Reflectivity', unit: '', min: 0.8, max: 1.0, step: 0.001, defaultValue: 0.995 },
    ],
  },
  beamsplitter: {
    type: 'beamsplitter',
    title: 'Beamsplitter Cube (NPBS / PBS)',
    category: 'Free-Space Optics',
    summary:
      '4-port unitary S-matrix beamsplitter supporting non-polarizing T:R split or polarizing (PBS) H/V separation.',
    equations: [
      '|t|^2 + |r|^2 = 10^{-\\text{IL}/10}, \\quad r = i\\sqrt{1 - T}',
    ],
    parameters: [
      { key: 'splitRatio', label: 'Transmission Ratio', unit: '', min: 0.05, max: 0.95, step: 0.01, defaultValue: 0.5 },
      { key: 'insertionLossDb', label: 'Excess Loss', unit: 'dB', min: 0, max: 3, step: 0.05, defaultValue: 0.15 },
    ],
  },
  polarizer: {
    type: 'polarizer',
    title: 'Linear Polarizer',
    category: 'Free-Space Optics',
    summary: 'Rotated 2x2 Jones linear polarizer with finite extinction ratio and insertion loss.',
    equations: [
      '\\mathbf{J}(\\theta) = \\mathbf{R}(-\\theta)\\begin{pmatrix} 1 & 0 \\\\ 0 & 10^{-\\text{ER}/20} \\end{pmatrix}\\mathbf{R}(\\theta)',
      'T_{\\text{ideal}}(\\theta) = \\cos^2\\theta',
    ],
    parameters: [
      { key: 'polarizerAngleDeg', label: 'Axis Angle', unit: 'deg', min: 0, max: 180, step: 1, defaultValue: 0 },
      { key: 'extinctionRatioDb', label: 'Extinction Ratio', unit: 'dB', min: 15, max: 60, step: 1, defaultValue: 40 },
      { key: 'insertionLossDb', label: 'Insertion Loss', unit: 'dB', min: 0, max: 3, step: 0.05, defaultValue: 0.4 },
    ],
  },
  waveplate: {
    type: 'waveplate',
    title: 'Birefringent Waveplate (HWP / QWP)',
    category: 'Free-Space Optics',
    summary: 'Retarder plate introducing phase delay Gamma between fast and slow axes.',
    equations: [
      '\\mathbf{J}(\\Gamma, \\theta) = \\mathbf{R}(-\\theta)\\begin{pmatrix} 1 & 0 \\\\ 0 & e^{-i\\Gamma} \\end{pmatrix}\\mathbf{R}(\\theta)',
    ],
    parameters: [
      { key: 'retardanceDeg', label: 'Retardance', unit: 'deg', min: 0, max: 360, step: 5, defaultValue: 180 },
      { key: 'fastAxisDeg', label: 'Fast Axis', unit: 'deg', min: -90, max: 90, step: 1, defaultValue: 0 },
      { key: 'insertionLossDb', label: 'Insertion Loss', unit: 'dB', min: 0, max: 2, step: 0.05, defaultValue: 0.1 },
    ],
  },
  isolator: {
    type: 'isolator',
    title: 'Faraday Optical Isolator',
    category: 'Free-Space Optics',
    summary: 'Non-reciprocal isolator transmitting forward light while blocking backward reflections.',
    equations: ['|S_{21}| = 10^{-\\text{IL}/20}, \\quad |S_{12}| = 10^{-\\text{Iso}/20}'],
    parameters: [
      { key: 'isolationDb', label: 'Reverse Isolation', unit: 'dB', min: 20, max: 60, step: 1, defaultValue: 38 },
      { key: 'insertionLossDb', label: 'Forward Loss', unit: 'dB', min: 0, max: 3, step: 0.05, defaultValue: 0.6 },
    ],
  },
  'fiber-segment': {
    type: 'fiber-segment',
    title: 'Optical Fiber Patch Cord',
    category: 'Fiber Optics',
    summary: 'Single-mode or PM fiber link with MFD, attenuation, bend loss, dispersion, and connector RL.',
    equations: [
      'L_{\\text{dB}} = \\alpha L + L_{\\text{bend}}(R) + \\text{IL}_{\\text{conn}}',
      '\\phi = \\frac{2\\pi}{\\lambda} n_{\\text{eff}} L',
    ],
    parameters: [
      { key: 'lengthM', label: 'Length', unit: 'm', min: 0.1, max: 1000, step: 0.5, defaultValue: 1.0 },
      { key: 'bendRadiusMm', label: 'Bend Radius', unit: 'mm', min: 3, max: 100, step: 1, defaultValue: 30 },
    ],
  },
  'fiber-port': {
    type: 'fiber-port',
    title: 'FiberPort / Collimator Coupler',
    category: 'Fiber Optics',
    summary: 'Free-space to fiber coupling lens with Gaussian mode-overlap efficiency and alignment sensitivity.',
    equations: [
      '\\eta = \\frac{4 w_1^2 w_2^2}{(w_1^2+w_2^2)^2 + (\\lambda\\Delta z / \\pi n)^2} \\cdot e^{-\\frac{2(\\Delta x^2+\\Delta y^2)}{w_1^2+w_2^2}}',
    ],
    parameters: [
      { key: 'focalLengthMm', label: 'Lens f', unit: 'mm', min: 2, max: 25, step: 0.5, defaultValue: 7.5 },
      { key: 'targetMfdUm', label: 'Fiber MFD', unit: 'um', min: 3, max: 12, step: 0.1, defaultValue: 4.1 },
      { key: 'dxUm', label: 'Offset dx', unit: 'um', min: -5, max: 5, step: 0.1, defaultValue: 0 },
      { key: 'dyUm', label: 'Offset dy', unit: 'um', min: -5, max: 5, step: 0.1, defaultValue: 0 },
    ],
  },
  'fiber-coupler': {
    type: 'fiber-coupler',
    title: '2x2 Fiber Directional Coupler',
    category: 'Fiber Optics',
    summary: 'Fused biconical taper 2x2 fiber splitter with excess loss and unitary phase.',
    equations: ['S_{\\text{thru}} = \\sqrt{\\eta\\,\\kappa}, \\quad S_{\\text{cross}} = i\\sqrt{\\eta(1-\\kappa)}'],
    parameters: [
      { key: 'splitRatio', label: 'Split Ratio', unit: '', min: 0.05, max: 0.95, step: 0.01, defaultValue: 0.5 },
      { key: 'excessLossDb', label: 'Excess Loss', unit: 'dB', min: 0, max: 2, step: 0.05, defaultValue: 0.2 },
    ],
  },
  'stage-alignment': {
    type: 'stage-alignment',
    title: '3-Axis Alignment Stage / Clamp',
    category: 'Stages & Optomechanics',
    summary: 'Precision micrometer stage controlling lateral (dx, dy) and axial (gap z) fiber-to-chip coupling.',
    equations: ['\\eta(\\Delta x, \\Delta y, \\Delta z) = \\eta_{\\text{Lumerical}}(\\Delta x, \\Delta y, z) \\;\\text{or}\\; \\eta_{\\text{Gauss}}'],
    parameters: [
      { key: 'dxUm', label: 'Lateral dx', unit: 'um', min: -2.5, max: 2.5, step: 0.1, defaultValue: 0 },
      { key: 'dyUm', label: 'Vertical dy', unit: 'um', min: -2.5, max: 2.5, step: 0.1, defaultValue: 0 },
      { key: 'gapZUm', label: 'Axial Gap z', unit: 'um', min: 0, max: 25, step: 0.5, defaultValue: 0 },
    ],
  },
  waveguide: {
    type: 'waveguide',
    title: 'PIC Strip Waveguide / Buried Corridor',
    category: 'PIC Chips',
    summary: 'Integrated Si/Si3N4 routing waveguide with effective index, propagation loss, cross-section width, and optional path-length dispersion.',
    equations: [
      '\\beta = \\frac{2\\pi n_{\\text{eff}}}{\\lambda}, \\quad \\text{FSR} = \\frac{\\lambda^2}{n_g \\Delta L}',
    ],
    parameters: [
      { key: 'lengthMm', label: 'Waveguide Length', unit: 'mm', min: 0.5, max: 50, step: 0.2, defaultValue: 3.6 },
      { key: 'nEff', label: 'Effective Index', unit: '', min: 1.4, max: 3.5, step: 0.005, defaultValue: 1.66 },
      { key: 'lossDbPerCm', label: 'Prop. Loss', unit: 'dB/cm', min: 0, max: 5, step: 0.05, defaultValue: 0.3 },
      { key: 'widthUm', label: 'Core Width', unit: 'um', min: 0.4, max: 4.5, step: 0.05, defaultValue: 1.0 },
      { key: 'phaseShiftRad', label: 'Phase Trim', unit: 'rad', min: -6.28, max: 6.28, step: 0.05, defaultValue: 0 },
    ],
  },
  'mmi-splitter': {
    type: 'mmi-splitter',
    title: '1x2 Multi-Mode Interference (MMI) Splitter',
    category: 'PIC Chips',
    summary:
      'Symmetric 1x2 multimode interference power divider / combiner with lithographic self-imaging length L = 3 L_pi / 8, C-band wavelength detuning, and excess loss.',
    equations: [
      'L_\\pi = \\frac{4 n_r W_e^2}{3 \\lambda_0}, \\quad L_{1\\times 2} = \\frac{3}{8} L_\\pi',
      'S_{21} = S_{31} = \\frac{1}{\\sqrt{2}} 10^{-\\text{EL}(\\lambda)/20} e^{i\\phi_{\\text{MMI}}}',
    ],
    parameters: [
      { key: 'mmiWidthUm', label: 'MMI Width W', unit: 'um', min: 3.0, max: 12.0, step: 0.1, defaultValue: 6.0 },
      { key: 'mmiLengthUm', label: 'MMI Length L', unit: 'um', min: 10.0, max: 65.0, step: 0.2, defaultValue: 22.8 },
      { key: 'accessWidthUm', label: 'Access WG Width', unit: 'um', min: 0.5, max: 2.0, step: 0.05, defaultValue: 1.0 },
      { key: 'nCore', label: 'Slab Index n_r', unit: '', min: 1.55, max: 3.4, step: 0.005, defaultValue: 1.794 },
      { key: 'excessLossDb', label: 'Excess Loss', unit: 'dB', min: 0, max: 3.0, step: 0.02, defaultValue: 0.25 },
      { key: 'imbalanceDb', label: 'Split Imbalance', unit: 'dB', min: -2.0, max: 2.0, step: 0.02, defaultValue: 0.0 },
    ],
  },
  'y-junction': {
    type: 'y-junction',
    title: 'Adiabatic Y-Junction Splitter / Combiner',
    category: 'PIC Chips',
    summary:
      'Broadband symmetric waveguide Y-branch power divider with lithographic crotch bluntness radiation loss and S-bend transition.',
    equations: [
      'L_{\\text{blunt}} \\approx 0.22 + 2.8\\,(g_{\\text{blunt}}/w)^2\\;\\text{dB}',
      'S_{21} = \\sqrt{\\eta\\,\\kappa}, \\quad S_{31} = \\sqrt{\\eta(1-\\kappa)}',
    ],
    parameters: [
      { key: 'branchLengthUm', label: 'S-Bend Length', unit: 'um', min: 10.0, max: 60.0, step: 0.5, defaultValue: 28.0 },
      { key: 'bluntGapUm', label: 'Crotch Bluntness', unit: 'um', min: 0.04, max: 0.5, step: 0.01, defaultValue: 0.18 },
      { key: 'splitRatio', label: 'Top Split Ratio', unit: '', min: 0.2, max: 0.8, step: 0.01, defaultValue: 0.5 },
      { key: 'excessLossDb', label: 'Base Excess Loss', unit: 'dB', min: 0, max: 3.0, step: 0.02, defaultValue: 0.22 },
    ],
  },
  'eo-phase-shifter': {
    type: 'eo-phase-shifter',
    title: 'Heterogeneous TFLN / Si3N4 EO Phase Shifter',
    category: 'PIC Chips',
    summary:
      'Unetched thin-film LiNbO3 (x-cut, r33 = 30.8 pm/V) slab loaded by a Si3N4 waveguide with 30 um pitch coplanar GSG electrodes (V_pi = 10 V at L = 3.6 mm).',
    equations: [
      '\\Delta\\phi(V, \\lambda) = \\pi \\frac{V}{V_\\pi(\\lambda)} = \\frac{\\pi n_e^3 r_{33} \\Gamma_{\\text{EO}} L}{\\lambda g} V',
      'S_{21} = 10^{-\\alpha L / 20}\\,e^{i(\\beta L + \\Delta\\phi)}',
    ],
    parameters: [
      { key: 'driveVoltageV', label: 'Drive Voltage V', unit: 'V', min: -20, max: 20, step: 0.2, defaultValue: 0.0 },
      { key: 'vPiVolts', label: 'Half-Wave V_pi', unit: 'V', min: 3.0, max: 25.0, step: 0.1, defaultValue: 10.0 },
      { key: 'lengthMm', label: 'Electrode Length', unit: 'mm', min: 0.5, max: 8.0, step: 0.1, defaultValue: 3.6 },
      { key: 'electrodeGapUm', label: 'Electrode Gap g', unit: 'um', min: 3.0, max: 12.0, step: 0.1, defaultValue: 6.5 },
      { key: 'nEff', label: 'Hybrid n_eff', unit: '', min: 1.6, max: 2.3, step: 0.005, defaultValue: 1.965 },
      { key: 'lossDbPerCm', label: 'Prop. Loss', unit: 'dB/cm', min: 0.05, max: 3.0, step: 0.05, defaultValue: 0.45 },
    ],
  },
  'phase-shifter': {
    type: 'phase-shifter',
    title: 'Thermo-Optic Phase Shifter',
    category: 'PIC Chips',
    summary: 'Controllable optical phase delay exp(i * Delta_phi) with insertion loss.',
    equations: ['S_{21} = 10^{-\\text{IL}/20}\\, e^{i\\Delta\\phi}'],
    parameters: [
      { key: 'phaseShiftRad', label: 'Phase Shift', unit: 'rad', min: -6.28, max: 6.28, step: 0.05, defaultValue: 0 },
      { key: 'insertionLossDb', label: 'Insertion Loss', unit: 'dB', min: 0, max: 3, step: 0.05, defaultValue: 0.2 },
    ],
  },
  'opa-array': {
    type: 'opa-array',
    title: 'PIC Optical Phased Array (OPA)',
    category: 'PIC Chips',
    summary: '1D/2D coherent emitter array with analytical array factor AF(theta) and grating-lobe solver.',
    equations: [
      '\\text{AF}(\\theta) = \\left|\\frac{\\sin(N\\psi/2)}{N\\sin(\\psi/2)}\\right|, \\quad \\psi = \\frac{2\\pi d}{\\lambda}\\sin\\theta - \\Delta\\phi',
    ],
    parameters: [
      { key: 'emitterCountZ', label: 'Emitters Nz', unit: '', min: 2, max: 64, step: 1, defaultValue: 16 },
      { key: 'emitterPitchUm', label: 'Pitch d', unit: 'um', min: 0.5, max: 5.0, step: 0.05, defaultValue: 1.55 },
      { key: 'steerAzimuthDeg', label: 'Steer Azimuth', unit: 'deg', min: -45, max: 45, step: 0.5, defaultValue: 12 },
      { key: 'insertionLossDb', label: 'On-Chip Loss', unit: 'dB', min: 0, max: 6, step: 0.1, defaultValue: 1.5 },
    ],
  },
  'smatrix-blackbox': {
    type: 'smatrix-blackbox',
    title: 'Imported S-Matrix Device',
    category: 'PIC Chips',
    summary: 'Multi-port device driven by imported Lumerical .dat or Touchstone .s2p/.snp tables.',
    equations: ['\\mathbf{b} = \\mathbf{S}(\\lambda)\\,\\mathbf{a}'],
    parameters: [
      { key: 'fallbackLossDb', label: 'Fallback Loss', unit: 'dB', min: 0, max: 20, step: 0.1, defaultValue: 1.0 },
    ],
  },
  detector: {
    type: 'detector',
    title: 'Photodiode / Power Meter',
    category: 'Detectors',
    summary: 'Square-law optical power detector integrating |E_H|^2 + |E_V|^2 with dark-noise floor.',
    equations: ['P_{\\text{det}} = |E_H|^2 + |E_V|^2, \\quad I_{\\text{ph}} = \\mathcal{R}_\\lambda P_{\\text{det}}'],
    parameters: [
      { key: 'responsivityAW', label: 'Responsivity', unit: 'A/W', min: 0.1, max: 1.2, step: 0.05, defaultValue: 0.95 },
      { key: 'apertureMm', label: 'Sensor Aperture', unit: 'mm', min: 0.5, max: 20, step: 0.5, defaultValue: 5.0 },
    ],
  },
  'beam-profiler': {
    type: 'beam-profiler',
    title: '2D Camera Beam Profiler',
    category: 'Detectors',
    summary: 'Evaluates transverse intensity profile |E(x,y)|^2 at the solved Gaussian spot size w(z).',
    equations: ['I(x,y) = I_0 \\left|\\psi_{mn}\\!\\left(\\frac{x}{w}, \\frac{y}{w}\\right)\\right|^2'],
    parameters: [
      { key: 'apertureMm', label: 'Sensor Width', unit: 'mm', min: 1, max: 15, step: 0.5, defaultValue: 7.0 },
    ],
  },
  'farfield-screen': {
    type: 'farfield-screen',
    title: 'Far-Field IR Viewing Card',
    category: 'Detectors',
    summary: '2D far-field projection screen visualizing steered PIC-OPA lobes.',
    equations: ['I(\\theta_z, \\theta_y) = |\\text{AF}_z\\,\\text{AF}_y|^2\\, E_{\\text{elem}}'],
    parameters: [],
  },
  'passive-mount': {
    type: 'passive-mount',
    title: 'Mechanical Post / Base',
    category: 'Stages & Optomechanics',
    summary: 'Passive mechanical support structure with no optical path interaction.',
    equations: [],
    parameters: [],
  },
};
