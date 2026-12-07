import type { OpticalParams, OpticalTelemetry } from '../types/optics';

export interface GuidedLab {
  id: string;
  title: string;
  presetId: string;
  summary: string;
  steps: string[];
  checkPassed: (params: OpticalParams, telemetry: OpticalTelemetry) => boolean;
}

export const GUIDED_LABS: GuidedLab[] = [
  {
    id: 'lab-mzi-fsr',
    title: 'Lab 1: Mach–Zehnder Interferometer & OSA Sweep',
    presetId: 'mzi-interferometer',
    summary:
      'Load the coherent MZI bench, switch the bottom-left instrument to OSA, and tune Arm Phase Δφ to observe constructive/destructive interference.',
    steps: [
      'Click "Start Lab" to load the MZI Interferometer preset.',
      'Open the OSA tab in the bottom-left instrument dock.',
      'Sweep Arm Phase Δφ in the Optical Rack to shift interference fringes.',
    ],
    checkPassed: (params) => Math.abs(params.phaseShiftRad) > 0.25,
  },
  {
    id: 'lab-uhna3-coupling',
    title: 'Lab 2: UHNA3-to-SiN Edge-Coupler Alignment',
    presetId: 'photodetector-bench',
    summary:
      'Use the built-in Lumerical FDE UHNA3 coupling table in Realistic mode and align Stage Offset Δx and Gap z to maximize coupled power.',
    steps: [
      'Ensure Physics Mode is set to Realistic.',
      'Keep Fiber–Chip Gap z ≤ 1.0 µm and Stage Offset |Δx| ≤ 0.2 µm.',
      'Observe the Per-Transition Loss Waterfall in the Power tab.',
    ],
    checkPassed: (params) =>
      params.physicsMode === 'realistic' &&
      params.alignmentGapZUm <= 1.0 &&
      Math.abs(params.alignmentDxUm) <= 0.2,
  },
  {
    id: 'lab-malus-law',
    title: "Lab 3: Polarization Control & Malus's Law",
    presetId: 'beamsplitter-interferometer',
    summary:
      "Rotate the LPNIR050 polarizer to 90° to verify polarization extinction (< 1% transmission).",
    steps: [
      'Rotate Polarizer Angle θ toward 90°.',
      'Verify polarizer transmission drops below 1% in the Power tab.',
    ],
    checkPassed: (_params, telemetry) => telemetry.polarizerTransmission < 0.01,
  },
  {
    id: 'lab-opa-aliasing',
    title: 'Lab 4: PIC-OPA Grating-Lobe Elimination',
    presetId: 'pic-opa-bench',
    summary:
      'Eliminate grating lobes in the PIC-OPA far-field by reducing emitter pitch d until d <= lambda / (1 + |sin(theta_z)|).',
    steps: [
      'Reduce Emitter Pitch (d) in the Optical Rack.',
      'Verify "Aliasing-Free" and Visible Lobes === 1 in the OPA tab.',
    ],
    checkPassed: (_params, telemetry) => telemetry.opa.isAliasingFree,
  },
];
