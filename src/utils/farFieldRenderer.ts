import { computeOpticalTelemetry } from '../physics/opticalEngine';
import {
  evaluateTflnFarField2D,
  evaluateTflnFarFieldGrid,
} from '../physics/tflnOpa4x4';
import type { OpticalParams, OpticalTelemetry } from '../types/optics';

export type FarFieldColormap =
  | 'ir-phosphor'
  | 'inferno'
  | 'viridis'
  | 'cyan-laser'
  | 'grayscale';

export type FarFieldScale = 'perceptual' | 'linear' | 'log-db';

export interface FarFieldRenderOptions {
  colormap: FarFieldColormap;
  scale: FarFieldScale;
  azSpanDeg: number; // total span, e.g. 100 => [-50, +50]
  elSpanDeg: number; // total span, e.g. 80  => [-40, +40]
  showReticle: boolean;
  showLobeMarkers: boolean;
  showAxisLabels: boolean;
  showColorbar: boolean;
  showSlices: boolean;
  showParamStamp: boolean;
  highlightParamText?: string;
  probePoint?: { thetaZDeg: number; thetaYDeg: number } | null;
}

export const DEFAULT_FAR_FIELD_OPTIONS: FarFieldRenderOptions = {
  colormap: 'ir-phosphor',
  scale: 'perceptual',
  azSpanDeg: 100,
  elSpanDeg: 80,
  showReticle: true,
  showLobeMarkers: true,
  showAxisLabels: true,
  showColorbar: true,
  showSlices: true,
  showParamStamp: true,
  probePoint: null,
};

export interface FarFieldLayoutRect {
  plotX: number;
  plotY: number;
  plotW: number;
  plotH: number;
}

export interface FarFieldProbeSample {
  thetaZDeg: number;
  thetaYDeg: number;
  intensityLinear: number;
  intensityDb: number;
}

const DEG_TO_RAD = Math.PI / 180;
const TWO_PI = Math.PI * 2;
const LOG_DB_FLOOR = -35; // -35 dB dynamic range for scientific sidelobe inspection

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function evalAf1dPower(n: number, psi: number): number {
  const count = Math.max(1, Math.round(n));
  if (count <= 1) return 1.0;
  const half = psi * 0.5;
  const denom = Math.sin(half);
  if (Math.abs(denom) < 1e-5) return 1.0;
  const ratio = Math.sin(count * half) / (count * denom);
  return ratio * ratio;
}

function mapIntensityToNormalized(
  rawIntensity: number,
  powerNorm: number,
  scale: FarFieldScale,
): number {
  const scaled = Math.max(0, rawIntensity * powerNorm);
  if (scale === 'linear') {
    return clamp(scaled, 0, 1);
  }
  if (scale === 'log-db') {
    const db = 10 * Math.log10(Math.max(rawIntensity, 1e-6));
    const norm = (db - LOG_DB_FLOOR) / -LOG_DB_FLOOR;
    return clamp(norm * Math.min(1, powerNorm > 0 ? 1 : 0), 0, 1);
  }
  // Perceptual gamma (matches 3D VRC4 screen & WebGPU analyzer)
  const clamped = clamp(scaled, 0, 1.35);
  return clamped > 1e-6 ? clamp(Math.pow(clamped, 0.42), 0, 1) : 0;
}

// Precomputed 5-stop color ramp helper
type ColorStop = [number, number, number, number]; // [t, r, g, b] in [0, 1]

const INFERNO_STOPS: ColorStop[] = [
  [0.0, 0.001, 0.000, 0.014],
  [0.25, 0.258, 0.039, 0.406],
  [0.5, 0.578, 0.148, 0.404],
  [0.75, 0.865, 0.317, 0.226],
  [0.92, 0.988, 0.645, 0.040],
  [1.0, 0.988, 0.998, 0.645],
];

const VIRIDIS_STOPS: ColorStop[] = [
  [0.0, 0.267, 0.005, 0.329],
  [0.25, 0.230, 0.322, 0.546],
  [0.5, 0.128, 0.567, 0.551],
  [0.75, 0.369, 0.789, 0.383],
  [1.0, 0.993, 0.906, 0.144],
];

const CYAN_LASER_STOPS: ColorStop[] = [
  [0.0, 0.016, 0.028, 0.058],
  [0.3, 0.031, 0.180, 0.340],
  [0.6, 0.024, 0.550, 0.780],
  [0.85, 0.220, 0.860, 0.960],
  [1.0, 0.940, 0.995, 1.000],
];

function sampleStops(t: number, stops: ColorStop[], out: [number, number, number]): void {
  const tc = clamp(t, 0, 1);
  for (let i = 0; i < stops.length - 1; i += 1) {
    const a = stops[i];
    const b = stops[i + 1];
    if (tc <= b[0] || i === stops.length - 2) {
      const span = Math.max(1e-6, b[0] - a[0]);
      const f = clamp((tc - a[0]) / span, 0, 1);
      out[0] = a[1] + (b[1] - a[1]) * f;
      out[1] = a[2] + (b[2] - a[2]) * f;
      out[2] = a[3] + (b[3] - a[3]) * f;
      return;
    }
  }
}

export function sampleColormapRgb(
  tIn: number,
  colormap: FarFieldColormap,
  wavelengthShift: number,
  out: [number, number, number],
): void {
  const t = clamp(tIn, 0, 1);

  if (colormap === 'grayscale') {
    const v = 0.02 + t * 0.98;
    out[0] = v;
    out[1] = v;
    out[2] = v;
    return;
  }

  if (colormap === 'inferno') {
    sampleStops(t, INFERNO_STOPS, out);
    return;
  }

  if (colormap === 'viridis') {
    sampleStops(t, VIRIDIS_STOPS, out);
    return;
  }

  if (colormap === 'cyan-laser') {
    sampleStops(t, CYAN_LASER_STOPS, out);
    return;
  }

  // Default: Signature SimuView IR Phosphor with subtle C-band wavelength shift
  const shift = clamp(wavelengthShift, -1, 1);
  const tNeg = Math.max(0, -shift);
  const tPos = Math.max(0, shift);
  const midR = shift < 0 ? 1.0 + (0.72 - 1.0) * tNeg : 1.0;
  const midG = shift < 0 ? 0.17 : 0.17 + (0.34 - 0.17) * tPos;
  const midB = shift < 0 ? 0.48 + (0.94 - 0.48) * tNeg : 0.48 + (0.16 - 0.48) * tPos;

  if (t < 0.26) {
    const f = t / 0.26;
    out[0] = 0.020 + (0.298 - 0.020) * f;
    out[1] = 0.031 + (0.114 - 0.031) * f;
    out[2] = 0.067 + (0.584 - 0.067) * f;
  } else if (t < 0.56) {
    const f = (t - 0.26) / 0.30;
    out[0] = 0.298 + (midR - 0.298) * f;
    out[1] = 0.114 + (midG - 0.114) * f;
    out[2] = 0.584 + (midB - 0.584) * f;
  } else if (t < 0.82) {
    const f = (t - 0.56) / 0.26;
    out[0] = midR + (1.0 - midR) * f;
    out[1] = midG + (0.478 - midG) * f;
    out[2] = midB + (0.239 - midB) * f;
  } else {
    const f = (t - 0.82) / 0.18;
    out[0] = 1.0;
    out[1] = 0.478 + (0.965 - 0.478) * f;
    out[2] = 0.239 + (0.863 - 0.239) * f;
  }
}

/**
 * Computes exact layout rectangle of the 2D Far-Field heatmap plot inside a canvas of size (width, height).
 */
export function computeFarFieldLayout(
  width: number,
  height: number,
  options: FarFieldRenderOptions,
): FarFieldLayoutRect {
  const padLeft = options.showAxisLabels ? 44 : 12;
  const padTop = options.showParamStamp ? 38 : 14;
  const sliceBottom = options.showSlices ? Math.max(58, Math.round(height * 0.17)) : 0;
  const sliceRight = options.showSlices ? Math.max(58, Math.round(width * 0.14)) : 0;
  const colorbarRight = options.showColorbar ? 48 : 0;
  const axisBottom = options.showAxisLabels ? 24 : 12;
  const rightMargin = 12;

  const plotX = padLeft;
  const plotY = padTop;
  const plotW = Math.max(64, Math.floor(width - padLeft - sliceRight - colorbarRight - rightMargin));
  const plotH = Math.max(64, Math.floor(height - padTop - sliceBottom - axisBottom));

  return { plotX, plotY, plotW, plotH };
}

/**
 * Evaluates the exact far-field intensity at a specific (thetaZDeg, thetaYDeg) probe angle.
 */
export function sampleFarFieldPoint(
  params: OpticalParams,
  telemetry: OpticalTelemetry,
  thetaZDeg: number,
  thetaYDeg: number,
): FarFieldProbeSample {
  const opa = telemetry.opa;
  const is2D = params.opaTopology === '2d';
  const wavelengthUm = Math.max(params.wavelengthNm * 0.001, 0.5);
  const kPitch = (TWO_PI * params.emitterPitchUm) / wavelengthUm;

  const thZ = thetaZDeg * DEG_TO_RAD;
  const thY = thetaYDeg * DEG_TO_RAD;

  let intensityLinear: number;
  if (opa.tfln) {
    intensityLinear = evaluateTflnFarField2D(opa.tfln, params.wavelengthNm, thZ, thY);
  } else if (is2D) {
    const afZ = evalAf1dPower(opa.effectiveCountZ, kPitch * Math.sin(thZ) - opa.phaseStepZRad);
    const cosZ = Math.max(0, Math.cos(thZ));
    const afY = evalAf1dPower(opa.effectiveCountY, kPitch * Math.sin(thY) - opa.phaseStepYRad);
    const cosY = Math.max(0, Math.cos(thY));
    intensityLinear = clamp(afZ * afY * cosZ * cosY, 0, 1);
  } else {
    const afZ = evalAf1dPower(opa.effectiveCountZ, kPitch * Math.sin(thZ) - opa.phaseStepZRad);
    const cosZ = Math.max(0, Math.cos(thZ));
    const vertEnv = Math.exp(-thY * thY * 1.8);
    intensityLinear = clamp(afZ * cosZ * vertEnv, 0, 1);
  }

  const intensityDb = 10 * Math.log10(Math.max(intensityLinear, 1e-6));
  return { thetaZDeg, thetaYDeg, intensityLinear, intensityDb };
}

function formatSignedDeg(deg: number): string {
  const sign = deg > 0.05 ? '+' : '';
  return `${sign}${deg.toFixed(1)}°`;
}

/**
 * Renders a complete, publication-grade Far-Field Monitor frame onto a 2D Canvas.
 * Uses separable 1D evaluations with 2x sub-pixel anti-aliasing for sharp, zero-aliasing N=64 lobes
 * at interactive 60 fps and fast multi-frame GIF fabrication.
 */
export function renderFarFieldFrame(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  params: OpticalParams,
  telemetryInput: OpticalTelemetry | null,
  options: FarFieldRenderOptions,
): FarFieldLayoutRect {
  const telemetry = telemetryInput ?? computeOpticalTelemetry(params);
  const opa = telemetry.opa;
  const is2D = params.opaTopology === '2d';

  const layout = computeFarFieldLayout(width, height, options);
  const { plotX, plotY, plotW, plotH } = layout;

  // 1. Background canvas fill
  ctx.fillStyle = '#060a14';
  ctx.fillRect(0, 0, width, height);

  // 2. Separable 2x supersampled evaluation of |AF_z(theta_z)|^2 and |AF_y(theta_y)|^2
  const wavelengthUm = Math.max(params.wavelengthNm * 0.001, 0.5);
  const kPitch = (TWO_PI * params.emitterPitchUm) / wavelengthUm;
  const halfAz = options.azSpanDeg * 0.5;
  const halfEl = options.elSpanDeg * 0.5;

  const rawPower =
    (Math.max(params.laserPowerMw, 0) / 10.0) * Math.max(telemetry.polarizerTransmission, 0);
  const powerNorm = rawPower > 0 ? clamp(Math.pow(rawPower, 0.45), 0, 1.25) : 0;
  const wavelengthShift = clamp((params.wavelengthNm - 1550.0) / 30.0, -1, 1);

  // Build 256-entry RGB LUT for the active colormap so inner pixel loop is blazing fast
  const lutR = new Uint8Array(256);
  const lutG = new Uint8Array(256);
  const lutB = new Uint8Array(256);
  const tmpRgb: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < 256; i += 1) {
    sampleColormapRgb(i / 255, options.colormap, wavelengthShift, tmpRgb);
    lutR[i] = clamp(Math.round(tmpRgb[0] * 255), 0, 255);
    lutG[i] = clamp(Math.round(tmpRgb[1] * 255), 0, 255);
    lutB[i] = clamp(Math.round(tmpRgb[2] * 255), 0, 255);
  }

  const afZPeak = new Float32Array(plotW);
  const afYPeak = new Float32Array(plotH);
  const img = ctx.createImageData(plotW, plotH);
  const data = img.data;

  if (opa.tfln) {
    // Exact 16-emitter complex coherent summation (heterogeneous Si3N4/TFLN 4×4 PIC)
    const tflnGrid = evaluateTflnFarFieldGrid(
      opa.tfln,
      params.wavelengthNm,
      options.azSpanDeg,
      options.elSpanDeg,
      plotW,
      plotH,
    );
    let offset = 0;
    for (let i = 0; i < tflnGrid.length; i += 1) {
      const norm = mapIntensityToNormalized(tflnGrid[i], powerNorm, options.scale);
      const lutIdx = Math.round(norm * 255);
      data[offset++] = lutR[lutIdx];
      data[offset++] = lutG[lutIdx];
      data[offset++] = lutB[lutIdx];
      data[offset++] = 255;
    }

    // Marginal 1D slices through the steered elevation (azimuth cut) and steered azimuth (elevation cut)
    const steerElRad = clamp(params.steerElevationDeg, -35, 35) * DEG_TO_RAD;
    const steerAzRad = clamp(params.steerAzimuthDeg, -45, 45) * DEG_TO_RAD;
    for (let px = 0; px < plotW; px += 1) {
      const thZ = (((px + 0.5) / plotW - 0.5) * options.azSpanDeg) * DEG_TO_RAD;
      afZPeak[px] = evaluateTflnFarField2D(opa.tfln, params.wavelengthNm, thZ, steerElRad);
    }
    for (let py = 0; py < plotH; py += 1) {
      const thY = ((0.5 - (py + 0.5) / plotH) * options.elSpanDeg) * DEG_TO_RAD;
      afYPeak[py] = evaluateTflnFarField2D(opa.tfln, params.wavelengthNm, steerAzRad, thY);
    }
  } else {
    // Separable 2x supersampled ULA evaluation
    const afZAvg = new Float32Array(plotW);
    const stepZ = options.azSpanDeg / plotW;

    for (let px = 0; px < plotW; px += 1) {
      const centerZ = ((px + 0.5) / plotW - 0.5) * options.azSpanDeg;
      const z0 = (centerZ - stepZ * 0.25) * DEG_TO_RAD;
      const z1 = (centerZ + stepZ * 0.25) * DEG_TO_RAD;
      const a0 = evalAf1dPower(opa.effectiveCountZ, kPitch * Math.sin(z0) - opa.phaseStepZRad) * Math.max(0, Math.cos(z0));
      const a1 = evalAf1dPower(opa.effectiveCountZ, kPitch * Math.sin(z1) - opa.phaseStepZRad) * Math.max(0, Math.cos(z1));
      afZPeak[px] = Math.max(a0, a1);
      afZAvg[px] = 0.5 * (a0 + a1);
    }

    const afYAvg = new Float32Array(plotH);
    const stepY = options.elSpanDeg / plotH;

    for (let py = 0; py < plotH; py += 1) {
      const centerY = (0.5 - (py + 0.5) / plotH) * options.elSpanDeg;
      const y0 = (centerY - stepY * 0.25) * DEG_TO_RAD;
      const y1 = (centerY + stepY * 0.25) * DEG_TO_RAD;
      let b0: number;
      let b1: number;
      if (is2D) {
        b0 = evalAf1dPower(opa.effectiveCountY, kPitch * Math.sin(y0) - opa.phaseStepYRad) * Math.max(0, Math.cos(y0));
        b1 = evalAf1dPower(opa.effectiveCountY, kPitch * Math.sin(y1) - opa.phaseStepYRad) * Math.max(0, Math.cos(y1));
      } else {
        b0 = Math.exp(-y0 * y0 * 1.8);
        b1 = Math.exp(-y1 * y1 * 1.8);
      }
      afYPeak[py] = Math.max(b0, b1);
      afYAvg[py] = 0.5 * (b0 + b1);
    }

    let offset = 0;
    for (let py = 0; py < plotH; py += 1) {
      const fyPeak = afYPeak[py];
      const fyAvg = afYAvg[py];
      for (let px = 0; px < plotW; px += 1) {
        const raw = 0.55 * (afZPeak[px] * fyPeak) + 0.45 * (afZAvg[px] * fyAvg);
        const norm = mapIntensityToNormalized(raw, powerNorm, options.scale);
        const lutIdx = Math.round(norm * 255);
        data[offset++] = lutR[lutIdx];
        data[offset++] = lutG[lutIdx];
        data[offset++] = lutB[lutIdx];
        data[offset++] = 255;
      }
    }
  }

  ctx.putImageData(img, plotX, plotY);

  // 3. Plot border
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.34)';
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotW - 1, plotH - 1);

  const degToX = (deg: number) => plotX + ((deg + halfAz) / options.azSpanDeg) * plotW;
  const degToY = (deg: number) => plotY + ((halfEl - deg) / options.elSpanDeg) * plotH;

  // 4. Calibrated Angular Reticle & Grid
  if (options.showReticle) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();

    // Subtle cartesian gridlines every 15°
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    for (const deg of [-45, -30, -15, 15, 30, 45]) {
      if (Math.abs(deg) < halfAz) {
        const gx = Math.round(degToX(deg)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(gx, plotY);
        ctx.lineTo(gx, plotY + plotH);
        ctx.stroke();
      }
      if (Math.abs(deg) < halfEl) {
        const gy = Math.round(degToY(deg)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(plotX, gy);
        ctx.lineTo(plotX + plotW, gy);
        ctx.stroke();
      }
    }

    // 0° primary crosshairs
    ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
    const cx0 = Math.round(degToX(0)) + 0.5;
    const cy0 = Math.round(degToY(0)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(cx0, plotY);
    ctx.lineTo(cx0, plotY + plotH);
    ctx.moveTo(plotX, cy0);
    ctx.lineTo(plotX + plotW, cy0);
    ctx.stroke();

    // Concentric polar angular ellipses for 15°, 30°, 45°
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.34)';
    ctx.setLineDash([4, 4]);
    for (const rDeg of [15, 30, 45]) {
      const rx = (rDeg / options.azSpanDeg) * plotW;
      const ry = (rDeg / options.elSpanDeg) * plotH;
      ctx.beginPath();
      ctx.ellipse(cx0, cy0, rx, ry, 0, 0, TWO_PI);
      ctx.stroke();

      if (rDeg < halfEl - 3) {
        ctx.fillStyle = 'rgba(125, 211, 252, 0.72)';
        ctx.font = '600 9.5px "JetBrains Mono", ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(`${rDeg}°`, cx0 + 4, cy0 - ry - 2);
      }
    }

    ctx.restore();
  }

  // 5. Main Lobe & Grating Lobe Markers
  if (options.showLobeMarkers) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();

    for (const lobe of opa.gratingLobes) {
      if (Math.abs(lobe.azimuthDeg) > halfAz || Math.abs(lobe.elevationDeg) > halfEl) {
        continue;
      }
      const lx = degToX(lobe.azimuthDeg);
      const ly = degToY(lobe.elevationDeg);
      const isMain = lobe.orderZ === 0 && lobe.orderY === 0;

      ctx.strokeStyle = isMain ? 'rgba(255, 255, 255, 0.92)' : 'rgba(251, 146, 60, 0.88)';
      ctx.lineWidth = isMain ? 1.5 : 1.25;
      const r = isMain ? 8 : 6;

      ctx.beginPath();
      ctx.arc(lx, ly, r, 0, TWO_PI);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(lx - r - 4, ly);
      ctx.lineTo(lx - r + 2, ly);
      ctx.moveTo(lx + r - 2, ly);
      ctx.lineTo(lx + r + 4, ly);
      ctx.moveTo(lx, ly - r - 4);
      ctx.lineTo(lx, ly - r + 2);
      ctx.moveTo(lx, ly + r - 2);
      ctx.lineTo(lx, ly + r + 4);
      ctx.stroke();

      const tag = isMain
        ? `MAIN (${formatSignedDeg(lobe.azimuthDeg)}${is2D ? `, ${formatSignedDeg(lobe.elevationDeg)}` : ''})`
        : `m=(${lobe.orderZ}${is2D ? `,${lobe.orderY}` : ''})`;

      ctx.font = '600 9.5px "JetBrains Mono", ui-monospace, monospace';
      const tw = ctx.measureText(tag).width;
      const labelX = lx + r + 7 + tw > plotX + plotW - 4 ? lx - r - 7 - tw : lx + r + 7;
      const labelY = ly - 7 < plotY + 14 ? ly + 15 : ly - 5;

      ctx.fillStyle = 'rgba(6, 10, 20, 0.78)';
      ctx.fillRect(labelX - 3, labelY - 10, tw + 6, 13);
      ctx.fillStyle = isMain ? '#f8fafc' : '#fdba74';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(tag, labelX, labelY);
    }

    ctx.restore();
  }

  // 6. Interactive Hover Crosshair Probe
  if (options.probePoint) {
    const { thetaZDeg, thetaYDeg } = options.probePoint;
    if (Math.abs(thetaZDeg) <= halfAz && Math.abs(thetaYDeg) <= halfEl) {
      const px = degToX(thetaZDeg);
      const py = degToY(thetaYDeg);
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, plotY, plotW, plotH);
      ctx.clip();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, plotY);
      ctx.lineTo(px, plotY + plotH);
      ctx.moveTo(plotX, py);
      ctx.lineTo(plotX + plotW, py);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, TWO_PI);
      ctx.fillStyle = '#38bdf8';
      ctx.fill();
      ctx.restore();
    }
  }

  // 7. Axis Labels & Degree Ticks
  if (options.showAxisLabels) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';

    // Left Y-axis (Elevation θ_y)
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const yTicks = [-30, -15, 0, 15, 30];
    for (const deg of yTicks) {
      if (Math.abs(deg) > halfEl) continue;
      const ty = degToY(deg);
      ctx.fillText(`${deg > 0 ? '+' : ''}${deg}°`, plotX - 6, ty);
    }

    // Bottom X-axis (Azimuth θ_z) — below slice plot if slices are shown, or below heatmap
    const xLabelY = options.showSlices
      ? plotY + plotH + Math.max(58, Math.round(height * 0.17)) + 14
      : plotY + plotH + 15;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const xTicks = [-45, -30, -15, 0, 15, 30, 45];
    for (const deg of xTicks) {
      if (Math.abs(deg) > halfAz) continue;
      const tx = degToX(deg);
      ctx.fillText(`${deg > 0 ? '+' : ''}${deg}°`, tx, xLabelY);
    }

    // Axis title annotations (placed in gutters so they never collide with degree ticks)
    ctx.fillStyle = '#64748b';
    ctx.font = '600 9px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('θ_y', 6, plotY + 9);
    if (options.showSlices) {
      ctx.fillText('θ_z', plotX + plotW + 10, xLabelY);
    } else {
      ctx.fillText('θ_z', 6, xLabelY);
    }
  }

  // 8. Optional 1D Marginal Slice Plots (Bottom: Azimuth cut, Right: Elevation cut)
  if (options.showSlices) {
    const sliceGap = 8;
    const bottomSliceH = Math.max(46, Math.round(height * 0.17) - sliceGap);
    const bottomSliceY = plotY + plotH + sliceGap;

    // Bottom Azimuth Cut Panel
    ctx.fillStyle = '#090f1d';
    ctx.fillRect(plotX, bottomSliceY, plotW, bottomSliceH);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX + 0.5, bottomSliceY + 0.5, plotW - 1, bottomSliceH - 1);

    // Subtle 50% / -15 dB horizontal reference line
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(plotX, bottomSliceY + bottomSliceH * 0.5);
    ctx.lineTo(plotX + plotW, bottomSliceY + bottomSliceH * 0.5);
    ctx.stroke();
    ctx.setLineDash([]);

    const azGrad = ctx.createLinearGradient(0, bottomSliceY, 0, bottomSliceY + bottomSliceH);
    azGrad.addColorStop(0, 'rgba(255, 59, 127, 0.34)');
    azGrad.addColorStop(1, 'rgba(255, 59, 127, 0.02)');

    ctx.beginPath();
    ctx.moveTo(plotX, bottomSliceY + bottomSliceH - 2);
    for (let px = 0; px < plotW; px += 1) {
      const val = mapIntensityToNormalized(afZPeak[px], powerNorm, options.scale);
      const y = bottomSliceY + bottomSliceH - 3 - val * (bottomSliceH - 12);
      ctx.lineTo(plotX + px, y);
    }
    ctx.lineTo(plotX + plotW, bottomSliceY + bottomSliceH - 2);
    ctx.closePath();
    ctx.fillStyle = azGrad;
    ctx.fill();

    ctx.beginPath();
    for (let px = 0; px < plotW; px += 1) {
      const val = mapIntensityToNormalized(afZPeak[px], powerNorm, options.scale);
      const y = bottomSliceY + bottomSliceH - 3 - val * (bottomSliceH - 12);
      if (px === 0) ctx.moveTo(plotX + px, y);
      else ctx.lineTo(plotX + px, y);
    }
    ctx.strokeStyle = '#ff548e';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 9px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      `AZIMUTH CUT (${options.scale === 'log-db' ? 'dB' : '|AF_z|²'})`,
      plotX + 6,
      bottomSliceY + 4,
    );

    // Right Elevation Cut Panel
    const rightSliceW = Math.max(46, Math.round(width * 0.14) - sliceGap);
    const rightSliceX = plotX + plotW + sliceGap;

    ctx.fillStyle = '#090f1d';
    ctx.fillRect(rightSliceX, plotY, rightSliceW, plotH);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
    ctx.lineWidth = 1;
    ctx.strokeRect(rightSliceX + 0.5, plotY + 0.5, rightSliceW - 1, plotH - 1);

    const elGrad = ctx.createLinearGradient(rightSliceX, 0, rightSliceX + rightSliceW, 0);
    elGrad.addColorStop(0, 'rgba(56, 189, 248, 0.04)');
    elGrad.addColorStop(1, 'rgba(56, 189, 248, 0.34)');

    ctx.beginPath();
    ctx.moveTo(rightSliceX + 2, plotY);
    for (let py = 0; py < plotH; py += 1) {
      const val = mapIntensityToNormalized(afYPeak[py], powerNorm, options.scale);
      const x = rightSliceX + 3 + val * (rightSliceW - 10);
      ctx.lineTo(x, plotY + py);
    }
    ctx.lineTo(rightSliceX + 2, plotY + plotH);
    ctx.closePath();
    ctx.fillStyle = elGrad;
    ctx.fill();

    ctx.beginPath();
    for (let py = 0; py < plotH; py += 1) {
      const val = mapIntensityToNormalized(afYPeak[py], powerNorm, options.scale);
      const x = rightSliceX + 3 + val * (rightSliceW - 10);
      if (py === 0) ctx.moveTo(x, plotY + py);
      else ctx.lineTo(x, plotY + py);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.fillStyle = 'rgba(6, 10, 20, 0.78)';
    ctx.fillRect(rightSliceX + 3, plotY + 2, rightSliceW - 6, 13);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 8.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('EL CUT', rightSliceX + rightSliceW * 0.5, plotY + 4);
  }

  // 9. Optional Calibrated Colorbar Legend
  if (options.showColorbar) {
    const sliceOffset = options.showSlices ? Math.max(58, Math.round(width * 0.14)) : 0;
    const barX = plotX + plotW + sliceOffset + 10;
    const barW = 11;
    const barY = plotY;
    const barH = plotH;

    for (let py = 0; py < barH; py += 1) {
      const t = 1 - py / Math.max(1, barH - 1);
      const idx = Math.round(t * 255);
      ctx.fillStyle = `rgb(${lutR[idx]},${lutG[idx]},${lutB[idx]})`;
      ctx.fillRect(barX, barY + py, barW, 1);
    }
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.34)';
    ctx.strokeRect(barX + 0.5, barY + 0.5, barW - 1, barH - 1);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 9px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'left';
    const labelX = barX + barW + 4;
    if (options.scale === 'log-db') {
      ctx.textBaseline = 'top';
      ctx.fillText('0 dB', labelX, barY);
      ctx.textBaseline = 'middle';
      ctx.fillText('-18', labelX, barY + barH * 0.5);
      ctx.textBaseline = 'bottom';
      ctx.fillText(`${LOG_DB_FLOOR}`, labelX, barY + barH);
    } else {
      ctx.textBaseline = 'top';
      ctx.fillText('1.0', labelX, barY);
      ctx.textBaseline = 'middle';
      ctx.fillText('0.5', labelX, barY + barH * 0.5);
      ctx.textBaseline = 'bottom';
      ctx.fillText('0.0', labelX, barY + barH);
    }
  }

  // 10. Publication Parameter Stamp Header
  if (options.showParamStamp) {
    ctx.fillStyle = '#0a1020';
    ctx.fillRect(0, 0, width, 30);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.beginPath();
    ctx.moveTo(0, 30.5);
    ctx.lineTo(width, 30.5);
    ctx.stroke();

    const topoStr = opa.tfln
      ? `TFLN 4×4 (FF=${opa.tfln.fillFactor.toFixed(2)})`
      : is2D
        ? `2D ${opa.effectiveCountZ}×${opa.effectiveCountY}`
        : `1D ${opa.effectiveCountZ}ch`;
    const steerStr = is2D
      ? `θ=(${formatSignedDeg(params.steerAzimuthDeg)}, ${formatSignedDeg(params.steerElevationDeg)})`
      : `θ_z=${formatSignedDeg(params.steerAzimuthDeg)}`;
    const leftText = `FAR-FIELD |AF(θ)|² · ${topoStr} · d=${params.emitterPitchUm.toFixed(2)} µm · λ=${params.wavelengthNm.toFixed(1)} nm · ${steerStr}`;
    const rightText =
      options.highlightParamText ??
      (opa.tfln
        ? `SLSR ${opa.tfln.sidelobeSuppressionDb.toFixed(1)} dB · Strehl ${(opa.tfln.strehlRatio * 100).toFixed(0)}%`
        : `FWHM ${opa.fwhmAzimuthDeg.toFixed(2)}° · ${opa.directivityDbi.toFixed(1)} dBi`);

    ctx.font = '600 10.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(leftText, 12, 15, Math.max(120, width - 220));

    ctx.textAlign = 'right';
    ctx.fillStyle = options.highlightParamText ? '#38bdf8' : '#ff6b9d';
    ctx.fillText(rightText, width - 12, 15, 200);
  }

  return layout;
}
