import { cFromPolar, type Complex } from '../solver/complex';

export type NumericalTableFormat = 'lumerical-dat' | 'touchstone-snp' | 'csv-sweep';

export interface SParamPoint {
  wavelengthNm: number;
  s21: Complex;
  s11: Complex;
}

export interface NumericalTable {
  id: string;
  name: string;
  format: NumericalTableFormat;
  portCount: number;
  points: SParamPoint[];
  createdAt: number;
}

const C_MPS = 299792458;

function freqToWavelengthNm(freqHz: number): number {
  if (freqHz <= 0) return 1550;
  return (C_MPS / freqHz) * 1e9;
}

export function parseLumericalDat(text: string, name: string): NumericalTable | null {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const points: SParamPoint[] = [];

  for (const line of lines) {
    if (line.startsWith('(') || line.startsWith('#')) continue;
    const parts = line.split(/[\s,;]+/).map(Number);
    if (parts.length >= 3 && parts.slice(0, 3).every((n) => Number.isFinite(n))) {
      const [freqHz, mag, phaseRad] = parts;
      points.push({
        wavelengthNm: freqToWavelengthNm(freqHz),
        s21: cFromPolar(mag, phaseRad),
        s11: { re: 0, im: 0 },
      });
    }
  }

  if (points.length === 0) return null;
  points.sort((a, b) => a.wavelengthNm - b.wavelengthNm);
  return {
    id: `import-dat-${Date.now()}`,
    name,
    format: 'lumerical-dat',
    portCount: 2,
    points,
    createdAt: Date.now(),
  };
}

export function parseTouchstoneSnp(text: string, name: string): NumericalTable | null {
  const lines = text.split(/\r?\n/);
  let freqUnitMul = 1e9; // GHz default
  let paramFormat: 'MA' | 'DB' | 'RI' = 'MA';
  const points: SParamPoint[] = [];

  for (const rawLine of lines) {
    const line = rawLine.split('!')[0].trim();
    if (!line) continue;
    if (line.startsWith('#')) {
      const tokens = line.toUpperCase().split(/\s+/);
      if (tokens.includes('HZ')) freqUnitMul = 1;
      else if (tokens.includes('KHZ')) freqUnitMul = 1e3;
      else if (tokens.includes('MHZ')) freqUnitMul = 1e6;
      else if (tokens.includes('GHZ')) freqUnitMul = 1e9;
      else if (tokens.includes('THZ')) freqUnitMul = 1e12;
      if (tokens.includes('DB')) paramFormat = 'DB';
      else if (tokens.includes('RI')) paramFormat = 'RI';
      else paramFormat = 'MA';
      continue;
    }

    const nums = line.split(/\s+/).map(Number);
    if (nums.length < 3 || nums.some((n) => !Number.isFinite(n))) continue;
    const freqHz = nums[0] * freqUnitMul;
    const toComplex = (a: number, b: number): Complex => {
      if (paramFormat === 'RI') return { re: a, im: b };
      if (paramFormat === 'DB') return cFromPolar(Math.pow(10, a / 20), (b * Math.PI) / 180);
      return cFromPolar(a, (b * Math.PI) / 180);
    };

    const s11 = toComplex(nums[1], nums[2]);
    const s21 = nums.length >= 5 ? toComplex(nums[3], nums[4]) : s11;
    points.push({
      wavelengthNm: freqToWavelengthNm(freqHz),
      s11,
      s21,
    });
  }

  if (points.length === 0) return null;
  points.sort((a, b) => a.wavelengthNm - b.wavelengthNm);
  return {
    id: `import-snp-${Date.now()}`,
    name,
    format: 'touchstone-snp',
    portCount: 2,
    points,
    createdAt: Date.now(),
  };
}

export function parseCouplingSweepCsv(text: string, name: string): NumericalTable | null {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const points: SParamPoint[] = [];

  for (const line of lines) {
    if (/^[a-zA-Z#]/.test(line)) continue;
    const nums = line.split(',').map(Number);
    if (nums.length >= 2 && Number.isFinite(nums[0]) && Number.isFinite(nums[1])) {
      const x = nums[0];
      const lossDb = nums[1];
      const mag = Math.pow(10, -Math.max(0, lossDb) / 20);
      points.push({
        wavelengthNm: x > 100 ? x : 1550 + x,
        s21: { re: mag, im: 0 },
        s11: { re: 0, im: 0 },
      });
    }
  }

  if (points.length === 0) return null;
  points.sort((a, b) => a.wavelengthNm - b.wavelengthNm);
  return {
    id: `import-csv-${Date.now()}`,
    name,
    format: 'csv-sweep',
    portCount: 2,
    points,
    createdAt: Date.now(),
  };
}

export function parseNumericalFile(fileName: string, content: string): NumericalTable | null {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.dat')) return parseLumericalDat(content, fileName);
  if (/\.s\d+p$/.test(lower)) return parseTouchstoneSnp(content, fileName);
  if (lower.endsWith('.csv')) return parseCouplingSweepCsv(content, fileName);
  return parseTouchstoneSnp(content, fileName) ?? parseLumericalDat(content, fileName) ?? parseCouplingSweepCsv(content, fileName);
}

export interface LumericalCsvDataset {
  id: string;
  name: string;
  headers: string[];
  rows: number[][];
  axisColumns: string[];
  lossColumns: string[];
  createdAt: number;
}

export function parseGenericLumericalCsv(text: string, name: string): LumericalCsvDataset | null {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length < 2) return null;

  const headerLine = lines.find((l) => /[a-zA-Z]/.test(l) && l.includes(','));
  if (!headerLine) return null;
  const headers = headerLine.split(',').map((h) => h.trim());
  const rows: number[][] = [];

  for (const line of lines) {
    if (line === headerLine || /^[a-zA-Z#]/.test(line)) continue;
    const nums = line.split(',').map((v) => Number(v.trim()));
    if (nums.length === headers.length && nums.every((n) => Number.isFinite(n))) {
      rows.push(nums);
    }
  }
  if (rows.length === 0) return null;

  const lossColumns = headers.filter((h) =>
    /loss|db|overlap|te1|s21|transmission/i.test(h)
  );
  const axisColumns = headers.filter((h) => !lossColumns.includes(h));

  return {
    id: `csv-${Date.now()}`,
    name,
    headers,
    rows,
    axisColumns: axisColumns.length > 0 ? axisColumns : [headers[0]],
    lossColumns: lossColumns.length > 0 ? lossColumns : [headers[headers.length - 1]],
    createdAt: Date.now(),
  };
}

export function evaluateLumericalCsvDataset(
  dataset: LumericalCsvDataset,
  axisValues: Record<string, number>,
  lossColumn?: string
): { lossDb: number; curveX: number[]; curveY: number[]; activeAxis: string; activeLossCol: string } {
  const activeLossCol =
    lossColumn && dataset.headers.includes(lossColumn)
      ? lossColumn
      : dataset.lossColumns[0] ?? dataset.headers[dataset.headers.length - 1];
  const lossIdx = Math.max(0, dataset.headers.indexOf(activeLossCol));
  const activeAxis =
    dataset.axisColumns[dataset.axisColumns.length - 1] ?? dataset.headers[0];
  const axisIdx = Math.max(0, dataset.headers.indexOf(activeAxis));

  // Find closest row matching any secondary axes + interpolate along activeAxis
  let bestRow = dataset.rows[0];
  let bestDist = Infinity;
  for (const row of dataset.rows) {
    let dist = 0;
    for (const ax of dataset.axisColumns) {
      const idx = dataset.headers.indexOf(ax);
      if (idx >= 0 && axisValues[ax] !== undefined) {
        const d = row[idx] - axisValues[ax];
        dist += d * d;
      }
    }
    if (dist < bestDist) {
      bestDist = dist;
      bestRow = row;
    }
  }

  let lossVal = bestRow[lossIdx];
  if (/overlap|transmission/i.test(activeLossCol) && !/db/i.test(activeLossCol)) {
    const pct = lossVal > 1 ? lossVal / 100 : lossVal;
    lossVal = -10 * Math.log10(Math.max(1e-5, pct));
  }

  const curveX: number[] = [];
  const curveY: number[] = [];
  for (const row of dataset.rows) {
    curveX.push(row[axisIdx]);
    curveY.push(row[lossIdx]);
  }

  return {
    lossDb: Math.max(0, lossVal),
    curveX,
    curveY,
    activeAxis,
    activeLossCol,
  };
}

export function evaluateNumericalTableAtWavelength(
  table: NumericalTable,
  wavelengthNm: number
): { s21: Complex; s11: Complex; lossDb: number } {
  const pts = table.points;
  if (pts.length === 0) {
    return { s21: { re: 1, im: 0 }, s11: { re: 0, im: 0 }, lossDb: 0 };
  }
  let p = pts[0];
  if (wavelengthNm >= pts[pts.length - 1].wavelengthNm) {
    p = pts[pts.length - 1];
  } else if (wavelengthNm > pts[0].wavelengthNm) {
    for (let i = 0; i < pts.length - 1; i += 1) {
      if (wavelengthNm >= pts[i].wavelengthNm && wavelengthNm <= pts[i + 1].wavelengthNm) {
        const t = (wavelengthNm - pts[i].wavelengthNm) / (pts[i + 1].wavelengthNm - pts[i].wavelengthNm);
        p = {
          wavelengthNm,
          s21: {
            re: pts[i].s21.re * (1 - t) + pts[i + 1].s21.re * t,
            im: pts[i].s21.im * (1 - t) + pts[i + 1].s21.im * t,
          },
          s11: {
            re: pts[i].s11.re * (1 - t) + pts[i + 1].s11.re * t,
            im: pts[i].s11.im * (1 - t) + pts[i + 1].s11.im * t,
          },
        };
        break;
      }
    }
  }
  const mag2 = p.s21.re * p.s21.re + p.s21.im * p.s21.im;
  return {
    s21: p.s21,
    s11: p.s11,
    lossDb: -10 * Math.log10(Math.max(1e-6, mag2)),
  };
}
