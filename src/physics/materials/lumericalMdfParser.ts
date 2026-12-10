/**
 * Zero-dependency, browser-safe parser for Ansys/Lumerical `.mdf` (Material Data File) v2.0 binaries.
 *
 * Binary layout (little-endian):
 *   - Null-terminated ASCII header: "Lumerical material data file version 2.0\0"
 *   - uint32: numMaterials
 *   - Repeated numMaterials times:
 *     - uint32: numProperties
 *     - Repeated numProperties times:
 *       - uint32: nameLen (includes trailing '\0')
 *       - byte[nameLen]: UTF-8 property name
 *       - uint32: typeCode
 *         - 0 (string):  uint32 strLen, byte[strLen] UTF-8 (null-terminated)
 *         - 1 (float64): uint32 count, float64[count]
 *         - 2 (int32):   uint32 count, int32[count]
 *         - 3 (matrix):  uint32 flags, uint32 totalElems, uint32 ndims, uint32[ndims] dims,
 *                        uint32 isReal (1 = real, 0 = complex), uint32 hasData,
 *                        float64[totalElems] realPart,
 *                        [if isReal === 0] float64[totalElems] imagPart
 *                        (2D matrices are stored column-major)
 */

import { mapUniaxialByCut, type CrystalCut, type MaterialSpec } from './materialLibrary';

const C_LIGHT_M_S = 299_792_458;
const EPS0_F_M = 8.854_187_812_8e-12;
const EXPECTED_HEADER_PREFIX = 'Lumerical material data file version';

export interface ParsedMdfMaterial {
  id: string;
  name: string;
  modelType: string;
  anisotropy: 'isotropic' | 'uniaxial' | 'biaxial';
  colorHex: string;
  constantN?: { nx: number; ny: number; nz: number };
  sampled?: {
    wavelengthsNm: number[];
    nx: number[];
    kx: number[];
    ny?: number[];
    ky?: number[];
    nz?: number[];
    kz?: number[];
  };
  evalIndex: (wavelengthNm: number) => {
    nx: number;
    ny: number;
    nz: number;
    kx: number;
    ky: number;
    kz: number;
  };
  summary1550: string;
}

export interface MdfParseResult {
  version: string;
  materials: ParsedMdfMaterial[];
  warnings: string[];
}

interface MdfMatrix {
  dims: number[];
  isReal: boolean;
  real: Float64Array;
  imag: Float64Array | null;
}

type MdfPropValue = string | number | number[] | MdfMatrix;
type RawMaterialProps = Record<string, MdfPropValue>;

const MODEL_TYPE_NAMES: Record<number, string> = {
  0: 'Dielectric',
  1: 'Conductive',
  2: 'Plasma',
  3: 'Debye',
  4: 'Lorentz',
  5: 'Lorentz/Drude',
  6: 'Sellmeier',
  7: 'Sampled 3D data',
  8: 'PEC',
  9: '(n,k) Material',
  12: 'Analytic Material',
};

class BinaryReader {
  private readonly view: DataView;
  private readonly bytes: Uint8Array;
  private readonly decoder = new TextDecoder('utf-8');
  public offset = 0;

  constructor(buffer: ArrayBuffer) {
    this.view = new DataView(buffer);
    this.bytes = new Uint8Array(buffer);
  }

  get byteLength(): number {
    return this.view.byteLength;
  }

  private ensure(n: number): void {
    if (this.offset + n > this.view.byteLength) {
      throw new Error(
        `Unexpected end of MDF buffer at offset ${this.offset} (needed ${n} bytes, total ${this.view.byteLength}).`
      );
    }
  }

  readNullTerminatedString(): string {
    let end = this.offset;
    while (end < this.bytes.length && this.bytes[end] !== 0) {
      end++;
    }
    if (end >= this.bytes.length) {
      throw new Error(`Unterminated header string at offset ${this.offset}.`);
    }
    const str = this.decoder.decode(this.bytes.subarray(this.offset, end));
    this.offset = end + 1;
    return str;
  }

  readUint32(): number {
    this.ensure(4);
    const val = this.view.getUint32(this.offset, true);
    this.offset += 4;
    return val;
  }

  readInt32(): number {
    this.ensure(4);
    const val = this.view.getInt32(this.offset, true);
    this.offset += 4;
    return val;
  }

  readFloat64(): number {
    this.ensure(8);
    const val = this.view.getFloat64(this.offset, true);
    this.offset += 8;
    return val;
  }

  readLengthPrefixedString(): string {
    const len = this.readUint32();
    this.ensure(len);
    const slice = this.bytes.subarray(this.offset, this.offset + len);
    this.offset += len;
    const trimmed = len > 0 && slice[len - 1] === 0 ? slice.subarray(0, len - 1) : slice;
    return this.decoder.decode(trimmed);
  }

  readFloat64Array(count: number): Float64Array {
    this.ensure(count * 8);
    const out = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = this.view.getFloat64(this.offset, true);
      this.offset += 8;
    }
    return out;
  }
}

/**
 * Convert complex relative permittivity eps = epsR + i * epsI into (n, k)
 * such that (n + i*k)^2 = epsR + i * epsI, with n >= 0.
 */
function epsToNK(epsR: number, epsI: number): { n: number; k: number } {
  if (!Number.isFinite(epsR) || !Number.isFinite(epsI)) {
    return { n: 1, k: 0 };
  }
  const mag = Math.hypot(epsR, epsI);
  const n = Math.sqrt(Math.max(0, 0.5 * (mag + epsR)));
  const kMag = Math.sqrt(Math.max(0, 0.5 * (mag - epsR)));
  const k = epsI < 0 ? -kMag : kMag;
  return { n, k };
}

function rgbFloatToHex(r: number, g: number, b: number): string {
  const toByte = (v: number): string => {
    const clamped = Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0.5));
    return Math.round(clamped * 255)
      .toString(16)
      .padStart(2, '0');
  };
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

function slugifyId(name: string, index: number, usedIds: Set<string>): string {
  const base = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  let candidate = `mdf-${base || `material-${index}`}`;
  if (!usedIds.has(candidate)) {
    usedIds.add(candidate);
    return candidate;
  }
  let suffix = 2;
  while (usedIds.has(`${candidate}-${suffix}`)) {
    suffix++;
  }
  candidate = `${candidate}-${suffix}`;
  usedIds.add(candidate);
  return candidate;
}

function classifyAnisotropy(
  rawFlag: number,
  nx: number,
  ny: number,
  nz: number,
  kx = 0,
  ky = 0,
  kz = 0
): 'isotropic' | 'uniaxial' | 'biaxial' {
  if (rawFlag === 0) return 'isotropic';
  const tol = 1e-5;
  const eqXY = Math.abs(nx - ny) <= tol && Math.abs(kx - ky) <= tol;
  const eqYZ = Math.abs(ny - nz) <= tol && Math.abs(ky - kz) <= tol;
  const eqXZ = Math.abs(nx - nz) <= tol && Math.abs(kx - kz) <= tol;
  if (eqXY && eqYZ) return 'isotropic';
  if (eqXY || eqYZ || eqXZ) return 'uniaxial';
  return 'biaxial';
}

function formatSummary1550(
  modelType: string,
  anisotropy: 'isotropic' | 'uniaxial' | 'biaxial',
  val: { nx: number; ny: number; nz: number; kx: number; ky: number; kz: number }
): string {
  if (modelType === 'PEC') {
    return 'PEC (ideal conductor)';
  }
  const f = (v: number) => v.toFixed(3);
  const maxK = Math.max(Math.abs(val.kx), Math.abs(val.ky), Math.abs(val.kz));
  if (anisotropy === 'isotropic') {
    return maxK >= 1e-4 ? `n = ${f(val.nx)}, k = ${f(val.kx)}` : `n = ${f(val.nx)}`;
  }
  if (maxK >= 1e-4) {
    return `nx = ${f(val.nx)}, ny = ${f(val.ny)}, nz = ${f(val.nz)} (k: ${f(val.kx)}/${f(val.ky)}/${f(val.kz)})`;
  }
  return `nx = ${f(val.nx)}, ny = ${f(val.ny)}, nz = ${f(val.nz)}`;
}

function interpSorted(xs: number[], ys: number[], x: number): number {
  const n = xs.length;
  if (n === 0) return 0;
  if (n === 1 || x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const dx = xs[hi] - xs[lo];
  if (dx <= 0) return ys[lo];
  const t = (x - xs[lo]) / dx;
  return ys[lo] + t * (ys[hi] - ys[lo]);
}

function getDiagonal3x3(mat: MdfMatrix | undefined): {
  r: [number, number, number];
  i: [number, number, number];
} {
  if (!mat || mat.real.length === 0) {
    return { r: [1, 1, 1], i: [0, 0, 0] };
  }
  if (mat.real.length >= 9) {
    const r: [number, number, number] = [mat.real[0], mat.real[4], mat.real[8]];
    const i: [number, number, number] = mat.imag
      ? [mat.imag[0], mat.imag[4], mat.imag[8]]
      : [0, 0, 0];
    return { r, i };
  }
  const r0 = mat.real[0];
  const i0 = mat.imag ? mat.imag[0] : 0;
  return { r: [r0, r0, r0], i: [i0, i0, i0] };
}

/**
 * Safe, zero-eval recursive-descent mathematical expression evaluator
 * for Lumerical Analytic Material formulas (supports +, -, *, /, ^, parentheses,
 * unary +/-, variables w, f, l, pi, c, x1..xN, and common math functions).
 */
function evalMathExpr(expr: string, vars: Record<string, number>): number {
  const src = expr.trim();
  if (!src) return 0;
  let pos = 0;

  const skipWs = () => {
    while (pos < src.length && /\s/.test(src[pos])) pos++;
  };

  const parseExpr = (): number => {
    let val = parseTerm();
    while (true) {
      skipWs();
      const ch = src[pos];
      if (ch === '+') {
        pos++;
        val += parseTerm();
      } else if (ch === '-') {
        pos++;
        val -= parseTerm();
      } else {
        break;
      }
    }
    return val;
  };

  const parseTerm = (): number => {
    let val = parseUnary();
    while (true) {
      skipWs();
      const ch = src[pos];
      if (ch === '*') {
        pos++;
        val *= parseUnary();
      } else if (ch === '/') {
        pos++;
        const denom = parseUnary();
        val = denom === 0 ? 0 : val / denom;
      } else {
        break;
      }
    }
    return val;
  };

  const parseUnary = (): number => {
    skipWs();
    if (src[pos] === '+') {
      pos++;
      return parseUnary();
    }
    if (src[pos] === '-') {
      pos++;
      return -parseUnary();
    }
    return parsePower();
  };

  const parsePower = (): number => {
    const base = parsePrimary();
    skipWs();
    if (src[pos] === '^') {
      pos++;
      const exp = parseUnary();
      return Math.pow(base, exp);
    }
    return base;
  };

  const parsePrimary = (): number => {
    skipWs();
    if (src[pos] === '(') {
      pos++;
      const val = parseExpr();
      skipWs();
      if (src[pos] === ')') pos++;
      return val;
    }

    // Number literal (including scientific notation like 1e-9)
    const numMatch = src.slice(pos).match(/^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/);
    if (numMatch) {
      pos += numMatch[0].length;
      return Number(numMatch[0]);
    }

    // Identifier or function call
    const idMatch = src.slice(pos).match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (idMatch) {
      const name = idMatch[0];
      pos += name.length;
      skipWs();
      if (src[pos] === '(') {
        pos++;
        const arg = parseExpr();
        skipWs();
        if (src[pos] === ')') pos++;
        switch (name.toLowerCase()) {
          case 'sqrt':
            return Math.sqrt(Math.max(0, arg));
          case 'abs':
            return Math.abs(arg);
          case 'exp':
            return Math.exp(arg);
          case 'log':
          case 'ln':
            return Math.log(arg);
          case 'log10':
            return Math.log10(arg);
          case 'sin':
            return Math.sin(arg);
          case 'cos':
            return Math.cos(arg);
          case 'tan':
            return Math.tan(arg);
          default:
            return arg;
        }
      }
      if (name in vars) return vars[name];
      if (name.toLowerCase() === 'pi') return Math.PI;
      if (name.toLowerCase() === 'e') return Math.E;
      return 0;
    }

    return 0;
  };

  const result = parseExpr();
  return Number.isFinite(result) ? result : 0;
}

function asNumber(v: MdfPropValue | undefined, fallback = 0): number {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (Array.isArray(v) && typeof v[0] === 'number' && Number.isFinite(v[0])) return v[0];
  return fallback;
}

function asString(v: MdfPropValue | undefined, fallback = ''): string {
  return typeof v === 'string' ? v : fallback;
}

function asMatrix(v: MdfPropValue | undefined): MdfMatrix | undefined {
  return v && typeof v === 'object' && 'real' in v ? (v as MdfMatrix) : undefined;
}

function buildMaterial(
  props: RawMaterialProps,
  index: number,
  usedIds: Set<string>,
  warnings: string[]
): ParsedMdfMaterial {
  const name = asString(props.name, `Material ${index + 1}`);
  const id = slugifyId(name, index, usedIds);
  const typeCode = Math.round(asNumber(props.type, 0));
  const modelType = MODEL_TYPE_NAMES[typeCode] ?? `Unknown (${typeCode})`;
  const rawAniso = Math.round(asNumber(props.anisotropy, 0));
  const colorHex = rgbFloatToHex(
    asNumber(props.red, 0.5),
    asNumber(props.green, 0.5),
    asNumber(props.blue, 0.5)
  );

  // Type 7: Sampled 3D data
  if (typeCode === 7) {
    const freqMat = asMatrix(props.frequency);
    const permMat = asMatrix(props.permittivity);
    if (!freqMat || !permMat || freqMat.real.length === 0) {
      warnings.push(`Material "${name}" (Sampled 3D data) is missing frequency or permittivity tables.`);
      const evalIndex = () => ({ nx: 1, ny: 1, nz: 1, kx: 0, ky: 0, kz: 0 });
      return {
        id,
        name,
        modelType,
        anisotropy: 'isotropic',
        colorHex,
        evalIndex,
        summary1550: 'n = 1.000',
      };
    }

    const nFreq = freqMat.real.length;
    const cols = permMat.dims.length >= 2 ? permMat.dims[1] : 1;
    const isDiagonal = cols >= 3 && permMat.real.length >= 3 * nFreq;

    interface SampleRow {
      wlNm: number;
      nx: number;
      kx: number;
      ny: number;
      ky: number;
      nz: number;
      kz: number;
    }

    const rows: SampleRow[] = [];
    for (let i = 0; i < nFreq; i++) {
      const freqHz = freqMat.real[i];
      if (!Number.isFinite(freqHz) || freqHz <= 0) continue;
      const wlNm = (C_LIGHT_M_S / freqHz) * 1e9;
      if (!Number.isFinite(wlNm) || wlNm <= 0) continue;

      const erX = permMat.real[i];
      const eiX = permMat.imag ? permMat.imag[i] : 0;
      const nkX = epsToNK(erX, eiX);

      if (isDiagonal) {
        const erY = permMat.real[nFreq + i];
        const eiY = permMat.imag ? permMat.imag[nFreq + i] : 0;
        const nkY = epsToNK(erY, eiY);

        const erZ = permMat.real[2 * nFreq + i];
        const eiZ = permMat.imag ? permMat.imag[2 * nFreq + i] : 0;
        const nkZ = epsToNK(erZ, eiZ);

        rows.push({
          wlNm,
          nx: nkX.n,
          kx: nkX.k,
          ny: nkY.n,
          ky: nkY.k,
          nz: nkZ.n,
          kz: nkZ.k,
        });
      } else {
        rows.push({
          wlNm,
          nx: nkX.n,
          kx: nkX.k,
          ny: nkX.n,
          ky: nkX.k,
          nz: nkX.n,
          kz: nkX.k,
        });
      }
    }

    rows.sort((a, b) => a.wlNm - b.wlNm);

    // Deduplicate identical wavelengths (keeping last)
    const deduped: SampleRow[] = [];
    for (const r of rows) {
      if (deduped.length > 0 && Math.abs(deduped[deduped.length - 1].wlNm - r.wlNm) < 1e-9) {
        deduped[deduped.length - 1] = r;
      } else {
        deduped.push(r);
      }
    }

    const wavelengthsNm = deduped.map((r) => r.wlNm);
    const nxArr = deduped.map((r) => r.nx);
    const kxArr = deduped.map((r) => r.kx);
    const nyArr = isDiagonal ? deduped.map((r) => r.ny) : undefined;
    const kyArr = isDiagonal ? deduped.map((r) => r.ky) : undefined;
    const nzArr = isDiagonal ? deduped.map((r) => r.nz) : undefined;
    const kzArr = isDiagonal ? deduped.map((r) => r.kz) : undefined;

    const evalIndex = (wavelengthNm: number) => {
      const nx = interpSorted(wavelengthsNm, nxArr, wavelengthNm);
      const kx = interpSorted(wavelengthsNm, kxArr, wavelengthNm);
      if (isDiagonal && nyArr && kyArr && nzArr && kzArr) {
        return {
          nx,
          ny: interpSorted(wavelengthsNm, nyArr, wavelengthNm),
          nz: interpSorted(wavelengthsNm, nzArr, wavelengthNm),
          kx,
          ky: interpSorted(wavelengthsNm, kyArr, wavelengthNm),
          kz: interpSorted(wavelengthsNm, kzArr, wavelengthNm),
        };
      }
      return { nx, ny: nx, nz: nx, kx, ky: kx, kz: kx };
    };

    const at1550 = evalIndex(1550);
    // Classify anisotropy across the sampled range (checking midpoint & 1550 nm)
    const mid = deduped[Math.floor(deduped.length / 2)];
    const anisotropy = isDiagonal
      ? classifyAnisotropy(
          rawAniso || 1,
          mid ? mid.nx : at1550.nx,
          mid ? mid.ny : at1550.ny,
          mid ? mid.nz : at1550.nz,
          mid ? mid.kx : at1550.kx,
          mid ? mid.ky : at1550.ky,
          mid ? mid.kz : at1550.kz
        )
      : 'isotropic';

    const sampled: ParsedMdfMaterial['sampled'] = isDiagonal
      ? { wavelengthsNm, nx: nxArr, kx: kxArr, ny: nyArr, ky: kyArr, nz: nzArr, kz: kzArr }
      : { wavelengthsNm, nx: nxArr, kx: kxArr };

    return {
      id,
      name,
      modelType,
      anisotropy,
      colorHex,
      sampled,
      evalIndex,
      summary1550: formatSummary1550(modelType, anisotropy, at1550),
    };
  }

  // Type 0 (Dielectric) & Type 9 ((n,k) Material): constant 3x3 permittivity
  if (typeCode === 0 || typeCode === 9) {
    const diag = getDiagonal3x3(asMatrix(props.permittivity));
    const nkX = epsToNK(diag.r[0], diag.i[0]);
    const nkY = epsToNK(diag.r[1], diag.i[1]);
    const nkZ = epsToNK(diag.r[2], diag.i[2]);

    const constantN = { nx: nkX.n, ny: nkY.n, nz: nkZ.n };
    const evalIndex = () => ({
      nx: nkX.n,
      ny: nkY.n,
      nz: nkZ.n,
      kx: nkX.k,
      ky: nkY.k,
      kz: nkZ.k,
    });
    const at1550 = evalIndex();
    const anisotropy = classifyAnisotropy(rawAniso, nkX.n, nkY.n, nkZ.n, nkX.k, nkY.k, nkZ.k);

    return {
      id,
      name,
      modelType,
      anisotropy,
      colorHex,
      constantN,
      evalIndex,
      summary1550: formatSummary1550(modelType, anisotropy, at1550),
    };
  }

  // Type 6: Sellmeier (coefficients0..coefficients6 as 3x3 diagonal matrices, lambda in um)
  if (typeCode === 6) {
    const c = [0, 1, 2, 3, 4, 5, 6].map((k) => getDiagonal3x3(asMatrix(props[`coefficients${k}`])).r);

    const evalAxis = (axis: 0 | 1 | 2, wlUm: number) => {
      const l2 = wlUm * wlUm;
      let eps = c[0][axis];
      for (let term = 0; term < 3; term++) {
        const b = c[1 + term * 2][axis];
        const cSq = c[2 + term * 2][axis];
        if (b !== 0) {
          const denom = l2 - cSq;
          if (Math.abs(denom) > 1e-12) {
            eps += (b * l2) / denom;
          }
        }
      }
      return epsToNK(eps, 0);
    };

    const evalIndex = (wavelengthNm: number) => {
      const wlUm = Math.max(1e-4, wavelengthNm) * 1e-3;
      const nkX = evalAxis(0, wlUm);
      const nkY = evalAxis(1, wlUm);
      const nkZ = evalAxis(2, wlUm);
      return {
        nx: nkX.n,
        ny: nkY.n,
        nz: nkZ.n,
        kx: nkX.k,
        ky: nkY.k,
        kz: nkZ.k,
      };
    };

    const at1550 = evalIndex(1550);
    const anisotropy = classifyAnisotropy(
      rawAniso,
      at1550.nx,
      at1550.ny,
      at1550.nz,
      at1550.kx,
      at1550.ky,
      at1550.kz
    );

    return {
      id,
      name,
      modelType,
      anisotropy,
      colorHex,
      evalIndex,
      summary1550: formatSummary1550(modelType, anisotropy, at1550),
    };
  }

  // Type 8: PEC (Perfect Electrical Conductor)
  if (typeCode === 8) {
    const evalIndex = () => ({ nx: 0, ny: 0, nz: 0, kx: 1e6, ky: 1e6, kz: 1e6 });
    return {
      id,
      name,
      modelType,
      anisotropy: 'isotropic',
      colorHex,
      evalIndex,
      summary1550: 'PEC (ideal conductor)',
    };
  }

  // Type 12: Analytic Material
  if (typeCode === 12) {
    const defineByIndex = Math.round(asNumber(props.defineByIndex, 0)) === 1;
    const paramMat = asMatrix(props.parameters);
    const paramArr = paramMat ? Array.from(paramMat.real) : [];
    const realExprs: [string, string, string] = [
      asString(props.real_eps1, '1'),
      asString(props.real_eps2, asString(props.real_eps1, '1')),
      asString(props.real_eps3, asString(props.real_eps1, '1')),
    ];
    const imagExprs: [string, string, string] = [
      asString(props.imag_eps1, '0'),
      asString(props.imag_eps2, asString(props.imag_eps1, '0')),
      asString(props.imag_eps3, asString(props.imag_eps1, '0')),
    ];

    const evalIndex = (wavelengthNm: number) => {
      const wlM = Math.max(1e-12, wavelengthNm * 1e-9);
      const f = C_LIGHT_M_S / wlM;
      const w = 2 * Math.PI * f;
      const vars: Record<string, number> = {
        w,
        f,
        l: wlM,
        c: C_LIGHT_M_S,
        pi: Math.PI,
      };
      for (let i = 0; i < paramArr.length; i++) {
        vars[`x${i + 1}`] = paramArr[i];
      }

      const axes = ([0, 1, 2] as const).map((a) => {
        const re = evalMathExpr(realExprs[a], vars);
        const im = evalMathExpr(imagExprs[a], vars);
        return defineByIndex ? { n: Math.max(0, re), k: im } : epsToNK(re, im);
      });

      return {
        nx: axes[0].n,
        ny: axes[1].n,
        nz: axes[2].n,
        kx: axes[0].k,
        ky: axes[1].k,
        kz: axes[2].k,
      };
    };

    const at1550 = evalIndex(1550);
    const anisotropy = classifyAnisotropy(
      rawAniso,
      at1550.nx,
      at1550.ny,
      at1550.nz,
      at1550.kx,
      at1550.ky,
      at1550.kz
    );

    return {
      id,
      name,
      modelType,
      anisotropy,
      colorHex,
      evalIndex,
      summary1550: formatSummary1550(modelType, anisotropy, at1550),
    };
  }

  // Type 1: Conductive (permittivity + conductivity sigma)
  if (typeCode === 1) {
    const diagPerm = getDiagonal3x3(asMatrix(props.permittivity));
    const diagCond = getDiagonal3x3(asMatrix(props.conductivity));

    const evalIndex = (wavelengthNm: number) => {
      const wlM = Math.max(1e-12, wavelengthNm * 1e-9);
      const omega = (2 * Math.PI * C_LIGHT_M_S) / wlM;
      const nkX = epsToNK(diagPerm.r[0], diagPerm.i[0] + diagCond.r[0] / (omega * EPS0_F_M));
      const nkY = epsToNK(diagPerm.r[1], diagPerm.i[1] + diagCond.r[1] / (omega * EPS0_F_M));
      const nkZ = epsToNK(diagPerm.r[2], diagPerm.i[2] + diagCond.r[2] / (omega * EPS0_F_M));
      return {
        nx: nkX.n,
        ny: nkY.n,
        nz: nkZ.n,
        kx: nkX.k,
        ky: nkY.k,
        kz: nkZ.k,
      };
    };

    const at1550 = evalIndex(1550);
    const anisotropy = classifyAnisotropy(
      rawAniso,
      at1550.nx,
      at1550.ny,
      at1550.nz,
      at1550.kx,
      at1550.ky,
      at1550.kz
    );

    return {
      id,
      name,
      modelType,
      anisotropy,
      colorHex,
      evalIndex,
      summary1550: formatSummary1550(modelType, anisotropy, at1550),
    };
  }

  // Fallback for other Lumerical model types
  warnings.push(
    `Material "${name}" uses model type "${modelType}" (code ${typeCode}); falling back to static permittivity if present.`
  );
  const diag = getDiagonal3x3(asMatrix(props.permittivity));
  const nkX = epsToNK(diag.r[0], diag.i[0]);
  const nkY = epsToNK(diag.r[1], diag.i[1]);
  const nkZ = epsToNK(diag.r[2], diag.i[2]);
  const evalIndex = () => ({
    nx: nkX.n,
    ny: nkY.n,
    nz: nkZ.n,
    kx: nkX.k,
    ky: nkY.k,
    kz: nkZ.k,
  });
  const at1550 = evalIndex();
  const anisotropy = classifyAnisotropy(rawAniso, nkX.n, nkY.n, nkZ.n, nkX.k, nkY.k, nkZ.k);

  return {
    id,
    name,
    modelType,
    anisotropy,
    colorHex,
    constantN: { nx: nkX.n, ny: nkY.n, nz: nkZ.n },
    evalIndex,
    summary1550: formatSummary1550(modelType, anisotropy, at1550),
  };
}

/**
 * Parse a Lumerical `.mdf` v2.0 binary file from an `ArrayBuffer`.
 */
export function parseLumericalMdf(buffer: ArrayBuffer): MdfParseResult {
  const warnings: string[] = [];
  const reader = new BinaryReader(buffer);

  const header = reader.readNullTerminatedString();
  if (!header.startsWith(EXPECTED_HEADER_PREFIX)) {
    throw new Error(
      `Invalid Lumerical MDF header: expected "${EXPECTED_HEADER_PREFIX}...", got "${header.slice(0, 64)}".`
    );
  }
  const versionMatch = header.match(/version\s+([0-9.]+)/i);
  const version = versionMatch ? versionMatch[1] : header;

  const numMaterials = reader.readUint32();
  const materials: ParsedMdfMaterial[] = [];
  const usedIds = new Set<string>();

  for (let m = 0; m < numMaterials; m++) {
    const numProps = reader.readUint32();
    const props: RawMaterialProps = {};

    for (let p = 0; p < numProps; p++) {
      const propName = reader.readLengthPrefixedString();
      const typeCode = reader.readUint32();

      switch (typeCode) {
        case 0: {
          props[propName] = reader.readLengthPrefixedString();
          break;
        }
        case 1: {
          const count = reader.readUint32();
          if (count === 1) {
            props[propName] = reader.readFloat64();
          } else {
            const arr: number[] = [];
            for (let i = 0; i < count; i++) arr.push(reader.readFloat64());
            props[propName] = arr;
          }
          break;
        }
        case 2: {
          const count = reader.readUint32();
          if (count === 1) {
            props[propName] = reader.readInt32();
          } else {
            const arr: number[] = [];
            for (let i = 0; i < count; i++) arr.push(reader.readInt32());
            props[propName] = arr;
          }
          break;
        }
        case 3: {
          reader.readUint32(); // flags / reserved (0)
          const totalElems = reader.readUint32();
          const ndims = reader.readUint32();
          const dims: number[] = [];
          for (let d = 0; d < ndims; d++) {
            dims.push(reader.readUint32());
          }
          const isRealFlag = reader.readUint32();
          reader.readUint32(); // hasData (1 or 0)
          const isReal = isRealFlag !== 0;
          const real = reader.readFloat64Array(totalElems);
          const imag = isReal ? null : reader.readFloat64Array(totalElems);
          props[propName] = { dims, isReal, real, imag };
          break;
        }
        default:
          throw new Error(
            `Unsupported MDF property type code ${typeCode} for property "${propName}" in material #${m} at offset ${reader.offset}.`
          );
      }
    }

    materials.push(buildMaterial(props, m, usedIds, warnings));
  }

  if (reader.offset < reader.byteLength) {
    warnings.push(
      `Parsed ${numMaterials} materials, with ${reader.byteLength - reader.offset} trailing unread bytes.`
    );
  }

  return { version, materials, warnings };
}

function extractUniaxialNoNe(
  nx: number,
  ny: number,
  nz: number
): { no: number; ne: number } | null {
  const tol = 1e-4;
  const eqXY = Math.abs(nx - ny) <= tol;
  const eqYZ = Math.abs(ny - nz) <= tol;
  const eqXZ = Math.abs(nx - nz) <= tol;
  if (eqXY && !eqXZ) return { no: 0.5 * (nx + ny), ne: nz };
  if (eqYZ && !eqXY) return { no: 0.5 * (ny + nz), ne: nx };
  if (eqXZ && !eqXY) return { no: 0.5 * (nx + nz), ne: ny };
  return null;
}

function makeShortLabel(name: string): string {
  const cleaned = name.replace(/^!+/, '').trim();
  if (cleaned.length <= 20) return cleaned;
  const beforeDash = cleaned.split(/\s+-\s+/)[0]?.trim();
  if (beforeDash && beforeDash.length <= 20) return beforeDash;
  return `${cleaned.slice(0, 18).trimEnd()}…`;
}

/**
 * Convert parsed Lumerical `.mdf` materials into `MaterialSpec[]` ready for
 * `registerImportedMaterialSpecs(...)` and `localStorage` persistence.
 */
export function mdfMaterialsToMaterialSpecs(materials: ParsedMdfMaterial[]): MaterialSpec[] {
  return materials.map((m): MaterialSpec => {
    const at1550 = m.evalIndex(1550);
    const maxK1550 = Math.max(Math.abs(at1550.kx), Math.abs(at1550.ky), Math.abs(at1550.kz));
    const isMetal = m.modelType === 'PEC' || maxK1550 > 0.5;
    const n1550 = (at1550.nx + at1550.ny + at1550.nz) / 3;

    // Build serializedData so localStorage hydration preserves dispersion even for Sellmeier/Analytic models
    let serializedData: MaterialSpec['serializedData'];
    if (m.sampled && m.sampled.wavelengthsNm.length > 0) {
      serializedData = { sampled: m.sampled };
    } else if (m.constantN) {
      serializedData = { constantN: { ...m.constantN } };
    } else if (m.modelType === 'Sellmeier' || m.modelType === 'Analytic Material') {
      const wavelengthsNm: number[] = [];
      const nx: number[] = [];
      const kx: number[] = [];
      const isAniso = m.anisotropy !== 'isotropic';
      const ny: number[] | undefined = isAniso ? [] : undefined;
      const ky: number[] | undefined = isAniso ? [] : undefined;
      const nz: number[] | undefined = isAniso ? [] : undefined;
      const kz: number[] | undefined = isAniso ? [] : undefined;
      for (let wl = 400; wl <= 2000; wl += 25) {
        const v = m.evalIndex(wl);
        wavelengthsNm.push(wl);
        nx.push(v.nx);
        kx.push(v.kx);
        if (isAniso && ny && ky && nz && kz) {
          ny.push(v.ny);
          ky.push(v.ky);
          nz.push(v.nz);
          kz.push(v.kz);
        }
      }
      serializedData = {
        sampled: isAniso ? { wavelengthsNm, nx, kx, ny, ky, nz, kz } : { wavelengthsNm, nx, kx },
      };
    } else {
      serializedData = {
        constantN: { nx: at1550.nx, ny: at1550.ny, nz: at1550.nz },
      };
    }

    const anisotropy: MaterialSpec['anisotropy'] =
      m.anisotropy === 'isotropic' && isMetal ? 'metal-ade' : m.anisotropy;

    return {
      id: m.id,
      name: m.name,
      shortLabel: makeShortLabel(m.name),
      anisotropy,
      source: 'lumerical-mdf',
      citation: `Lumerical .mdf (${m.modelType})`,
      evalIndex: (wavelengthNm: number, cut?: CrystalCut) => {
        const v = m.evalIndex(wavelengthNm);
        const k = (Math.abs(v.kx) + Math.abs(v.ky) + Math.abs(v.kz)) / 3;
        if (m.anisotropy === 'uniaxial') {
          const uni = extractUniaxialNoNe(v.nx, v.ny, v.nz);
          if (uni) {
            if (cut) {
              const mapped = mapUniaxialByCut(uni.no, uni.ne, cut);
              return { ...mapped, k };
            }
            return { nx: v.nx, ny: v.ny, nz: v.nz, k, no: uni.no, ne: uni.ne };
          }
        }
        return { nx: v.nx, ny: v.ny, nz: v.nz, k };
      },
      visual: {
        colorHex: m.colorHex,
        opacity: 1.0,
        roughness: isMetal ? 0.25 : 0.38,
        metalness: isMetal ? 0.85 : 0.08,
        ior: Math.max(1.0, Math.min(3.5, n1550)),
      },
      serializedData,
    };
  });
}
