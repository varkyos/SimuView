/**
 * Universal Lumerical & Tidy3D Compact Model Importer + Standard Exporter.
 *
 * Automatically identifies and parses simulation exports from:
 *   1. Ansys Lumerical INTERCONNECT multi-port `.dat` S-parameter files
 *      (both full tuple-header blocks `("port 2","TE",1,"port 1",1,"transmission")`
 *      and legacy 3-column `freq mag phase` files)
 *   2. Touchstone `.s1p / .s2p / .s3p / .s4p` (IEEE / Lumerical / Tidy3D `skrf` / VNA)
 *      with complete multi-line row continuation, RI/MA/DB formats, Hz..THz units,
 *      and standard 2-port `S11 S21 S12 S22` ordering.
 *   3. Flexcompute Tidy3D JSON exports (`ComponentModeler` S-matrix, `ModeSolver`,
 *      `FieldProjectionAngleMonitor` / k-space far-field, or `simuview-compact-model/v1`).
 *   4. Lumerical & Tidy3D CSV/TXT tables — auto-classified into:
 *        - `s-matrix`       (complex S21/S31/S11 re/im or mag/phase vs wavelength/freq)
 *        - `mode-fde`       (n_eff, n_g, k_eff or loss dB/cm, V_pi vs wavelength)
 *        - `far-field`      (theta_deg / theta_rad / ux vs |E|^2 / E_re,E_im / dB)
 *        - `coupling-sweep` (dx, dy, gap_z vs coupling loss dB / overlap %)
 *
 * Also exports SimuView models to Touchstone `.sNp` & canonical JSON, and provides
 * turnkey Python (`tidy3d`) and Lumerical (`.lsf`) export bridge scripts.
 */
import type { SimuViewCircuit } from '../../circuit/circuitSchema';
import { cFromPolar, type Complex } from '../solver/complex';
import {
  CANONICAL_JSON_SCHEMA,
  computeFarFieldDiagnostics,
  computeSMatrixDiagnostics,
  resampleFarFieldTo121,
  type CanonicalCompactModel,
  type CompactModelSource,
  type CouplingSweepCompactModel,
  type FarFieldCompactModel,
  type ModeFdeCompactModel,
  type ModeFdeSample,
  type SMatrixCompactModel,
  type SMatrixSample,
} from './compactModel';

const C_MPS = 299_792_458;

export interface AutoMatchTarget {
  targetType: 'node' | 'transition';
  targetId: string;
  connectionEnd?: 'start' | 'end';
}

export interface UniversalParseResult {
  ok: boolean;
  model?: CanonicalCompactModel;
  detectedFormat: string;
  summary: string;
  error?: string;
  autoMatchTarget?: AutoMatchTarget;
}

export interface BatchImportItem {
  fileName: string;
  parseResult: UniversalParseResult;
  autoMatchTarget?: AutoMatchTarget;
  matchedLabel: string | null;
}

/**
 * Detect SimuView auto-match target metadata from either:
 *   1. Embedded JSON `simuviewTarget` / `metadata.simuviewTarget`
 *   2. Comment header `# simuview_target_id=node:<id>` or `transition:<connId>:<start|end>`
 *   3. Standardized filename `simuview__node__<id>__...` or `simuview__transition__<connId>__<start|end>__...`
 */
function detectAutoMatchTarget(
  fileName: string,
  content: string,
): AutoMatchTarget | undefined {
  const trimmed = content.trim();

  // 1. JSON embedded simuviewTarget
  if (trimmed.startsWith('{')) {
    try {
      const obj = JSON.parse(trimmed) as Record<string, unknown>;
      const rawTarget = (obj.simuviewTarget ??
        (obj.metadata && typeof obj.metadata === 'object'
          ? (obj.metadata as Record<string, unknown>).simuviewTarget
          : undefined)) as Record<string, unknown> | undefined;
      if (
        rawTarget &&
        (rawTarget.targetType === 'node' || rawTarget.targetType === 'transition') &&
        typeof rawTarget.targetId === 'string' &&
        rawTarget.targetId.length > 0
      ) {
        const end =
          rawTarget.connectionEnd === 'start' || rawTarget.connectionEnd === 'end'
            ? rawTarget.connectionEnd
            : undefined;
        return {
          targetType: rawTarget.targetType,
          targetId: rawTarget.targetId,
          ...(end ? { connectionEnd: end } : {}),
        };
      }
    } catch {
      // Ignore JSON parse errors here
    }
  }

  // 2. Comment header `# simuview_target_id=...`
  const headerMatch = trimmed.match(/simuview_target_id\s*=\s*([^\s\r\n]+)/i);
  if (headerMatch) {
    const token = headerMatch[1].trim();
    if (token.startsWith('node:')) {
      return { targetType: 'node', targetId: token.slice(5) };
    }
    if (token.startsWith('transition:')) {
      const rest = token.slice(11);
      const lastColon = rest.lastIndexOf(':');
      if (lastColon > 0) {
        const endStr = rest.slice(lastColon + 1);
        if (endStr === 'start' || endStr === 'end') {
          return {
            targetType: 'transition',
            targetId: rest.slice(0, lastColon),
            connectionEnd: endStr,
          };
        }
      }
      return { targetType: 'transition', targetId: rest, connectionEnd: 'end' };
    }
  }

  // 3. Standardized filename convention: simuview__node__<id>__... or simuview__transition__<connId>__<start|end>__...
  const baseName = fileName.split(/[\\/]/).pop() ?? fileName;
  const transMatch = baseName.match(/^simuview__transition__(.+?)__(start|end)__/i);
  if (transMatch) {
    return {
      targetType: 'transition',
      targetId: transMatch[1],
      connectionEnd: transMatch[2].toLowerCase() as 'start' | 'end',
    };
  }
  const nodeMatch = baseName.match(/^simuview__node__(.+?)__/i);
  if (nodeMatch) {
    return {
      targetType: 'node',
      targetId: nodeMatch[1],
    };
  }

  return undefined;
}

/** Convert an arbitrary wavelength or frequency scalar into nanometers using header hints + magnitude heuristics. */
function normalizeAxisToWavelengthNm(value: number, headerHint: string): number {
  const h = headerHint.toLowerCase();
  if (!Number.isFinite(value) || value <= 0) return 1550;

  if (h.includes('thz')) return (C_MPS / (value * 1e12)) * 1e9;
  if (h.includes('ghz')) return (C_MPS / (value * 1e9)) * 1e9;
  if (h.includes('mhz')) return (C_MPS / (value * 1e6)) * 1e9;
  if (h.includes('hz') || h === 'f' || h.includes('freq')) {
    // Distinguish Hz (~1.93e14) vs THz (~193.4)
    if (value > 1e10) return (C_MPS / value) * 1e9;
    if (value > 10 && value < 2000) return (C_MPS / (value * 1e12)) * 1e9;
  }
  if (h.includes('nm')) return value;
  if (h.includes('um') || h.includes('µm') || h.includes('micron')) return value * 1e3;
  if (h.includes('(m)') || h.endsWith('_m')) return value * 1e9;

  // Magnitude heuristics when header lacks explicit units
  if (value > 1e11) return (C_MPS / value) * 1e9; // Hz (e.g. 1.934e14)
  if (value > 1e-7 && value < 1e-4) return value * 1e9; // meters (e.g. 1.55e-6)
  if (value > 0.2 && value < 20) return value * 1e3; // microns (e.g. 1.55)
  if (value >= 200 && value <= 5000) return value; // nanometers (e.g. 1550)
  return (C_MPS / (value * 1e12)) * 1e9; // THz fallback
}

/** Parse Python/JSON complex encodings like {re, im}, [re, im], "(0.7-0.1j)", or plain number. */
function parseComplexToken(val: unknown): Complex | null {
  if (typeof val === 'number' && Number.isFinite(val)) return { re: val, im: 0 };
  if (Array.isArray(val) && val.length >= 2) {
    const re = Number(val[0]);
    const im = Number(val[1]);
    if (Number.isFinite(re) && Number.isFinite(im)) return { re, im };
  }
  if (val && typeof val === 'object') {
    const obj = val as Record<string, unknown>;
    const re = Number(obj.re ?? obj.real ?? obj.r ?? 0);
    const im = Number(obj.im ?? obj.imag ?? obj.i ?? 0);
    if (Number.isFinite(re) && Number.isFinite(im)) return { re, im };
  }
  if (typeof val === 'string') {
    const s = val.trim().replace(/[()]/g, '').replace(/\s+/g, '');
    if (!s) return null;
    // Match pure real
    if (!/[ij]/i.test(s)) {
      const n = Number(s);
      return Number.isFinite(n) ? { re: n, im: 0 } : null;
    }
    // Match a+bj or a-bj (accounting for scientific notation e-05 / e+05)
    const m = s.match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)?([+-]?(?:\d+\.?\d*|\.\d+)?(?:e[+-]?\d+)?)[ij]$/i);
    if (m) {
      const re = m[1] ? Number(m[1]) : 0;
      const imStr = m[2];
      const im =
        imStr === '' || imStr === '+' ? 1 : imStr === '-' ? -1 : Number(imStr);
      if (Number.isFinite(re) && Number.isFinite(im)) return { re, im };
    }
  }
  return null;
}

function defaultPortNames(portCount: number): string[] {
  if (portCount === 1) return ['in'];
  if (portCount === 2) return ['in', 'out'];
  if (portCount === 3) return ['in', 'out-top', 'out-bot'];
  if (portCount === 4) return ['in-a', 'out-t', 'out-r', 'in-b'];
  return Array.from({ length: portCount }, (_, i) => `port-${i + 1}`);
}

/**
 * 1. Parse Lumerical INTERCONNECT `.dat` S-parameter format (full multi-port blocks + legacy 3-col).
 *
 * Standard Lumerical block header:
 *   ("port 2","TE",1,"port 1",1,"transmission")
 *   (101,3)
 *   1.93414e14  0.692  -1.42
 */
export function parseLumericalInterconnectDat(
  text: string,
  fileName: string,
): SMatrixCompactModel | null {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length === 0) return null;

  // Detect multi-port tuple headers
  const tupleRe = /^\(\s*"([^"]+)"\s*,\s*"([^"]*)"\s*,\s*(\d+)\s*,\s*"([^"]+)"\s*,\s*(\d+)/;
  const portOrder: string[] = [];
  const getPortIdx = (label: string): number => {
    const clean = label.trim();
    const existing = portOrder.indexOf(clean);
    if (existing >= 0) return existing;
    portOrder.push(clean);
    return portOrder.length - 1;
  };

  interface BlockData {
    outPort: number;
    inPort: number;
    rows: Array<{ wavelengthNm: number; value: Complex }>;
  }

  const blocks: BlockData[] = [];
  let activeBlock: BlockData | null = null;
  let hasTupleHeaders = false;

  for (const line of lines) {
    if (line.startsWith('#') || line.startsWith('!')) continue;
    const tm = line.match(tupleRe);
    if (tm) {
      hasTupleHeaders = true;
      const outIdx = getPortIdx(tm[1]);
      const inIdx = getPortIdx(tm[4]);
      activeBlock = { outPort: outIdx, inPort: inIdx, rows: [] };
      blocks.push(activeBlock);
      continue;
    }
    // Skip matrix dimension headers like (101, 3)
    if (/^\(\s*\d+\s*,\s*\d+\s*\)$/.test(line)) continue;

    const nums = line.split(/[\s,;]+/).map(Number);
    if (nums.length >= 3 && nums.slice(0, 3).every((n) => Number.isFinite(n))) {
      const wavelengthNm = normalizeAxisToWavelengthNm(nums[0], 'hz');
      const val = cFromPolar(nums[1], nums[2]);
      if (!activeBlock) {
        // Legacy 3-col Lumerical .dat => S21 block
        getPortIdx('port 1');
        getPortIdx('port 2');
        activeBlock = { outPort: 1, inPort: 0, rows: [] };
        blocks.push(activeBlock);
      }
      activeBlock.rows.push({ wavelengthNm, value: val });
    }
  }

  const nonEmpty = blocks.filter((b) => b.rows.length > 0);
  if (nonEmpty.length === 0) return null;

  // Sort port names naturally ("port 1", "port 2", "port 3"...) while preserving indices
  const portCount = Math.max(2, portOrder.length);
  const sortedNames = [...portOrder].sort((a, b) => {
    const na = parseInt(a.replace(/\D+/g, ''), 10);
    const nb = parseInt(b.replace(/\D+/g, ''), 10);
    if (Number.isFinite(na) && Number.isFinite(nb) && na !== nb) return na - nb;
    return a.localeCompare(b);
  });
  const remap = portOrder.map((name) => sortedNames.indexOf(name));

  // Group samples by rounded wavelength (0.001 nm precision)
  const sampleMap = new Map<number, { wavelengthNm: number; matrix: Complex[][] }>();
  for (const blk of nonEmpty) {
    const r = remap[blk.outPort] ?? blk.outPort;
    const c = remap[blk.inPort] ?? blk.inPort;
    for (const row of blk.rows) {
      const key = Math.round(row.wavelengthNm * 1000);
      let entry = sampleMap.get(key);
      if (!entry) {
        entry = {
          wavelengthNm: row.wavelengthNm,
          matrix: Array.from({ length: portCount }, () =>
            Array.from({ length: portCount }, () => ({ re: 0, im: 0 })),
          ),
        };
        sampleMap.set(key, entry);
      }
      entry.matrix[r][c] = row.value;
    }
  }

  // Enforce reciprocity fill if only one triangle (e.g. S21, S31 from port 1) was exported
  const samples: SMatrixSample[] = Array.from(sampleMap.values()).sort(
    (a, b) => a.wavelengthNm - b.wavelengthNm,
  );
  let inferredReciprocity = false;
  for (const s of samples) {
    for (let r = 0; r < portCount; r += 1) {
      for (let c = 0; c < portCount; c += 1) {
        const cur = s.matrix[r][c];
        const opp = s.matrix[c][r];
        if (cur.re === 0 && cur.im === 0 && (opp.re !== 0 || opp.im !== 0)) {
          s.matrix[r][c] = { re: opp.re, im: opp.im };
          inferredReciprocity = true;
        }
      }
    }
  }

  const warnings: string[] = [];
  if (inferredReciprocity) {
    warnings.push('Reciprocal mirror entries (S_ji = S_ij) auto-completed for partial port export.');
  }

  const diagnostics = computeSMatrixDiagnostics(portCount, samples, warnings);
  return {
    id: `ext-lum-dat-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    name: fileName.replace(/\.[^.]+$/, ''),
    kind: 's-matrix',
    source: 'lumerical',
    originDetail: hasTupleHeaders
      ? `Lumerical INTERCONNECT ${portCount}-port .dat (${samples.length} λ pts)`
      : `Lumerical 3-col .dat (${samples.length} λ pts)`,
    portCount,
    portNames: defaultPortNames(portCount),
    samples,
    wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
    diagnostics,
    createdAt: Date.now(),
  };
}

/**
 * 2. Parse IEEE Touchstone `.s1p / .s2p / .s3p / .s4p` (supports multi-line N-port matrices).
 * Standard Touchstone rules:
 *   - 2-port row order is: freq S11 S21 S12 S22 (NOTE S21 before S12!)
 *   - 1-port, 3-port, 4-port row order is standard row-major: S11 S12 ... S1N, S21 ... SNN.
 */
export function parseTouchstoneFull(
  text: string,
  fileName: string,
): SMatrixCompactModel | null {
  const extMatch = fileName.toLowerCase().match(/\.s(\d+)p$/);
  const hintPorts = extMatch ? Math.max(1, Math.min(8, parseInt(extMatch[1], 10))) : 0;

  let freqUnitMul = 1e9; // Touchstone default = GHz
  let paramFormat: 'MA' | 'DB' | 'RI' = 'MA';
  let sourceHint: CompactModelSource = 'touchstone';
  const rawTokens: number[] = [];

  for (const rawLine of text.split(/\r?\n/)) {
    if (rawLine.toLowerCase().includes('tidy3d')) sourceHint = 'tidy3d';
    if (rawLine.toLowerCase().includes('lumerical')) sourceHint = 'lumerical';

    const clean = rawLine.split('!')[0].trim();
    if (!clean) continue;
    if (clean.startsWith('#')) {
      const toks = clean.toUpperCase().split(/\s+/);
      if (toks.includes('HZ')) freqUnitMul = 1;
      else if (toks.includes('KHZ')) freqUnitMul = 1e3;
      else if (toks.includes('MHZ')) freqUnitMul = 1e6;
      else if (toks.includes('GHZ')) freqUnitMul = 1e9;
      else if (toks.includes('THZ')) freqUnitMul = 1e12;
      if (toks.includes('RI')) paramFormat = 'RI';
      else if (toks.includes('DB')) paramFormat = 'DB';
      else paramFormat = 'MA';
      continue;
    }
    if (clean.startsWith('[')) continue; // Touchstone 2.0 metadata keywords

    const parts = clean.split(/\s+/);
    for (const p of parts) {
      const n = Number(p);
      if (Number.isFinite(n)) rawTokens.push(n);
    }
  }

  if (rawTokens.length < 3) return null;

  // Infer portCount if extension wasn't explicit
  let portCount = hintPorts;
  if (!portCount) {
    for (const candidate of [2, 3, 4, 1]) {
      const stride = 1 + 2 * candidate * candidate;
      if (rawTokens.length >= stride && rawTokens.length % stride === 0) {
        portCount = candidate;
        break;
      }
    }
    if (!portCount) portCount = 2;
  }

  const stride = 1 + 2 * portCount * portCount;
  const numSamples = Math.floor(rawTokens.length / stride);
  if (numSamples === 0) return null;

  const toComplex = (a: number, b: number): Complex => {
    if (paramFormat === 'RI') return { re: a, im: b };
    if (paramFormat === 'DB') return cFromPolar(Math.pow(10, a / 20), (b * Math.PI) / 180);
    return cFromPolar(a, (b * Math.PI) / 180);
  };

  const samples: SMatrixSample[] = [];
  for (let s = 0; s < numSamples; s += 1) {
    const base = s * stride;
    const freqHz = rawTokens[base] * freqUnitMul;
    const wavelengthNm = normalizeAxisToWavelengthNm(freqHz, 'hz');
    const matrix: Complex[][] = Array.from({ length: portCount }, () =>
      Array.from({ length: portCount }, () => ({ re: 0, im: 0 })),
    );

    if (portCount === 2) {
      // Touchstone 2-port convention: S11, S21, S12, S22
      matrix[0][0] = toComplex(rawTokens[base + 1], rawTokens[base + 2]);
      matrix[1][0] = toComplex(rawTokens[base + 3], rawTokens[base + 4]);
      matrix[0][1] = toComplex(rawTokens[base + 5], rawTokens[base + 6]);
      matrix[1][1] = toComplex(rawTokens[base + 7], rawTokens[base + 8]);
    } else {
      let ptr = base + 1;
      for (let r = 0; r < portCount; r += 1) {
        for (let c = 0; c < portCount; c += 1) {
          matrix[r][c] = toComplex(rawTokens[ptr], rawTokens[ptr + 1]);
          ptr += 2;
        }
      }
    }
    samples.push({ wavelengthNm, matrix });
  }

  samples.sort((a, b) => a.wavelengthNm - b.wavelengthNm);
  const diagnostics = computeSMatrixDiagnostics(portCount, samples);

  return {
    id: `ext-snp-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    name: fileName.replace(/\.[^.]+$/, ''),
    kind: 's-matrix',
    source: sourceHint,
    originDetail: `Touchstone .s${portCount}p (${paramFormat}, ${samples.length} λ pts)`,
    portCount,
    portNames: defaultPortNames(portCount),
    samples,
    wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
    diagnostics,
    createdAt: Date.now(),
  };
}

/**
 * 3. Parse Tidy3D / SimuView Canonical JSON exports.
 * Supports:
 *   - SimuView canonical compact model JSON (`schema: "simuview-compact-model/v1"`)
 *   - Tidy3D `ComponentModeler` S-matrix JSON (`f`/`wavelength_um` + `s_matrix`/`S`)
 *   - Tidy3D `ModeSolver` JSON (`wavelength_um`/`f` + `n_eff`, `k_eff`, `n_group`)
 *   - Tidy3D `FieldProjectionAngleMonitor` Far-Field JSON (`theta`/`theta_deg`/`ux` + `intensity`/`power`/`E_theta`)
 */
export function parseTidy3dOrCanonicalJson(
  text: string,
  fileName: string,
): CanonicalCompactModel | null {
  let raw: Record<string, unknown>;
  try {
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== 'object') return null;
    raw = parsed as Record<string, unknown>;
  } catch {
    return null;
  }

  const baseName =
    typeof raw.name === 'string' && raw.name.trim()
      ? raw.name.trim()
      : fileName.replace(/\.[^.]+$/, '');
  const detectedSource: CompactModelSource =
    raw.source === 'lumerical'
      ? 'lumerical'
      : raw.source === 'tidy3d' || String(raw.tool ?? '').toLowerCase().includes('tidy3d')
        ? 'tidy3d'
        : raw.schema === CANONICAL_JSON_SCHEMA
          ? 'canonical-json'
          : 'tidy3d';

  // Case A: SimuView canonical schema pass-through with fresh diagnostics
  if (raw.schema === CANONICAL_JSON_SCHEMA && typeof raw.kind === 'string') {
    if (raw.kind === 's-matrix' && Array.isArray(raw.samples)) {
      const portCount = Number(raw.portCount ?? 2);
      const samples: SMatrixSample[] = (raw.samples as Array<Record<string, unknown>>)
        .map((s) => ({
          wavelengthNm: Number(s.wavelengthNm ?? 1550),
          matrix: (s.matrix as unknown[][]).map((row) =>
            row.map((cell) => parseComplexToken(cell) ?? { re: 0, im: 0 }),
          ),
        }))
        .sort((a, b) => a.wavelengthNm - b.wavelengthNm);
      if (samples.length > 0) {
        return {
          id: `ext-json-s-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: baseName,
          kind: 's-matrix',
          source: detectedSource,
          originDetail: String(raw.originDetail ?? `${detectedSource} canonical S-matrix (${samples.length} λ pts)`),
          portCount,
          portNames: Array.isArray(raw.portNames)
            ? (raw.portNames as string[])
            : defaultPortNames(portCount),
          samples,
          wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
          diagnostics: computeSMatrixDiagnostics(portCount, samples),
          createdAt: Date.now(),
        };
      }
    }
    if (raw.kind === 'far-field' && (Array.isArray(raw.anglesDeg) || Array.isArray(raw.pattern121))) {
      const anglesDeg = Array.isArray(raw.anglesDeg)
        ? (raw.anglesDeg as number[])
        : Array.from({ length: 121 }, (_, i) => -60 + i);
      const intensityLinear = Array.isArray(raw.intensityLinear)
        ? (raw.intensityLinear as number[])
        : (raw.pattern121 as number[]);
      const pattern121 = resampleFarFieldTo121(anglesDeg, intensityLinear);
      const wavelengthNm = Number(raw.wavelengthNm ?? 1550);
      const transmissionLinear =
        typeof raw.transmissionLinear === 'number' ? raw.transmissionLinear : undefined;
      const returnLossDb = typeof raw.returnLossDb === 'number' ? raw.returnLossDb : undefined;
      return {
        id: `ext-json-ff-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name: baseName,
        kind: 'far-field',
        source: detectedSource,
        originDetail: String(raw.originDetail ?? `${detectedSource} 3D Far-Field NTFF`),
        wavelengthNm,
        anglesDeg,
        intensityLinear,
        pattern121,
        transmissionLinear,
        returnLossDb,
        emitterWidthUm: typeof raw.emitterWidthUm === 'number' ? raw.emitterWidthUm : undefined,
        wavelengthRangeNm: [wavelengthNm, wavelengthNm],
        diagnostics: computeFarFieldDiagnostics(pattern121, transmissionLinear, returnLossDb),
        createdAt: Date.now(),
      };
    }
    if (raw.kind === 'mode-fde' && Array.isArray(raw.samples)) {
      const samples = (raw.samples as ModeFdeSample[]).sort(
        (a, b) => a.wavelengthNm - b.wavelengthNm,
      );
      if (samples.length > 0) {
        const eo = raw.eo as ModeFdeCompactModel['eo'] | undefined;
        return {
          id: `ext-json-fde-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: baseName,
          kind: 'mode-fde',
          source: detectedSource,
          originDetail: String(raw.originDetail ?? `${detectedSource} Mode Solver (${samples.length} λ pts)`),
          polarization: (raw.polarization as 'TE' | 'TM' | 'hybrid') ?? 'TE',
          samples,
          eo,
          wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
          diagnostics: {
            lossAt1550Db: samples[Math.floor(samples.length / 2)].lossDbPerCm,
            warnings: [],
          },
          createdAt: Date.now(),
        };
      }
    }
  }

  // Case B: Tidy3D FieldProjectionAngleMonitor / Far-Field JSON
  const rawAngles = (raw.theta_deg ?? raw.thetaDeg ?? raw.theta ?? raw.angles_deg ?? raw.ux) as
    | number[]
    | undefined;
  const rawPower = (raw.intensity ?? raw.power ?? raw.E2 ?? raw.far_field ?? raw.pattern) as
    | number[]
    | undefined;
  if (Array.isArray(rawAngles) && Array.isArray(rawPower) && rawAngles.length >= 5) {
    const isUx = raw.ux !== undefined && raw.theta_deg === undefined && raw.theta === undefined;
    const maxAbs = Math.max(...rawAngles.map((a) => Math.abs(Number(a) || 0)));
    const isRadians = !isUx && raw.theta_deg === undefined && raw.thetaDeg === undefined && maxAbs <= Math.PI + 0.05;
    const anglesDeg = rawAngles.map((v) => {
      const n = Number(v);
      if (isUx) return (Math.asin(Math.max(-1, Math.min(1, n))) * 180) / Math.PI;
      return isRadians ? (n * 180) / Math.PI : n;
    });
    const intensityLinear = rawPower.map((v) => Math.max(0, Number(v) || 0));
    const pattern121 = resampleFarFieldTo121(anglesDeg, intensityLinear);
    const wavelengthNm = normalizeAxisToWavelengthNm(
      Number(raw.wavelength_nm ?? raw.wavelength_um ?? raw.wavelength ?? raw.f ?? 1550),
      raw.wavelength_um !== undefined ? 'um' : raw.f !== undefined ? 'hz' : 'nm',
    );
    const transmissionLinear =
      typeof raw.transmission === 'number'
        ? raw.transmission
        : typeof raw.upward_efficiency === 'number'
          ? raw.upward_efficiency
          : undefined;
    const returnLossDb =
      typeof raw.return_loss_db === 'number'
        ? raw.return_loss_db
        : typeof raw.s11_db === 'number'
          ? Math.abs(raw.s11_db)
          : undefined;

    return {
      id: `ext-t3d-ff-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: baseName,
      kind: 'far-field',
      source: detectedSource,
      originDetail: `Tidy3D Far-Field Projection (${anglesDeg.length} angles)`,
      wavelengthNm,
      anglesDeg,
      intensityLinear,
      pattern121,
      transmissionLinear,
      returnLossDb,
      wavelengthRangeNm: [wavelengthNm, wavelengthNm],
      diagnostics: computeFarFieldDiagnostics(pattern121, transmissionLinear, returnLossDb),
      createdAt: Date.now(),
    };
  }

  // Case C: Tidy3D ModeSolver JSON (`n_eff` array vs `wavelength_um` / `f`)
  const rawNeff = (raw.n_eff ?? raw.neff) as number[] | undefined;
  const rawAxis = (raw.wavelength_nm ?? raw.wavelength_um ?? raw.wavelengths ?? raw.f ?? raw.freqs) as
    | number[]
    | undefined;
  if (Array.isArray(rawNeff) && Array.isArray(rawAxis) && rawNeff.length > 0) {
    const axisHint =
      raw.wavelength_nm !== undefined
        ? 'nm'
        : raw.wavelength_um !== undefined
          ? 'um'
          : raw.f !== undefined || raw.freqs !== undefined
            ? 'hz'
            : '';
    const rawNg = (raw.n_group ?? raw.ng) as number[] | undefined;
    const rawKeff = (raw.k_eff ?? raw.keff) as number[] | undefined;
    const rawLoss = (raw.loss_db_per_cm ?? raw.lossDbPerCm) as number[] | undefined;
    const samples: ModeFdeSample[] = rawNeff
      .map((neff, i) => {
        const lamNm = normalizeAxisToWavelengthNm(Number(rawAxis[i] ?? 1550), axisHint);
        let lossDbPerCm = rawLoss ? Number(rawLoss[i]) : undefined;
        if (lossDbPerCm === undefined && rawKeff && Number.isFinite(rawKeff[i])) {
          // alpha (1/cm) = 4*pi*k_eff / lambda_cm; dB/cm = 10/ln(10) * alpha = 4.34294 * alpha
          const lamCm = lamNm * 1e-7;
          lossDbPerCm = 4.3429448 * ((4 * Math.PI * Math.abs(rawKeff[i])) / Math.max(1e-9, lamCm));
        }
        return {
          wavelengthNm: lamNm,
          nEff: Number(neff),
          nGroup: rawNg ? Number(rawNg[i]) : undefined,
          lossDbPerCm,
        };
      })
      .filter((s) => Number.isFinite(s.nEff))
      .sort((a, b) => a.wavelengthNm - b.wavelengthNm);

    if (samples.length > 0) {
      const eoRaw = raw.eo as Record<string, unknown> | undefined;
      return {
        id: `ext-t3d-fde-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name: baseName,
        kind: 'mode-fde',
        source: detectedSource,
        originDetail: `Tidy3D ModeSolver JSON (${samples.length} λ pts)`,
        polarization: raw.polarization === 'TM' ? 'TM' : 'TE',
        samples,
        eo: eoRaw
          ? {
              vPiL_Vcm: Number(eoRaw.vPiL_Vcm ?? eoRaw.v_pi_l_vcm ?? 3.6),
              vPiVolts: Number(eoRaw.vPiVolts ?? eoRaw.v_pi_v ?? 10.0),
              shifterLengthMm: Number(eoRaw.shifterLengthMm ?? eoRaw.length_mm ?? 3.6),
              electrodeGapUm: Number(eoRaw.electrodeGapUm ?? eoRaw.gap_um ?? 4.5),
            }
          : undefined,
        wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
        diagnostics: {
          lossAt1550Db: samples[Math.floor(samples.length / 2)].lossDbPerCm,
          warnings: [],
        },
        createdAt: Date.now(),
      };
    }
  }

  // Case D: Tidy3D ComponentModeler S-matrix JSON (`s_matrix` dict like {"s21": [...], "s31": [...]})
  const smatObj = (raw.s_matrix ?? raw.S ?? raw.s_params) as Record<string, unknown> | undefined;
  if (smatObj && typeof smatObj === 'object' && Array.isArray(rawAxis) && rawAxis.length > 0) {
    const axisHint =
      raw.wavelength_nm !== undefined
        ? 'nm'
        : raw.wavelength_um !== undefined
          ? 'um'
          : raw.f !== undefined || raw.freqs !== undefined
            ? 'hz'
            : '';
    let maxPort = 2;
    const entries: Array<{ r: number; c: number; arr: Complex[] }> = [];
    for (const [k, v] of Object.entries(smatObj)) {
      const m = k.toLowerCase().match(/^s(\d)(\d)$/);
      if (!m || !Array.isArray(v)) continue;
      const r = parseInt(m[1], 10) - 1;
      const c = parseInt(m[2], 10) - 1;
      maxPort = Math.max(maxPort, r + 1, c + 1);
      entries.push({
        r,
        c,
        arr: v.map((tok) => parseComplexToken(tok) ?? { re: 0, im: 0 }),
      });
    }
    if (entries.length > 0) {
      const samples: SMatrixSample[] = rawAxis
        .map((ax, i) => {
          const matrix: Complex[][] = Array.from({ length: maxPort }, () =>
            Array.from({ length: maxPort }, () => ({ re: 0, im: 0 })),
          );
          for (const e of entries) {
            if (e.arr[i]) {
              matrix[e.r][e.c] = e.arr[i];
              if (matrix[e.c][e.r].re === 0 && matrix[e.c][e.r].im === 0) {
                matrix[e.c][e.r] = e.arr[i];
              }
            }
          }
          return {
            wavelengthNm: normalizeAxisToWavelengthNm(Number(ax), axisHint),
            matrix,
          };
        })
        .sort((a, b) => a.wavelengthNm - b.wavelengthNm);

      return {
        id: `ext-t3d-s-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name: baseName,
        kind: 's-matrix',
        source: detectedSource,
        originDetail: `Tidy3D ComponentModeler ${maxPort}-port JSON (${samples.length} λ pts)`,
        portCount: maxPort,
        portNames: Array.isArray(raw.ports) ? (raw.ports as string[]) : defaultPortNames(maxPort),
        samples,
        wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
        diagnostics: computeSMatrixDiagnostics(maxPort, samples),
        createdAt: Date.now(),
      };
    }
  }

  return null;
}

/**
 * 4. Smart Classifier & Parser for Lumerical / Tidy3D CSV & TXT Tables.
 * Inspects column headers to automatically build `far-field`, `mode-fde`, `s-matrix`, or `coupling-sweep`.
 */
export function parseSmartPhotonicCsv(
  text: string,
  fileName: string,
): CanonicalCompactModel | null {
  const rawLines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (rawLines.length < 2) return null;

  // Detect source tool from comments
  let source: CompactModelSource = 'csv';
  for (const l of rawLines.slice(0, 8)) {
    const low = l.toLowerCase();
    if (low.includes('tidy3d')) source = 'tidy3d';
    else if (low.includes('lumerical')) source = 'lumerical';
  }

  // Find header line (first non-comment line containing letters)
  const headerIdx = rawLines.findIndex(
    (l) => !l.startsWith('#') && !l.startsWith('!') && /[a-zA-Z]/.test(l),
  );
  if (headerIdx < 0) return null;

  const sep = rawLines[headerIdx].includes(',') ? ',' : rawLines[headerIdx].includes(';') ? ';' : /\s+/;
  const headers = rawLines[headerIdx]
    .split(sep)
    .map((h) => h.trim().replace(/^["']|["']$/g, ''))
    .filter(Boolean);
  if (headers.length < 2) return null;

  const rows: number[][] = [];
  for (let i = headerIdx + 1; i < rawLines.length; i += 1) {
    const line = rawLines[i];
    if (line.startsWith('#') || line.startsWith('!') || /^[a-zA-Z]/.test(line)) continue;
    const vals = line.split(sep).map((v) => Number(v.trim()));
    if (vals.length >= headers.length && vals.slice(0, headers.length).every((n) => Number.isFinite(n))) {
      rows.push(vals.slice(0, headers.length));
    }
  }
  if (rows.length === 0) return null;

  const lowerHeaders = headers.map((h) => h.toLowerCase());
  const findCol = (re: RegExp): number => lowerHeaders.findIndex((h) => re.test(h));
  const baseName = fileName.replace(/\.[^.]+$/, '');

  // A) Far-Field Pattern CSV: theta/angle/ux + intensity/E2/power/dB
  const angleIdx = findCol(/^(theta|angle|az|el|ux)/i);
  const ffValIdx = findCol(/(intensity|e2|\|e\|\^2|power|farfield|far_field|gain|pattern|db)/i);
  if (angleIdx >= 0 && ffValIdx >= 0 && rows.length >= 5) {
    const angleHeader = lowerHeaders[angleIdx];
    const valHeader = lowerHeaders[ffValIdx];
    const rawAngles = rows.map((r) => r[angleIdx]);
    const maxAbs = Math.max(...rawAngles.map((a) => Math.abs(a)));
    const isUx = angleHeader.startsWith('ux');
    const isRad = !isUx && (angleHeader.includes('rad') || (!angleHeader.includes('deg') && maxAbs <= Math.PI + 0.05));
    const isDb = valHeader.includes('db');

    const anglesDeg = rawAngles.map((a) =>
      isUx ? (Math.asin(Math.max(-1, Math.min(1, a))) * 180) / Math.PI : isRad ? (a * 180) / Math.PI : a,
    );
    const intensityLinear = rows.map((r) => {
      const v = r[ffValIdx];
      return isDb ? Math.pow(10, v / 10) : Math.max(0, v);
    });
    const pattern121 = resampleFarFieldTo121(anglesDeg, intensityLinear);

    return {
      id: `ext-csv-ff-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: baseName,
      kind: 'far-field',
      source,
      originDetail: `${source.toUpperCase()} Far-Field CSV (${rows.length} angles)`,
      wavelengthNm: 1550,
      anglesDeg,
      intensityLinear,
      pattern121,
      wavelengthRangeNm: [1550, 1550],
      diagnostics: computeFarFieldDiagnostics(pattern121),
      createdAt: Date.now(),
    } satisfies FarFieldCompactModel;
  }

  // B) Waveguide Mode FDE CSV: neff / n_eff column
  const neffIdx = findCol(/(^n_?eff|effective.?index)/i);
  if (neffIdx >= 0) {
    const lamIdx = findCol(/(wave|lam|freq|^f$|^f_)/i);
    const ngIdx = findCol(/(^n_?g|group.?index)/i);
    const lossIdx = findCol(/(loss|alpha|atten)/i);
    const keffIdx = findCol(/(^k_?eff|imag.?n)/i);
    const teIdx = findCol(/(te.?frac|pol)/i);
    const vpiIdx = findCol(/(v_?pi|vpi)/i);

    const lamHeader = lamIdx >= 0 ? headers[lamIdx] : 'nm';
    const samples: ModeFdeSample[] = rows
      .map((r) => {
        const lamNm = lamIdx >= 0 ? normalizeAxisToWavelengthNm(r[lamIdx], lamHeader) : 1550;
        let lossDbPerCm = lossIdx >= 0 ? Math.abs(r[lossIdx]) : undefined;
        if (lossDbPerCm === undefined && keffIdx >= 0) {
          const lamCm = lamNm * 1e-7;
          lossDbPerCm = 4.3429448 * ((4 * Math.PI * Math.abs(r[keffIdx])) / Math.max(1e-9, lamCm));
        }
        return {
          wavelengthNm: lamNm,
          nEff: r[neffIdx],
          nGroup: ngIdx >= 0 ? r[ngIdx] : undefined,
          lossDbPerCm,
          teFraction: teIdx >= 0 ? (r[teIdx] > 1 ? r[teIdx] / 100 : r[teIdx]) : undefined,
        };
      })
      .sort((a, b) => a.wavelengthNm - b.wavelengthNm);

    const vPiVal = vpiIdx >= 0 ? rows[Math.floor(rows.length / 2)][vpiIdx] : undefined;
    return {
      id: `ext-csv-fde-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: baseName,
      kind: 'mode-fde',
      source,
      originDetail: `${source.toUpperCase()} FDE Mode CSV (${samples.length} λ pts)`,
      polarization: 'TE',
      samples,
      eo:
        vPiVal !== undefined && Number.isFinite(vPiVal) && vPiVal > 0
          ? {
              vPiVolts: vPiVal,
              vPiL_Vcm: vPiVal * 0.36,
              shifterLengthMm: 3.6,
              electrodeGapUm: 4.5,
            }
          : undefined,
      wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
      diagnostics: {
        lossAt1550Db: samples[Math.floor(samples.length / 2)].lossDbPerCm,
        warnings: [],
      },
      createdAt: Date.now(),
    } satisfies ModeFdeCompactModel;
  }

  // C) S-Parameter CSV (columns like s21_re, s21_im, s31_re, s31_im, or s21_mag, s21_phase, or s21_db)
  const sColMatches = lowerHeaders
    .map((h, idx) => {
      const m = h.match(/s(\d)(\d)[_-]?(re|real|im|imag|mag|abs|phase|ang|deg|rad|db)?/i);
      if (!m) return null;
      return {
        idx,
        r: parseInt(m[1], 10) - 1,
        c: parseInt(m[2], 10) - 1,
        part: (m[3] ?? 'mag').toLowerCase(),
      };
    })
    .filter((x): x is NonNullable<typeof x> => x !== null);

  if (sColMatches.length > 0) {
    const lamIdx = Math.max(0, findCol(/(wave|lam|freq|^f$|^f_)/i));
    const lamHeader = headers[lamIdx];
    const portCount = Math.max(2, ...sColMatches.map((m) => Math.max(m.r, m.c) + 1));

    // Group by (r, c)
    const pairs = new Map<string, { r: number; c: number; cols: Record<string, number> }>();
    for (const m of sColMatches) {
      const key = `${m.r}-${m.c}`;
      const cur = pairs.get(key) ?? { r: m.r, c: m.c, cols: {} };
      cur.cols[m.part] = m.idx;
      pairs.set(key, cur);
    }

    const samples: SMatrixSample[] = rows
      .map((row) => {
        const matrix: Complex[][] = Array.from({ length: portCount }, () =>
          Array.from({ length: portCount }, () => ({ re: 0, im: 0 })),
        );
        for (const p of pairs.values()) {
          const { cols } = p;
          let val: Complex = { re: 0, im: 0 };
          if (cols.re !== undefined || cols.real !== undefined) {
            val = {
              re: row[cols.re ?? cols.real],
              im: cols.im !== undefined || cols.imag !== undefined ? row[cols.im ?? cols.imag] : 0,
            };
          } else if (cols.db !== undefined) {
            const mag = Math.pow(10, row[cols.db] / 20);
            const ang =
              cols.rad !== undefined
                ? row[cols.rad]
                : cols.deg !== undefined
                  ? (row[cols.deg] * Math.PI) / 180
                  : cols.phase !== undefined
                    ? row[cols.phase]
                    : 0;
            val = cFromPolar(mag, ang);
          } else {
            const mag = row[cols.mag ?? cols.abs ?? Object.values(cols)[0]];
            const ang =
              cols.rad !== undefined
                ? row[cols.rad]
                : cols.deg !== undefined
                  ? (row[cols.deg] * Math.PI) / 180
                  : cols.phase !== undefined
                    ? row[cols.phase]
                    : 0;
            val = cFromPolar(mag, ang);
          }
          matrix[p.r][p.c] = val;
          if (matrix[p.c][p.r].re === 0 && matrix[p.c][p.r].im === 0) {
            matrix[p.c][p.r] = val;
          }
        }
        return {
          wavelengthNm: normalizeAxisToWavelengthNm(row[lamIdx], lamHeader),
          matrix,
        };
      })
      .sort((a, b) => a.wavelengthNm - b.wavelengthNm);

    return {
      id: `ext-csv-s-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: baseName,
      kind: 's-matrix',
      source,
      originDetail: `${source.toUpperCase()} ${portCount}-port S-Param CSV (${samples.length} λ pts)`,
      portCount,
      portNames: defaultPortNames(portCount),
      samples,
      wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
      diagnostics: computeSMatrixDiagnostics(portCount, samples),
      createdAt: Date.now(),
    } satisfies SMatrixCompactModel;
  }

  // D) Coupling / Alignment Sweep CSV fallback
  const lossColumns = headers.filter((h) => /loss|db|overlap|te1|transmission|eta|eff/i.test(h));
  const axisColumns = headers.filter((h) => !lossColumns.includes(h));
  const activeLossCol = lossColumns[0] ?? headers[headers.length - 1];
  const lossIdx = headers.indexOf(activeLossCol);
  const midVal = rows[Math.floor(rows.length / 2)][lossIdx];
  const nominalLossDb =
    /overlap|transmission|eta|eff/i.test(activeLossCol) && !/db/i.test(activeLossCol)
      ? -10 * Math.log10(Math.max(1e-5, midVal > 1 ? midVal / 100 : midVal))
      : Math.max(0, midVal);

  return {
    id: `ext-csv-sweep-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    name: baseName,
    kind: 'coupling-sweep',
    source,
    originDetail: `Coupling / Alignment Sweep CSV (${rows.length} rows)`,
    headers,
    rows,
    axisColumns: axisColumns.length > 0 ? axisColumns : [headers[0]],
    lossColumns: lossColumns.length > 0 ? lossColumns : [headers[headers.length - 1]],
    nominalLossDb,
    wavelengthRangeNm: [1550, 1550],
    diagnostics: {
      lossAt1550Db: nominalLossDb,
      warnings: [],
    },
    createdAt: Date.now(),
  } satisfies CouplingSweepCompactModel;
}

/**
 * Master entry point: auto-detects file format from extension + content and returns a
 * validated `CanonicalCompactModel` with human-readable diagnostics.
 */
export function parseExternalSimulationFile(
  fileName: string,
  content: string,
): UniversalParseResult {
  const lower = fileName.toLowerCase();
  const trimmed = content.trim();
  const autoMatchTarget = detectAutoMatchTarget(fileName, trimmed);
  if (!trimmed) {
    return {
      ok: false,
      detectedFormat: 'empty',
      summary: '',
      error: `File "${fileName}" is empty.`,
      autoMatchTarget,
    };
  }

  // 1. JSON (Tidy3D / SimuView canonical)
  if (lower.endsWith('.json') || trimmed.startsWith('{')) {
    const model = parseTidy3dOrCanonicalJson(trimmed, fileName);
    if (model) {
      return {
        ok: true,
        model,
        detectedFormat: model.originDetail ?? 'JSON Compact Model',
        summary: `Parsed ${model.kind} model "${model.name}" (${model.originDetail}).`,
        autoMatchTarget,
      };
    }
  }

  // 2. Touchstone .sNp
  if (/\.s\d+p$/.test(lower) || /^#.*\bS\b/im.test(trimmed)) {
    const model = parseTouchstoneFull(trimmed, fileName);
    if (model) {
      return {
        ok: true,
        model,
        detectedFormat: model.originDetail ?? 'Touchstone S-Parameters',
        summary: `Parsed ${model.portCount}-port Touchstone S-matrix (${model.samples.length} λ pts).`,
        autoMatchTarget,
      };
    }
  }

  // 3. Lumerical INTERCONNECT .dat
  if (lower.endsWith('.dat') || /^\(\s*"[^"]+"\s*,/m.test(trimmed)) {
    const model = parseLumericalInterconnectDat(trimmed, fileName);
    if (model) {
      return {
        ok: true,
        model,
        detectedFormat: model.originDetail ?? 'Lumerical INTERCONNECT .dat',
        summary: `Parsed Lumerical ${model.portCount}-port S-matrix (${model.samples.length} λ pts).`,
        autoMatchTarget,
      };
    }
  }

  // 4. Smart CSV / TXT (Lumerical MODE/FDTD or Tidy3D tables)
  const csvModel = parseSmartPhotonicCsv(trimmed, fileName);
  if (csvModel) {
    return {
      ok: true,
      model: csvModel,
      detectedFormat: csvModel.originDetail ?? 'CSV Table',
      summary: `Parsed ${csvModel.kind} from "${fileName}" (${csvModel.originDetail}).`,
      autoMatchTarget,
    };
  }

  // Fallback tries
  const fallback =
    parseTouchstoneFull(trimmed, fileName) ?? parseLumericalInterconnectDat(trimmed, fileName);
  if (fallback) {
    return {
      ok: true,
      model: fallback,
      detectedFormat: fallback.originDetail ?? 'S-Matrix',
      summary: `Parsed ${fallback.kind} model "${fallback.name}".`,
      autoMatchTarget,
    };
  }

  return {
    ok: false,
    detectedFormat: 'unknown',
    summary: '',
    error: `Could not recognize format of "${fileName}". Supported: Lumerical .dat/.csv, Touchstone .s1p-.s4p, Tidy3D .json/.csv.`,
    autoMatchTarget,
  };
}

/**
 * Batch-parse multiple dropped external simulation results (Lumerical, Tidy3D, Meep, Touchstone)
 * and automatically resolve each file's `simuviewTarget` / standardized filename against
 * `circuit.nodes` and `circuit.connections`.
 */
export function parseAndAutoMatchBatch(
  files: Array<{ name: string; content: string }>,
  circuit: SimuViewCircuit,
): BatchImportItem[] {
  const sanitize = (s: string) => s.replace(/[^a-zA-Z0-9_-]/g, '_');

  return files.map((file) => {
    const parseResult = parseExternalSimulationFile(file.name, file.content);
    const target = parseResult.autoMatchTarget;
    let resolvedTarget: AutoMatchTarget | undefined = target;
    let matchedLabel: string | null = null;

    if (target) {
      if (target.targetType === 'node') {
        const node =
          circuit.nodes.find((n) => n.id === target.targetId) ??
          circuit.nodes.find((n) => sanitize(n.id) === target.targetId);
        if (node) {
          resolvedTarget = { targetType: 'node', targetId: node.id };
          matchedLabel = `${node.label ?? node.partNumber} (${node.id})`;
        }
      } else if (target.targetType === 'transition') {
        const conn =
          circuit.connections.find((c) => c.id === target.targetId) ??
          circuit.connections.find((c) => sanitize(c.id) === target.targetId);
        if (conn) {
          const fromNode = circuit.nodes.find((n) => n.id === conn.fromNodeId);
          const toNode = circuit.nodes.find((n) => n.id === conn.toNodeId);
          const fromLbl = fromNode?.label ?? fromNode?.partNumber ?? conn.fromNodeId;
          const toLbl = toNode?.label ?? toNode?.partNumber ?? conn.toNodeId;
          const end = target.connectionEnd ?? 'end';
          resolvedTarget = { targetType: 'transition', targetId: conn.id, connectionEnd: end };
          matchedLabel = `Link: ${fromLbl} -> ${toLbl} (${end})`;
        }
      }
    }

    return {
      fileName: file.name,
      parseResult: resolvedTarget
        ? { ...parseResult, autoMatchTarget: resolvedTarget }
        : parseResult,
      autoMatchTarget: resolvedTarget,
      matchedLabel,
    };
  });
}

/**
 * Serialize any `SMatrixCompactModel` to standard IEEE Touchstone `.sNp` text (THz, RI).
 */
export function exportSMatrixToTouchstone(model: SMatrixCompactModel): string {
  const lines: string[] = [
    `! SimuView Exported ${model.portCount}-Port S-Parameter Matrix`,
    `! Name: ${model.name}`,
    `! Source: ${model.source} (${model.originDetail ?? ''})`,
    `! Ports: ${model.portNames.join(', ')}`,
    `# THZ S RI R 50`,
  ];

  // Touchstone frequencies are conventionally ascending (descending wavelength)
  const sorted = [...model.samples].sort((a, b) => b.wavelengthNm - a.wavelengthNm);
  for (const s of sorted) {
    const freqThz = (C_MPS / (s.wavelengthNm * 1e-9)) * 1e-12;
    const nums: string[] = [freqThz.toFixed(6)];
    if (model.portCount === 2) {
      const order: Array<[number, number]> = [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
      ];
      for (const [r, c] of order) {
        const v = s.matrix[r]?.[c] ?? { re: 0, im: 0 };
        nums.push(v.re.toFixed(6), v.im.toFixed(6));
      }
      lines.push(nums.join(' '));
    } else {
      for (let r = 0; r < model.portCount; r += 1) {
        const rowVals: string[] = r === 0 ? [freqThz.toFixed(6)] : ['          '];
        for (let c = 0; c < model.portCount; c += 1) {
          const v = s.matrix[r]?.[c] ?? { re: 0, im: 0 };
          rowVals.push(v.re.toFixed(6), v.im.toFixed(6));
        }
        lines.push(rowVals.join(' '));
      }
    }
  }
  return lines.join('\n') + '\n';
}

/**
 * Serialize any `CanonicalCompactModel` to standardized `simuview-compact-model/v1` JSON.
 */
export function exportCompactModelToJson(model: CanonicalCompactModel): string {
  return JSON.stringify({ schema: CANONICAL_JSON_SCHEMA, ...model }, null, 2);
}

// ── Built-In Benchmark External Samples (so users can test Lumerical & Tidy3D workflows immediately) ──

export function createSampleLumerical3dMmiDat(): string {
  const lines: string[] = [
    '# Ansys Lumerical 3D FDTD — Si3N4 1x2 MMI Splitter (W=6.0 um, L=22.4 um)',
  ];
  const lamsNm = [1520, 1530, 1540, 1550, 1560, 1570, 1580];
  const freqs = lamsNm.map((l) => C_MPS / (l * 1e-9));

  const writeBlock = (outPort: string, inPort: string, fn: (lamNm: number) => [number, number]) => {
    lines.push(`("${outPort}","TE",1,"${inPort}",1,"transmission")`);
    lines.push(`(${lamsNm.length}, 3)`);
    lamsNm.forEach((lam, idx) => {
      const [mag, phi] = fn(lam);
      lines.push(`${freqs[idx].toExponential(6)} ${mag.toFixed(6)} ${phi.toFixed(6)}`);
    });
  };

  // Port 1 -> Port 2 (top output): ~0.28 dB excess loss at 1550 nm with gentle C-band rolloff
  writeBlock('port 2', 'port 1', (lam) => {
    const d = (lam - 1550) / 30;
    const elDb = 0.28 + 0.32 * d * d;
    const mag = Math.sqrt(0.5 * Math.pow(10, -elDb / 10));
    const phi = ((2 * Math.PI * 1.79 * 22.4) / (lam * 1e-3)) % (2 * Math.PI);
    return [mag, phi];
  });
  // Port 1 -> Port 3 (bottom output): +0.06 dB fab asymmetry
  writeBlock('port 3', 'port 1', (lam) => {
    const d = (lam - 1550) / 30;
    const elDb = 0.34 + 0.32 * d * d;
    const mag = Math.sqrt(0.5 * Math.pow(10, -elDb / 10));
    const phi = ((2 * Math.PI * 1.79 * 22.4) / (lam * 1e-3) + 0.015) % (2 * Math.PI);
    return [mag, phi];
  });
  // Port 1 -> Port 1 reflection (RL ~ 26 dB)
  writeBlock('port 1', 'port 1', (lam) => [0.048, ((lam - 1550) * 0.05) % Math.PI]);
  return lines.join('\n');
}

export function createSampleTidy3dEmitterJson(): string {
  const anglesDeg = Array.from({ length: 121 }, (_, i) => -60 + i);
  const intensity = anglesDeg.map((deg) => {
    const rad = (deg * Math.PI) / 180;
    // Realistic 3D FDTD sub-pitch 1.2 um Si3N4 nano-antenna with gentle 2 deg blaze & broad +/-38 deg BW
    const u = (1.2 / 1.55) * Math.sin(rad - (2.0 * Math.PI) / 180);
    const sinc = Math.abs(u) < 1e-5 ? 1 : Math.sin(Math.PI * u) / (Math.PI * u);
    return Number((Math.max(0.002, (sinc * Math.cos(rad)) ** 2 * (1 + 0.04 * Math.cos(4 * rad)))).toFixed(5));
  });
  return JSON.stringify(
    {
      tool: 'Tidy3D 2.7 FieldProjectionAngleMonitor',
      name: 'Tidy3D_3D_FDTD_NanoAntenna_1.2um',
      wavelength_um: 1.55,
      transmission: 0.78,
      return_loss_db: 24.5,
      theta_deg: anglesDeg,
      intensity,
    },
    null,
    2,
  );
}

export function createSampleTidy3dTflnModeCsv(): string {
  return [
    '# Tidy3D ModeSolver — Hybrid Si3N4 (200nm) / X-Cut TFLN (400nm) EO Waveguide',
    'wavelength_um,n_eff,n_group,loss_db_per_cm,te_fraction,v_pi_v',
    '1.520,1.9082,2.248,0.41,0.96,9.78',
    '1.535,1.9029,2.243,0.40,0.96,9.88',
    '1.550,1.8976,2.239,0.39,0.96,9.98',
    '1.565,1.8924,2.236,0.40,0.96,10.08',
    '1.580,1.8872,2.233,0.42,0.95,10.19',
  ].join('\n');
}

// ── Copyable Bridge Scripts for Real Lumerical & Tidy3D Users ─────────────────

export const TIDY3D_EXPORT_PYTHON_SCRIPT = `# SimuView <-> Flexcompute Tidy3D Universal Export Bridge (Python)
# Drop the generated .json / .s3p files directly into SimuView -> External Data Studio.
import json, numpy as np

def export_tidy3d_smatrix_to_simuview(smatrix, out_path="mmi_1x2_tidy3d.json", name="Tidy3D_MMI_1x2"):
    """Export Tidy3D ComponentModeler S-matrix (xarray.DataArray) to SimuView JSON."""
    freqs = smatrix.coords["f"].values.tolist()
    ports = sorted(set(smatrix.coords["port_in"].values.tolist()))
    s_dict = {}
    for i, p_out in enumerate(ports, start=1):
        for j, p_in in enumerate(ports, start=1):
            arr = smatrix.sel(port_out=p_out, port_in=p_in, mode_index_out=0, mode_index_in=0).values
            s_dict[f"s{i}{j}"] = [{"re": float(np.real(v)), "im": float(np.imag(v))} for v in arr]
    with open(out_path, "w") as f:
        json.dump({"tool": "Tidy3D", "name": name, "f": freqs, "ports": ports, "s_matrix": s_dict}, f, indent=2)

def export_tidy3d_farfield_to_simuview(proj_data, out_path="emitter_ff_tidy3d.json", name="Tidy3D_Emitter"):
    """Export Tidy3D FieldProjectionAngleMonitorData (phi=0 cut) to SimuView JSON."""
    theta_deg = np.rad2deg(proj_data.theta.values).tolist()
    power = np.squeeze(proj_data.power.sel(phi=0, method="nearest").values)
    power = (power / np.max(power)).tolist()
    lam_um = float(299792458.0 / float(proj_data.f.values[0]) * 1e6)
    with open(out_path, "w") as f:
        json.dump({"tool": "Tidy3D", "name": name, "wavelength_um": lam_um,
                   "theta_deg": theta_deg, "intensity": power}, f, indent=2)

def export_tidy3d_mode_to_simuview(mode_data, out_path="tfln_mode_tidy3d.csv"):
    """Export Tidy3D ModeSolverData fundamental mode dispersion to SimuView CSV."""
    lams_um = 299792458.0 / mode_data.f.values * 1e6
    neff = mode_data.n_eff.isel(mode_index=0).values
    keff = mode_data.k_eff.isel(mode_index=0).values
    ng = mode_data.n_group.isel(mode_index=0).values
    np.savetxt(out_path, np.column_stack([lams_um, neff, ng, keff]),
               delimiter=",", header="wavelength_um,n_eff,n_group,k_eff", comments="# Tidy3D ModeSolver\\n")
`;

export const LUMERICAL_EXPORT_LSF_SCRIPT = `# SimuView <-> Ansys Lumerical Universal Export Bridge (.lsf)
# 1) FDTD S-Matrix (MMI / Y-Branch) -> INTERCONNECT .dat:
#    Run S-parameter sweep in FDTD, then right-click "s-parameter sweep" -> Export to INTERCONNECT (.dat)
#    SimuView natively parses multi-port ("port 2","TE",1,"port 1",1,"transmission") blocks.

# 2) MODE FDE Frequency Sweep -> CSV:
f = getdata("FDE::data::frequencysweep", "f");
neff = real(getdata("FDE::data::frequencysweep", "neff"));
ng = real(getdata("FDE::data::frequencysweep", "ng"));
loss = getdata("FDE::data::frequencysweep", "loss"); # dB/cm
lam_um = (c / f) * 1e6;
write("lumerical_fde_mode.csv", "# Lumerical MODE FDE\\nwavelength_um,n_eff,n_group,loss_db_per_cm");
for (i=1:length(f)) {
  write("lumerical_fde_mode.csv", num2str(lam_um(i))+","+num2str(neff(i))+","+num2str(ng(i))+","+num2str(loss(i)));
}

# 3) FDTD Emitter Far-Field Projection -> CSV:
E2 = farfield2d("farfield_monitor", 1, 121);
theta = farfieldangle("farfield_monitor", 1, 121);
E2 = E2 / max(E2);
write("lumerical_emitter_ff.csv", "# Lumerical FDTD farfield2d\\ntheta_deg,intensity");
for (i=1:length(theta)) {
  write("lumerical_emitter_ff.csv", num2str(theta(i))+","+num2str(E2(i)));
}
`;
