import type { GpuAdapterOption, GpuSelectionId } from '../../types/optics';

export interface GpuDiscoveryResult {
  options: GpuAdapterOption[];
  recommendedId: GpuSelectionId;
  bestGpuName: string;
  hasDiscreteGpu: boolean;
}

export interface GpuScoreInfo {
  score: number;
  isDiscrete: boolean;
  isSoftware: boolean;
}

interface GpuAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

interface GpuAdapterProbeLike {
  info?: GpuAdapterInfoLike;
  requestAdapterInfo?: () => Promise<GpuAdapterInfoLike>;
}

interface GpuNavigatorProbeLike {
  gpu?: {
    requestAdapter(options?: {
      powerPreference?: 'high-performance' | 'low-power';
    }): Promise<GpuAdapterProbeLike | null>;
  };
}

function titleCaseToken(s: string): string {
  const trimmed = s.trim();
  if (!trimmed) return '';
  const lower = trimmed.toLowerCase();
  if (lower === 'nvidia') return 'NVIDIA';
  if (lower === 'amd' || lower === 'ati') return 'AMD';
  if (lower === 'intel') return 'Intel';
  if (lower === 'apple') return 'Apple';
  if (lower === 'qualcomm') return 'Qualcomm';
  if (lower === 'arm') return 'ARM';
  if (lower === 'microsoft') return 'Microsoft';
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

/**
 * Unwraps ANGLE / D3D11 / Vulkan / OpenGL driver wrappers into a clean,
 * human-readable GPU hardware name (e.g., "NVIDIA GeForce RTX 3060 Laptop GPU").
 */
function cleanGpuRendererName(rawName: string, rawVendor = ''): string {
  let name = rawName.trim();
  const vendor = rawVendor.trim();

  // Unwrap ANGLE (Vendor, <Renderer>, Backend)
  const angleMatch = name.match(/^ANGLE\s*\(([^,]+),\s*(.+)\)$/i);
  if (angleMatch) {
    const innerVendor = angleMatch[1].trim();
    const innerRest = angleMatch[2].trim();
    // Take segment before trailing ", D3D11" / ", OpenGL" / ", Vulkan" if present
    const primary = innerRest.split(/,\s*(?:D3D\d+|Direct3D|OpenGL|Vulkan|Metal|SwiftShader)/i)[0] ?? innerRest;
    name = primary.trim();
    if (!rawVendor && innerVendor && !/google/i.test(innerVendor)) {
      rawVendor = innerVendor;
    }
  }

  // Strip shader-model / API suffixes & hex PCI IDs
  name = name
    .replace(/\s*\(0x[0-9a-fA-F]+\)/g, '')
    .replace(/\s+Direct3D\d+.*$/i, '')
    .replace(/\s+D3D\d+.*$/i, '')
    .replace(/\s+vs_\d+_\d+.*$/i, '')
    .replace(/\s+ps_\d+_\d+.*$/i, '')
    .replace(/\s+OpenGL\s+Engine.*$/i, '')
    .replace(/\s*\/\s*PCIe\s*\/\s*SSE2.*$/i, '')
    .replace(/\s+/g, ' ')
    .trim();

  // Deduplicate repeated leading vendor word (e.g. "NVIDIA NVIDIA GeForce ...")
  name = name.replace(/^(\w+)\s+\1\b/i, '$1');

  const cleanVendor = titleCaseToken(
    (vendor || rawVendor)
      .replace(/^Google Inc\.\s*\(([^)]+)\)/i, '$1')
      .replace(/Corporation|Corp\.|Inc\.|Ltd\.|Technologies/gi, '')
      .trim()
  );

  if (!name) {
    return cleanVendor ? `${cleanVendor} Graphics` : 'Graphics Adapter';
  }

  if (
    cleanVendor &&
    !/google|unknown|generic/i.test(cleanVendor) &&
    !name.toLowerCase().includes(cleanVendor.toLowerCase())
  ) {
    // Avoid prepending Intel to "Iris" only if already branded; otherwise prepend nicely
    return `${cleanVendor} ${name}`;
  }

  return name;
}

/**
 * Scores a discovered GPU adapter by real-world performance tier.
 * Discrete GPUs score 75–100, integrated GPUs 40, software renderers 10,
 * plus a +12 bonus for native WebGPU over WebGL2.
 */
export function scoreGpuName(
  name: string,
  vendor: string,
  backend: 'WebGPU' | 'WebGL2'
): GpuScoreInfo {
  const combined = `${name} ${vendor}`.toLowerCase();
  const webgpuBonus = backend === 'WebGPU' ? 12 : 0;

  // Software / CPU rasterizers
  if (
    /swiftshader|llvmpipe|lavapipe|microsoft basic render|software adapter|warp|subzero/.test(
      combined
    )
  ) {
    return {
      score: 10 + webgpuBonus,
      isDiscrete: false,
      isSoftware: true,
    };
  }

  // High-performance discrete GPUs (NVIDIA / AMD Radeon RX / Radeon Pro)
  if (
    /nvidia|geforce|\brtx\b|\bgtx\b|quadro|titan|tesla|radeon\s*rx|radeon\s*pro|firepro|radeon\s*vii/.test(
      combined
    )
  ) {
    return {
      score: 100 + webgpuBonus,
      isDiscrete: true,
      isSoftware: false,
    };
  }

  // Apple Silicon unified high-throughput GPUs
  if (/apple\s*m[1-9]|apple\s*gpu/.test(combined)) {
    return {
      score: 85 + webgpuBonus,
      isDiscrete: true,
      isSoftware: false,
    };
  }

  // Intel Arc discrete GPUs
  if (/intel.*\barc\b|\barc\s*[ab]\d{3}|\barc\b.*graphics/.test(combined)) {
    return {
      score: 75 + webgpuBonus,
      isDiscrete: true,
      isSoftware: false,
    };
  }

  // Integrated GPUs (Intel HD/UHD/Iris, AMD Radeon(TM) Graphics, mobile)
  if (
    /intel|uhd|iris|\bhd\s*graphics|radeon\(tm\)\s*graphics|amd\s*radeon\s*graphics|adreno|mali/.test(
      combined
    )
  ) {
    return {
      score: 40 + webgpuBonus,
      isDiscrete: false,
      isSoftware: false,
    };
  }

  // Unknown hardware GPU
  return {
    score: 50 + webgpuBonus,
    isDiscrete: false,
    isSoftware: false,
  };
}

async function readWebGpuAdapterInfo(
  adapter: GpuAdapterProbeLike
): Promise<GpuAdapterInfoLike> {
  if (adapter.info) {
    const info = adapter.info;
    if (info.description || info.device || info.vendor || info.architecture) {
      return info;
    }
  }
  if (typeof adapter.requestAdapterInfo === 'function') {
    try {
      const asyncInfo = await adapter.requestAdapterInfo();
      if (asyncInfo) return asyncInfo;
    } catch {
      // Ignore permission/deprecation errors
    }
  }
  return adapter.info ?? {};
}

function formatWebGpuAdapterName(
  info: GpuAdapterInfoLike,
  powerPreference: 'high-performance' | 'low-power'
): { label: string; vendor: string } {
  const rawVendor = (info.vendor ?? '').trim();
  const vendor = titleCaseToken(rawVendor) || 'Unknown';
  const desc = (info.description ?? '').trim();
  const device = (info.device ?? '').trim();
  const arch = (info.architecture ?? '').trim();

  if (desc) {
    return {
      label: cleanGpuRendererName(desc, rawVendor),
      vendor,
    };
  }

  if (device && !/^0x[0-9a-f]+$/i.test(device)) {
    return {
      label: cleanGpuRendererName(device, rawVendor),
      vendor,
    };
  }

  if (rawVendor) {
    const archTag = arch && arch !== 'common-3' ? ` (${arch})` : '';
    return {
      label: `${vendor} WebGPU${archTag}`,
      vendor,
    };
  }

  return {
    label:
      powerPreference === 'high-performance'
        ? 'WebGPU High-Performance Adapter'
        : 'WebGPU Low-Power Adapter',
    vendor,
  };
}

async function probeWebGpuOption(
  id: 'webgpu-high' | 'webgpu-low',
  powerPreference: 'high-performance' | 'low-power'
): Promise<GpuAdapterOption | null> {
  if (typeof navigator === 'undefined') return null;
  const gpuApi = (navigator as unknown as GpuNavigatorProbeLike).gpu;
  if (!gpuApi) return null;

  try {
    const adapter = await gpuApi.requestAdapter({ powerPreference });
    if (!adapter) return null;

    const info = await readWebGpuAdapterInfo(adapter);
    const { label, vendor } = formatWebGpuAdapterName(info, powerPreference);
    const scored = scoreGpuName(label, vendor, 'WebGPU');

    return {
      id,
      label,
      backend: 'WebGPU',
      powerPreference,
      vendor,
      isDiscrete: scored.isDiscrete,
      isSoftware: scored.isSoftware,
      score: scored.score,
    };
  } catch {
    return null;
  }
}

function probeWebGl2Option(): GpuAdapterOption | null {
  if (typeof document === 'undefined') return null;

  let gl: WebGL2RenderingContext | null = null;
  try {
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    gl = canvas.getContext('webgl2', {
      powerPreference: 'high-performance',
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
    });

    if (!gl) return null;

    let rawRenderer = '';
    let rawVendor = '';

    const debugExt = gl.getExtension('WEBGL_debug_renderer_info');
    if (debugExt) {
      rawRenderer = String(gl.getParameter(debugExt.UNMASKED_RENDERER_WEBGL) ?? '');
      rawVendor = String(gl.getParameter(debugExt.UNMASKED_VENDOR_WEBGL) ?? '');
    }

    if (!rawRenderer) {
      rawRenderer = String(gl.getParameter(gl.RENDERER) ?? 'WebGL2 Graphics');
    }
    if (!rawVendor) {
      rawVendor = String(gl.getParameter(gl.VENDOR) ?? 'Unknown');
    }

    const label = cleanGpuRendererName(rawRenderer, rawVendor);
    const vendor =
      titleCaseToken(
        rawVendor
          .replace(/^Google Inc\.\s*\(([^)]+)\)/i, '$1')
          .replace(/Corporation|Corp\.|Inc\.|Ltd\./gi, '')
          .trim()
      ) || 'Unknown';
    const scored = scoreGpuName(label, `${vendor} ${rawRenderer}`, 'WebGL2');

    return {
      id: 'webgl2',
      label,
      backend: 'WebGL2',
      powerPreference: 'default',
      vendor,
      isDiscrete: scored.isDiscrete,
      isSoftware: scored.isSoftware,
      score: scored.score,
    };
  } catch {
    return null;
  } finally {
    if (gl) {
      try {
        gl.getExtension('WEBGL_lose_context')?.loseContext();
      } catch {
        // Ignore cleanup errors
      }
    }
  }
}

/**
 * Probes WebGPU (`high-performance` and `low-power`) and WebGL2 adapters,
 * extracts real hardware GPU names, scores every adapter, and selects the
 * highest-performance option automatically.
 */
export async function discoverAvailableGpus(): Promise<GpuDiscoveryResult> {
  const [webgpuHigh, webgpuLow] = await Promise.all([
    probeWebGpuOption('webgpu-high', 'high-performance'),
    probeWebGpuOption('webgpu-low', 'low-power'),
  ]);
  const webgl2 = probeWebGl2Option();

  const options: GpuAdapterOption[] = [];
  if (webgpuHigh) options.push(webgpuHigh);
  if (webgpuLow) options.push(webgpuLow);
  if (webgl2) options.push(webgl2);

  // Order highest-scoring GPU first; prefer webgpu-high > webgpu-low > webgl2 on ties
  const tiePriority: Record<GpuSelectionId, number> = {
    auto: 4,
    'webgpu-high': 3,
    'webgpu-low': 2,
    webgl2: 1,
  };

  options.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return tiePriority[b.id] - tiePriority[a.id];
  });

  const best = options[0] ?? null;
  const recommendedId: GpuSelectionId = best ? best.id : 'webgl2';
  const bestGpuName = best ? best.label : 'Default Graphics Adapter';
  const hasDiscreteGpu = options.some((opt) => opt.isDiscrete && !opt.isSoftware);

  return {
    options,
    recommendedId,
    bestGpuName,
    hasDiscreteGpu,
  };
}

/**
 * Resolves a user selection (`'auto'`, `'webgpu-high'`, `'webgpu-low'`, `'webgl2'`)
 * to a concrete discovered `GpuAdapterOption`.
 */
export function resolveGpuSelection(
  selectionId: GpuSelectionId,
  discovery: GpuDiscoveryResult
): GpuAdapterOption | null {
  if (discovery.options.length === 0) return null;

  if (selectionId === 'auto') {
    return (
      discovery.options.find((opt) => opt.id === discovery.recommendedId) ??
      discovery.options[0] ??
      null
    );
  }

  return (
    discovery.options.find((opt) => opt.id === selectionId) ??
    discovery.options.find((opt) => opt.id === discovery.recommendedId) ??
    discovery.options[0] ??
    null
  );
}
