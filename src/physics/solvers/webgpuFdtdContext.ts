/**
 * WebGPU Device Context, Explicit Limit Negotiation, Exact Pre-Flight VRAM/RAM Calculator,
 * Strict GPUBuffer Lifecycle Pool, and Device-Loss Recovery for 3D FDTD.
 *
 * Uses lightweight local WebGPU structural interfaces (zero @webgpu/types dependency)
 * so strict TypeScript (`tsc --noEmit`) compiles cleanly in all environments.
 */

// ── Lightweight WebGPU Type Definitions ──────────────────────────────────────

export interface FdtdGpuLimits {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxStorageBuffersPerShaderStage: number;
  maxComputeWorkgroupsPerDimension: number;
  maxComputeInvocationsPerWorkgroup: number;
}

export interface FdtdGpuBufferLike {
  readonly size: number;
  readonly usage: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface FdtdGpuComputePassEncoderLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface FdtdGpuCommandEncoderLike {
  beginComputePass(): FdtdGpuComputePassEncoderLike;
  copyBufferToBuffer(
    source: FdtdGpuBufferLike,
    sourceOffset: number,
    destination: FdtdGpuBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): unknown;
}

export interface FdtdGpuQueueLike {
  writeBuffer(
    buffer: FdtdGpuBufferLike,
    bufferOffset: number,
    data: ArrayBufferView,
    dataOffset?: number,
    size?: number,
  ): void;
  submit(commandBuffers: unknown[]): void;
  onSubmittedWorkDone?: () => Promise<void>;
}

export interface FdtdGpuDeviceLostInfo {
  reason?: string;
  message?: string;
}

export interface FdtdGpuDeviceLike {
  readonly limits: Partial<FdtdGpuLimits>;
  readonly queue: FdtdGpuQueueLike;
  readonly lost: Promise<FdtdGpuDeviceLostInfo>;
  createShaderModule(desc: { label?: string; code: string }): unknown;
  createComputePipeline(desc: {
    label?: string;
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): { getBindGroupLayout(index: number): unknown };
  createBuffer(desc: {
    label?: string;
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }): FdtdGpuBufferLike;
  createBindGroup(desc: {
    label?: string;
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: FdtdGpuBufferLike } }>;
  }): unknown;
  createCommandEncoder(desc?: { label?: string }): FdtdGpuCommandEncoderLike;
  destroy(): void;
}

export interface FdtdGpuAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

export interface FdtdGpuAdapterLike {
  readonly limits?: Partial<FdtdGpuLimits>;
  readonly info?: FdtdGpuAdapterInfoLike;
  requestDevice(desc?: {
    label?: string;
    requiredLimits?: Record<string, number>;
  }): Promise<FdtdGpuDeviceLike | null>;
}

interface NavigatorWithGpu {
  gpu?: {
    requestAdapter(options?: {
      powerPreference?: 'high-performance' | 'low-power';
    }): Promise<FdtdGpuAdapterLike | null>;
  };
}

// Standard WebGPU bitflags
export const GPU_BUF_MAP_READ = 0x0001;
export const GPU_BUF_COPY_SRC = 0x0004;
export const GPU_BUF_COPY_DST = 0x0008;
export const GPU_BUF_UNIFORM = 0x0040;
export const GPU_BUF_STORAGE = 0x0080;
export const GPU_MAP_READ = 0x0001;

// WebGPU specification guaranteed baseline defaults
export const WEBGPU_DEFAULT_MAX_BUFFER_SIZE = 256 * 1024 * 1024; // 256 MB
export const WEBGPU_DEFAULT_MAX_STORAGE_BINDING = 128 * 1024 * 1024; // 128 MB
export const DEFAULT_VRAM_CONFIRM_THRESHOLD_MB = 512;

export const DEFAULT_FDTD_GPU_LIMITS: FdtdGpuLimits = {
  maxBufferSize: WEBGPU_DEFAULT_MAX_BUFFER_SIZE,
  maxStorageBufferBindingSize: WEBGPU_DEFAULT_MAX_STORAGE_BINDING,
  maxStorageBuffersPerShaderStage: 8,
  maxComputeWorkgroupsPerDimension: 65535,
  maxComputeInvocationsPerWorkgroup: 256,
};

// ── Pre-Flight Memory & Storage Estimation ───────────────────────────────────

export interface Fdtd3dMemorySpec {
  nx: number;
  ny: number;
  nz: number;
  pmlCells: number;
  dftMonitorCount: number;
  /** Number of simultaneous frequency/wavelength DFT bins (1 for CW, 9..31 for broadband pulse) */
  freqCount?: number;
  /** True when dispersive ADE/Lorentz TiN or Au electrodes are enabled */
  hasDispersiveMetal?: boolean;
  /** Estimated fraction of 3D voxels occupied by dispersive TiN/Au metal (default ~0.06) */
  metalVoxelFraction?: number;
  targetSteps?: number;
  confirmThresholdMb?: number;
}

export interface Fdtd3dMemoryEstimate {
  nx: number;
  ny: number;
  nz: number;
  totalCells: number;
  /** Single largest GPUBuffer allocation: Nx * Ny * Nz * 4 bytes (float32). */
  singleLargestBufferBytes: number;
  /** Effective per-buffer ceiling: min(maxStorageBufferBindingSize, maxBufferSize). */
  effectiveSingleBufferLimitBytes: number;
  /** Breakdown of GPU VRAM allocations (bytes). */
  fieldBuffersBytes: number;
  materialBuffersBytes: number;
  cpmlBuffersBytes: number;
  dftBuffersBytes: number;
  adeMetalBuffersBytes: number;
  sliceAndStagingBytes: number;
  /** Exact total GPU VRAM required (bytes). */
  totalVramBytes: number;
  /** Estimated CPU System RAM for voxelization + optional result export (bytes). */
  estimatedSystemRamBytes: number;
  /** Estimated result export payload size (bytes). */
  estimatedExportBytes: number;
  /** Active simultaneous DFT wavelength bin count */
  freqCount: number;
  /** Estimated GPU step time (ms/step) and total run duration (s). */
  estimatedStepMs: number;
  estimatedRunDurationSec: number;
  estimatedThroughputMCellsPerSec: number;
  /** Guardrail status: 'ok' | 'confirm' (>512 MB VRAM) | 'blocked' (exceeds GPU buffer limit). */
  status: 'ok' | 'confirm' | 'blocked';
  exceededLimitName: 'maxStorageBufferBindingSize' | 'maxBufferSize' | null;
  exceededLimitBytes: number | null;
  confirmThresholdMb: number;
  limits: FdtdGpuLimits;
}

const BYTES_PER_F32 = 4;

/**
 * Exact pre-flight storage & memory calculator for the 3D WebGPU FDTD solver.
 *
 * Separate GPUBuffer layout (never packing all 6 fields into one buffer):
 *   - 6 field storage buffers: Ex, Ey, Ez, Hx, Hy, Hz  (each Nx*Ny*Nz*4 bytes)
 *   - 4 material update coefficient buffers: Ca, Cb, Da, Db (each Nx*Ny*Nz*4 bytes)
 *   - 12 compact CPML auxiliary face-slab buffers (psi_E & psi_H on ±X, ±Y, ±Z faces)
 *   - Multi-frequency DFT plane accumulators (freqCount × Re/Im for 4 tangential fields per monitor plane)
 *   - Optional sparse ADE Drude-Lorentz auxiliary state buffers (metalMeta, Eold, JD/JL/PL per metal voxel)
 *   - 2D live slice extraction buffer + CPU staging readback buffer + energy stability buffer
 */
export function estimateFdtd3dMemory(
  spec: Fdtd3dMemorySpec,
  limits: FdtdGpuLimits = DEFAULT_FDTD_GPU_LIMITS,
): Fdtd3dMemoryEstimate {
  const nx = Math.max(16, Math.round(spec.nx));
  const ny = Math.max(16, Math.round(spec.ny));
  const nz = Math.max(16, Math.round(spec.nz));
  const pml = Math.max(4, Math.min(24, Math.round(spec.pmlCells)));
  const dftMonitors = Math.max(1, Math.round(spec.dftMonitorCount));
  const freqCount = Math.max(1, Math.min(31, Math.round(spec.freqCount ?? 1)));
  const hasMetal = Boolean(spec.hasDispersiveMetal);
  const metalFrac = Math.max(0.01, Math.min(0.35, spec.metalVoxelFraction ?? 0.06));
  const targetSteps = Math.max(100, Math.round(spec.targetSteps ?? 1000));
  const confirmThresholdMb = Math.max(64, spec.confirmThresholdMb ?? DEFAULT_VRAM_CONFIRM_THRESHOLD_MB);

  const totalCells = nx * ny * nz;
  const fieldSingleBufferBytes = totalCells * BYTES_PER_F32;

  // 6 field buffers: Ex, Ey, Ez, Hx, Hy, Hz
  const fieldBuffersBytes = 6 * fieldSingleBufferBytes;

  // 4 material coefficient buffers: Ca, Cb, Da, Db
  const materialBuffersBytes = 4 * fieldSingleBufferBytes;

  // 12 CPML auxiliary face-slab buffers (2 faces × pml thickness per axis × 4 psi components per axis)
  const cpmlXCells = 2 * Math.min(pml, Math.floor(nx / 2)) * ny * nz;
  const cpmlYCells = 2 * Math.min(pml, Math.floor(ny / 2)) * nx * nz;
  const cpmlZCells = 2 * Math.min(pml, Math.floor(nz / 2)) * nx * ny;
  const cpml1dUniformBytes = 3 * 512 * 6 * BYTES_PER_F32; // invKappa/b/c 1D lookup tables
  const cpmlBuffersBytes = (cpmlXCells + cpmlYCells + cpmlZCells) * 4 * BYTES_PER_F32 + cpml1dUniformBytes;

  // Multi-frequency DFT accumulators: each monitor plane stores freqCount × 8 float32 per 2D cell
  const maxPlaneCells = Math.max(nx * ny, nx * nz, ny * nz);
  const singleDftPlaneBytes = freqCount * maxPlaneCells * 8 * BYTES_PER_F32;
  const dftBuffersBytes = dftMonitors * singleDftPlaneBytes;

  // Sparse ADE Drude-Lorentz auxiliary state buffers for TiN / Au voxels:
  //   metalMeta: 4 u32/f32 per metal voxel (16 B)
  //   adeEold:   vec4<f32> per metal voxel (16 B)
  //   adeState:  3 components × [JD, JL, PL, pad] = 12 f32 per metal voxel (48 B)
  const estimatedMetalVoxels = hasMetal ? Math.max(64, Math.round(totalCells * metalFrac)) : 0;
  const adeMetalBuffersBytes = hasMetal ? estimatedMetalVoxels * (16 + 16 + 48) + 256 : 0;

  // Single largest GPUBuffer could be a 3D field OR a dense multi-frequency DFT plane on very high bin counts
  const singleLargestBufferBytes = Math.max(fieldSingleBufferBytes, singleDftPlaneBytes);

  // 2D slice GPU output + staging readback + 2D modal source + DFT readback staging + energy guard
  const sliceBytes = maxPlaneCells * BYTES_PER_F32;
  const source2dBytes = ny * nz * BYTES_PER_F32;
  const energyGuardBytes = 256 * BYTES_PER_F32 * 3;
  const sliceAndStagingBytes = sliceBytes * 3 + source2dBytes + dftBuffersBytes * 0.5 + energyGuardBytes + 4800;

  const totalVramBytes = Math.ceil(
    fieldBuffersBytes +
      materialBuffersBytes +
      cpmlBuffersBytes +
      dftBuffersBytes +
      adeMetalBuffersBytes +
      sliceAndStagingBytes,
  );

  // CPU System RAM needed for voxelization (Ca, Cb, Da, Db, nMap staging) + export arrays
  const voxelizationRamBytes = 5 * fieldSingleBufferBytes + adeMetalBuffersBytes;
  const estimatedExportBytes = Math.ceil(maxPlaneCells * 12 + freqCount * 8192 + 256 * 1024);
  const estimatedSystemRamBytes = voxelizationRamBytes + estimatedExportBytes;

  // Conservative WebGPU compute throughput estimate (~650 Mcells/s mid-range GPU, slight cost for ADE + multi-DFT)
  const freqOverhead = 1 + (freqCount - 1) * 0.015;
  const adeOverhead = hasMetal ? 1.12 : 1.0;
  const estimatedThroughputMCellsPerSec = 650 / (freqOverhead * adeOverhead);
  const estimatedStepMs = Math.max(0.05, totalCells / (estimatedThroughputMCellsPerSec * 1e3));
  const estimatedRunDurationSec = (estimatedStepMs * targetSteps) / 1000;

  const effectiveSingleBufferLimitBytes = Math.min(
    limits.maxStorageBufferBindingSize,
    limits.maxBufferSize,
  );

  let exceededLimitName: 'maxStorageBufferBindingSize' | 'maxBufferSize' | null = null;
  let exceededLimitBytes: number | null = null;
  if (singleLargestBufferBytes > limits.maxStorageBufferBindingSize) {
    exceededLimitName = 'maxStorageBufferBindingSize';
    exceededLimitBytes = limits.maxStorageBufferBindingSize;
  } else if (singleLargestBufferBytes > limits.maxBufferSize) {
    exceededLimitName = 'maxBufferSize';
    exceededLimitBytes = limits.maxBufferSize;
  }

  const confirmThresholdBytes = confirmThresholdMb * 1024 * 1024;
  const status: Fdtd3dMemoryEstimate['status'] =
    exceededLimitName !== null
      ? 'blocked'
      : totalVramBytes > confirmThresholdBytes
        ? 'confirm'
        : 'ok';

  return {
    nx,
    ny,
    nz,
    totalCells,
    singleLargestBufferBytes,
    effectiveSingleBufferLimitBytes,
    fieldBuffersBytes,
    materialBuffersBytes,
    cpmlBuffersBytes,
    dftBuffersBytes,
    adeMetalBuffersBytes,
    sliceAndStagingBytes,
    totalVramBytes,
    estimatedSystemRamBytes,
    estimatedExportBytes,
    freqCount,
    estimatedStepMs,
    estimatedRunDurationSec,
    estimatedThroughputMCellsPerSec,
    status,
    exceededLimitName,
    exceededLimitBytes,
    confirmThresholdMb,
    limits,
  };
}

/** Round a grid dimension down to a workgroup-aligned multiple while preserving a safe minimum. */
function alignDown(val: number, mult: number, minVal: number): number {
  const floored = Math.floor(val / mult) * mult;
  return Math.max(minVal, floored);
}

/**
 * 1-click "Auto-Fit Grid to GPU": scales (Nx, Ny, Nz) uniformly while preserving aspect ratio
 * and workgroup alignment (8, 8, 4) so the single largest buffer fits safely under
 * min(maxStorageBufferBindingSize, maxBufferSize).
 */
export function autoFitGridToGpu(
  nx: number,
  ny: number,
  nz: number,
  limits: FdtdGpuLimits = DEFAULT_FDTD_GPU_LIMITS,
  safetyMargin = 0.88,
): { nx: number; ny: number; nz: number } {
  const maxAllowedBytes =
    Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) * safetyMargin;
  const maxAllowedCells = Math.max(32 * 32 * 24, Math.floor(maxAllowedBytes / BYTES_PER_F32));
  const curCells = Math.max(1, nx * ny * nz);
  if (curCells <= maxAllowedCells) {
    return {
      nx: alignDown(nx, 8, 32),
      ny: alignDown(ny, 8, 32),
      nz: alignDown(nz, 4, 24),
    };
  }
  const scale = Math.cbrt(maxAllowedCells / curCells);
  let outNx = alignDown(nx * scale, 8, 32);
  let outNy = alignDown(ny * scale, 8, 32);
  let outNz = alignDown(nz * scale, 4, 24);
  while (outNx * outNy * outNz * BYTES_PER_F32 > maxAllowedBytes && (outNx > 32 || outNy > 32 || outNz > 24)) {
    if (outNx >= outNy && outNx >= outNz && outNx > 32) outNx -= 8;
    else if (outNy >= outNz && outNy > 32) outNy -= 8;
    else if (outNz > 24) outNz -= 4;
    else break;
  }
  return { nx: outNx, ny: outNy, nz: outNz };
}

/**
 * 1-click "Auto-Downscale to Safe Preset (512 MB)": iteratively scales (Nx, Ny, Nz)
 * while preserving aspect ratio until total estimated VRAM <= targetVramMb.
 */
export function autoDownscaleToSafeVram(
  nx: number,
  ny: number,
  nz: number,
  pmlCells = 12,
  dftMonitorCount = 3,
  targetVramMb = DEFAULT_VRAM_CONFIRM_THRESHOLD_MB,
  limits: FdtdGpuLimits = DEFAULT_FDTD_GPU_LIMITS,
  freqCount = 1,
  hasDispersiveMetal = false,
): { nx: number; ny: number; nz: number } {
  const targetBytes = targetVramMb * 1024 * 1024 * 0.94;
  let cur = autoFitGridToGpu(nx, ny, nz, limits, 0.88);
  let est = estimateFdtd3dMemory(
    {
      nx: cur.nx,
      ny: cur.ny,
      nz: cur.nz,
      pmlCells,
      dftMonitorCount,
      freqCount,
      hasDispersiveMetal,
      confirmThresholdMb: targetVramMb,
    },
    limits,
  );
  if (est.totalVramBytes <= targetBytes) {
    return cur;
  }

  const ratio = Math.cbrt(targetBytes / Math.max(1, est.totalVramBytes));
  cur = {
    nx: alignDown(cur.nx * ratio, 8, 32),
    ny: alignDown(cur.ny * ratio, 8, 32),
    nz: alignDown(cur.nz * ratio, 4, 24),
  };

  for (let iter = 0; iter < 64; iter += 1) {
    est = estimateFdtd3dMemory(
      {
        nx: cur.nx,
        ny: cur.ny,
        nz: cur.nz,
        pmlCells,
        dftMonitorCount,
        freqCount,
        hasDispersiveMetal,
        confirmThresholdMb: targetVramMb,
      },
      limits,
    );
    if (est.totalVramBytes <= targetBytes && est.status !== 'blocked') break;
    if (cur.nx >= cur.ny && cur.nx >= cur.nz && cur.nx > 32) cur.nx -= 8;
    else if (cur.ny >= cur.nz && cur.ny > 32) cur.ny -= 8;
    else if (cur.nz > 24) cur.nz -= 4;
    else break;
  }

  return cur;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1.0) return `${gb.toFixed(2)} GB`;
  const mb = bytes / (1024 * 1024);
  if (mb >= 1.0) return `${mb.toFixed(mb >= 100 ? 0 : 1)} MB`;
  const kb = bytes / 1024;
  return `${kb.toFixed(1)} KB`;
}

// ── Strict GPUBuffer Resource Pool ───────────────────────────────────────────

/**
 * Tracks all allocated GPUBuffers for an FDTD simulation so `.destroy()` is
 * deterministically invoked before re-allocation, on divergence abort, or on unmount.
 */
export class FdtdGpuBufferPool {
  private readonly buffers = new Set<FdtdGpuBufferLike>();

  public create(
    device: FdtdGpuDeviceLike,
    desc: { label?: string; size: number; usage: number; mappedAtCreation?: boolean },
  ): FdtdGpuBufferLike {
    // WebGPU requires buffer sizes to be multiples of 4 bytes (and >= 4)
    const alignedSize = Math.max(4, Math.ceil(desc.size / 4) * 4);
    const buf = device.createBuffer({ ...desc, size: alignedSize });
    this.buffers.add(buf);
    return buf;
  }

  public destroyBuffer(buf: FdtdGpuBufferLike | null | undefined): void {
    if (!buf) return;
    try {
      buf.destroy();
    } catch {
      // Ignore already-destroyed buffers
    }
    this.buffers.delete(buf);
  }

  public destroyAll(): void {
    for (const buf of this.buffers) {
      try {
        buf.destroy();
      } catch {
        // Ignore already-destroyed buffers
      }
    }
    this.buffers.clear();
  }

  public get activeCount(): number {
    return this.buffers.size;
  }
}

// ── WebGPU Context Acquisition & Device-Loss Recovery ────────────────────────

export interface WebGpuFdtdContextInfo {
  available: boolean;
  device: FdtdGpuDeviceLike | null;
  adapterName: string;
  limits: FdtdGpuLimits;
  unavailableReason: string | null;
  lostMessage: string | null;
  onDeviceLost: (cb: (message: string) => void) => () => void;
  destroyDevice: () => void;
}

/**
 * Requests a high-performance WebGPU adapter and explicitly negotiates maximum
 * adapter-supported `maxBufferSize` and `maxStorageBufferBindingSize` limits.
 */
export async function requestWebGpuFdtdContext(): Promise<WebGpuFdtdContextInfo> {
  const lostListeners = new Set<(msg: string) => void>();
  let lostMessage: string | null = null;

  const makeFallback = (reason: string): WebGpuFdtdContextInfo => ({
    available: false,
    device: null,
    adapterName: 'CPU 2D Fallback (No WebGPU Adapter)',
    limits: { ...DEFAULT_FDTD_GPU_LIMITS },
    unavailableReason: reason,
    lostMessage: null,
    onDeviceLost: (cb) => {
      lostListeners.add(cb);
      return () => lostListeners.delete(cb);
    },
    destroyDevice: () => {},
  });

  if (typeof navigator === 'undefined') {
    return makeFallback('Non-browser runtime — WebGPU unavailable.');
  }
  const gpu = (navigator as unknown as NavigatorWithGpu).gpu;
  if (!gpu) {
    return makeFallback('Browser does not expose navigator.gpu (WebGPU unavailable).');
  }

  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return makeFallback('No compatible high-performance WebGPU GPU adapter found.');
    }

    const adapterLimits = adapter.limits ?? {};
    // Explicitly read and clamp adapter limits so we unlock >256 MB / >128 MB when supported
    const requestedMaxBufferSize = Math.max(
      WEBGPU_DEFAULT_MAX_BUFFER_SIZE,
      Math.min(adapterLimits.maxBufferSize ?? WEBGPU_DEFAULT_MAX_BUFFER_SIZE, 2 * 1024 * 1024 * 1024),
    );
    const requestedMaxStorageBinding = Math.max(
      WEBGPU_DEFAULT_MAX_STORAGE_BINDING,
      Math.min(
        adapterLimits.maxStorageBufferBindingSize ?? WEBGPU_DEFAULT_MAX_STORAGE_BINDING,
        requestedMaxBufferSize,
      ),
    );

    let device: FdtdGpuDeviceLike | null = null;
    try {
      device = await adapter.requestDevice({
        label: 'SimuView-3D-FDTD-Device',
        requiredLimits: {
          maxBufferSize: requestedMaxBufferSize,
          maxStorageBufferBindingSize: requestedMaxStorageBinding,
        },
      });
    } catch {
      // Fallback to default device limits if driver rejects elevated request
      device = await adapter.requestDevice({ label: 'SimuView-3D-FDTD-Device-Default' });
    }

    if (!device) {
      return makeFallback('WebGPU adapter refused device allocation.');
    }

    const devLimits: FdtdGpuLimits = {
      maxBufferSize: device.limits?.maxBufferSize ?? WEBGPU_DEFAULT_MAX_BUFFER_SIZE,
      maxStorageBufferBindingSize:
        device.limits?.maxStorageBufferBindingSize ?? WEBGPU_DEFAULT_MAX_STORAGE_BINDING,
      maxStorageBuffersPerShaderStage: device.limits?.maxStorageBuffersPerShaderStage ?? 8,
      maxComputeWorkgroupsPerDimension: device.limits?.maxComputeWorkgroupsPerDimension ?? 65535,
      maxComputeInvocationsPerWorkgroup: device.limits?.maxComputeInvocationsPerWorkgroup ?? 256,
    };

    const info = adapter.info;
    const adapterName =
      info?.description ||
      [info?.vendor, info?.architecture].filter(Boolean).join(' ') ||
      'WebGPU High-Performance GPU';

    const ctx: WebGpuFdtdContextInfo = {
      available: true,
      device,
      adapterName,
      limits: devLimits,
      unavailableReason: null,
      lostMessage: null,
      onDeviceLost: (cb) => {
        lostListeners.add(cb);
        if (lostMessage) cb(lostMessage);
        return () => lostListeners.delete(cb);
      },
      destroyDevice: () => {
        try {
          device?.destroy();
        } catch {
          // Ignore
        }
        ctx.available = false;
        ctx.device = null;
      },
    };

    // Attach device.lost recovery listener to catch OOM driver resets gracefully
    void device.lost.then((lostInfo) => {
      const reason = lostInfo?.reason ?? 'unknown';
      const detail = lostInfo?.message ? ` (${lostInfo.message})` : '';
      const msg =
        reason === 'destroyed'
          ? 'WebGPU device closed cleanly.'
          : `WebGPU device reset (${reason}${detail}). VRAM freed — switched safely to CPU 2D fallback.`;
      lostMessage = msg;
      ctx.lostMessage = msg;
      ctx.available = false;
      ctx.device = null;
      if (reason !== 'destroyed') {
        for (const cb of lostListeners) cb(msg);
      }
    });

    return ctx;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return makeFallback(`WebGPU initialization failed: ${msg}`);
  }
}

// ── Double-Buffered Async Staging Ring ───────────────────────────────────────

export interface DoubleBufferedStagingSlot {
  readonly index: 0 | 1;
  readonly buffer: FdtdGpuBufferLike;
  inFlight: boolean;
  pendingPromise: Promise<void> | null;
}

/**
 * Ping-pong double-buffered staging ring for non-blocking GPU -> CPU readbacks.
 * While one staging buffer is mapped asynchronously via `mapAsync()`, the GPU
 * can copy the next frame into the alternate idle slot without stalling.
 */
export class DoubleBufferedStagingRing {
  private readonly slots: [DoubleBufferedStagingSlot, DoubleBufferedStagingSlot];
  private cursor: 0 | 1 = 0;

  constructor(buffers: [FdtdGpuBufferLike, FdtdGpuBufferLike]) {
    this.slots = [
      { index: 0, buffer: buffers[0], inFlight: false, pendingPromise: null },
      { index: 1, buffer: buffers[1], inFlight: false, pendingPromise: null },
    ];
  }

  /**
   * Returns an idle staging slot (preferring the ping-pong cursor), or `null`
   * if both slots are currently in-flight so the caller can skip without stalling.
   */
  public acquireIdleSlot(): DoubleBufferedStagingSlot | null {
    const first = this.slots[this.cursor];
    if (!first.inFlight) {
      this.cursor = this.cursor === 0 ? 1 : 0;
      return first;
    }
    const second = this.slots[this.cursor === 0 ? 1 : 0];
    if (!second.inFlight) {
      this.cursor = first.index;
      return second;
    }
    return null;
  }

  /**
   * Returns an idle staging slot immediately, or awaits the earliest pending
   * readback if both slots are currently in-flight. Used for explicit paused/final reads.
   */
  public async acquireSlotOrWait(): Promise<DoubleBufferedStagingSlot | null> {
    const idle = this.acquireIdleSlot();
    if (idle) return idle;
    const pending = this.slots
      .map((s) => s.pendingPromise)
      .filter((p): p is Promise<void> => p !== null);
    if (pending.length > 0) {
      await Promise.race(pending);
    }
    return this.acquireIdleSlot();
  }

  /**
   * Marks a slot as in-flight until `promise` settles, then clears `inFlight`.
   */
  public markInFlight(slot: DoubleBufferedStagingSlot, promise: Promise<void>): void {
    slot.inFlight = true;
    const tracked = promise
      .catch(() => {
        // Swallow abort/dispose errors cleanly
      })
      .finally(() => {
        slot.inFlight = false;
        if (slot.pendingPromise === tracked) {
          slot.pendingPromise = null;
        }
      });
    slot.pendingPromise = tracked;
  }
}

// ── Non-V-Sync Async Macrotask Scheduler ─────────────────────────────────────

export interface AsyncMacrotaskScheduler {
  schedule(cb: () => void): void;
  dispose(): void;
}

/**
 * Schedules solver batches as zero-delay macrotasks using `MessageChannel`
 * (falling back to `setTimeout(..., 0)`), bypassing 60 Hz `requestAnimationFrame`
 * V-Sync throttling while still yielding to browser input/paint events.
 */
export function createAsyncMacrotaskScheduler(): AsyncMacrotaskScheduler {
  let disposed = false;
  let pendingCb: (() => void) | null = null;
  let timerId: ReturnType<typeof setTimeout> | null = null;

  if (typeof MessageChannel !== 'undefined') {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => {
      if (disposed) return;
      const cb = pendingCb;
      pendingCb = null;
      if (cb) cb();
    };
    return {
      schedule(cb: () => void) {
        if (disposed) return;
        pendingCb = cb;
        channel.port2.postMessage(null);
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        pendingCb = null;
        channel.port1.onmessage = null;
        try {
          channel.port1.close();
          channel.port2.close();
        } catch {
          // Ignore
        }
      },
    };
  }

  return {
    schedule(cb: () => void) {
      if (disposed) return;
      pendingCb = cb;
      if (timerId !== null) clearTimeout(timerId);
      timerId = setTimeout(() => {
        timerId = null;
        if (disposed) return;
        const next = pendingCb;
        pendingCb = null;
        if (next) next();
      }, 0);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      pendingCb = null;
      if (timerId !== null) {
        clearTimeout(timerId);
        timerId = null;
      }
    },
  };
}
