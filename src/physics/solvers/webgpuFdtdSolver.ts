/**
 * Hardware-Accelerated 3D WebGPU WGSL FDTD Electromagnetic Solver.
 *
 * Architecture:
 *  - Separate float32 GPUBuffers for all 6 field components (Ex, Ey, Ez, Hx, Hy, Hz),
 *    4 material coefficient buffers (Ca, Cb, Da, Db), and 12 compact CPML face-slab
 *    auxiliary buffers (psi_E, psi_H).
 *  - Full 3D staggered Yee leapfrog passes (`updateH` -> `cpmlH` -> `updateE` -> `cpmlE`)
 *    at `@workgroup_size(8, 8, 4)` with 12-cell cubic-graded Roden-Gedney CPML.
 *  - On-GPU DFT monitor planes + live 2D cross-section slice extraction (`XY`, `XZ`, `YZ`)
 *    without ever copying full 3D field volumes back to the CPU.
 *  - On-GPU field-energy stability guard (sum |E|^2 every 200 steps) that aborts cleanly
 *    and frees all VRAM if numerical divergence occurs.
 *  - Deterministic `.destroy()` cleanup on every GPUBuffer before rebuild or unmount.
 */
import fdtd3dWgsl from './fdtd3d.wgsl?raw';
import {
  buildCpml1dProfile,
  buildFdtd3dGeometry,
  buildFdtd3dGeometryFromEmScene,
  compute3dNtffAndMetrics,
  extract2dMetalSlice,
  extract2dRefractiveSlice,
  type Fdtd3dBuiltGeometry,
  type Fdtd3dGridSpec,
  type FdtdSliceAxis,
} from './fdtd3dGeometry';
import type { EmSceneObject } from './emSceneModel';
import type { ChipMaterialStack } from '../materials/materialLibrary';
import type { FdtdLabConfig, FdtdNtffResult } from './fdtdEmitterSolver';
import {
  createAsyncMacrotaskScheduler,
  DoubleBufferedStagingRing,
  FdtdGpuBufferPool,
  GPU_BUF_COPY_DST,
  GPU_BUF_COPY_SRC,
  GPU_BUF_MAP_READ,
  GPU_BUF_STORAGE,
  GPU_BUF_UNIFORM,
  GPU_MAP_READ,
  type AsyncMacrotaskScheduler,
  type DoubleBufferedStagingSlot,
  type FdtdGpuBufferLike,
  type FdtdGpuDeviceLike,
  type WebGpuFdtdContextInfo,
} from './webgpuFdtdContext';

export interface Fdtd3dSliceFrame {
  axis: FdtdSliceAxis;
  sliceIndex: number;
  width: number;
  height: number;
  fieldData: Float32Array;
  nSlice: Float32Array;
  metalSlice: Uint8Array;
  stepCount: number;
}

export interface FdtdConvergenceSample {
  step: number;
  timeFs: number;
  energy: number;
  energyDb: number;
  peakSliceEz: number;
}

export interface FdtdAsyncLoopOptions {
  targetSteps: number;
  batchSize?: number;
  getSliceConfig: () => {
    axis: FdtdSliceAxis;
    sliceIndex: number;
    mode: 'ez' | 'intensity';
  };
  onBatchSubmitted?: (stepCount: number, energy: number) => void;
  onSliceReady?: (frame: Fdtd3dSliceFrame) => void;
  onConvergenceUpdate?: (history: FdtdConvergenceSample[]) => void;
  onComplete?: (stepCount: number) => void;
  onDiverged?: (energy: number) => void;
}

const STEPS_PER_SUBMIT = 50;
const SLICE_READBACK_INTERVAL = 100;
const STABILITY_CHECK_INTERVAL = 200;
const ENERGY_DIVERGENCE_LIMIT = 1e12;
const SIM_PARAMS_WORDS = 28;
const SIM_PARAMS_BYTES = SIM_PARAMS_WORDS * 4;
const MAX_CONVERGENCE_SAMPLES = 400;

export class WebGpuFdtd3dSolver {
  public static readonly STEPS_PER_SUBMIT = STEPS_PER_SUBMIT;

  private readonly ctx: WebGpuFdtdContextInfo;
  private readonly device: FdtdGpuDeviceLike;
  private readonly pool = new FdtdGpuBufferPool();

  private config: FdtdLabConfig;
  private geom: Fdtd3dBuiltGeometry;

  private disposed = false;
  private diverged = false;
  private lastEnergy = 0;
  public stepCount = 0;
  private dftSamples = 0;
  private readonly dftStartStep = 140;

  // Separate GPUBuffers for all 6 fields, 4 materials, 12 CPML face slabs, DFTs, slice, energy
  private bufEx!: FdtdGpuBufferLike;
  private bufEy!: FdtdGpuBufferLike;
  private bufEz!: FdtdGpuBufferLike;
  private bufHx!: FdtdGpuBufferLike;
  private bufHy!: FdtdGpuBufferLike;
  private bufHz!: FdtdGpuBufferLike;

  private bufCa!: FdtdGpuBufferLike;
  private bufCb!: FdtdGpuBufferLike;
  private bufMatE!: FdtdGpuBufferLike;
  private bufDa!: FdtdGpuBufferLike;
  private bufDb!: FdtdGpuBufferLike;

  // 12 compact CPML face-slab buffers
  private psiHyX!: FdtdGpuBufferLike;
  private psiHzX!: FdtdGpuBufferLike;
  private psiHxY!: FdtdGpuBufferLike;
  private psiHzY!: FdtdGpuBufferLike;
  private psiHxZ!: FdtdGpuBufferLike;
  private psiHyZ!: FdtdGpuBufferLike;

  private psiEzX!: FdtdGpuBufferLike;
  private psiEyX!: FdtdGpuBufferLike;
  private psiExY!: FdtdGpuBufferLike;
  private psiEzY!: FdtdGpuBufferLike;
  private psiEyZ!: FdtdGpuBufferLike;
  private psiExZ!: FdtdGpuBufferLike;

  // Uniform buffers
  private bufSimParams!: FdtdGpuBufferLike;
  private bufKappaProfiles!: FdtdGpuBufferLike;
  private bufSlabX!: FdtdGpuBufferLike;
  private bufSlabY!: FdtdGpuBufferLike;
  private bufSlabZ!: FdtdGpuBufferLike;
  private bufFreqTable!: FdtdGpuBufferLike;
  private bufAdeTable!: FdtdGpuBufferLike;

  // Sparse dispersive ADE TiN/Au metal buffers
  private bufMetalMeta!: FdtdGpuBufferLike;
  private bufAdeEold!: FdtdGpuBufferLike;
  private bufAdeState!: FdtdGpuBufferLike;

  // Source, DFT, live 2D slice, and energy guard buffers
  private bufModeProfile!: FdtdGpuBufferLike;
  private bufDftIn!: FdtdGpuBufferLike;
  private bufDftRef!: FdtdGpuBufferLike;
  private bufDftOut!: FdtdGpuBufferLike;
  private bufDftTop!: FdtdGpuBufferLike;
  private bufDftInRead!: FdtdGpuBufferLike;
  private bufDftRefRead!: FdtdGpuBufferLike;
  private bufDftOutRead!: FdtdGpuBufferLike;
  private bufDftTopRead!: FdtdGpuBufferLike;

  private bufSliceOut!: FdtdGpuBufferLike;
  private sliceStagingRing!: DoubleBufferedStagingRing;
  private bufEnergyBuckets!: FdtdGpuBufferLike;
  private energyStagingRing!: DoubleBufferedStagingRing;
  private bufSimParamsBatch!: FdtdGpuBufferLike;

  // Compute pipelines & bind groups
  private pipeUpdateH!: { getBindGroupLayout(i: number): unknown };
  private pipeUpdateE!: { getBindGroupLayout(i: number): unknown };
  private pipeCpmlHX!: { getBindGroupLayout(i: number): unknown };
  private pipeCpmlHY!: { getBindGroupLayout(i: number): unknown };
  private pipeCpmlHZ!: { getBindGroupLayout(i: number): unknown };
  private pipeCpmlEX!: { getBindGroupLayout(i: number): unknown };
  private pipeCpmlEY!: { getBindGroupLayout(i: number): unknown };
  private pipeCpmlEZ!: { getBindGroupLayout(i: number): unknown };
  private pipeInjectSource!: { getBindGroupLayout(i: number): unknown };
  private pipeDftX!: { getBindGroupLayout(i: number): unknown };
  private pipeDftTopY!: { getBindGroupLayout(i: number): unknown };
  private pipeExtractSlice!: { getBindGroupLayout(i: number): unknown };
  private pipeEnergyGuard!: { getBindGroupLayout(i: number): unknown };
  private pipeAdePre!: { getBindGroupLayout(i: number): unknown };
  private pipeAdePost!: { getBindGroupLayout(i: number): unknown };
  private pipeFaceBc!: { getBindGroupLayout(i: number): unknown };

  private bgUpdateH0!: unknown;
  private bgUpdateH1!: unknown;
  private bgUpdateE0!: unknown;
  private bgUpdateE1!: unknown;
  private bgCpmlHX!: unknown;
  private bgCpmlHY!: unknown;
  private bgCpmlHZ!: unknown;
  private bgCpmlEX!: unknown;
  private bgCpmlEY!: unknown;
  private bgCpmlEZ!: unknown;
  private bgSource!: unknown;
  private bgDftX!: unknown;
  private bgDftX1!: unknown;
  private bgDftTopY!: unknown;
  private bgDftTopY1!: unknown;
  private bgSlice!: unknown;
  private bgEnergy!: unknown;
  private bgAdePre!: unknown;
  private bgAdePost0!: unknown;
  private bgAdePost1!: unknown;
  private bgFaceBc!: unknown;

  // Uniform CPU staging buffers (single-step 96 B + 50-step batched 4,800 B)
  private readonly paramsData = new ArrayBuffer(SIM_PARAMS_BYTES);
  private readonly paramsU32 = new Uint32Array(this.paramsData);
  private readonly paramsF32 = new Float32Array(this.paramsData);
  private readonly batchParamsData = new ArrayBuffer(STEPS_PER_SUBMIT * SIM_PARAMS_BYTES);
  private readonly batchParamsU32 = new Uint32Array(this.batchParamsData);
  private readonly batchParamsF32 = new Float32Array(this.batchParamsData);

  // Async non-V-Sync loop & latest non-blocking slice state
  private asyncScheduler: AsyncMacrotaskScheduler | null = null;
  private asyncLoopActive = false;
  private latestSliceFrame: Fdtd3dSliceFrame | null = null;
  private latestPeakSliceEz = 0;
  private peakEnergyRef = 1e-12;
  private convergenceHistory: FdtdConvergenceSample[] = [];
  private onSliceReadyCallback: ((frame: Fdtd3dSliceFrame) => void) | null = null;
  private onConvergenceUpdateCallback: ((history: FdtdConvergenceSample[]) => void) | null = null;
  private onDivergedCallback: ((energy: number) => void) | null = null;

  // Cached DFT plane arrays on CPU (populated only on explicit NTFF readback)
  private dftInCpu!: Float32Array;
  private dftRefCpu!: Float32Array;
  private dftOutCpu!: Float32Array;
  private dftTopCpu!: Float32Array;

  constructor(
    ctx: WebGpuFdtdContextInfo,
    config: FdtdLabConfig,
    grid: Fdtd3dGridSpec,
    materialStack?: ChipMaterialStack,
    emSceneObjects?: EmSceneObject[],
  ) {
    if (!ctx.available || !ctx.device) {
      throw new Error('WebGPU device is not available for 3D FDTD solver.');
    }
    this.ctx = ctx;
    this.device = ctx.device;
    this.config = { ...config };
    this.geom =
      emSceneObjects && emSceneObjects.length > 0
        ? buildFdtd3dGeometryFromEmScene(emSceneObjects, config, grid, materialStack)
        : buildFdtd3dGeometry(config, grid, materialStack);
    this.compilePipelines();
    this.allocateAndUpload();
  }

  public getGeometry(): Fdtd3dBuiltGeometry {
    return this.geom;
  }

  public getConfig(): FdtdLabConfig {
    return this.config;
  }

  public isDisposed(): boolean {
    return this.disposed || !this.ctx.available;
  }

  public hasDiverged(): boolean {
    return this.diverged;
  }

  private compilePipelines(): void {
    const shaderModule = this.device.createShaderModule({
      label: 'SimuView-FDTD3D-WGSL',
      code: fdtd3dWgsl,
    });
    const mk = (entryPoint: string) =>
      this.device.createComputePipeline({
        label: `fdtd3d-${entryPoint}`,
        layout: 'auto',
        compute: { module: shaderModule, entryPoint },
      });

    this.pipeUpdateH = mk('updateH');
    this.pipeUpdateE = mk('updateE');
    this.pipeCpmlHX = mk('cpmlHX');
    this.pipeCpmlHY = mk('cpmlHY');
    this.pipeCpmlHZ = mk('cpmlHZ');
    this.pipeCpmlEX = mk('cpmlEX');
    this.pipeCpmlEY = mk('cpmlEY');
    this.pipeCpmlEZ = mk('cpmlEZ');
    this.pipeInjectSource = mk('injectSource');
    this.pipeDftX = mk('accumulateDftX');
    this.pipeDftTopY = mk('accumulateDftTopY');
    this.pipeExtractSlice = mk('extractSlice');
    this.pipeEnergyGuard = mk('computeEnergyGuard');
    this.pipeAdePre = mk('adeSaveOldE');
    this.pipeAdePost = mk('adeFinalizeAndAdvance');
    this.pipeFaceBc = mk('applyFaceBoundaries');
  }

  private allocateAndUpload(): void {
    // Strictly destroy any previous GPUBuffers before allocating new ones
    this.pool.destroyAll();

    const { nx, ny, nz, dxUm, dyUm, dzUm, pmlCells } = this.geom.grid;
    const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
    const totalBytes = nx * ny * nz * 4;
    const storageRW = GPU_BUF_STORAGE | GPU_BUF_COPY_DST;

    // 1. Six separate field storage buffers (Ex, Ey, Ez, Hx, Hy, Hz)
    this.bufEx = this.pool.create(this.device, { label: 'Ex', size: totalBytes, usage: storageRW });
    this.bufEy = this.pool.create(this.device, { label: 'Ey', size: totalBytes, usage: storageRW });
    this.bufEz = this.pool.create(this.device, { label: 'Ez', size: totalBytes, usage: storageRW });
    this.bufHx = this.pool.create(this.device, { label: 'Hx', size: totalBytes, usage: storageRW });
    this.bufHy = this.pool.create(this.device, { label: 'Hy', size: totalBytes, usage: storageRW });
    this.bufHz = this.pool.create(this.device, { label: 'Hz', size: totalBytes, usage: storageRW });

    // 2. Material update coefficient storage buffers (Ca, Cb, anisotropic MatE vec4, Da, Db)
    this.bufCa = this.pool.create(this.device, { label: 'Ca', size: totalBytes, usage: storageRW });
    this.bufCb = this.pool.create(this.device, { label: 'Cb', size: totalBytes, usage: storageRW });
    this.bufMatE = this.pool.create(this.device, { label: 'MatE', size: totalBytes * 4, usage: storageRW });
    this.bufDa = this.pool.create(this.device, { label: 'Da', size: totalBytes, usage: storageRW });
    this.bufDb = this.pool.create(this.device, { label: 'Db', size: totalBytes, usage: storageRW });

    this.device.queue.writeBuffer(this.bufCa, 0, this.geom.ca);
    this.device.queue.writeBuffer(this.bufCb, 0, this.geom.cb);
    this.device.queue.writeBuffer(this.bufMatE, 0, this.geom.matE);
    this.device.queue.writeBuffer(this.bufDa, 0, this.geom.da);
    this.device.queue.writeBuffer(this.bufDb, 0, this.geom.db);

    // 3. Twelve separate compact CPML face-slab buffers
    const slabXBytes = Math.max(16, 2 * pml * ny * nz * 4);
    const slabYBytes = Math.max(16, 2 * pml * nx * nz * 4);
    const slabZBytes = Math.max(16, 2 * pml * nx * ny * 4);

    this.psiHyX = this.pool.create(this.device, { label: 'psiHyX', size: slabXBytes, usage: storageRW });
    this.psiHzX = this.pool.create(this.device, { label: 'psiHzX', size: slabXBytes, usage: storageRW });
    this.psiHxY = this.pool.create(this.device, { label: 'psiHxY', size: slabYBytes, usage: storageRW });
    this.psiHzY = this.pool.create(this.device, { label: 'psiHzY', size: slabYBytes, usage: storageRW });
    this.psiHxZ = this.pool.create(this.device, { label: 'psiHxZ', size: slabZBytes, usage: storageRW });
    this.psiHyZ = this.pool.create(this.device, { label: 'psiHyZ', size: slabZBytes, usage: storageRW });

    this.psiEzX = this.pool.create(this.device, { label: 'psiEzX', size: slabXBytes, usage: storageRW });
    this.psiEyX = this.pool.create(this.device, { label: 'psiEyX', size: slabXBytes, usage: storageRW });
    this.psiExY = this.pool.create(this.device, { label: 'psiExY', size: slabYBytes, usage: storageRW });
    this.psiEzY = this.pool.create(this.device, { label: 'psiEzY', size: slabYBytes, usage: storageRW });
    this.psiEyZ = this.pool.create(this.device, { label: 'psiEyZ', size: slabZBytes, usage: storageRW });
    this.psiExZ = this.pool.create(this.device, { label: 'psiExZ', size: slabZBytes, usage: storageRW });

    // 4. CPML 1D profiles (uniform buffers: 6 * 512 * 4 = 12,288 bytes)
    const cpmlX = buildCpml1dProfile(nx, pml, dxUm, this.geom.courant.c0DtUm, 3);
    const cpmlY = buildCpml1dProfile(ny, pml, dyUm, this.geom.courant.c0DtUm, 3);
    const cpmlZ = buildCpml1dProfile(nz, pml, dzUm, this.geom.courant.c0DtUm, 3);

    const kappaData = new Float32Array(6 * 512).fill(1.0);
    kappaData.set(cpmlX.invKappaE.subarray(0, Math.min(512, nx)), 0 * 512);
    kappaData.set(cpmlX.invKappaH.subarray(0, Math.min(512, nx)), 1 * 512);
    kappaData.set(cpmlY.invKappaE.subarray(0, Math.min(512, ny)), 2 * 512);
    kappaData.set(cpmlY.invKappaH.subarray(0, Math.min(512, ny)), 3 * 512);
    kappaData.set(cpmlZ.invKappaE.subarray(0, Math.min(512, nz)), 4 * 512);
    kappaData.set(cpmlZ.invKappaH.subarray(0, Math.min(512, nz)), 5 * 512);

    this.bufKappaProfiles = this.pool.create(this.device, {
      label: 'cpmlKappa',
      size: kappaData.byteLength,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
    });
    this.device.queue.writeBuffer(this.bufKappaProfiles, 0, kappaData);

    const packSlab = (prof: ReturnType<typeof buildCpml1dProfile>): Float32Array => {
      const arr = new Float32Array(4 * 64);
      const len = Math.min(64, prof.bE.length);
      arr.set(prof.bE.subarray(0, len), 0 * 64);
      arr.set(prof.cE.subarray(0, len), 1 * 64);
      arr.set(prof.bH.subarray(0, len), 2 * 64);
      arr.set(prof.cH.subarray(0, len), 3 * 64);
      return arr;
    };

    const slabDataX = packSlab(cpmlX);
    const slabDataY = packSlab(cpmlY);
    const slabDataZ = packSlab(cpmlZ);
    this.bufSlabX = this.pool.create(this.device, {
      label: 'cpmlSlabX',
      size: slabDataX.byteLength,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
    });
    this.bufSlabY = this.pool.create(this.device, {
      label: 'cpmlSlabY',
      size: slabDataY.byteLength,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
    });
    this.bufSlabZ = this.pool.create(this.device, {
      label: 'cpmlSlabZ',
      size: slabDataZ.byteLength,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
    });
    this.device.queue.writeBuffer(this.bufSlabX, 0, slabDataX);
    this.device.queue.writeBuffer(this.bufSlabY, 0, slabDataY);
    this.device.queue.writeBuffer(this.bufSlabZ, 0, slabDataZ);

    // 5. Simulation params uniform + 50-step batched staging buffer + 2D modal source buffer
    this.bufSimParams = this.pool.create(this.device, {
      label: 'simParams',
      size: SIM_PARAMS_BYTES,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
    });
    this.bufSimParamsBatch = this.pool.create(this.device, {
      label: 'simParamsBatch',
      size: STEPS_PER_SUBMIT * SIM_PARAMS_BYTES,
      usage: GPU_BUF_COPY_SRC | GPU_BUF_COPY_DST,
    });

    this.bufModeProfile = this.pool.create(this.device, {
      label: 'modeProfile2D',
      size: this.geom.modeProfile2D.byteLength,
      usage: GPU_BUF_STORAGE | GPU_BUF_COPY_DST,
    });
    this.device.queue.writeBuffer(this.bufModeProfile, 0, this.geom.modeProfile2D);

    // 5B. Broadband DFT frequency table uniform (144 bytes = u32[4] + f32[32])
    const freqCount = Math.max(1, Math.min(32, this.geom.wavelengthsNm.length));
    const freqTableBuf = new ArrayBuffer(144);
    const freqU32 = new Uint32Array(freqTableBuf);
    const freqF32 = new Float32Array(freqTableBuf);
    freqU32[0] = freqCount;
    for (let f = 0; f < freqCount; f += 1) {
      const lamUm = Math.max(0.5, this.geom.wavelengthsNm[f] * 0.001);
      freqF32[4 + f] = (2 * Math.PI * this.geom.courant.c0DtUm) / lamUm;
    }
    this.bufFreqTable = this.pool.create(this.device, {
      label: 'broadbandFreqTable',
      size: freqTableBuf.byteLength,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
    });
    this.device.queue.writeBuffer(this.bufFreqTable, 0, freqU32);

    // 5C. Dispersive ADE Drude-Lorentz material table (64 bytes) & sparse metal buffers
    const adeTableData = new Float32Array(16);
    const tin = this.geom.adeCoeffsTin;
    const au = this.geom.adeCoeffsAu;
    adeTableData[0] = tin.kD;
    adeTableData[1] = tin.betaD;
    adeTableData[2] = tin.aL;
    adeTableData[3] = tin.cL;
    adeTableData[4] = tin.betaL;
    adeTableData[8] = au.kD;
    adeTableData[9] = au.betaD;
    adeTableData[10] = au.aL;
    adeTableData[11] = au.cL;
    adeTableData[12] = au.betaL;
    this.bufAdeTable = this.pool.create(this.device, {
      label: 'adeMaterialTable',
      size: adeTableData.byteLength,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
    });
    this.device.queue.writeBuffer(this.bufAdeTable, 0, adeTableData);

    const metalSlots = Math.max(1, this.geom.metalVoxelCount);
    this.bufMetalMeta = this.pool.create(this.device, {
      label: 'metalVoxelMeta',
      size: metalSlots * 16,
      usage: GPU_BUF_STORAGE | GPU_BUF_COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.bufMetalMeta,
      0,
      new Uint32Array(this.geom.metalMetaBuffer),
    );
    this.bufAdeEold = this.pool.create(this.device, {
      label: 'adeEold',
      size: metalSlots * 16,
      usage: storageRW,
    });
    this.bufAdeState = this.pool.create(this.device, {
      label: 'adeState',
      size: metalSlots * 3 * 16,
      usage: storageRW,
    });

    // 6. Multi-frequency on-GPU DFT monitor plane accumulators + staging readbacks
    const dftXLen = freqCount * ny * nz * 8;
    const dftTopLen = freqCount * nx * nz * 8;
    const dftXBytes = dftXLen * 4;
    const dftTopBytes = dftTopLen * 4;

    this.dftInCpu = new Float32Array(dftXLen);
    this.dftRefCpu = new Float32Array(dftXLen);
    this.dftOutCpu = new Float32Array(dftXLen);
    this.dftTopCpu = new Float32Array(dftTopLen);

    const dftUsage = GPU_BUF_STORAGE | GPU_BUF_COPY_SRC | GPU_BUF_COPY_DST;
    const readUsage = GPU_BUF_COPY_DST | GPU_BUF_MAP_READ;

    this.bufDftIn = this.pool.create(this.device, { label: 'dftIn', size: dftXBytes, usage: dftUsage });
    this.bufDftRef = this.pool.create(this.device, { label: 'dftRef', size: dftXBytes, usage: dftUsage });
    this.bufDftOut = this.pool.create(this.device, { label: 'dftOut', size: dftXBytes, usage: dftUsage });
    this.bufDftTop = this.pool.create(this.device, { label: 'dftTop', size: dftTopBytes, usage: dftUsage });

    this.bufDftInRead = this.pool.create(this.device, { label: 'dftInRead', size: dftXBytes, usage: readUsage });
    this.bufDftRefRead = this.pool.create(this.device, { label: 'dftRefRead', size: dftXBytes, usage: readUsage });
    this.bufDftOutRead = this.pool.create(this.device, { label: 'dftOutRead', size: dftXBytes, usage: readUsage });
    this.bufDftTopRead = this.pool.create(this.device, { label: 'dftTopRead', size: dftTopBytes, usage: readUsage });

    // 7. Live 2D slice output buffer + double-buffered async readback staging
    const maxPlaneBytes = Math.max(nx * ny, nx * nz, ny * nz) * 4;
    this.bufSliceOut = this.pool.create(this.device, {
      label: 'sliceOut',
      size: maxPlaneBytes,
      usage: GPU_BUF_STORAGE | GPU_BUF_COPY_SRC,
    });
    const sliceRead0 = this.pool.create(this.device, {
      label: 'sliceRead0',
      size: maxPlaneBytes,
      usage: readUsage,
    });
    const sliceRead1 = this.pool.create(this.device, {
      label: 'sliceRead1',
      size: maxPlaneBytes,
      usage: readUsage,
    });
    this.sliceStagingRing = new DoubleBufferedStagingRing([sliceRead0, sliceRead1]);

    // 8. On-GPU stability energy reduction buckets + double-buffered async staging
    this.bufEnergyBuckets = this.pool.create(this.device, {
      label: 'energyBuckets',
      size: 256 * 4,
      usage: GPU_BUF_STORAGE | GPU_BUF_COPY_SRC,
    });
    const energyRead0 = this.pool.create(this.device, {
      label: 'energyRead0',
      size: 256 * 4,
      usage: readUsage,
    });
    const energyRead1 = this.pool.create(this.device, {
      label: 'energyRead1',
      size: 256 * 4,
      usage: readUsage,
    });
    this.energyStagingRing = new DoubleBufferedStagingRing([energyRead0, energyRead1]);

    this.createBindGroups();
    this.stepCount = 0;
    this.dftSamples = 0;
    this.diverged = false;
    this.lastEnergy = 0;
  }

  private createBindGroups(): void {
    const bg = (
      pipe: { getBindGroupLayout(i: number): unknown },
      groupIndex: number,
      buffers: FdtdGpuBufferLike[],
    ) =>
      this.device.createBindGroup({
        layout: pipe.getBindGroupLayout(groupIndex),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });

    this.bgUpdateH0 = bg(this.pipeUpdateH, 0, [
      this.bufSimParams,
      this.bufKappaProfiles,
      this.bufEx,
      this.bufEy,
      this.bufEz,
      this.bufHx,
      this.bufHy,
      this.bufHz,
    ]);
    this.bgUpdateH1 = bg(this.pipeUpdateH, 1, [this.bufDa, this.bufDb]);

    this.bgUpdateE0 = bg(this.pipeUpdateE, 0, [
      this.bufSimParams,
      this.bufKappaProfiles,
      this.bufEx,
      this.bufEy,
      this.bufEz,
      this.bufHx,
      this.bufHy,
      this.bufHz,
    ]);
    this.bgUpdateE1 = bg(this.pipeUpdateE, 1, [this.bufMatE]);

    this.bgCpmlHX = bg(this.pipeCpmlHX, 0, [
      this.bufSimParams,
      this.bufSlabX,
      this.bufEz,
      this.bufEy,
      this.bufHy,
      this.bufHz,
      this.bufDb,
      this.psiHyX,
      this.psiHzX,
    ]);
    this.bgCpmlHY = bg(this.pipeCpmlHY, 0, [
      this.bufSimParams,
      this.bufSlabY,
      this.bufEz,
      this.bufEx,
      this.bufHx,
      this.bufHz,
      this.bufDb,
      this.psiHxY,
      this.psiHzY,
    ]);
    this.bgCpmlHZ = bg(this.pipeCpmlHZ, 0, [
      this.bufSimParams,
      this.bufSlabZ,
      this.bufEy,
      this.bufEx,
      this.bufHx,
      this.bufHy,
      this.bufDb,
      this.psiHxZ,
      this.psiHyZ,
    ]);

    this.bgCpmlEX = bg(this.pipeCpmlEX, 0, [
      this.bufSimParams,
      this.bufSlabX,
      this.bufHy,
      this.bufHz,
      this.bufEz,
      this.bufEy,
      this.bufCb,
      this.psiEzX,
      this.psiEyX,
    ]);
    this.bgCpmlEY = bg(this.pipeCpmlEY, 0, [
      this.bufSimParams,
      this.bufSlabY,
      this.bufHz,
      this.bufHx,
      this.bufEx,
      this.bufEz,
      this.bufCb,
      this.psiExY,
      this.psiEzY,
    ]);
    this.bgCpmlEZ = bg(this.pipeCpmlEZ, 0, [
      this.bufSimParams,
      this.bufSlabZ,
      this.bufHx,
      this.bufHy,
      this.bufEy,
      this.bufEx,
      this.bufCb,
      this.psiEyZ,
      this.psiExZ,
    ]);

    this.bgSource = bg(this.pipeInjectSource, 0, [
      this.bufSimParams,
      this.bufModeProfile,
      this.bufEz,
      this.bufEy,
    ]);

    this.bgDftX = bg(this.pipeDftX, 0, [
      this.bufSimParams,
      this.bufEy,
      this.bufEz,
      this.bufHy,
      this.bufHz,
      this.bufDftIn,
      this.bufDftRef,
      this.bufDftOut,
    ]);
    this.bgDftX1 = bg(this.pipeDftX, 1, [this.bufFreqTable]);

    this.bgDftTopY = bg(this.pipeDftTopY, 0, [
      this.bufSimParams,
      this.bufEx,
      this.bufEz,
      this.bufHx,
      this.bufHz,
      this.bufDftTop,
    ]);
    this.bgDftTopY1 = bg(this.pipeDftTopY, 1, [this.bufFreqTable]);

    this.bgSlice = bg(this.pipeExtractSlice, 0, [
      this.bufSimParams,
      this.bufEx,
      this.bufEy,
      this.bufEz,
      this.bufSliceOut,
    ]);

    this.bgEnergy = bg(this.pipeEnergyGuard, 0, [
      this.bufSimParams,
      this.bufEx,
      this.bufEy,
      this.bufEz,
      this.bufEnergyBuckets,
    ]);

    this.bgAdePre = bg(this.pipeAdePre, 0, [
      this.bufSimParams,
      this.bufEx,
      this.bufEy,
      this.bufEz,
      this.bufMetalMeta,
      this.bufAdeEold,
    ]);

    this.bgAdePost0 = bg(this.pipeAdePost, 0, [
      this.bufSimParams,
      this.bufAdeTable,
      this.bufEx,
      this.bufEy,
      this.bufEz,
      this.bufCb,
      this.bufMetalMeta,
      this.bufAdeEold,
    ]);
    this.bgAdePost1 = bg(this.pipeAdePost, 1, [this.bufAdeState]);
    this.bgFaceBc = bg(this.pipeFaceBc, 0, [
      this.bufSimParams,
      this.bufEx,
      this.bufEy,
      this.bufEz,
    ]);
  }

  private fillParamsInto(
    u32: Uint32Array,
    f32: Float32Array,
    wordOffset: number,
    step: number,
    sliceAxis: FdtdSliceAxis,
    sliceIndex: number,
    sliceMode: 'ez' | 'intensity',
  ): void {
    const { nx, ny, nz, pmlCells } = this.geom.grid;
    const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
    const isPulse = this.geom.sourceMode === 'broadband-pulse';
    const lamUm = Math.max(0.5, this.config.wavelengthNm * 0.001);
    const omegaDt = isPulse
      ? this.geom.pulseParams.omega0Dt
      : (2 * Math.PI * this.geom.courant.c0DtUm) / lamUm;

    u32[wordOffset + 0] = nx;
    u32[wordOffset + 1] = ny;
    u32[wordOffset + 2] = nz;
    u32[wordOffset + 3] = pml;
    f32[wordOffset + 4] = this.geom.courant.sx;
    f32[wordOffset + 5] = this.geom.courant.sy;
    f32[wordOffset + 6] = this.geom.courant.sz;
    f32[wordOffset + 7] = omegaDt;
    u32[wordOffset + 8] = step;
    u32[wordOffset + 9] = this.geom.srcX;
    u32[wordOffset + 10] = this.geom.inMonX;
    u32[wordOffset + 11] = this.geom.refMonX;
    u32[wordOffset + 12] = this.geom.outMonX;
    u32[wordOffset + 13] = this.geom.topMonY;
    u32[wordOffset + 14] = sliceAxis === 'xy' ? 0 : sliceAxis === 'xz' ? 1 : 2;
    u32[wordOffset + 15] = sliceIndex;
    u32[wordOffset + 16] = sliceMode === 'ez' ? 0 : 1;
    u32[wordOffset + 17] = this.geom.sourcePol; // 0 = Ez (TE), 1 = Ey (TM)
    f32[wordOffset + 18] = 60.0; // smooth raised-cosine ramp steps
    f32[wordOffset + 19] = isPulse ? 1.15 : 0.55; // soft source drive amplitude
    u32[wordOffset + 20] = isPulse ? 1 : 0;
    f32[wordOffset + 21] = this.geom.pulseParams.t0Steps;
    f32[wordOffset + 22] = this.geom.pulseParams.tauSteps;
    u32[wordOffset + 23] = this.geom.metalVoxelCount;
    u32[wordOffset + 24] = this.geom.bcBitfield ?? 0;
    u32[wordOffset + 25] = 0;
    u32[wordOffset + 26] = 0;
    u32[wordOffset + 27] = 0;
  }

  private writeParamsUniform(
    step: number,
    sliceAxis: FdtdSliceAxis,
    sliceIndex: number,
    sliceMode: 'ez' | 'intensity',
  ): void {
    this.fillParamsInto(this.paramsU32, this.paramsF32, 0, step, sliceAxis, sliceIndex, sliceMode);
    this.device.queue.writeBuffer(this.bufSimParams, 0, this.paramsU32);
  }

  /**
   * Advances the 3D WebGPU FDTD simulation by `numSteps` leapfrog iterations,
   * encoding up to 50 consecutive steps into a single GPUCommandEncoder per
   * queue.submit() call.
   *
   * Live 2D slices (every ~100 steps) and field-energy stability checks (every
   * 200 steps) are copied into double-buffered staging buffers and read back
   * asynchronously without ever calling `await buffer.mapAsync()` inside the
   * time-stepping loop.
   */
  public async stepBatch(
    numSteps: number,
    sliceAxis: FdtdSliceAxis = 'xy',
    sliceIndex?: number,
    sliceMode: 'ez' | 'intensity' = 'ez',
  ): Promise<{ diverged: boolean; energy: number }> {
    if (this.isDisposed() || this.diverged || numSteps <= 0) {
      return { diverged: this.diverged, energy: this.lastEnergy };
    }

    const { nx, ny, nz, pmlCells } = this.geom.grid;
    const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
    const maxIdx = sliceAxis === 'xy' ? nz - 1 : sliceAxis === 'xz' ? ny - 1 : nx - 1;
    const rawSliceIdx =
      sliceIndex ??
      (sliceAxis === 'xy'
        ? Math.floor(nz / 2)
        : sliceAxis === 'xz'
          ? Math.floor(ny / 2)
          : Math.floor(nx / 2));
    const defSliceIdx = Math.max(0, Math.min(maxIdx, rawSliceIdx));

    const wgX = Math.ceil(nx / 8);
    const wgY = Math.ceil(ny / 8);
    const wgZ = Math.ceil(nz / 4);
    const wgPml2X = Math.ceil((2 * pml) / 8);
    const wgPml2Y = Math.ceil((2 * pml) / 8);
    const wgPml2Z = Math.ceil((2 * pml) / 4);
    const wgSrcX = Math.ceil(ny / 8);
    const wgSrcY = Math.ceil(nz / 8);
    const wgTopX = Math.ceil(nx / 8);
    const wgTopY = Math.ceil(nz / 8);
    const wgAde = Math.ceil(this.geom.metalVoxelCount / 128);
    const dftStart = this.geom.sourceMode === 'broadband-pulse' ? 0 : this.dftStartStep;

    let stepsRemaining = numSteps;
    while (stepsRemaining > 0 && !this.isDisposed() && !this.diverged) {
      const batchLen = Math.min(STEPS_PER_SUBMIT, stepsRemaining);
      const startStep = this.stepCount;

      // Pack all `batchLen` step uniforms once and upload to the GPU staging buffer
      for (let k = 0; k < batchLen; k += 1) {
        this.fillParamsInto(
          this.batchParamsU32,
          this.batchParamsF32,
          k * SIM_PARAMS_WORDS,
          startStep + k,
          sliceAxis,
          defSliceIdx,
          sliceMode,
        );
      }
      this.device.queue.writeBuffer(
        this.bufSimParamsBatch,
        0,
        this.batchParamsU32,
        0,
        batchLen * SIM_PARAMS_WORDS,
      );

      // Encode all `batchLen` FDTD leapfrog steps into ONE GPUCommandEncoder
      const enc = this.device.createCommandEncoder({
        label: `fdtd3d-batch-${startStep}-${startStep + batchLen - 1}`,
      });

      for (let k = 0; k < batchLen; k += 1) {
        const curStep = startStep + k;
        enc.copyBufferToBuffer(
          this.bufSimParamsBatch,
          k * SIM_PARAMS_BYTES,
          this.bufSimParams,
          0,
          SIM_PARAMS_BYTES,
        );

        // 1. Update H + 12-cell CPML H
        const passH = enc.beginComputePass();
        passH.setPipeline(this.pipeUpdateH);
        passH.setBindGroup(0, this.bgUpdateH0);
        passH.setBindGroup(1, this.bgUpdateH1);
        passH.dispatchWorkgroups(wgX, wgY, wgZ);

        passH.setPipeline(this.pipeCpmlHX);
        passH.setBindGroup(0, this.bgCpmlHX);
        passH.dispatchWorkgroups(wgPml2X, wgY, wgZ);

        passH.setPipeline(this.pipeCpmlHY);
        passH.setBindGroup(0, this.bgCpmlHY);
        passH.dispatchWorkgroups(wgX, wgPml2Y, wgZ);

        passH.setPipeline(this.pipeCpmlHZ);
        passH.setBindGroup(0, this.bgCpmlHZ);
        passH.dispatchWorkgroups(wgX, wgY, wgPml2Z);
        passH.end();

        // 2. Sparse ADE Save E^n -> Update E -> 12-cell CPML E -> Sparse ADE Finalize -> Source -> Multi-Freq DFT
        const passE = enc.beginComputePass();
        if (this.geom.metalVoxelCount > 0) {
          passE.setPipeline(this.pipeAdePre);
          passE.setBindGroup(0, this.bgAdePre);
          passE.dispatchWorkgroups(wgAde, 1, 1);
        }

        passE.setPipeline(this.pipeUpdateE);
        passE.setBindGroup(0, this.bgUpdateE0);
        passE.setBindGroup(1, this.bgUpdateE1);
        passE.dispatchWorkgroups(wgX, wgY, wgZ);

        passE.setPipeline(this.pipeCpmlEX);
        passE.setBindGroup(0, this.bgCpmlEX);
        passE.dispatchWorkgroups(wgPml2X, wgY, wgZ);

        passE.setPipeline(this.pipeCpmlEY);
        passE.setBindGroup(0, this.bgCpmlEY);
        passE.dispatchWorkgroups(wgX, wgPml2Y, wgZ);

        passE.setPipeline(this.pipeCpmlEZ);
        passE.setBindGroup(0, this.bgCpmlEZ);
        passE.dispatchWorkgroups(wgX, wgY, wgPml2Z);

        if (this.geom.metalVoxelCount > 0) {
          passE.setPipeline(this.pipeAdePost);
          passE.setBindGroup(0, this.bgAdePost0);
          passE.setBindGroup(1, this.bgAdePost1);
          passE.dispatchWorkgroups(wgAde, 1, 1);
        }

        if ((this.geom.bcBitfield ?? 0) !== 0) {
          passE.setPipeline(this.pipeFaceBc);
          passE.setBindGroup(0, this.bgFaceBc);
          passE.dispatchWorkgroups(wgX, wgY, wgZ);
        }

        passE.setPipeline(this.pipeInjectSource);
        passE.setBindGroup(0, this.bgSource);
        passE.dispatchWorkgroups(wgSrcX, wgSrcY, 1);

        if (curStep >= dftStart) {
          passE.setPipeline(this.pipeDftX);
          passE.setBindGroup(0, this.bgDftX);
          passE.setBindGroup(1, this.bgDftX1);
          passE.dispatchWorkgroups(wgSrcX, wgSrcY, 1);

          if (this.geom.isUpwardRadiator) {
            passE.setPipeline(this.pipeDftTopY);
            passE.setBindGroup(0, this.bgDftTopY);
            passE.setBindGroup(1, this.bgDftTopY1);
            passE.dispatchWorkgroups(wgTopX, wgTopY, 1);
          }
          this.dftSamples += 1;
        }
        passE.end();
      }

      const endStep = startStep + batchLen;

      // Non-blocking double-buffered slice copy every ~100 steps
      let pendingSliceSlot: DoubleBufferedStagingSlot | null = null;
      const sliceWidth = sliceAxis === 'yz' ? ny : nx;
      const sliceHeight = sliceAxis === 'xy' ? ny : nz;
      const sliceByteLen = sliceWidth * sliceHeight * 4;
      if (Math.floor(endStep / SLICE_READBACK_INTERVAL) > Math.floor(startStep / SLICE_READBACK_INTERVAL)) {
        pendingSliceSlot = this.sliceStagingRing.acquireIdleSlot();
        if (pendingSliceSlot) {
          const passSlice = enc.beginComputePass();
          passSlice.setPipeline(this.pipeExtractSlice);
          passSlice.setBindGroup(0, this.bgSlice);
          passSlice.dispatchWorkgroups(Math.ceil(sliceWidth / 8), Math.ceil(sliceHeight / 8), 1);
          passSlice.end();
          enc.copyBufferToBuffer(this.bufSliceOut, 0, pendingSliceSlot.buffer, 0, sliceByteLen);
        }
      }

      // Non-blocking double-buffered energy stability copy every 200 steps
      let pendingEnergySlot: DoubleBufferedStagingSlot | null = null;
      if (Math.floor(endStep / STABILITY_CHECK_INTERVAL) > Math.floor(startStep / STABILITY_CHECK_INTERVAL)) {
        pendingEnergySlot = this.energyStagingRing.acquireIdleSlot();
        if (pendingEnergySlot) {
          const passEnergy = enc.beginComputePass();
          passEnergy.setPipeline(this.pipeEnergyGuard);
          passEnergy.setBindGroup(0, this.bgEnergy);
          passEnergy.dispatchWorkgroups(1, 1, 1);
          passEnergy.end();
          enc.copyBufferToBuffer(this.bufEnergyBuckets, 0, pendingEnergySlot.buffer, 0, 256 * 4);
        }
      }

      this.device.queue.submit([enc.finish()]);
      this.stepCount = endStep;
      stepsRemaining -= batchLen;

      // Kick off non-blocking async readbacks without stalling the next GPU dispatch batch
      if (pendingSliceSlot) {
        this.kickAsyncSliceReadback(
          pendingSliceSlot,
          sliceAxis,
          defSliceIdx,
          sliceWidth,
          sliceHeight,
          sliceByteLen,
          endStep,
        );
      }
      if (pendingEnergySlot) {
        this.kickAsyncEnergyReadback(pendingEnergySlot, endStep);
      }
    }

    return { diverged: this.diverged, energy: this.lastEnergy };
  }

  private kickAsyncSliceReadback(
    slot: DoubleBufferedStagingSlot,
    axis: FdtdSliceAxis,
    sliceIndex: number,
    width: number,
    height: number,
    byteLen: number,
    capturedStep: number,
  ): void {
    const promise = (async () => {
      await slot.buffer.mapAsync(GPU_MAP_READ, 0, byteLen);
      if (this.isDisposed()) {
        try {
          slot.buffer.unmap();
        } catch {
          // Ignore
        }
        return;
      }
      const fieldData = new Float32Array(slot.buffer.getMappedRange(0, byteLen)).slice();
      slot.buffer.unmap();

      const { nx, ny, nz } = this.geom.grid;
      const nSlice = extract2dRefractiveSlice(this.geom.nMap, nx, ny, nz, axis, sliceIndex).data;
      const metalSlice = extract2dMetalSlice(this.geom.metalMap, nx, ny, nz, axis, sliceIndex).data;
      const frame: Fdtd3dSliceFrame = {
        axis,
        sliceIndex,
        width,
        height,
        fieldData,
        nSlice,
        metalSlice,
        stepCount: capturedStep,
      };
      let peakEz = 0;
      for (let i = 0; i < fieldData.length; i += 1) {
        const a = Math.abs(fieldData[i]);
        if (a > peakEz) peakEz = a;
      }
      this.latestPeakSliceEz = peakEz;
      this.latestSliceFrame = frame;
      this.onSliceReadyCallback?.(frame);
    })();
    this.sliceStagingRing.markInFlight(slot, promise);
  }

  private kickAsyncEnergyReadback(slot: DoubleBufferedStagingSlot, capturedStep: number): void {
    const promise = (async () => {
      await slot.buffer.mapAsync(GPU_MAP_READ);
      if (this.isDisposed()) {
        try {
          slot.buffer.unmap();
        } catch {
          // Ignore
        }
        return;
      }
      const buckets = new Float32Array(slot.buffer.getMappedRange());
      let sum = 0;
      for (let i = 0; i < buckets.length; i += 1) {
        const v = buckets[i];
        if (!Number.isFinite(v)) {
          sum = Number.POSITIVE_INFINITY;
          break;
        }
        sum += v;
      }
      slot.buffer.unmap();
      this.lastEnergy = sum;
      if (Number.isFinite(sum)) {
        if (sum > this.peakEnergyRef) this.peakEnergyRef = sum;
        const energyDb = 10 * Math.log10(Math.max(1e-18, sum / Math.max(1e-18, this.peakEnergyRef)));
        this.convergenceHistory.push({
          step: capturedStep,
          timeFs: capturedStep * this.geom.courant.dtFs,
          energy: sum,
          energyDb,
          peakSliceEz: this.latestPeakSliceEz,
        });
        if (this.convergenceHistory.length > MAX_CONVERGENCE_SAMPLES) {
          this.convergenceHistory.shift();
        }
        this.onConvergenceUpdateCallback?.(this.convergenceHistory.slice());
      }
      if (!Number.isFinite(sum) || sum > ENERGY_DIVERGENCE_LIMIT) {
        this.diverged = true;
        this.stopAsyncLoop();
        this.onDivergedCallback?.(sum);
        this.dispose();
      }
    })();
    this.energyStagingRing.markInFlight(slot, promise);
  }

  public getConvergenceHistory(): FdtdConvergenceSample[] {
    return this.convergenceHistory.slice();
  }

  public getLatestSlice(): Fdtd3dSliceFrame | null {
    return this.latestSliceFrame;
  }

  public isAsyncLoopRunning(): boolean {
    return this.asyncLoopActive;
  }

  /**
   * Runs the FDTD solver asynchronously via `MessageChannel` / `setTimeout(..., 0)`
   * without throttling to the 60 Hz display refresh rate (`requestAnimationFrame`).
   */
  public startAsyncLoop(options: FdtdAsyncLoopOptions): void {
    this.stopAsyncLoop();
    if (this.isDisposed() || this.diverged) return;

    const batchSize = Math.max(1, options.batchSize ?? STEPS_PER_SUBMIT);
    this.onSliceReadyCallback = options.onSliceReady ?? null;
    this.onConvergenceUpdateCallback = options.onConvergenceUpdate ?? null;
    this.onDivergedCallback = options.onDiverged ?? null;
    this.asyncLoopActive = true;
    const scheduler = createAsyncMacrotaskScheduler();
    this.asyncScheduler = scheduler;

    const runTick = () => {
      if (!this.asyncLoopActive || this.isDisposed() || this.diverged) {
        this.stopAsyncLoop();
        return;
      }
      const remaining = options.targetSteps - this.stepCount;
      if (remaining <= 0) {
        this.stopAsyncLoop();
        options.onComplete?.(this.stepCount);
        return;
      }

      const { axis, sliceIndex, mode } = options.getSliceConfig();
      const stepsThisBatch = Math.min(batchSize, remaining);
      void this.stepBatch(stepsThisBatch, axis, sliceIndex, mode).then((res) => {
        if (!this.asyncLoopActive || this.isDisposed()) return;
        if (res.diverged) {
          this.stopAsyncLoop();
          options.onDiverged?.(res.energy);
          return;
        }
        options.onBatchSubmitted?.(this.stepCount, res.energy);
        if (this.stepCount >= options.targetSteps) {
          this.stopAsyncLoop();
          options.onComplete?.(this.stepCount);
          return;
        }
        scheduler.schedule(runTick);
      });
    };

    scheduler.schedule(runTick);
  }

  public stopAsyncLoop(): void {
    this.asyncLoopActive = false;
    if (this.asyncScheduler) {
      this.asyncScheduler.dispose();
      this.asyncScheduler = null;
    }
    this.onSliceReadyCallback = null;
    this.onConvergenceUpdateCallback = null;
    this.onDivergedCallback = null;
  }

  /**
   * Extracts ONLY a single 2D cross-section slice (`XY`, `XZ`, or `YZ`) from GPU VRAM
   * without copying the 3D field volume back to CPU.
   */
  public async extractLiveSlice(
    axis: FdtdSliceAxis,
    sliceIndex: number,
    mode: 'ez' | 'intensity',
  ): Promise<Fdtd3dSliceFrame | null> {
    if (this.isDisposed()) return null;

    const { nx, ny, nz } = this.geom.grid;
    const width = axis === 'yz' ? ny : nx;
    const height = axis === 'xy' ? ny : nz;
    const maxIdx = axis === 'xy' ? nz - 1 : axis === 'xz' ? ny - 1 : nx - 1;
    const clampedIdx = Math.max(0, Math.min(maxIdx, sliceIndex));
    const byteLen = width * height * 4;

    const slot = await this.sliceStagingRing.acquireSlotOrWait();
    if (!slot || this.isDisposed()) return null;

    this.writeParamsUniform(this.stepCount, axis, clampedIdx, mode);

    const enc = this.device.createCommandEncoder({ label: 'fdtd3d-slice' });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeExtractSlice);
    pass.setBindGroup(0, this.bgSlice);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
    pass.end();
    enc.copyBufferToBuffer(this.bufSliceOut, 0, slot.buffer, 0, byteLen);
    this.device.queue.submit([enc.finish()]);

    await slot.buffer.mapAsync(GPU_MAP_READ, 0, byteLen);
    if (this.isDisposed()) return null;
    const fieldData = new Float32Array(slot.buffer.getMappedRange(0, byteLen)).slice();
    slot.buffer.unmap();

    const nSlice = extract2dRefractiveSlice(this.geom.nMap, nx, ny, nz, axis, clampedIdx).data;
    const metalSlice = extract2dMetalSlice(this.geom.metalMap, nx, ny, nz, axis, clampedIdx).data;
    return {
      axis,
      sliceIndex: clampedIdx,
      width,
      height,
      fieldData,
      nSlice,
      metalSlice,
      stepCount: this.stepCount,
    };
  }

  /**
   * Copies accumulated on-GPU multi-frequency 2D DFT planes to CPU and evaluates 3D Poynting flux,
   * C-band broadband spectrum, and full 2D angular Huygens NTFF pattern E_elem(theta_AZ, theta_EL).
   */
  public async readDftAndExtractNtff(selectedFreqIndex?: number): Promise<FdtdNtffResult> {
    if (!this.isDisposed()) {
      const enc = this.device.createCommandEncoder({ label: 'fdtd3d-dft-readback' });
      enc.copyBufferToBuffer(this.bufDftIn, 0, this.bufDftInRead, 0, this.dftInCpu.byteLength);
      enc.copyBufferToBuffer(this.bufDftRef, 0, this.bufDftRefRead, 0, this.dftRefCpu.byteLength);
      enc.copyBufferToBuffer(this.bufDftOut, 0, this.bufDftOutRead, 0, this.dftOutCpu.byteLength);
      if (this.geom.isUpwardRadiator) {
        enc.copyBufferToBuffer(this.bufDftTop, 0, this.bufDftTopRead, 0, this.dftTopCpu.byteLength);
      }
      this.device.queue.submit([enc.finish()]);

      const reads = [
        this.bufDftInRead.mapAsync(GPU_MAP_READ),
        this.bufDftRefRead.mapAsync(GPU_MAP_READ),
        this.bufDftOutRead.mapAsync(GPU_MAP_READ),
      ];
      if (this.geom.isUpwardRadiator) {
        reads.push(this.bufDftTopRead.mapAsync(GPU_MAP_READ));
      }
      await Promise.all(reads);

      if (!this.isDisposed()) {
        this.dftInCpu.set(new Float32Array(this.bufDftInRead.getMappedRange()));
        this.dftRefCpu.set(new Float32Array(this.bufDftRefRead.getMappedRange()));
        this.dftOutCpu.set(new Float32Array(this.bufDftOutRead.getMappedRange()));
        this.bufDftInRead.unmap();
        this.bufDftRefRead.unmap();
        this.bufDftOutRead.unmap();
        if (this.geom.isUpwardRadiator) {
          this.dftTopCpu.set(new Float32Array(this.bufDftTopRead.getMappedRange()));
          this.bufDftTopRead.unmap();
        }
      }
    }

    return this.extractCachedNtffForBin(selectedFreqIndex);
  }

  /** Recomputes NTFF + broadband spectrum at a selected wavelength bin from already-cached DFT planes. */
  public extractCachedNtffForBin(selectedFreqIndex?: number): FdtdNtffResult {
    return compute3dNtffAndMetrics({
      config: this.config,
      geom: this.geom,
      dftIn: this.dftInCpu,
      dftRef: this.dftRefCpu,
      dftOut: this.dftOutCpu,
      dftTop: this.dftTopCpu,
      dftSamples: this.dftSamples,
      steps: this.stepCount,
      selectedFreqIndex,
      stabilityEnergy: this.lastEnergy,
      diverged: this.diverged,
    });
  }

  /**
   * Deterministically destroys all allocated GPUBuffers so GPU VRAM is freed immediately.
   */
  public dispose(): void {
    if (this.disposed) return;
    this.stopAsyncLoop();
    this.disposed = true;
    this.pool.destroyAll();
  }
}
