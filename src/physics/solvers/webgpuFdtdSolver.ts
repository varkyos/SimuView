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
  compute3dNtffAndMetrics,
  extract2dMetalSlice,
  extract2dRefractiveSlice,
  type Fdtd3dBuiltGeometry,
  type Fdtd3dGridSpec,
  type FdtdSliceAxis,
} from './fdtd3dGeometry';
import type { FdtdLabConfig, FdtdNtffResult } from './fdtdEmitterSolver';
import {
  FdtdGpuBufferPool,
  GPU_BUF_COPY_DST,
  GPU_BUF_COPY_SRC,
  GPU_BUF_MAP_READ,
  GPU_BUF_STORAGE,
  GPU_BUF_UNIFORM,
  GPU_MAP_READ,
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

const STABILITY_CHECK_INTERVAL = 200;
const ENERGY_DIVERGENCE_LIMIT = 1e12;

export class WebGpuFdtd3dSolver {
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
  private bufSliceRead!: FdtdGpuBufferLike;
  private bufEnergyBuckets!: FdtdGpuBufferLike;
  private bufEnergyRead!: FdtdGpuBufferLike;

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

  // Uniform CPU staging buffer (24 x 4 = 96 bytes)
  private readonly paramsData = new ArrayBuffer(96);
  private readonly paramsU32 = new Uint32Array(this.paramsData);
  private readonly paramsF32 = new Float32Array(this.paramsData);

  // Cached DFT plane arrays on CPU (populated only on explicit NTFF readback)
  private dftInCpu!: Float32Array;
  private dftRefCpu!: Float32Array;
  private dftOutCpu!: Float32Array;
  private dftTopCpu!: Float32Array;

  constructor(ctx: WebGpuFdtdContextInfo, config: FdtdLabConfig, grid: Fdtd3dGridSpec) {
    if (!ctx.available || !ctx.device) {
      throw new Error('WebGPU device is not available for 3D FDTD solver.');
    }
    this.ctx = ctx;
    this.device = ctx.device;
    this.config = { ...config };
    this.geom = buildFdtd3dGeometry(config, grid);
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

    // 2. Four separate material update coefficient storage buffers (Ca, Cb, Da, Db)
    this.bufCa = this.pool.create(this.device, { label: 'Ca', size: totalBytes, usage: storageRW });
    this.bufCb = this.pool.create(this.device, { label: 'Cb', size: totalBytes, usage: storageRW });
    this.bufDa = this.pool.create(this.device, { label: 'Da', size: totalBytes, usage: storageRW });
    this.bufDb = this.pool.create(this.device, { label: 'Db', size: totalBytes, usage: storageRW });

    this.device.queue.writeBuffer(this.bufCa, 0, this.geom.ca);
    this.device.queue.writeBuffer(this.bufCb, 0, this.geom.cb);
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

    // 5. Simulation params uniform + 2D modal source buffer
    this.bufSimParams = this.pool.create(this.device, {
      label: 'simParams',
      size: this.paramsData.byteLength,
      usage: GPU_BUF_UNIFORM | GPU_BUF_COPY_DST,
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

    // 7. Live 2D slice output buffer + readback staging (sized for largest plane)
    const maxPlaneBytes = Math.max(nx * ny, nx * nz, ny * nz) * 4;
    this.bufSliceOut = this.pool.create(this.device, {
      label: 'sliceOut',
      size: maxPlaneBytes,
      usage: GPU_BUF_STORAGE | GPU_BUF_COPY_SRC,
    });
    this.bufSliceRead = this.pool.create(this.device, {
      label: 'sliceRead',
      size: maxPlaneBytes,
      usage: readUsage,
    });

    // 8. On-GPU stability energy reduction buckets (256 floats)
    this.bufEnergyBuckets = this.pool.create(this.device, {
      label: 'energyBuckets',
      size: 256 * 4,
      usage: GPU_BUF_STORAGE | GPU_BUF_COPY_SRC,
    });
    this.bufEnergyRead = this.pool.create(this.device, {
      label: 'energyRead',
      size: 256 * 4,
      usage: readUsage,
    });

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
    this.bgUpdateE1 = bg(this.pipeUpdateE, 1, [this.bufCa, this.bufCb]);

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
  }

  private writeParamsUniform(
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

    this.paramsU32[0] = nx;
    this.paramsU32[1] = ny;
    this.paramsU32[2] = nz;
    this.paramsU32[3] = pml;
    this.paramsF32[4] = this.geom.courant.sx;
    this.paramsF32[5] = this.geom.courant.sy;
    this.paramsF32[6] = this.geom.courant.sz;
    this.paramsF32[7] = omegaDt;
    this.paramsU32[8] = step;
    this.paramsU32[9] = this.geom.srcX;
    this.paramsU32[10] = this.geom.inMonX;
    this.paramsU32[11] = this.geom.refMonX;
    this.paramsU32[12] = this.geom.outMonX;
    this.paramsU32[13] = this.geom.topMonY;
    this.paramsU32[14] = sliceAxis === 'xy' ? 0 : sliceAxis === 'xz' ? 1 : 2;
    this.paramsU32[15] = sliceIndex;
    this.paramsU32[16] = sliceMode === 'ez' ? 0 : 1;
    this.paramsU32[17] = 0; // Ez polarization
    this.paramsF32[18] = 60.0; // smooth raised-cosine ramp steps
    this.paramsF32[19] = isPulse ? 1.15 : 0.55; // soft source drive amplitude
    this.paramsU32[20] = isPulse ? 1 : 0;
    this.paramsF32[21] = this.geom.pulseParams.t0Steps;
    this.paramsF32[22] = this.geom.pulseParams.tauSteps;
    this.paramsU32[23] = this.geom.metalVoxelCount;

    this.device.queue.writeBuffer(this.bufSimParams, 0, this.paramsU32);
  }

  /**
   * Advances the 3D WebGPU FDTD simulation by `numSteps` leapfrog iterations.
   * Performs the on-GPU field-energy stability guard every 200 steps and aborts
   * cleanly (freeing all VRAM) if divergence is detected.
   */
  public async stepBatch(
    numSteps: number,
    sliceAxis: FdtdSliceAxis = 'xy',
    sliceIndex?: number,
    sliceMode: 'ez' | 'intensity' = 'ez',
  ): Promise<{ diverged: boolean; energy: number }> {
    if (this.isDisposed() || this.diverged) {
      return { diverged: this.diverged, energy: this.lastEnergy };
    }

    const { nx, ny, nz, pmlCells } = this.geom.grid;
    const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
    const defSliceIdx =
      sliceIndex ??
      (sliceAxis === 'xy'
        ? Math.floor(nz / 2)
        : sliceAxis === 'xz'
          ? Math.floor(ny / 2)
          : Math.floor(nx / 2));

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

    for (let s = 0; s < numSteps; s += 1) {
      if (this.isDisposed() || this.diverged) break;

      const curStep = this.stepCount;
      this.writeParamsUniform(curStep, sliceAxis, defSliceIdx, sliceMode);

      const enc = this.device.createCommandEncoder({ label: `fdtd3d-step-${curStep}` });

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
      const wgAde = Math.ceil(this.geom.metalVoxelCount / 128);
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

      passE.setPipeline(this.pipeInjectSource);
      passE.setBindGroup(0, this.bgSource);
      passE.dispatchWorkgroups(wgSrcX, wgSrcY, 1);

      const dftStart = this.geom.sourceMode === 'broadband-pulse' ? 0 : this.dftStartStep;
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

      this.device.queue.submit([enc.finish()]);
      this.stepCount += 1;

      // On-GPU field-energy stability guard every 200 steps
      if (this.stepCount > 0 && this.stepCount % STABILITY_CHECK_INTERVAL === 0) {
        const energy = await this.sampleStabilityEnergy();
        this.lastEnergy = energy;
        if (!Number.isFinite(energy) || energy > ENERGY_DIVERGENCE_LIMIT) {
          this.diverged = true;
          this.dispose();
          return { diverged: true, energy };
        }
      }
    }

    return { diverged: this.diverged, energy: this.lastEnergy };
  }

  private async sampleStabilityEnergy(): Promise<number> {
    if (this.isDisposed()) return 0;
    const enc = this.device.createCommandEncoder({ label: 'fdtd3d-energy-guard' });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeEnergyGuard);
    pass.setBindGroup(0, this.bgEnergy);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();
    enc.copyBufferToBuffer(this.bufEnergyBuckets, 0, this.bufEnergyRead, 0, 256 * 4);
    this.device.queue.submit([enc.finish()]);

    await this.bufEnergyRead.mapAsync(GPU_MAP_READ);
    if (this.isDisposed()) return 0;
    const buckets = new Float32Array(this.bufEnergyRead.getMappedRange());
    let sum = 0;
    for (let i = 0; i < buckets.length; i += 1) {
      const v = buckets[i];
      if (!Number.isFinite(v)) {
        this.bufEnergyRead.unmap();
        return Number.POSITIVE_INFINITY;
      }
      sum += v;
    }
    this.bufEnergyRead.unmap();
    return sum;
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

    this.writeParamsUniform(this.stepCount, axis, clampedIdx, mode);

    const enc = this.device.createCommandEncoder({ label: 'fdtd3d-slice' });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeExtractSlice);
    pass.setBindGroup(0, this.bgSlice);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
    pass.end();
    enc.copyBufferToBuffer(this.bufSliceOut, 0, this.bufSliceRead, 0, byteLen);
    this.device.queue.submit([enc.finish()]);

    await this.bufSliceRead.mapAsync(GPU_MAP_READ, 0, byteLen);
    if (this.isDisposed()) return null;
    const fieldData = new Float32Array(this.bufSliceRead.getMappedRange(0, byteLen)).slice();
    this.bufSliceRead.unmap();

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
    this.disposed = true;
    this.pool.destroyAll();
  }
}
