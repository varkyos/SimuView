import test from 'node:test';
import assert from 'node:assert/strict';
import {
  autoDownscaleToSafeVram,
  autoFitGridToGpu,
  DEFAULT_FDTD_GPU_LIMITS,
  estimateFdtd3dMemory,
  FdtdGpuBufferPool,
  type FdtdGpuBufferLike,
  type FdtdGpuDeviceLike,
} from '../src/physics/solvers/webgpuFdtdContext';
import {
  buildCpml1dProfile,
  buildFdtd3dGeometry,
  compute3dCourantStep,
  extract2dRefractiveSlice,
} from '../src/physics/solvers/fdtd3dGeometry';
import {
  CalibratedFdtdSolver,
  createDefaultFdtdLabConfig,
} from '../src/physics/solvers/fdtdEmitterSolver';
import { sellmeierMaterials } from '../src/physics/solvers/fdeModeSolver';
import {
  createDefaultTflnOpaConfig,
  evaluateTflnFarFieldGrid,
  solveTflnOpa4x4,
} from '../src/physics/tflnOpa4x4';

test('estimateFdtd3dMemory computes exact single-buffer size, VRAM, RAM, and guardrail states', () => {
  // 1. Safe grid (128x96x64) -> ok
  const safeEst = estimateFdtd3dMemory(
    { nx: 128, ny: 96, nz: 64, pmlCells: 12, dftMonitorCount: 3 },
    DEFAULT_FDTD_GPU_LIMITS,
  );
  assert.equal(safeEst.singleLargestBufferBytes, 128 * 96 * 64 * 4);
  assert.equal(safeEst.fieldBuffersBytes, 6 * safeEst.singleLargestBufferBytes);
  assert.equal(safeEst.materialBuffersBytes, 4 * safeEst.singleLargestBufferBytes);
  assert.ok(safeEst.totalVramBytes > safeEst.fieldBuffersBytes + safeEst.materialBuffersBytes);
  assert.ok(safeEst.estimatedSystemRamBytes > 5 * safeEst.singleLargestBufferBytes);
  assert.equal(safeEst.status, 'ok');
  assert.equal(safeEst.exceededLimitName, null);

  // 2. High VRAM grid (320x240x160) -> single buffer 49.15 MB (< 128 MB) but total VRAM > 512 MB -> confirm
  const confirmEst = estimateFdtd3dMemory(
    { nx: 320, ny: 240, nz: 160, pmlCells: 12, dftMonitorCount: 3, confirmThresholdMb: 512 },
    DEFAULT_FDTD_GPU_LIMITS,
  );
  assert.equal(confirmEst.singleLargestBufferBytes, 320 * 240 * 160 * 4);
  assert.ok(confirmEst.singleLargestBufferBytes < DEFAULT_FDTD_GPU_LIMITS.maxStorageBufferBindingSize);
  assert.ok(confirmEst.totalVramBytes > 512 * 1024 * 1024);
  assert.equal(confirmEst.status, 'confirm');

  // 3. Oversized single buffer (384x320x288) -> 141.6 MB > 128 MB maxStorageBufferBindingSize -> blocked
  const blockedEst = estimateFdtd3dMemory(
    { nx: 384, ny: 320, nz: 288, pmlCells: 12, dftMonitorCount: 3 },
    DEFAULT_FDTD_GPU_LIMITS,
  );
  assert.equal(blockedEst.status, 'blocked');
  assert.equal(blockedEst.exceededLimitName, 'maxStorageBufferBindingSize');
});

test('autoFitGridToGpu and autoDownscaleToSafeVram clamp grids cleanly with workgroup alignment', () => {
  const fitted = autoFitGridToGpu(384, 320, 288, DEFAULT_FDTD_GPU_LIMITS);
  assert.equal(fitted.nx % 8, 0);
  assert.equal(fitted.ny % 8, 0);
  assert.equal(fitted.nz % 4, 0);
  const fitEst = estimateFdtd3dMemory(
    { nx: fitted.nx, ny: fitted.ny, nz: fitted.nz, pmlCells: 12, dftMonitorCount: 3 },
    DEFAULT_FDTD_GPU_LIMITS,
  );
  assert.notEqual(fitEst.status, 'blocked');
  assert.ok(fitEst.singleLargestBufferBytes <= DEFAULT_FDTD_GPU_LIMITS.maxStorageBufferBindingSize);

  const downscaled = autoDownscaleToSafeVram(320, 240, 160, 12, 3, 512, DEFAULT_FDTD_GPU_LIMITS);
  assert.equal(downscaled.nx % 8, 0);
  assert.equal(downscaled.ny % 8, 0);
  assert.equal(downscaled.nz % 4, 0);
  const dsEst = estimateFdtd3dMemory(
    { nx: downscaled.nx, ny: downscaled.ny, nz: downscaled.nz, pmlCells: 12, dftMonitorCount: 3, confirmThresholdMb: 512 },
    DEFAULT_FDTD_GPU_LIMITS,
  );
  assert.equal(dsEst.status, 'ok');
  assert.ok(dsEst.totalVramBytes <= 512 * 1024 * 1024);
});

test('FdtdGpuBufferPool tracks and deterministically destroys every allocated GPUBuffer', () => {
  let destroyed = 0;
  const mockDevice = {
    createBuffer: ({ size, usage }: { size: number; usage: number }): FdtdGpuBufferLike => ({
      size,
      usage,
      mapAsync: async () => {},
      getMappedRange: () => new ArrayBuffer(size),
      unmap: () => {},
      destroy: () => {
        destroyed += 1;
      },
    }),
  } as unknown as FdtdGpuDeviceLike;

  const pool = new FdtdGpuBufferPool();
  pool.create(mockDevice, { label: 'Ex', size: 1024, usage: 0x80 });
  pool.create(mockDevice, { label: 'Ey', size: 1024, usage: 0x80 });
  pool.create(mockDevice, { label: 'Ez', size: 1024, usage: 0x80 });
  assert.equal(pool.activeCount, 3);
  pool.destroyAll();
  assert.equal(destroyed, 3);
  assert.equal(pool.activeCount, 0);
});

test('3D Courant stability step and 12-cell cubic Roden-Gedney CPML profile', () => {
  const courant = compute3dCourantStep(0.06, 0.06, 0.06, 0.99);
  const expectedS = 0.99 / Math.sqrt(3);
  assert.ok(Math.abs(courant.sx - expectedS) < 1e-6);
  assert.ok(Math.abs(courant.sy - expectedS) < 1e-6);
  assert.ok(Math.abs(courant.sz - expectedS) < 1e-6);
  const stabilitySum = courant.sx * courant.sx + courant.sy * courant.sy + courant.sz * courant.sz;
  assert.ok(stabilitySum < 1.0 && stabilitySum > 0.97);
  assert.ok(courant.dtFs > 0.05 && courant.dtFs < 0.25);

  const cpml = buildCpml1dProfile(96, 12, 0.06, courant.c0DtUm, 3);
  assert.equal(cpml.invKappaE[48], 1.0);
  assert.equal(cpml.invKappaH[48], 1.0);
  assert.ok(cpml.invKappaE[0] < 1.0);
  assert.ok(cpml.bE[0] < cpml.bE[11]);
  assert.ok(cpml.cE[0] < 0);
});

test('3D Sellmeier geometry voxelizer builds all core structures with subpixel averaging', () => {
  const sell = sellmeierMaterials(1550);
  assert.ok(sell.nSi3N4 > 1.98 && sell.nSi3N4 < 2.02); // Luke 2015
  assert.ok(sell.nSiO2 > 1.44 && sell.nSiO2 < 1.45); // Malitson 1965
  assert.ok(sell.nSi > 3.45 && sell.nSi < 3.50); // Salzberg & Villa 1957
  assert.ok(sell.nTflnE > 2.12 && sell.nTflnE < 2.16); // Zelmon 1997

  const grid = { nx: 64, ny: 48, nz: 32, dxUm: 0.08, dyUm: 0.08, dzUm: 0.08, pmlCells: 12 };
  const structures = [
    'bilevel-endfire-facet',
    'surface-grating-emitter',
    'vertical-interlayer-coupler',
    'fresnel-slab-benchmark',
  ] as const;

  for (const structure of structures) {
    const cfg = createDefaultFdtdLabConfig(structure);
    const built = buildFdtd3dGeometry(cfg, grid);
    assert.equal(built.ca.length, 64 * 48 * 32);
    assert.equal(built.cb.length, 64 * 48 * 32);
    assert.equal(built.nMap.length, 64 * 48 * 32);
    assert.equal(built.modeProfile2D.length, 48 * 32);

    let minN = Infinity;
    let maxN = 0;
    for (let i = 0; i < built.nMap.length; i += 1) {
      const n = built.nMap[i];
      if (n < minN) minN = n;
      if (n > maxN) maxN = n;
      assert.ok(Number.isFinite(built.cb[i]) && built.cb[i] > 0);
    }
    assert.ok(minN >= 1.0 - 1e-4);
    assert.ok(maxN > 1.9, `Expected high-index core for ${structure}, got maxN=${maxN}`);

    const sliceXZ = extract2dRefractiveSlice(built.nMap, 64, 48, 32, 'xz', 24);
    assert.equal(sliceXZ.width, 64);
    assert.equal(sliceXZ.height, 32);
    assert.equal(sliceXZ.data.length, 64 * 32);
  }
});

test('Fresnel Slab Benchmark matches analytical R = ((n1 - n2)/(n1 + n2))^2', () => {
  const cfg = createDefaultFdtdLabConfig('fresnel-slab-benchmark');
  const solver = new CalibratedFdtdSolver(cfg);
  solver.step(520);
  const res = solver.extractNtffAndMetrics();

  assert.ok(res.fresnelBenchmark, 'Expected fresnelBenchmark metrics');
  const fb = res.fresnelBenchmark!;
  const expectedR = Math.pow((1.0 - fb.n2) / (1.0 + fb.n2), 2);
  assert.ok(Math.abs(fb.analyticalR - expectedR) < 1e-6);
  // Simulated FDTD Fresnel reflection must match analytical (~11.06%) closely
  assert.ok(
    fb.relativeErrorPct < 10.0,
    `Expected Fresnel relative error < 10%, got ${fb.relativeErrorPct.toFixed(2)}% (sim=${(fb.simulatedR * 100).toFixed(2)}%, exact=${(fb.analyticalR * 100).toFixed(2)}%)`,
  );
  assert.ok(res.ntff2D, 'Expected 2D NTFF pattern output');
  assert.equal(res.ntff2D!.azAnglesDeg.length, 41);
  assert.equal(res.ntff2D!.elAnglesDeg.length, 33);
});

test('TFLN 4x4 OPA far-field solver consumes pushed 2D FDTD NTFF pattern and insertion loss', () => {
  const fdtdSolver = new CalibratedFdtdSolver(createDefaultFdtdLabConfig('nano-antenna-emitter'));
  fdtdSolver.step(320);
  const ntff = fdtdSolver.extractNtffAndMetrics();
  assert.ok(ntff.ntff2D);

  const baseParams = {
    wavelengthNm: 1550,
    emitterPitchUm: 2.0,
    steerAzimuthDeg: 0,
    steerElevationDeg: 0,
    tflnConfig: createDefaultTflnOpaConfig(),
  } as unknown as Parameters<typeof solveTflnOpa4x4>[0];
  const baseSol = solveTflnOpa4x4(baseParams, 10);

  const calParams = {
    ...baseParams,
    tflnConfig: {
      ...baseParams.tflnConfig,
      fdtdElementPattern121: ntff.fdtdPattern,
      fdtdElementPattern2D: {
        azCount: ntff.ntff2D!.azAnglesDeg.length,
        elCount: ntff.ntff2D!.elAnglesDeg.length,
        azSpanDeg: 100,
        elSpanDeg: 80,
        data: Array.from(ntff.ntff2D!.pattern2D),
      },
      fdtdInsertionLossDb: 1.5,
      fdtdElementLabel: '3D WebGPU Nano-Antenna',
    },
  };
  const calSol = solveTflnOpa4x4(calParams, 10);

  assert.equal(calSol.fdtdElementLabel, '3D WebGPU Nano-Antenna');
  assert.equal(calSol.fdtdInsertionLossDb, 1.5);
  assert.ok(calSol.totalRadiatedPowerMw < baseSol.totalRadiatedPowerMw);

  const ffGrid = evaluateTflnFarFieldGrid(calSol, 1550, 100, 80, 33, 33);
  assert.equal(ffGrid.length, 33 * 33);
  let maxVal = 0;
  for (let i = 0; i < ffGrid.length; i += 1) {
    assert.ok(Number.isFinite(ffGrid[i]));
    if (ffGrid[i] > maxVal) maxVal = ffGrid[i];
  }
  assert.ok(maxVal > 0.5, `Expected boresight peak > 0.5, got ${maxVal}`);
});
