import test from 'node:test';
import assert from 'node:assert/strict';
import {
  autoDownscaleToSafeVram,
  autoFitGridToGpu,
  createAsyncMacrotaskScheduler,
  DEFAULT_FDTD_GPU_LIMITS,
  DoubleBufferedStagingRing,
  estimateFdtd3dMemory,
  FdtdGpuBufferPool,
  type FdtdGpuBufferLike,
  type FdtdGpuDeviceLike,
} from '../src/physics/solvers/webgpuFdtdContext';
import {
  buildCpml1dProfile,
  buildFdtd3dGeometry,
  compute3dCourantStep,
  extract2dMetalSlice,
  extract2dRefractiveSlice,
} from '../src/physics/solvers/fdtd3dGeometry';
import {
  buildCbandWavelengths,
  computeAdeCoefficients,
  designBroadbandCbandPulse,
  DISPERSIVE_METALS,
  evaluateDrudeLorentz,
  MAT_ID_AU,
  MAT_ID_TIN,
} from '../src/physics/solvers/dispersiveMaterials';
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

test('Drude-Lorentz models for TiN heaters and Au electrodes reproduce published 1550 nm optical constants', () => {
  const tin1550 = evaluateDrudeLorentz(DISPERSIVE_METALS.tin, 1550);
  assert.ok(tin1550.epsReal < -15 && tin1550.epsReal > -45, `TiN eps' out of range: ${tin1550.epsReal}`);
  assert.ok(tin1550.epsImag > 15 && tin1550.epsImag < 45, `TiN eps'' out of range: ${tin1550.epsImag}`);
  assert.ok(tin1550.n > 1.8 && tin1550.n < 3.4, `TiN n=${tin1550.n}`);
  assert.ok(tin1550.k > 4.5 && tin1550.k < 7.5, `TiN k=${tin1550.k}`);
  assert.ok(tin1550.normalReflectanceAir > 0.72 && tin1550.normalReflectanceAir < 0.86);
  assert.ok(tin1550.skinDepthNm > 15 && tin1550.skinDepthNm < 35);

  const au1550 = evaluateDrudeLorentz(DISPERSIVE_METALS.au, 1550);
  assert.ok(au1550.epsReal < -85 && au1550.epsReal > -140, `Au eps' out of range: ${au1550.epsReal}`);
  assert.ok(au1550.epsImag > 4 && au1550.epsImag < 20, `Au eps'' out of range: ${au1550.epsImag}`);
  assert.ok(au1550.n > 0.2 && au1550.n < 0.9, `Au n=${au1550.n}`);
  assert.ok(au1550.k > 9.0 && au1550.k < 12.5, `Au k=${au1550.k}`);
  assert.ok(au1550.normalReflectanceAir > 0.96, `Expected Au R > 96%, got ${au1550.normalReflectanceAir}`);

  // Dispersion across C-band: longer wavelength -> more negative real permittivity for Drude metals
  const au1520 = evaluateDrudeLorentz(DISPERSIVE_METALS.au, 1520);
  const au1580 = evaluateDrudeLorentz(DISPERSIVE_METALS.au, 1580);
  assert.ok(au1580.epsReal < au1520.epsReal);

  // Semi-implicit ADE coefficients must satisfy stability bounds for 3D Courant dt
  const dt = compute3dCourantStep(0.06, 0.06, 0.06).dtSec;
  for (const metal of [DISPERSIVE_METALS.tin, DISPERSIVE_METALS.au]) {
    for (const f of [0.25, 0.5, 1.0]) {
      const c = computeAdeCoefficients(metal, dt, f, 2.085);
      assert.ok(c.kD > 0 && c.kD < 1);
      assert.ok(c.aL > 0 && c.aL < 1);
      assert.ok(c.betaD > 0 && c.betaL > 0);
      assert.ok(c.cb > 0 && Number.isFinite(c.ca));
      assert.ok(Math.abs(c.ca) <= 1.0);
    }
  }
});

test('Broadband pulsed C-band FDTD sweep extracts full 1520-1580 nm spectrum in a single run', () => {
  const waves = buildCbandWavelengths(1520, 1580, 13);
  assert.equal(waves.length, 13);
  assert.equal(waves[0], 1520);
  assert.equal(waves[12], 1580);

  const pulse = designBroadbandCbandPulse(compute3dCourantStep(0.06, 0.06, 0.06).dtSec, 1520, 1580);
  assert.ok(pulse.tauFs >= 6 && pulse.tauFs <= 14);
  assert.ok(pulse.recommendedSteps >= 600);

  const cfg = {
    ...createDefaultFdtdLabConfig('bilevel-endfire-facet'),
    sourceMode: 'broadband-pulse' as const,
    broadbandMinNm: 1520,
    broadbandMaxNm: 1580,
    broadbandFreqCount: 13,
  };
  const solver = new CalibratedFdtdSolver(cfg);
  solver.step(640);
  const res = solver.extractNtffAndMetrics(6);

  assert.equal(res.sourceMode, 'broadband-pulse');
  assert.ok(res.broadbandSpectrum, 'Expected broadbandSpectrum from broadband-pulse run');
  const spec = res.broadbandSpectrum!;
  assert.equal(spec.wavelengthsNm.length, 13);
  assert.equal(spec.points.length, 13);

  for (const pt of spec.points) {
    assert.ok(Number.isFinite(pt.transmissionFrac) && pt.transmissionFrac > 0.01 && pt.transmissionFrac <= 1);
    assert.ok(Number.isFinite(pt.reflectionFrac) && pt.reflectionFrac >= 0 && pt.reflectionFrac < 1);
    assert.ok(Number.isFinite(pt.absorptionFrac) && pt.absorptionFrac >= 0 && pt.absorptionFrac <= 1);
    assert.ok(pt.transmissionFrac + pt.reflectionFrac + pt.absorptionFrac <= 1.02);
  }
  assert.ok(spec.peakTransmissionFrac > 0.15);
  assert.ok(spec.peakWavelengthNm >= 1520 && spec.peakWavelengthNm <= 1580);
});

test('Dispersive ADE TiN and Au metallic interfaces remain stable and match metallic reflectance regimes', () => {
  const auSlabCfg = {
    ...createDefaultFdtdLabConfig('fresnel-slab-benchmark'),
    metalMode: 'au-electrodes' as const,
  };
  const auSolver = new CalibratedFdtdSolver(auSlabCfg);
  auSolver.step(640);
  const auRes = auSolver.extractNtffAndMetrics();
  assert.ok(auRes.reflectionFrac > 0.85, `Expected high Au mirror reflectance > 85%, got ${(auRes.reflectionFrac * 100).toFixed(1)}%`);
  for (let i = 0; i < auSolver.ez.length; i += 31) {
    assert.ok(Number.isFinite(auSolver.ez[i]) && Math.abs(auSolver.ez[i]) < 1e4);
  }

  const tinSlabCfg = {
    ...createDefaultFdtdLabConfig('fresnel-slab-benchmark'),
    metalMode: 'tin-heater' as const,
  };
  const tinSolver = new CalibratedFdtdSolver(tinSlabCfg);
  tinSolver.step(640);
  const tinRes = tinSolver.extractNtffAndMetrics();
  assert.ok(
    tinRes.reflectionFrac > 0.55 && tinRes.reflectionFrac < 0.96,
    `Expected TiN reflectance in [55%, 96%], got ${(tinRes.reflectionFrac * 100).toFixed(1)}%`,
  );
  assert.ok(auRes.reflectionFrac > tinRes.reflectionFrac, 'Gold must be more reflective than lossy TiN at 1550 nm');
});

test('TiN heater cladding buffer gap controls evanescent optical absorption loss', () => {
  const closeCfg = {
    ...createDefaultFdtdLabConfig('edge-coupler'),
    metalMode: 'tin-heater' as const,
    sourceMode: 'broadband-pulse' as const,
    broadbandFreqCount: 9,
    metalCladGapUm: 0.18,
  };
  const farCfg = {
    ...createDefaultFdtdLabConfig('edge-coupler'),
    metalMode: 'tin-heater' as const,
    sourceMode: 'broadband-pulse' as const,
    broadbandFreqCount: 9,
    metalCladGapUm: 1.15,
  };

  const closeSolver = new CalibratedFdtdSolver(closeCfg);
  closeSolver.step(640);
  const closeRes = closeSolver.extractNtffAndMetrics(4);

  const farSolver = new CalibratedFdtdSolver(farCfg);
  farSolver.step(640);
  const farRes = farSolver.extractNtffAndMetrics(4);

  assert.ok(closeRes.broadbandSpectrum?.metalOptics?.tin);
  assert.ok(
    closeRes.broadbandSpectrum!.meanInsertionLossDb > farRes.broadbandSpectrum!.meanInsertionLossDb,
    `Expected closer TiN heater (0.18 um) IL (${closeRes.broadbandSpectrum!.meanInsertionLossDb.toFixed(2)} dB) > far heater (1.15 um) IL (${farRes.broadbandSpectrum!.meanInsertionLossDb.toFixed(2)} dB)`,
  );
});

test('3D voxelizer builds sparse TiN/Au ADE structures and VRAM estimator scales with broadband DFT bins', () => {
  const grid = { nx: 64, ny: 48, nz: 48, dxUm: 0.08, dyUm: 0.08, dzUm: 0.08, pmlCells: 12 };

  const tinGeom = buildFdtd3dGeometry(
    {
      ...createDefaultFdtdLabConfig('edge-coupler'),
      metalMode: 'tin-heater' as const,
      sourceMode: 'broadband-pulse',
      broadbandFreqCount: 13,
      metalCladGapUm: 0.35,
    },
    grid,
  );
  assert.equal(tinGeom.metalMode, 'tin-heater');
  assert.equal(tinGeom.wavelengthsNm.length, 13);
  assert.ok(tinGeom.metalVoxelCount > 0, 'Expected interior TiN voxels in 3D grid');
  const tinSliceXY = extract2dMetalSlice(tinGeom.metalMap, 64, 48, 48, 'xy', 24);
  assert.ok(tinSliceXY.data.includes(MAT_ID_TIN));

  const auGeom = buildFdtd3dGeometry(
    {
      ...createDefaultFdtdLabConfig('edge-coupler'),
      metalMode: 'au-electrodes' as const,
      sourceMode: 'broadband-pulse',
      broadbandFreqCount: 13,
      metalCladGapUm: 0.35,
    },
    grid,
  );
  assert.equal(auGeom.metalMode, 'au-electrodes');
  assert.ok(auGeom.metalVoxelCount > 0, 'Expected interior Au electrode voxels in 3D grid');
  const auSliceXZ = extract2dMetalSlice(auGeom.metalMap, 64, 48, 48, 'xz', 24);
  assert.ok(auSliceXZ.data.includes(MAT_ID_AU));

  // Verify VRAM estimator scales with multi-frequency DFT bins & sparse ADE metal buffers
  const cwEst = estimateFdtd3dMemory(
    { nx: 128, ny: 96, nz: 64, pmlCells: 12, dftMonitorCount: 3, freqCount: 1, hasDispersiveMetal: false },
    DEFAULT_FDTD_GPU_LIMITS,
  );
  const bbMetalEst = estimateFdtd3dMemory(
    { nx: 128, ny: 96, nz: 64, pmlCells: 12, dftMonitorCount: 3, freqCount: 21, hasDispersiveMetal: true },
    DEFAULT_FDTD_GPU_LIMITS,
  );
  assert.equal(cwEst.adeMetalBuffersBytes, 0);
  assert.ok(bbMetalEst.adeMetalBuffersBytes > 0);
  assert.ok(bbMetalEst.dftBuffersBytes > cwEst.dftBuffersBytes * 15);
  assert.ok(bbMetalEst.totalVramBytes > cwEst.totalVramBytes);
});

test('DoubleBufferedStagingRing ping-pongs without stalling and skips when both slots are in-flight', async () => {
  const mkBuf = (size: number): FdtdGpuBufferLike => ({
    size,
    usage: 0x09,
    mapAsync: async () => {},
    getMappedRange: () => new ArrayBuffer(size),
    unmap: () => {},
    destroy: () => {},
  });

  const ring = new DoubleBufferedStagingRing([mkBuf(256), mkBuf(256)]);

  const slot0 = ring.acquireIdleSlot();
  assert.ok(slot0);
  assert.equal(slot0.index, 0);

  let resolveSlot0!: () => void;
  ring.markInFlight(
    slot0,
    new Promise<void>((res) => {
      resolveSlot0 = res;
    }),
  );

  // Slot 0 is in-flight; acquiring again immediately returns slot 1 without blocking
  const slot1 = ring.acquireIdleSlot();
  assert.ok(slot1);
  assert.equal(slot1.index, 1);

  let resolveSlot1!: () => void;
  ring.markInFlight(
    slot1,
    new Promise<void>((res) => {
      resolveSlot1 = res;
    }),
  );

  // Both slots in-flight -> acquireIdleSlot returns null (no GPU stall)
  assert.equal(ring.acquireIdleSlot(), null);

  // Resolve slot 0 -> slot 0 becomes available again
  resolveSlot0();
  await new Promise((r) => setTimeout(r, 0));
  const reused0 = ring.acquireIdleSlot();
  assert.ok(reused0);
  assert.equal(reused0.index, 0);

  resolveSlot1();
  await new Promise((r) => setTimeout(r, 0));
});

test('createAsyncMacrotaskScheduler executes consecutive ticks without requestAnimationFrame and disposes cleanly', async () => {
  const scheduler = createAsyncMacrotaskScheduler();
  let ticks = 0;

  await new Promise<void>((resolve) => {
    const step = () => {
      ticks += 1;
      if (ticks >= 4) {
        scheduler.dispose();
        resolve();
        return;
      }
      scheduler.schedule(step);
    };
    scheduler.schedule(step);
  });

  assert.equal(ticks, 4);
});
