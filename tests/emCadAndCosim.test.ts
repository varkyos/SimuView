import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  mdfMaterialsToMaterialSpecs,
  parseLumericalMdf,
} from '../src/physics/materials/lumericalMdfParser';
import { createDefaultChipMaterialStack } from '../src/physics/materials/materialLibrary';
import {
  buildFdtd3dGeometryFromEmScene,
  emBcToCode,
  encodeFaceBcBitfield,
  type FdtdBcCode,
} from '../src/physics/solvers/fdtd3dGeometry';
import {
  buildEmSceneFromContext,
  createDefaultEmObject,
  runEmParameterSweep,
  type EmSceneObject,
  type EmSolverRegionObject,
  type EmStructureObject,
} from '../src/physics/solvers/emSceneModel';
import { createDefaultFdtdLabConfig } from '../src/physics/solvers/fdtdEmitterSolver';
import { createDefaultFdeConfig } from '../src/physics/solvers/fdeModeSolver';
import { createDefaultBpmConfig } from '../src/physics/solvers/bpmMmiSolver';
import {
  analyzeCircuitSimRequirements,
  generatePreSimFromEmScene,
  generatePreSimPackage,
} from '../src/physics/cosim/preSimPackageGenerator';
import { parseAndAutoMatchBatch } from '../src/physics/cosim/universalImporter';
import {
  bindCompactModelToTransition,
  deleteExternalCompactModel,
  registerExternalCompactModel,
  resolveTransitionCompactModel,
  unbindCompactModelFromTransition,
} from '../src/physics/cosim/compactModelRegistry';
import type { SMatrixCompactModel } from '../src/physics/cosim/compactModel';
import { solveOpticalCircuit } from '../src/physics/solver/circuitSolver';
import { CIRCUIT_PRESETS } from '../src/circuit/presets';
import { DEFAULT_OPTICAL_PARAMS } from '../src/physics/opticalEngine';

// ── 1. Lumerical .mdf v2.0 Parser ────────────────────────────────────────────

test('parseLumericalMdf parses bundled Material_List_October.mdf (83 materials, 0 warnings) with accurate 1550 nm indices', () => {
  const mdfPath = resolve(process.cwd(), 'public/materials/Material_List_October.mdf');
  const rawBuf = readFileSync(mdfPath);
  const arrayBuf = rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength);

  const parsed = parseLumericalMdf(arrayBuf);
  assert.equal(parsed.version, '2.0');
  assert.equal(parsed.materials.length, 83);
  assert.equal(parsed.warnings.length, 0);

  const byName = new Map(parsed.materials.map((m) => [m.name, m]));

  const sin = byName.get('Si3N4 (Silicon Nitride) - Luke');
  assert.ok(sin, 'Expected Si3N4 (Silicon Nitride) - Luke in .mdf');
  const sinIdx = sin.evalIndex(1550);
  assert.ok(Math.abs(sinIdx.nx - 1.996) < 0.02, `Expected Si3N4 n≈1.996, got ${sinIdx.nx}`);

  const sio2 = byName.get('SiO2 (Glass) - Palik');
  assert.ok(sio2, 'Expected SiO2 (Glass) - Palik in .mdf');
  const sio2Idx = sio2.evalIndex(1550);
  assert.ok(Math.abs(sio2Idx.nx - 1.444) < 0.02, `Expected SiO2 n≈1.444, got ${sio2Idx.nx}`);

  const si = byName.get('Si (Silicon) - Palik');
  assert.ok(si, 'Expected Si (Silicon) - Palik in .mdf');
  const siIdx = si.evalIndex(1550);
  assert.ok(Math.abs(siIdx.nx - 3.476) < 0.03, `Expected Si n≈3.476, got ${siIdx.nx}`);

  const ln = byName.get('Core_LN_Xcut');
  assert.ok(ln, 'Expected uniaxial Core_LN_Xcut in .mdf');
  assert.equal(ln.anisotropy, 'uniaxial');
  const lnIdx = ln.evalIndex(1550);
  assert.ok(Math.abs(lnIdx.nx - 2.138) < 0.02, `Expected Core_LN_Xcut nx≈2.138, got ${lnIdx.nx}`);
  assert.ok(Math.abs(lnIdx.ny - 2.211) < 0.02, `Expected Core_LN_Xcut ny≈2.211, got ${lnIdx.ny}`);
  assert.ok(Math.abs(lnIdx.nz - 2.211) < 0.02, `Expected Core_LN_Xcut nz≈2.211, got ${lnIdx.nz}`);

  // Verify mdfMaterialsToMaterialSpecs x-cut vs z-cut axis mapping
  const specs = mdfMaterialsToMaterialSpecs([ln]);
  assert.equal(specs.length, 1);
  const lnSpec = specs[0];
  const xCut = lnSpec.evalIndex(1550, 'x-cut');
  const zCut = lnSpec.evalIndex(1550, 'z-cut');
  assert.ok(Math.abs(xCut.nz - 2.138) < 0.02, `Expected x-cut nz (ne) ≈ 2.138, got ${xCut.nz}`);
  assert.ok(Math.abs(xCut.ny - 2.211) < 0.02, `Expected x-cut ny (no) ≈ 2.211, got ${xCut.ny}`);
  assert.ok(Math.abs(zCut.ny - 2.138) < 0.02, `Expected z-cut ny (ne) ≈ 2.138, got ${zCut.ny}`);
  assert.ok(Math.abs(zCut.nz - 2.211) < 0.02, `Expected z-cut nz (no) ≈ 2.211, got ${zCut.nz}`);
});

// ── 2. Custom EmSceneObject[] -> 3D FDTD Voxelizer & 6-Face BCs ──────────────

test('encodeFaceBcBitfield & emBcToCode pack and decode all 6 face BCs into 18 bits cleanly', () => {
  assert.equal(emBcToCode('PML'), 0);
  assert.equal(emBcToCode('PEC'), 1);
  assert.equal(emBcToCode('PMC'), 2);
  assert.equal(emBcToCode('Periodic'), 3);
  assert.equal(emBcToCode('Symmetric'), 4);
  assert.equal(emBcToCode('Anti-Symmetric'), 5);

  const allPml = encodeFaceBcBitfield([0, 0, 0, 0, 0, 0]);
  assert.equal(allPml, 0);

  const faces: [FdtdBcCode, FdtdBcCode, FdtdBcCode, FdtdBcCode, FdtdBcCode, FdtdBcCode] = [
    0, 1, 2, 3, 4, 5,
  ];
  const bits = encodeFaceBcBitfield(faces);
  for (let f = 0; f < 6; f += 1) {
    assert.equal((bits >>> (f * 3)) & 0x7, faces[f], `Face ${f} mismatch`);
  }
});

test('buildFdtd3dGeometryFromEmScene honors meshOrder precedence, shapes, ADE metals, anisotropy, and 6-face BCs', () => {
  const stack = createDefaultChipMaterialStack('sin-tfln-hybrid');
  const objects: EmSceneObject[] = [
    {
      id: 'solver-1',
      kind: 'solver-region',
      name: 'Custom FDTD',
      enabled: true,
      xUm: 0,
      yUm: 0,
      zUm: 0,
      spanXUm: 6.0,
      spanYUm: 3.0,
      spanZUm: 3.0,
      solverType: 'FDTD-3D',
      meshAccuracy: 2,
      dxUm: 0.1,
      dyUm: 0.1,
      dzUm: 0.1,
      autoShutoff: 1e-5,
      bcXMin: 'PML',
      bcXMax: 'PML',
      bcYMin: 'PEC',
      bcYMax: 'PML',
      bcZMin: 'Periodic',
      bcZMax: 'Periodic',
    } satisfies EmSolverRegionObject,
    {
      id: 'clad',
      kind: 'structure',
      name: 'SiO2 Cladding',
      enabled: true,
      xUm: 0,
      yUm: 0,
      zUm: 0,
      spanXUm: 6.0,
      spanYUm: 3.0,
      spanZUm: 3.0,
      shape: 'rect',
      materialId: 'sio2-thermal',
      meshOrder: 1,
    } satisfies EmStructureObject,
    {
      id: 'core-si',
      kind: 'structure',
      name: 'Si Core',
      enabled: true,
      xUm: 0,
      yUm: 0,
      zUm: 0,
      spanXUm: 6.0,
      spanYUm: 0.6,
      spanZUm: 0.8,
      shape: 'waveguide',
      materialId: 'si-crystalline',
      meshOrder: 3,
    } satisfies EmStructureObject,
    {
      id: 'etch-trench',
      kind: 'structure',
      name: 'Air Etch Trench',
      enabled: true,
      xUm: 0.5,
      yUm: 0,
      zUm: 0,
      spanXUm: 0.6,
      spanYUm: 0.6,
      spanZUm: 0.8,
      shape: 'etch',
      materialId: 'air',
      meshOrder: 4,
    } satisfies EmStructureObject,
    {
      id: 'fiber-in',
      kind: 'structure',
      name: 'Input Fiber',
      enabled: true,
      xUm: -2.0,
      yUm: 0,
      zUm: 0,
      spanXUm: 1.5,
      spanYUm: 1.0,
      spanZUm: 1.0,
      shape: 'fiber',
      materialId: 'sio2-thermal',
      meshOrder: 2,
    } satisfies EmStructureObject,
    {
      id: 'tin-heater',
      kind: 'structure',
      name: 'TiN Heater',
      enabled: true,
      xUm: 0,
      yUm: 0.7,
      zUm: 0,
      spanXUm: 2.0,
      spanYUm: 0.3,
      spanZUm: 0.8,
      shape: 'electrode',
      materialId: 'tin-heater',
      meshOrder: 5,
    } satisfies EmStructureObject,
  ];

  const grid = { nx: 36, ny: 28, nz: 28, dxUm: 0.1, dyUm: 0.1, dzUm: 0.1, pmlCells: 6 };
  const geom = buildFdtd3dGeometryFromEmScene(objects, createDefaultFdtdLabConfig(), grid, stack);

  const totalCells = grid.nx * grid.ny * grid.nz;
  assert.equal(geom.matE.length, totalCells * 4);
  for (let i = 0; i < geom.matE.length; i += 1) {
    assert.ok(Number.isFinite(geom.matE[i]), `Non-finite matE at ${i}`);
  }

  // Verify expected bcBitfield (yMin=PEC=1, zMin=Periodic=3, zMax=Periodic=3)
  const expectedBc = encodeFaceBcBitfield([0, 0, 1, 0, 3, 3]);
  assert.equal(geom.bcBitfield, expectedBc);

  // Verify dispersive TiN electrode created interior metal voxels
  assert.ok(geom.metalVoxelCount > 0, `Expected metalVoxelCount > 0, got ${geom.metalVoxelCount}`);

  // Verify meshOrder precedence: center of Si core (x=-0.5) has n ≈ 3.476, while etch trench (x=+0.5) has n = 1.0
  const cy = Math.floor(grid.ny / 2);
  const cz = Math.floor(grid.nz / 2);
  const xCoreIdx = Math.floor(((-0.5 - -3.0) / 6.0) * grid.nx);
  const xEtchIdx = Math.floor(((0.5 - -3.0) / 6.0) * grid.nx);
  const nCoreCell = geom.nMap[(cz * grid.ny + cy) * grid.nx + xCoreIdx];
  const nEtchCell = geom.nMap[(cz * grid.ny + cy) * grid.nx + xEtchIdx];
  assert.ok(nCoreCell > 3.2, `Expected Si core voxel n > 3.2, got ${nCoreCell}`);
  assert.ok(Math.abs(nEtchCell - 1.0) < 0.01, `Expected meshOrder=4 etch voxel n=1.0, got ${nEtchCell}`);
});

// ── 3. EM Scene Builder & Parameter Sweep ────────────────────────────────────

test('buildEmSceneFromContext, createDefaultEmObject, and runEmParameterSweep (FDE + BPM + cancel)', async () => {
  const stack = createDefaultChipMaterialStack('sin-tfln-hybrid');
  const objects = buildEmSceneFromContext({ materialStack: stack, wavelengthNm: 1550 });

  assert.ok(objects.some((o) => o.kind === 'structure'), 'Expected structures');
  assert.ok(objects.some((o) => o.kind === 'solver-region'), 'Expected solver-region');
  assert.ok(objects.some((o) => o.kind === 'source'), 'Expected source');
  assert.ok(objects.some((o) => o.kind === 'monitor'), 'Expected monitor');
  assert.ok(objects.some((o) => o.kind === 'mesh-override'), 'Expected mesh-override');

  const added = createDefaultEmObject('structure', objects.length);
  assert.equal(added.kind, 'structure');
  assert.equal(added.enabled, true);

  // FDE sweep (3 steps on coreWidthUm)
  const fdeSweep = await runEmParameterSweep(
    { paramKey: 'coreWidthUm', start: 0.7, stop: 1.1, steps: 3, metric: 'nEff' },
    {
      materialStack: stack,
      wavelengthNm: 1550,
      baseFdeConfig: createDefaultFdeConfig('sin-upper-strip'),
      baseBpmConfig: createDefaultBpmConfig('mmi-1x2'),
    },
  );
  assert.equal(fdeSweep.points.length, 3);
  for (const pt of fdeSweep.points) {
    assert.ok(Number.isFinite(pt.nEff ?? NaN), `Expected finite nEff, got ${pt.nEff}`);
    assert.ok(Number.isFinite(pt.insertionLossDb));
  }
  assert.ok(Number.isFinite(fdeSweep.optimalPoint.paramValue));

  // BPM sweep (3 steps on mmiLengthUm)
  const bpmSweep = await runEmParameterSweep(
    { paramKey: 'mmiLengthUm', start: 21.0, stop: 24.0, steps: 3, metric: 'insertionLossDb' },
    {
      materialStack: stack,
      wavelengthNm: 1550,
      baseFdeConfig: createDefaultFdeConfig('sin-upper-strip'),
      baseBpmConfig: createDefaultBpmConfig('mmi-1x2'),
    },
  );
  assert.equal(bpmSweep.points.length, 3);
  for (const pt of bpmSweep.points) {
    assert.ok(Number.isFinite(pt.insertionLossDb));
    assert.ok(pt.transmissionFrac > 0 && pt.transmissionFrac <= 1.05);
  }
  assert.ok(Number.isFinite(bpmSweep.optimalPoint.insertionLossDb));

  // Cancel test: abort after 1 point
  let seen = 0;
  const cancelled = await runEmParameterSweep(
    { paramKey: 'coreWidthUm', start: 0.6, stop: 1.2, steps: 6, metric: 'nEff' },
    {
      materialStack: stack,
      wavelengthNm: 1550,
      baseFdeConfig: createDefaultFdeConfig('sin-upper-strip'),
      baseBpmConfig: createDefaultBpmConfig('mmi-1x2'),
    },
    {
      onProgress: (done) => {
        seen = done;
      },
      shouldCancel: () => seen >= 1,
    },
  );
  assert.ok(cancelled.points.length < 6, `Expected early cancel (<6 points), got ${cancelled.points.length}`);
});

// ── 4. External Pre-Sim Package Generator ────────────────────────────────────

test('analyzeCircuitSimRequirements, generatePreSimPackage, and generatePreSimFromEmScene output valid manifest & solver scripts', () => {
  const circuit = CIRCUIT_PRESETS[0];
  const stack = createDefaultChipMaterialStack('sin-tfln-hybrid');
  const params = { ...DEFAULT_OPTICAL_PARAMS, chipMaterialStack: stack };

  const reqs = analyzeCircuitSimRequirements(circuit, stack, params.wavelengthNm);
  assert.ok(reqs.length > 0, 'Expected at least 1 simulation requirement for preset circuit');

  const pkg = generatePreSimPackage(circuit, stack, params);
  const manifest = JSON.parse(pkg.manifestJson) as { schema: string; jobs: unknown[] };
  assert.equal(manifest.schema, 'simuview-presim-manifest/v1');
  assert.equal(manifest.jobs.length, reqs.length);
  assert.ok(pkg.lsfScript.includes('switchtolayout'), 'Expected switchtolayout in .lsf');
  assert.ok(pkg.lsfScript.includes('simuview_target_id'), 'Expected simuview_target_id in .lsf');
  assert.ok(pkg.tidy3dScript.includes('import tidy3d'), 'Expected import tidy3d in .py');
  assert.ok(pkg.meepScript.includes('import meep'), 'Expected import meep in .py');

  // Custom EM Scene Pre-Sim export
  const emObjects = buildEmSceneFromContext({ materialStack: stack, wavelengthNm: 1550 });
  const emPkg = generatePreSimFromEmScene(emObjects, stack, params);
  const emManifest = JSON.parse(emPkg.manifestJson) as { schema: string; emSceneObjects: unknown[] };
  assert.equal(emManifest.schema, 'simuview-presim-manifest/v1');
  assert.ok(emManifest.emSceneObjects.length > 0);
  assert.ok(emPkg.lsfScript.includes('switchtolayout'));
  assert.ok(emPkg.lsfScript.includes('simuview_target_id'));
  assert.ok(emPkg.tidy3dScript.includes('import tidy3d'));
  assert.ok(emPkg.meepScript.includes('import meep'));
});

// ── 5. Auto-Matching Batch Import & Transition Bindings ──────────────────────

test('parseAndAutoMatchBatch matches embedded simuviewTarget & standardized filenames, and transition bindings affect solveOpticalCircuit', () => {
  const circuit = CIRCUIT_PRESETS[0];
  const targetNode = circuit.nodes[0];
  const targetConn = circuit.connections[0];
  assert.ok(targetNode && targetConn, 'Preset circuit must have nodes and connections');

  const s21Mag = Math.SQRT1_2; // |S21|^2 = 0.5 -> 3.0103 dB insertion loss
  const nodeJsonPayload = JSON.stringify({
    schema: 'simuview-compact-model/v1',
    simuviewTarget: { targetType: 'node', targetId: targetNode.id },
    id: 'test-node-batch-model',
    name: 'Batch Node Test',
    kind: 's-matrix',
    source: 'tidy3d',
    portCount: 2,
    portNames: ['in', 'out'],
    samples: [
      {
        wavelengthNm: 1550,
        matrix: [
          [{ re: 0, im: 0 }, { re: s21Mag, im: 0 }],
          [{ re: s21Mag, im: 0 }, { re: 0, im: 0 }],
        ],
      },
    ],
    wavelengthRangeNm: [1550, 1550],
    diagnostics: { warnings: [] },
    createdAt: Date.now(),
  });

  const connFilenamePayload = JSON.stringify({
    schema: 'simuview-compact-model/v1',
    id: 'test-conn-batch-model',
    name: 'Batch Transition Test',
    kind: 's-matrix',
    source: 'tidy3d',
    portCount: 2,
    portNames: ['in', 'out'],
    samples: [
      {
        wavelengthNm: 1550,
        matrix: [
          [{ re: 0, im: 0 }, { re: s21Mag, im: 0 }],
          [{ re: s21Mag, im: 0 }, { re: 0, im: 0 }],
        ],
      },
    ],
    wavelengthRangeNm: [1550, 1550],
    diagnostics: { warnings: [] },
    createdAt: Date.now(),
  });

  const safeConnId = targetConn.id.replace(/[^a-zA-Z0-9_-]/g, '_');
  const batch = parseAndAutoMatchBatch(
    [
      { name: 'arbitrary_name.json', content: nodeJsonPayload },
      { name: `simuview__transition__${safeConnId}__end__coupling.json`, content: connFilenamePayload },
    ],
    circuit,
  );

  assert.equal(batch.length, 2);
  assert.equal(batch[0].parseResult.ok, true);
  assert.equal(batch[0].autoMatchTarget?.targetType, 'node');
  assert.equal(batch[0].autoMatchTarget?.targetId, targetNode.id);
  assert.ok(batch[0].matchedLabel !== null, 'Expected matchedLabel for node');

  assert.equal(batch[1].parseResult.ok, true);
  assert.equal(batch[1].autoMatchTarget?.targetType, 'transition');
  assert.equal(batch[1].autoMatchTarget?.targetId, targetConn.id);
  assert.equal(batch[1].autoMatchTarget?.connectionEnd, 'end');
  assert.ok(batch[1].matchedLabel !== null, 'Expected matchedLabel for transition');

  // Bind synthetic 3.01 dB S-matrix model to targetConn ('end') and verify circuitSolver picks it up
  const syntheticModel: SMatrixCompactModel = {
    id: 'test-transition-3db-model',
    name: 'Synthetic 3dB Coupler',
    kind: 's-matrix',
    source: 'simuview-fdtd',
    portCount: 2,
    portNames: ['in', 'out'],
    samples: [
      {
        wavelengthNm: 1550,
        matrix: [
          [{ re: 0, im: 0 }, { re: s21Mag, im: 0 }],
          [{ re: s21Mag, im: 0 }, { re: 0, im: 0 }],
        ],
      },
    ],
    wavelengthRangeNm: [1550, 1550],
    diagnostics: { lossAt1550Db: 3.01, warnings: [] },
    createdAt: Date.now(),
  };

  try {
    registerExternalCompactModel(syntheticModel);
    bindCompactModelToTransition(targetConn.id, 'end', syntheticModel.id);

    const resolved = resolveTransitionCompactModel(targetConn.id, 'end');
    assert.equal(resolved?.id, syntheticModel.id);

    const solved = solveOpticalCircuit(circuit, {
      ...DEFAULT_OPTICAL_PARAMS,
      physicsMode: 'realistic',
    });
    const linkLossDb = solved.connectionLossDb[targetConn.id];
    assert.ok(
      linkLossDb >= 2.95,
      `Expected bound 3.01 dB transition loss to increase link loss (>= 2.95 dB), got ${linkLossDb}`,
    );
    const snap = solved.linkSnapshots[targetConn.id];
    assert.ok(
      snap?.transitionMode?.includes('Synthetic 3dB Coupler'),
      `Expected linkSnapshot transitionMode to include bound model name, got "${snap?.transitionMode}"`,
    );
  } finally {
    unbindCompactModelFromTransition(targetConn.id, 'end');
    deleteExternalCompactModel(syntheticModel.id);
    assert.equal(resolveTransitionCompactModel(targetConn.id, 'end'), null);
  }
});
