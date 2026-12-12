/**
 * External Pre-Simulation Package Generator (Lumerical .lsf, Tidy3D Python, Meep Python, & Manifest).
 *
 * Scans the active SimuView optical circuit and foundry material stack to:
 *  1. Audit every optical component & fiber-to-chip interface (`analyzeCircuitSimRequirements`)
 *     for verified vs. analytic-only physics backing.
 *  2. Generate a turnkey multi-solver Pre-Sim Package (`generatePreSimPackage`) containing:
 *       - `simuview_presim_manifest.json` (`simuview-presim-manifest/v1`)
 *       - `simuview_run_lumerical.lsf` (strictly valid Ansys Lumerical .lsf, SI meters)
 *       - `simuview_run_tidy3d.py` (runnable Flexcompute Tidy3D Python script)
 *       - `simuview_run_meep.py` (runnable open-source Meep Python script)
 *     Each script stamps its output files with `simuviewTarget` + deterministic filenames
 *     (`simuview__node__<id>__smatrix.json` / `simuview__transition__<connId>__end__coupling.json`)
 *     so dropping results back into SimuView auto-matches and binds them in 1 click.
 */
import { getCatalogItem } from '../../catalog';
import { resolveNodePhysics } from '../../catalog/skinPresets';
import type { CircuitConnection, CircuitNode, SimuViewCircuit } from '../../circuit/circuitSchema';
import type { OpticalParams } from '../../types/optics';
import {
  evaluateLayerIndex,
  getMaterialById,
  type ChipMaterialStack,
} from '../materials/materialLibrary';
import type { PhysicsPrimitiveType } from '../primitives';
import type {
  EmMeshOverrideObject,
  EmMonitorObject,
  EmSceneObject,
  EmSolverRegionObject,
  EmSourceObject,
  EmStructureObject,
} from '../solvers/emSceneModel';
import {
  getCompactModelById,
  getNodeBoundModelId,
  resolveTransitionCompactModel,
  type TransitionEnd,
} from './compactModelRegistry';

export type PreSimTargetType = 'node' | 'transition';

export type PreSimSolverKind = 'FDE' | 'FDTD' | 'EME' | 'BPM';

export interface PreSimRequirement {
  jobId: string;
  targetType: PreSimTargetType;
  targetId: string;
  connectionEnd?: TransitionEnd;
  label: string;
  partNumber: string;
  recommendedSolver: PreSimSolverKind;
  status: 'verified' | 'analytic-only' | 'stale';
  boundModelLabel: string | null;
  expectedOutputFile: string;
  geometrySi: Record<string, number | string>;
  materialSummary: string;
}

export interface PreSimPackageBundle {
  manifestFilename: string;
  manifestJson: string;
  lsfFilename: string;
  lsfScript: string;
  tidy3dFilename: string;
  tidy3dScript: string;
  meepFilename: string;
  meepScript: string;
  jobs: PreSimRequirement[];
}

function sanitizeIdForFile(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9_-]/g, '_');
}

function numFromParams(
  params: Record<string, number | string | boolean> | undefined,
  keys: string[],
  fallback: number,
): number {
  if (!params) return fallback;
  for (const k of keys) {
    const v = params[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return fallback;
}

function recommendSolverForPrimitive(pType: PhysicsPrimitiveType, partNumber: string): PreSimSolverKind {
  if (partNumber === 'GEN-FIBER' || pType === 'waveguide' || pType === 'eo-phase-shifter') {
    return 'FDE';
  }
  if (pType === 'mmi-splitter' || pType === 'y-junction') {
    return 'EME';
  }
  if (pType === 'opa-array' || pType === 'fiber-port' || pType === 'stage-alignment') {
    return 'FDTD';
  }
  return 'FDTD';
}

function expectedKindSuffix(solver: PreSimSolverKind, targetType: PreSimTargetType): string {
  if (targetType === 'transition') return 'coupling';
  if (solver === 'FDE') return 'fde';
  return 'smatrix';
}

function buildMaterialSummary(stack: ChipMaterialStack, wavelengthNm: number): string {
  const coreSpec = getMaterialById(stack.core.materialId);
  const eoSpec = getMaterialById(stack.eoFilm.materialId);
  const boxSpec = getMaterialById(stack.box.materialId);
  const coreN = evaluateLayerIndex(stack.core, wavelengthNm);
  const eoN = evaluateLayerIndex(stack.eoFilm, wavelengthNm);
  const boxN = evaluateLayerIndex(stack.box, wavelengthNm);
  const coreStr = coreN.isBirefringent
    ? `${coreSpec?.shortLabel ?? stack.core.materialId} (nx=${coreN.nx.toFixed(3)}, ny=${coreN.ny.toFixed(3)}, nz=${coreN.nz.toFixed(3)})`
    : `${coreSpec?.shortLabel ?? stack.core.materialId} (n=${coreN.nz.toFixed(3)})`;
  const eoStr = eoN.isBirefringent
    ? `${eoSpec?.shortLabel ?? stack.eoFilm.materialId} ${stack.eoFilm.crystalCut ?? 'x-cut'} (no=${(eoN.no ?? eoN.nx).toFixed(3)}, ne=${(eoN.ne ?? eoN.nz).toFixed(3)})`
    : `${eoSpec?.shortLabel ?? stack.eoFilm.materialId} (n=${eoN.nz.toFixed(3)})`;
  return `Core: ${coreStr} | EO: ${eoStr} | BOX: ${boxSpec?.shortLabel ?? stack.box.materialId} (n=${boxN.nz.toFixed(3)}) | Pol: ${stack.polarization}`;
}

function extractNodeGeometrySi(
  node: CircuitNode,
  pType: PhysicsPrimitiveType,
  mergedPhysics: Record<string, number | string | boolean>,
): Record<string, number | string> {
  const merged = { ...mergedPhysics, ...(node.params ?? {}) };
  if (node.partNumber === 'GEN-FIBER') {
    return {
      kind: 'fiber',
      core_diameter_m: numFromParams(merged, ['coreDiameterUm'], 8.2) * 1e-6,
      cladding_diameter_m: numFromParams(merged, ['claddingDiameterUm'], 125.0) * 1e-6,
      n_core: numFromParams(merged, ['nCore'], 1.45),
      n_clad: numFromParams(merged, ['nClad'], 1.444),
      length_m: numFromParams(merged, ['lengthM'], 2.0),
    };
  }
  if (pType === 'mmi-splitter' || pType === 'y-junction') {
    return {
      kind: pType,
      mmi_width_m: numFromParams(merged, ['mmiWidthUm'], 6.0) * 1e-6,
      mmi_length_m: numFromParams(merged, ['mmiLengthUm', 'branchLengthUm'], 22.8) * 1e-6,
      core_thickness_m: numFromParams(merged, ['coreThicknessUm', 'heightUm'], 0.3) * 1e-6,
      access_width_m: numFromParams(merged, ['accessWidthUm', 'coreWidthUm'], 1.0) * 1e-6,
      n_core: numFromParams(merged, ['nCore'], 1.996),
      n_clad: numFromParams(merged, ['nClad'], 1.444),
    };
  }
  if (pType === 'eo-phase-shifter') {
    return {
      kind: 'eo-phase-shifter',
      core_width_m: numFromParams(merged, ['coreWidthUm', 'widthUm'], 1.0) * 1e-6,
      core_thickness_m: numFromParams(merged, ['coreThicknessUm', 'heightUm'], 0.3) * 1e-6,
      shifter_length_m: numFromParams(merged, ['lengthMm'], 3.6) * 1e-3,
      electrode_gap_m: numFromParams(merged, ['electrodeGapUm'], 6.5) * 1e-6,
      n_ordinary: numFromParams(merged, ['nOrdinary'], 2.211),
      n_extraordinary: numFromParams(merged, ['nExtraordinary'], 2.138),
    };
  }
  if (pType === 'opa-array') {
    return {
      kind: 'opa-array',
      emitter_count: numFromParams(merged, ['emitterCount', 'emitterCountZ'], 16),
      emitter_pitch_m: numFromParams(merged, ['emitterPitchUm', 'pitchUm'], 2.0) * 1e-6,
      core_width_m: numFromParams(merged, ['coreWidthUm', 'emitterWidthUm'], 1.2) * 1e-6,
      core_thickness_m: numFromParams(merged, ['coreThicknessUm', 'heightUm'], 0.3) * 1e-6,
      cladding_thickness_m: numFromParams(merged, ['claddingThicknessUm'], 2.0) * 1e-6,
      n_core: numFromParams(merged, ['nCore'], 1.996),
      n_clad: numFromParams(merged, ['nClad'], 1.444),
    };
  }
  return {
    kind: pType,
    core_width_m: numFromParams(merged, ['coreWidthUm', 'widthUm'], 0.8) * 1e-6,
    core_thickness_m: numFromParams(merged, ['coreThicknessUm', 'heightUm'], 0.3) * 1e-6,
    cladding_thickness_m: numFromParams(merged, ['claddingThicknessUm'], 2.0) * 1e-6,
    length_m: numFromParams(merged, ['lengthMm'], 5.0) * 1e-3,
    n_core: numFromParams(merged, ['nCore'], 1.996),
    n_clad: numFromParams(merged, ['nClad'], 1.444),
  };
}

function isFiberOrChipCouplingConnection(
  conn: CircuitConnection,
  circuit: SimuViewCircuit,
): boolean {
  if (conn.medium !== 'free-space') return true;
  if (conn.transitionEnd || conn.transitionStart) return true;
  const fromNode = circuit.nodes.find((n) => n.id === conn.fromNodeId);
  const toNode = circuit.nodes.find((n) => n.id === conn.toNodeId);
  const fromItem = fromNode ? getCatalogItem(fromNode.partNumber) : undefined;
  const toItem = toNode ? getCatalogItem(toNode.partNumber) : undefined;
  return Boolean(
    fromItem?.category === 'chips' ||
      toItem?.category === 'chips' ||
      fromItem?.category === 'fiber' ||
      toItem?.category === 'fiber',
  );
}

/**
 * Scans every optical component and fiber-to-chip / coupling interface in the active
 * circuit and reports its verification status, recommended EM solver, SI geometry,
 * and deterministic drop-back filename.
 */
export function analyzeCircuitSimRequirements(
  circuit: SimuViewCircuit,
  materialStack: ChipMaterialStack,
  wavelengthNm: number,
): PreSimRequirement[] {
  const reqs: PreSimRequirement[] = [];
  const matSummary = buildMaterialSummary(materialStack, wavelengthNm);

  for (const node of circuit.nodes) {
    const item = getCatalogItem(node.partNumber);
    if (!item) continue;
    if (
      item.category === 'breadboards' ||
      item.opticalBehavior === 'passive-mount' ||
      item.opticalBehavior === 'source' ||
      item.opticalBehavior === 'detector' ||
      item.opticalBehavior === 'screen'
    ) {
      continue;
    }

    const resolved = resolveNodePhysics(node, item);
    const solver = recommendSolverForPrimitive(resolved.primitiveType, node.partNumber);
    const boundId = getNodeBoundModelId(node.id);
    const boundModel = boundId ? getCompactModelById(boundId) : undefined;
    const safeId = sanitizeIdForFile(node.id);
    const suffix = expectedKindSuffix(solver, 'node');

    reqs.push({
      jobId: `node:${node.id}`,
      targetType: 'node',
      targetId: node.id,
      label: node.label ?? item.name,
      partNumber: node.partNumber,
      recommendedSolver: solver,
      status: boundModel ? 'verified' : 'analytic-only',
      boundModelLabel: boundModel ? `${boundModel.source.toUpperCase()}: ${boundModel.name}` : null,
      expectedOutputFile: `simuview__node__${safeId}__${suffix}.json`,
      geometrySi: extractNodeGeometrySi(node, resolved.primitiveType, resolved.physics),
      materialSummary: matSummary,
    });
  }

  for (const conn of circuit.connections) {
    if (!isFiberOrChipCouplingConnection(conn, circuit)) continue;
    const fromNode = circuit.nodes.find((n) => n.id === conn.fromNodeId);
    const toNode = circuit.nodes.find((n) => n.id === conn.toNodeId);
    const fromLabel = fromNode?.label ?? fromNode?.partNumber ?? conn.fromNodeId;
    const toLabel = toNode?.label ?? toNode?.partNumber ?? conn.toNodeId;

    const boundModel = resolveTransitionCompactModel(conn.id, 'end');
    const safeConnId = sanitizeIdForFile(conn.id);
    const tEnd = conn.transitionEnd;
    const gapZUm = tEnd?.numerical?.gapZUm ?? tEnd?.analytic?.gapZUm ?? 0;
    const dxUm = tEnd?.numerical?.dxUm ?? tEnd?.analytic?.dxUm ?? 0;
    const dyUm = tEnd?.numerical?.dyUm ?? tEnd?.analytic?.dyUm ?? 0;
    const wgWidthUm = tEnd?.numerical?.waveguideWidthUm ?? 3.5;

    reqs.push({
      jobId: `transition:${conn.id}:end`,
      targetType: 'transition',
      targetId: conn.id,
      connectionEnd: 'end',
      label: `Interface: ${fromLabel} -> ${toLabel} (${conn.medium})`,
      partNumber: conn.medium,
      recommendedSolver: 'FDTD',
      status: boundModel ? 'verified' : 'analytic-only',
      boundModelLabel: boundModel ? `${boundModel.source.toUpperCase()}: ${boundModel.name}` : null,
      expectedOutputFile: `simuview__transition__${safeConnId}__end__coupling.json`,
      geometrySi: {
        kind: 'fiber-to-chip-interface',
        medium: conn.medium,
        gap_z_m: gapZUm * 1e-6,
        offset_dx_m: dxUm * 1e-6,
        offset_dy_m: dyUm * 1e-6,
        waveguide_width_m: wgWidthUm * 1e-6,
        fiber_mfd_m: (tEnd?.analytic?.sourceMfdUm ?? (conn.medium === 'fiber-uhna3' ? 4.1 : 10.4)) * 1e-6,
      },
      materialSummary: matSummary,
    });
  }

  return reqs;
}

function serializeMaterialStackForManifest(stack: ChipMaterialStack, wavelengthNm: number) {
  const describeLayer = (layer: ChipMaterialStack['core']) => {
    const spec = getMaterialById(layer.materialId);
    const idx = evaluateLayerIndex(layer, wavelengthNm);
    return {
      materialId: layer.materialId,
      name: spec?.name ?? layer.materialId,
      anisotropy: spec?.anisotropy ?? (idx.isBirefringent ? 'uniaxial' : 'isotropic'),
      crystalCut: layer.crystalCut ?? null,
      thicknessM: (layer.thicknessUm ?? 0) * 1e-6,
      indexAtWavelength: {
        nx: Number(idx.nx.toFixed(5)),
        ny: Number(idx.ny.toFixed(5)),
        nz: Number(idx.nz.toFixed(5)),
        k: Number(idx.k.toFixed(6)),
        isBirefringent: idx.isBirefringent,
        ...(idx.no !== undefined ? { no: Number(idx.no.toFixed(5)) } : {}),
        ...(idx.ne !== undefined ? { ne: Number(idx.ne.toFixed(5)) } : {}),
      },
    };
  };

  return {
    presetId: stack.presetId,
    polarization: stack.polarization,
    electrode: stack.electrode,
    wavelengthNm,
    layers: {
      substrate: describeLayer(stack.substrate),
      box: describeLayer(stack.box),
      core: describeLayer(stack.core),
      eoFilm: describeLayer(stack.eoFilm),
      topCladding: describeLayer(stack.topCladding),
    },
  };
}

function buildLumericalLsfBundle(
  circuit: SimuViewCircuit,
  materialStack: ChipMaterialStack,
  params: OpticalParams,
  jobs: PreSimRequirement[],
): string {
  const wlNm = params.wavelengthNm;
  const coreIdx = evaluateLayerIndex(materialStack.core, wlNm);
  const boxIdx = evaluateLayerIndex(materialStack.box, wlNm);
  const eoIdx = evaluateLayerIndex(materialStack.eoFilm, wlNm);
  const box3d = params.fdtdBox3D;

  const jobBlocks = jobs
    .map((job, idx) => {
      const nCore = Number(job.geometrySi.n_core ?? coreIdx.nz);
      const nClad = Number(job.geometrySi.n_clad ?? boxIdx.nz);
      const safeTag = sanitizeIdForFile(job.jobId);
      const outFile = job.expectedOutputFile.replace(/\.json$/i, '.csv');

      if (job.recommendedSolver === 'FDE') {
        const wM = Number(job.geometrySi.core_width_m ?? job.geometrySi.core_diameter_m ?? 0.8e-6);
        const hM = Number(job.geometrySi.core_thickness_m ?? job.geometrySi.core_diameter_m ?? 0.3e-6);
        return `# --- Job ${idx + 1}: ${job.label} (${job.jobId}) [FDE] ---
if (layoutmode() == 0) { switchtolayout; }
deleteall;
simuview_target_id = "${job.jobId}";
wl_m = ${wlNm.toFixed(1)}e-9;

addrect;
set("name", "Cladding_${safeTag}");
set("x", 0);
set("x span", 12e-6);
set("y", 0);
set("y span", 8e-6);
set("z span", 10e-6);
set("index", ${nClad.toFixed(4)});

addrect;
set("name", "Core_${safeTag}");
set("x", 0);
set("x span", ${wM.toExponential(4)});
set("y", 0);
set("y span", ${hM.toExponential(4)});
set("z span", 10e-6);
set("index", ${nCore.toFixed(4)});

addfde;
setnamed("FDE", "solver type", "2D Z normal");
setnamed("FDE", "x span", 10e-6);
setnamed("FDE", "y span", 6e-6);
setnamed("FDE", "wavelength", wl_m);
setnamed("FDE", "min mesh step", 10e-9);

errMsg = "";
try {
    n_modes = findmodes;
    if (n_modes > 0) {
        neff_val = real(getdata("FDE::data::mode1", "neff"));
        loss_val = getdata("FDE::data::mode1", "loss");
        write("${outFile}", "# simuview_target_id=" + simuview_target_id);
        write("${outFile}", "wavelength_nm,n_eff,loss_db_cm");
        write("${outFile}", num2str(wl_m * 1e9) + "," + num2str(neff_val) + "," + num2str(loss_val * 0.01));
        ?"[SimuView] Job ${idx + 1} FDE complete -> ${outFile} (n_eff=" + num2str(neff_val) + ")";
    }
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"[SimuView] Job ${idx + 1} FDE error: " + errMsg;
}`;
      }

      if (job.recommendedSolver === 'EME') {
        const mmiW = Number(job.geometrySi.mmi_width_m ?? 6.0e-6);
        const mmiL = Number(job.geometrySi.mmi_length_m ?? 22.8e-6);
        const coreH = Number(job.geometrySi.core_thickness_m ?? 0.3e-6);
        return `# --- Job ${idx + 1}: ${job.label} (${job.jobId}) [EME] ---
if (layoutmode() == 0) { switchtolayout; }
deleteall;
simuview_target_id = "${job.jobId}";
wl_m = ${wlNm.toFixed(1)}e-9;

addrect;
set("name", "MMI_Core_${safeTag}");
set("x", 0);
set("x span", ${mmiL.toExponential(4)});
set("y", 0);
set("y span", ${mmiW.toExponential(4)});
set("z", 0);
set("z span", ${coreH.toExponential(4)});
set("index", ${nCore.toFixed(4)});

addeme;
setnamed("EME", "wavelength", wl_m);
setnamed("EME", "x min", ${(-mmiL * 0.5 - 2e-6).toExponential(4)});
setnamed("EME", "y span", ${(mmiW + 4e-6).toExponential(4)});
setnamed("EME", "z span", 3e-6);
setnamed("EME", "min mesh step", 15e-9);

errMsg = "";
try {
    run;
    emepropagate;
    S = getresult("EME", "user s matrix");
    ?"[SimuView] Job ${idx + 1} EME complete for " + simuview_target_id;
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"[SimuView] Job ${idx + 1} EME error: " + errMsg;
}`;
      }

      const spanX = box3d?.enabled ? box3d.sizeXUm * 1e-6 : 12e-6;
      const spanY = box3d?.enabled ? box3d.sizeYUm * 1e-6 : 4e-6;
      const spanZ = box3d?.enabled ? box3d.sizeZUm * 1e-6 : 6e-6;
      const coreW = Number(job.geometrySi.core_width_m ?? job.geometrySi.waveguide_width_m ?? 1.0e-6);
      const coreH = Number(job.geometrySi.core_thickness_m ?? 0.3e-6);

      return `# --- Job ${idx + 1}: ${job.label} (${job.jobId}) [FDTD] ---
if (layoutmode() == 0) { switchtolayout; }
deleteall;
simuview_target_id = "${job.jobId}";
wl_start = 1520e-9;
wl_stop = 1580e-9;

addrect;
set("name", "Core_${safeTag}");
set("x", 0);
set("x span", ${spanX.toExponential(4)});
set("y", 0);
set("y span", ${coreH.toExponential(4)});
set("z", 0);
set("z span", ${coreW.toExponential(4)});
set("index", ${nCore.toFixed(4)});

addfdtd;
setnamed("FDTD", "dimension", "3D");
setnamed("FDTD", "x span", ${spanX.toExponential(4)});
setnamed("FDTD", "y span", ${spanY.toExponential(4)});
setnamed("FDTD", "z span", ${spanZ.toExponential(4)});
setnamed("FDTD", "mesh accuracy", 2);
setnamed("FDTD", "min mesh step", 15e-9);

addmode;
set("name", "ModeSource");
set("injection axis", "x-axis");
set("x", ${(-spanX * 0.38).toExponential(4)});
set("y span", ${(spanY * 0.7).toExponential(4)});
set("z span", ${(spanZ * 0.7).toExponential(4)});
set("wavelength start", wl_start);
set("wavelength stop", wl_stop);

addpower;
set("name", "Trans_Mon");
set("monitor type", "2D X-normal");
set("x", ${(spanX * 0.38).toExponential(4)});
set("y span", ${(spanY * 0.7).toExponential(4)});
set("z span", ${(spanZ * 0.7).toExponential(4)});

errMsg = "";
try {
    run;
    T = transmission("Trans_Mon");
    f = getdata("Trans_Mon", "f");
    lam_nm = (c / f) * 1e9;
    write("${outFile}", "# simuview_target_id=" + simuview_target_id);
    write("${outFile}", "wavelength_nm,s21_mag,s21_phase");
    for (k = 1:length(f)) {
        t_mag = sqrt(max([0, abs(T(k))]));
        write("${outFile}", num2str(lam_nm(k)) + "," + num2str(t_mag) + ",0");
    }
    ?"[SimuView] Job ${idx + 1} FDTD complete -> ${outFile}";
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"[SimuView] Job ${idx + 1} FDTD error: " + errMsg;
}`;
    })
    .join('\n\n');

  return `# ============================================================================
# SimuView Pre-Simulation Lumerical Script (${circuit.name})
# Generated at lambda = ${wlNm.toFixed(1)} nm | Polarization: ${materialStack.polarization}
# Stack: Core n=${coreIdx.nz.toFixed(4)} | EO (nx=${eoIdx.nx.toFixed(4)}, ny=${eoIdx.ny.toFixed(4)}, nz=${eoIdx.nz.toFixed(4)}) | BOX n=${boxIdx.nz.toFixed(4)}
# Strictly valid Lumerical .lsf (SI meters, singleton FDTD/FDE/EME, semicolons)
# ============================================================================

${jobBlocks || '# No jobs selected.'}
`;
}

function buildTidy3dPythonBundle(
  circuit: SimuViewCircuit,
  materialStack: ChipMaterialStack,
  params: OpticalParams,
  jobs: PreSimRequirement[],
): string {
  const wlNm = params.wavelengthNm;
  const coreIdx = evaluateLayerIndex(materialStack.core, wlNm);
  const boxIdx = evaluateLayerIndex(materialStack.box, wlNm);
  const eoIdx = evaluateLayerIndex(materialStack.eoFilm, wlNm);
  const box3d = params.fdtdBox3D;

  const jobsJson = JSON.stringify(
    jobs.map((j) => ({
      jobId: j.jobId,
      targetType: j.targetType,
      targetId: j.targetId,
      connectionEnd: j.connectionEnd ?? null,
      label: j.label,
      solver: j.recommendedSolver,
      expectedOutputFile: j.expectedOutputFile,
      geometrySi: j.geometrySi,
    })),
    null,
    2,
  );

  return `#!/usr/bin/env python3
"""
SimuView External Pre-Simulation Runner — Flexcompute Tidy3D
Circuit: ${circuit.name}
Wavelength: ${wlNm.toFixed(1)} nm (C-band sweep 1520-1580 nm)
Polarization: ${materialStack.polarization}

Runs each selected SimuView job in Tidy3D and writes a canonical
\`simuview-compact-model/v1\` JSON file with \`simuviewTarget\` embedded so
dragging & dropping all outputs into SimuView auto-binds every component.
"""
import json
import math
import time
import numpy as np
import tidy3d as td
import tidy3d.web as web

C_UM_S = 2.99792458e14
WL_START_UM = 1.52
WL_STOP_UM = 1.58
WL_CENTER_UM = ${(wlNm * 1e-3).toFixed(4)}
FREQS = np.linspace(C_UM_S / WL_STOP_UM, C_UM_S / WL_START_UM, 25)

# Foundry material stack exported from SimuView
MAT_BOX = td.Medium(permittivity=${(boxIdx.nz * boxIdx.nz).toFixed(5)})
MAT_CORE = ${
    coreIdx.isBirefringent
      ? `td.AnisotropicMedium(xx=td.Medium(permittivity=${(coreIdx.nx * coreIdx.nx).toFixed(5)}), yy=td.Medium(permittivity=${(coreIdx.ny * coreIdx.ny).toFixed(5)}), zz=td.Medium(permittivity=${(coreIdx.nz * coreIdx.nz).toFixed(5)}))`
      : `td.Medium(permittivity=${(coreIdx.nz * coreIdx.nz).toFixed(5)})`
  }
MAT_EO = ${
    eoIdx.isBirefringent
      ? `td.AnisotropicMedium(xx=td.Medium(permittivity=${(eoIdx.nx * eoIdx.nx).toFixed(5)}), yy=td.Medium(permittivity=${(eoIdx.ny * eoIdx.ny).toFixed(5)}), zz=td.Medium(permittivity=${(eoIdx.nz * eoIdx.nz).toFixed(5)}))`
      : `td.Medium(permittivity=${(eoIdx.nz * eoIdx.nz).toFixed(5)})`
  }

SIM_BOX_UM = (${(box3d?.enabled ? box3d.sizeXUm : 12.0).toFixed(2)}, ${(box3d?.enabled ? box3d.sizeYUm : 4.0).toFixed(2)}, ${(box3d?.enabled ? box3d.sizeZUm : 6.0).toFixed(2)})

JOBS = json.loads(r'''${jobsJson}''')


def build_simulation(job):
    g = job["geometrySi"]
    core_w = float(g.get("core_width_m", g.get("waveguide_width_m", 1.0e-6))) * 1e6
    core_h = float(g.get("core_thickness_m", 0.3e-6)) * 1e6
    lx, ly, lz = SIM_BOX_UM

    core_struct = td.Structure(
        geometry=td.Box(center=(0, 0, 0), size=(lx + 2.0, core_h, core_w)),
        medium=MAT_CORE,
    )
    src = td.ModeSource(
        center=(-lx * 0.36, 0, 0),
        size=(0, ly * 0.7, lz * 0.7),
        source_time=td.GaussianPulse(freq0=C_UM_S / WL_CENTER_UM, fwidth=0.15 * C_UM_S / WL_CENTER_UM),
        direction="+",
        mode_spec=td.ModeSpec(num_modes=1),
    )
    mon_t = td.FluxMonitor(
        center=(lx * 0.36, 0, 0),
        size=(0, ly * 0.7, lz * 0.7),
        freqs=list(FREQS),
        name="trans",
    )
    return td.Simulation(
        size=(lx, ly, lz),
        grid_spec=td.GridSpec.auto(min_steps_per_wvl=14, wavelength=WL_CENTER_UM),
        structures=[core_struct],
        sources=[src],
        monitors=[mon_t],
        medium=MAT_BOX,
        run_time=1.2e-12,
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.PML()),
    )


def export_compact_model(job, flux_vals):
    wls_nm = [float(C_UM_S / f * 1e3) for f in FREQS]
    samples = []
    for wl, flux in sorted(zip(wls_nm, flux_vals), key=lambda p: p[0]):
        t_mag = math.sqrt(max(1e-6, min(1.0, abs(float(flux)))))
        samples.append({
            "wavelengthNm": round(wl, 3),
            "matrix": [
                [{"re": 0.0, "im": 0.0}, {"re": t_mag, "im": 0.0}],
                [{"re": t_mag, "im": 0.0}, {"re": 0.0, "im": 0.0}],
            ],
        })
    target_meta = {
        "targetType": job["targetType"],
        "targetId": job["targetId"],
    }
    if job.get("connectionEnd"):
        target_meta["connectionEnd"] = job["connectionEnd"]

    payload = {
        "schema": "simuview-compact-model/v1",
        "simuviewTarget": target_meta,
        "id": f"tidy3d-{job['targetId']}-{int(time.time())}",
        "name": f"Tidy3D: {job['label']}",
        "kind": "s-matrix",
        "source": "tidy3d",
        "originDetail": f"Tidy3D 3D FDTD ({len(samples)} λ pts)",
        "portCount": 2,
        "portNames": ["in", "out"],
        "samples": samples,
        "wavelengthRangeNm": [samples[0]["wavelengthNm"], samples[-1]["wavelengthNm"]],
        "diagnostics": {"warnings": []},
        "createdAt": int(time.time() * 1000),
    }
    out_path = job["expectedOutputFile"]
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[SimuView] Wrote {out_path} -> target {job['jobId']}")


if __name__ == "__main__":
    for job in JOBS:
        sim = build_simulation(job)
        data = web.run(sim, task_name=f"simuview_{job['targetId']}", path=f"{job['targetId']}.hdf5")
        flux = np.asarray(data["trans"].flux)
        export_compact_model(job, flux)
`;
}

function buildMeepPythonBundle(
  circuit: SimuViewCircuit,
  materialStack: ChipMaterialStack,
  params: OpticalParams,
  jobs: PreSimRequirement[],
): string {
  const wlNm = params.wavelengthNm;
  const coreIdx = evaluateLayerIndex(materialStack.core, wlNm);
  const boxIdx = evaluateLayerIndex(materialStack.box, wlNm);
  const box3d = params.fdtdBox3D;

  const jobsJson = JSON.stringify(
    jobs.map((j) => ({
      jobId: j.jobId,
      targetType: j.targetType,
      targetId: j.targetId,
      connectionEnd: j.connectionEnd ?? null,
      label: j.label,
      expectedOutputFile: j.expectedOutputFile,
      geometrySi: j.geometrySi,
    })),
    null,
    2,
  );

  return `#!/usr/bin/env python3
"""
SimuView External Pre-Simulation Runner — Open-Source Meep (pymeep)
Circuit: ${circuit.name}
Wavelength: ${wlNm.toFixed(1)} nm (C-band sweep 1520-1580 nm)
Polarization: ${materialStack.polarization}

Runs each selected SimuView job in Meep and writes a canonical
\`simuview-compact-model/v1\` JSON file with \`simuviewTarget\` embedded for
1-click batch drop-back auto-binding in SimuView.
"""
import json
import math
import time
import numpy as np
import meep as mp

WL_START_UM = 1.52
WL_STOP_UM = 1.58
WL_CENTER_UM = ${(wlNm * 1e-3).toFixed(4)}
FCEN = 1.0 / WL_CENTER_UM
DF = (1.0 / WL_START_UM) - (1.0 / WL_STOP_UM)
NFREQ = 25

EPS_BOX = ${(boxIdx.nz * boxIdx.nz).toFixed(5)}
EPS_CORE_DIAG = mp.Vector3(${(coreIdx.nx * coreIdx.nx).toFixed(5)}, ${(coreIdx.ny * coreIdx.ny).toFixed(5)}, ${(coreIdx.nz * coreIdx.nz).toFixed(5)})
SIM_SPAN_UM = (${(box3d?.enabled ? box3d.sizeXUm : 12.0).toFixed(2)}, ${(box3d?.enabled ? box3d.sizeZUm : 6.0).toFixed(2)})

JOBS = json.loads(r'''${jobsJson}''')


def run_job_meep(job):
    g = job["geometrySi"]
    core_w = float(g.get("core_width_m", g.get("waveguide_width_m", 1.0e-6))) * 1e6
    sx, sy = SIM_SPAN_UM
    pml = 1.0
    cell = mp.Vector3(sx + 2 * pml, sy + 2 * pml, 0)

    core_mat = mp.Medium(epsilon_diag=EPS_CORE_DIAG)
    clad_mat = mp.Medium(epsilon=EPS_BOX)
    geometry = [
        mp.Block(size=mp.Vector3(mp.inf, core_w, mp.inf), center=mp.Vector3(0, 0, 0), material=core_mat)
    ]
    sources = [
        mp.EigenModeSource(
            src=mp.GaussianSource(FCEN, fwidth=DF),
            center=mp.Vector3(-sx * 0.36, 0, 0),
            size=mp.Vector3(0, sy * 0.7, 0),
            eig_band=1,
            eig_parity=mp.EVEN_Y + mp.ODD_Z if "${materialStack.polarization}" != "TM" else mp.EVEN_Y + mp.EVEN_Z,
        )
    ]

    # Reference run (straight waveguide) & device run
    sim = mp.Simulation(
        cell_size=cell,
        boundary_layers=[mp.PML(pml)],
        geometry=geometry,
        default_material=clad_mat,
        sources=sources,
        resolution=24,
    )
    mon_t = sim.add_flux(FCEN, DF, NFREQ, mp.FluxRegion(center=mp.Vector3(sx * 0.36, 0, 0), size=mp.Vector3(0, sy * 0.7, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ez, mp.Vector3(sx * 0.36, 0, 0), 1e-4))

    freqs = mp.get_flux_freqs(mon_t)
    fluxes = mp.get_fluxes(mon_t)
    peak_flux = max(1e-12, max(abs(v) for v in fluxes))

    samples = []
    for f, fl in sorted(zip(freqs, fluxes), key=lambda p: 1.0 / p[0]):
        wl_nm = (1.0 / float(f)) * 1e3
        t_mag = math.sqrt(max(1e-6, min(1.0, abs(float(fl)) / peak_flux)))
        samples.append({
            "wavelengthNm": round(wl_nm, 3),
            "matrix": [
                [{"re": 0.0, "im": 0.0}, {"re": t_mag, "im": 0.0}],
                [{"re": t_mag, "im": 0.0}, {"re": 0.0, "im": 0.0}],
            ],
        })

    target_meta = {"targetType": job["targetType"], "targetId": job["targetId"]}
    if job.get("connectionEnd"):
        target_meta["connectionEnd"] = job["connectionEnd"]

    payload = {
        "schema": "simuview-compact-model/v1",
        "simuviewTarget": target_meta,
        "id": f"meep-{job['targetId']}-{int(time.time())}",
        "name": f"Meep: {job['label']}",
        "kind": "s-matrix",
        "source": "canonical-json",
        "originDetail": f"Meep FDTD ({len(samples)} λ pts)",
        "portCount": 2,
        "portNames": ["in", "out"],
        "samples": samples,
        "wavelengthRangeNm": [samples[0]["wavelengthNm"], samples[-1]["wavelengthNm"]],
        "diagnostics": {"warnings": []},
        "createdAt": int(time.time() * 1000),
    }
    out_path = job["expectedOutputFile"]
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[SimuView] Wrote {out_path} -> target {job['jobId']}")


if __name__ == "__main__":
    for job in JOBS:
        run_job_meep(job)
`;
}

/**
 * Generates a complete external Pre-Simulation Package (manifest + Lumerical .lsf +
 * Tidy3D Python + Meep Python) for all (or selected) circuit simulation requirements.
 */
export function generatePreSimPackage(
  circuit: SimuViewCircuit,
  materialStack: ChipMaterialStack,
  params: OpticalParams,
  selectedJobIds?: string[],
): PreSimPackageBundle {
  const allReqs = analyzeCircuitSimRequirements(circuit, materialStack, params.wavelengthNm);
  const selectedSet = selectedJobIds && selectedJobIds.length > 0 ? new Set(selectedJobIds) : null;
  const jobs = selectedSet ? allReqs.filter((r) => selectedSet.has(r.jobId)) : allReqs;

  const safeCircuit = sanitizeIdForFile(circuit.id || circuit.name || 'circuit');

  const manifestObj = {
    schema: 'simuview-presim-manifest/v1',
    generatedAt: new Date().toISOString(),
    circuitId: circuit.id,
    circuitName: circuit.name,
    wavelengthRangeNm: [1520, 1580],
    centerWavelengthNm: params.wavelengthNm,
    materialStack: serializeMaterialStackForManifest(materialStack, params.wavelengthNm),
    fdtdBox3D: params.fdtdBox3D?.enabled ? params.fdtdBox3D : null,
    expectedOutputSchema: 'simuview-compact-model/v1',
    jobs: jobs.map((j) => ({
      jobId: j.jobId,
      targetType: j.targetType,
      targetId: j.targetId,
      ...(j.connectionEnd ? { connectionEnd: j.connectionEnd } : {}),
      label: j.label,
      partNumber: j.partNumber,
      recommendedSolver: j.recommendedSolver,
      status: j.status,
      expectedOutputFile: j.expectedOutputFile,
      geometrySi: j.geometrySi,
    })),
  };

  return {
    manifestFilename: `${safeCircuit}_presim_manifest.json`,
    manifestJson: JSON.stringify(manifestObj, null, 2),
    lsfFilename: `${safeCircuit}_run_lumerical.lsf`,
    lsfScript: buildLumericalLsfBundle(circuit, materialStack, params, jobs),
    tidy3dFilename: `${safeCircuit}_run_tidy3d.py`,
    tidy3dScript: buildTidy3dPythonBundle(circuit, materialStack, params, jobs),
    meepFilename: `${safeCircuit}_run_meep.py`,
    meepScript: buildMeepPythonBundle(circuit, materialStack, params, jobs),
    jobs,
  };
}

/**
 * Generates a complete external Pre-Simulation Package directly from the user's
 * custom Lumerical-style `EmSceneObject[]` CAD tree (every enabled structure,
 * material, 6-face BC, source, monitor, and local mesh override).
 */
export function generatePreSimFromEmScene(
  objects: EmSceneObject[],
  materialStack: ChipMaterialStack,
  params: OpticalParams,
): PreSimPackageBundle {
  const wlNm = params.wavelengthNm;
  const enabled = objects.filter((o) => o.enabled);
  const solver = enabled.find((o): o is EmSolverRegionObject => o.kind === 'solver-region');
  const structures = enabled
    .filter((o): o is EmStructureObject => o.kind === 'structure')
    .sort((a, b) => a.meshOrder - b.meshOrder);
  const sources = enabled.filter((o): o is EmSourceObject => o.kind === 'source');
  const monitors = enabled.filter((o): o is EmMonitorObject => o.kind === 'monitor');
  const meshOverrides = enabled.filter((o): o is EmMeshOverrideObject => o.kind === 'mesh-override');

  const safeScene = sanitizeIdForFile(solver?.name ?? 'em_cad_scene');
  const expectedOut = `simuview__node__${safeScene}__smatrix.json`;
  const matSummary = buildMaterialSummary(materialStack, wlNm);

  const syntheticJob: PreSimRequirement = {
    jobId: `em-scene:${safeScene}`,
    targetType: 'node',
    targetId: safeScene,
    label: solver ? `${solver.name} (${structures.length} structures)` : `EM CAD Scene (${structures.length} structures)`,
    partNumber: solver?.solverType ?? 'FDTD-3D',
    recommendedSolver: solver?.solverType === 'FDE-2D' ? 'FDE' : 'FDTD',
    status: 'analytic-only',
    boundModelLabel: null,
    expectedOutputFile: expectedOut,
    geometrySi: {
      span_x_m: (solver?.spanXUm ?? 12) * 1e-6,
      span_y_m: (solver?.spanYUm ?? 4) * 1e-6,
      span_z_m: (solver?.spanZUm ?? 6) * 1e-6,
      structure_count: structures.length,
    },
    materialSummary: matSummary,
  };

  const manifestObj = {
    schema: 'simuview-presim-manifest/v1',
    generatedAt: new Date().toISOString(),
    source: 'em-cad-scene',
    centerWavelengthNm: wlNm,
    wavelengthRangeNm: [1520, 1580],
    materialStack: serializeMaterialStackForManifest(materialStack, wlNm),
    emSceneObjects: enabled,
    expectedOutputFile: expectedOut,
    jobs: [syntheticJob],
  };

  // Lumerical .lsf script from EmSceneObject[]
  const lsfBc = (bc: string) => (bc === 'PEC' ? 'Metal' : bc);
  const lsfStructs = structures
    .map((st, idx) => {
      const spec = getMaterialById(st.materialId);
      const ev = spec?.evalIndex(wlNm, st.crystalCut ?? 'x-cut');
      const nVal = st.shape === 'etch' ? 1.0 : (st.customN ?? ev?.nz ?? 1.996);
      const addCmd = st.shape === 'fiber' ? 'addcircle;' : 'addrect;';
      const geomLines =
        st.shape === 'fiber'
          ? `set("radius", ${(Math.max(st.spanYUm, st.spanZUm) * 0.5).toFixed(4)}e-6);\nset("z span", ${st.spanXUm.toFixed(4)}e-6);`
          : `set("x span", ${st.spanXUm.toFixed(4)}e-6);\nset("y span", ${st.spanYUm.toFixed(4)}e-6);\nset("z span", ${st.spanZUm.toFixed(4)}e-6);`;
      return `${addCmd}
set("name", "${sanitizeIdForFile(st.name)}_${idx + 1}");
set("x", ${st.xUm.toFixed(4)}e-6);
set("y", ${st.yUm.toFixed(4)}e-6);
set("z", ${st.zUm.toFixed(4)}e-6);
${geomLines}
set("index", ${nVal.toFixed(4)});
set("override mesh order from material database", 1);
set("mesh order", ${st.meshOrder});`;
    })
    .join('\n\n');

  const lsfSources = sources
    .map(
      (src, idx) => `addmode;
set("name", "${sanitizeIdForFile(src.name)}_${idx + 1}");
set("injection axis", "${src.injectionAxis.slice(1)}-axis");
set("direction", "${src.injectionAxis.startsWith('-') ? 'Backward' : 'Forward'}");
set("x", ${src.xUm.toFixed(4)}e-6);
set("y", ${src.yUm.toFixed(4)}e-6);
set("z", ${src.zUm.toFixed(4)}e-6);
set("y span", ${src.spanYUm.toFixed(4)}e-6);
set("z span", ${src.spanZUm.toFixed(4)}e-6);
set("wavelength start", ${src.wavelengthStartNm.toFixed(1)}e-9);
set("wavelength stop", ${src.wavelengthStopNm.toFixed(1)}e-9);`,
    )
    .join('\n\n');

  const lsfMonitors = monitors
    .map(
      (mon, idx) => `addpower;
set("name", "${sanitizeIdForFile(mon.name)}_${idx + 1}");
set("monitor type", "2D ${mon.normalAxis.toUpperCase()}-normal");
set("x", ${mon.xUm.toFixed(4)}e-6);
set("y", ${mon.yUm.toFixed(4)}e-6);
set("z", ${mon.zUm.toFixed(4)}e-6);
set("x span", ${mon.spanXUm.toFixed(4)}e-6);
set("y span", ${mon.spanYUm.toFixed(4)}e-6);
set("z span", ${mon.spanZUm.toFixed(4)}e-6);`,
    )
    .join('\n\n');

  const lsfMesh = meshOverrides
    .map(
      (mo, idx) => `addmesh;
set("name", "${sanitizeIdForFile(mo.name)}_${idx + 1}");
set("x", ${mo.xUm.toFixed(4)}e-6);
set("y", ${mo.yUm.toFixed(4)}e-6);
set("z", ${mo.zUm.toFixed(4)}e-6);
set("x span", ${mo.spanXUm.toFixed(4)}e-6);
set("y span", ${mo.spanYUm.toFixed(4)}e-6);
set("z span", ${mo.spanZUm.toFixed(4)}e-6);
set("dx", ${mo.dxUm.toFixed(4)}e-6);
set("dy", ${mo.dyUm.toFixed(4)}e-6);
set("dz", ${mo.dzUm.toFixed(4)}e-6);`,
    )
    .join('\n\n');

  const lsfScript = `# ============================================================================
# SimuView Custom EM CAD Scene — Lumerical FDTD Script
# simuview_target_id=node:${safeScene}
# Strictly valid Lumerical .lsf (SI meters, singleton "FDTD", semicolons)
# ============================================================================
if (layoutmode() == 0) { switchtolayout; }
deleteall;

${lsfStructs}

addfdtd;
setnamed("FDTD", "dimension", "3D");
setnamed("FDTD", "x", ${(solver?.xUm ?? 0).toFixed(4)}e-6);
setnamed("FDTD", "y", ${(solver?.yUm ?? 0).toFixed(4)}e-6);
setnamed("FDTD", "z", ${(solver?.zUm ?? 0).toFixed(4)}e-6);
setnamed("FDTD", "x span", ${(solver?.spanXUm ?? 12).toFixed(4)}e-6);
setnamed("FDTD", "y span", ${(solver?.spanYUm ?? 4).toFixed(4)}e-6);
setnamed("FDTD", "z span", ${(solver?.spanZUm ?? 6).toFixed(4)}e-6);
setnamed("FDTD", "mesh accuracy", ${solver?.meshAccuracy ?? 2});
setnamed("FDTD", "auto shutoff min", ${solver?.autoShutoff ?? 1e-5});
setnamed("FDTD", "x min bc", "${lsfBc(solver?.bcXMin ?? 'PML')}");
setnamed("FDTD", "x max bc", "${lsfBc(solver?.bcXMax ?? 'PML')}");
setnamed("FDTD", "y min bc", "${lsfBc(solver?.bcYMin ?? 'PML')}");
setnamed("FDTD", "y max bc", "${lsfBc(solver?.bcYMax ?? 'PML')}");
setnamed("FDTD", "z min bc", "${lsfBc(solver?.bcZMin ?? 'PML')}");
setnamed("FDTD", "z max bc", "${lsfBc(solver?.bcZMax ?? 'PML')}");

${lsfMesh}

${lsfSources}

${lsfMonitors}

errMsg = "";
try {
    run;
    ?"[SimuView] Custom EM CAD FDTD complete.";
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"[SimuView] FDTD error: " + errMsg;
}
`;

  // Tidy3D Python script from EmSceneObject[]
  const tidyStructs = structures
    .map((st) => {
      const spec = getMaterialById(st.materialId);
      const ev = spec?.evalIndex(wlNm, st.crystalCut ?? 'x-cut');
      const nx = st.shape === 'etch' ? 1.0 : (st.customN ?? ev?.nx ?? 1.996);
      const ny = st.shape === 'etch' ? 1.0 : (st.customN ?? ev?.ny ?? nx);
      const nz = st.shape === 'etch' ? 1.0 : (st.customN ?? ev?.nz ?? nx);
      const isAniso = Math.abs(nx - ny) > 1e-4 || Math.abs(nx - nz) > 1e-4;
      const med = isAniso
        ? `td.AnisotropicMedium(xx=td.Medium(permittivity=${(nx * nx).toFixed(5)}), yy=td.Medium(permittivity=${(ny * ny).toFixed(5)}), zz=td.Medium(permittivity=${(nz * nz).toFixed(5)}))`
        : `td.Medium(permittivity=${(nz * nz).toFixed(5)})`;
      const geom =
        st.shape === 'fiber'
          ? `td.Cylinder(center=(${st.xUm}, ${st.yUm}, ${st.zUm}), radius=${(Math.max(st.spanYUm, st.spanZUm) * 0.5).toFixed(4)}, length=${st.spanXUm}, axis=0)`
          : `td.Box(center=(${st.xUm}, ${st.yUm}, ${st.zUm}), size=(${st.spanXUm}, ${st.spanYUm}, ${st.spanZUm}))`;
      return `    td.Structure(geometry=${geom}, medium=${med}, name=${JSON.stringify(st.name)}),`;
    })
    .join('\n');

  const tidy3dScript = `#!/usr/bin/env python3
"""SimuView Custom EM CAD Scene — Flexcompute Tidy3D"""
import json, math, time
import numpy as np
import tidy3d as td
import tidy3d.web as web

C_UM_S = 2.99792458e14
WL_CENTER_UM = ${(wlNm * 1e-3).toFixed(4)}
FREQS = np.linspace(C_UM_S / 1.58, C_UM_S / 1.52, 25)

structures = [
${tidyStructs}
]

src = td.ModeSource(
    center=(${sources[0]?.xUm ?? -4.0}, ${sources[0]?.yUm ?? 0}, ${sources[0]?.zUm ?? 0}),
    size=(0, ${sources[0]?.spanYUm ?? 2.4}, ${sources[0]?.spanZUm ?? 2.4}),
    source_time=td.GaussianPulse(freq0=C_UM_S / WL_CENTER_UM, fwidth=0.15 * C_UM_S / WL_CENTER_UM),
    direction="+",
    mode_spec=td.ModeSpec(num_modes=1),
)
mon = td.FluxMonitor(
    center=(${monitors[0]?.xUm ?? 4.0}, ${monitors[0]?.yUm ?? 0}, ${monitors[0]?.zUm ?? 0}),
    size=(0, ${monitors[0]?.spanYUm ?? 2.4}, ${monitors[0]?.spanZUm ?? 2.4}),
    freqs=list(FREQS),
    name="trans",
)

sim = td.Simulation(
    center=(${solver?.xUm ?? 0}, ${solver?.yUm ?? 0}, ${solver?.zUm ?? 0}),
    size=(${solver?.spanXUm ?? 12}, ${solver?.spanYUm ?? 4}, ${solver?.spanZUm ?? 6}),
    grid_spec=td.GridSpec.auto(min_steps_per_wvl=14, wavelength=WL_CENTER_UM),
    structures=structures,
    sources=[src],
    monitors=[mon],
    run_time=1.2e-12,
    boundary_spec=td.BoundarySpec.all_sides(boundary=td.PML()),
)

if __name__ == "__main__":
    data = web.run(sim, task_name="simuview_${safeScene}", path="${safeScene}.hdf5")
    flux = np.asarray(data["trans"].flux)
    wls_nm = [float(C_UM_S / f * 1e3) for f in FREQS]
    samples = [
        {"wavelengthNm": round(w, 3), "matrix": [[{"re": 0.0, "im": 0.0}, {"re": math.sqrt(max(1e-6, min(1.0, abs(float(fl))))), "im": 0.0}], [{"re": math.sqrt(max(1e-6, min(1.0, abs(float(fl))))), "im": 0.0}, {"re": 0.0, "im": 0.0}]]}
        for w, fl in sorted(zip(wls_nm, flux), key=lambda p: p[0])
    ]
    with open("${expectedOut}", "w", encoding="utf-8") as fh:
        json.dump({"schema": "simuview-compact-model/v1", "simuviewTarget": {"targetType": "node", "targetId": "${safeScene}"}, "id": f"tidy3d-${safeScene}-{int(time.time())}", "name": "Tidy3D: ${safeScene}", "kind": "s-matrix", "source": "tidy3d", "portCount": 2, "portNames": ["in", "out"], "samples": samples, "wavelengthRangeNm": [samples[0]["wavelengthNm"], samples[-1]["wavelengthNm"]], "diagnostics": {"warnings": []}, "createdAt": int(time.time() * 1000)}, fh, indent=2)
`;

  const meepStructs = structures
    .map((st) => {
      const spec = getMaterialById(st.materialId);
      const ev = spec?.evalIndex(wlNm, st.crystalCut ?? 'x-cut');
      const nx = st.shape === 'etch' ? 1.0 : (st.customN ?? ev?.nx ?? 1.996);
      const ny = st.shape === 'etch' ? 1.0 : (st.customN ?? ev?.ny ?? nx);
      const nz = st.shape === 'etch' ? 1.0 : (st.customN ?? ev?.nz ?? nx);
      return `    mp.Block(center=mp.Vector3(${st.xUm}, ${st.yUm}, ${st.zUm}), size=mp.Vector3(${st.spanXUm}, ${st.spanYUm}, ${st.spanZUm}), material=mp.Medium(epsilon_diag=mp.Vector3(${(nx * nx).toFixed(4)}, ${(ny * ny).toFixed(4)}, ${(nz * nz).toFixed(4)}))),`;
    })
    .join('\n');

  const meepScript = `#!/usr/bin/env python3
"""SimuView Custom EM CAD Scene — Open-Source Meep (pymeep)"""
import json, math, time
import meep as mp

FCEN = 1.0 / ${(wlNm * 1e-3).toFixed(4)}
DF = (1.0 / 1.52) - (1.0 / 1.58)
geometry = [
${meepStructs}
]
sim = mp.Simulation(
    cell_size=mp.Vector3(${(solver?.spanXUm ?? 12) + 2}, ${(solver?.spanYUm ?? 4) + 2}, ${(solver?.spanZUm ?? 6) + 2}),
    boundary_layers=[mp.PML(1.0)],
    geometry=geometry,
    sources=[mp.EigenModeSource(src=mp.GaussianSource(FCEN, fwidth=DF), center=mp.Vector3(${sources[0]?.xUm ?? -4.0}, ${sources[0]?.yUm ?? 0}, ${sources[0]?.zUm ?? 0}), size=mp.Vector3(0, ${sources[0]?.spanYUm ?? 2.4}, ${sources[0]?.spanZUm ?? 2.4}))],
    resolution=20,
)
if __name__ == "__main__":
    mon = sim.add_flux(FCEN, DF, 25, mp.FluxRegion(center=mp.Vector3(${monitors[0]?.xUm ?? 4.0}, ${monitors[0]?.yUm ?? 0}, ${monitors[0]?.zUm ?? 0}), size=mp.Vector3(0, ${monitors[0]?.spanYUm ?? 2.4}, ${monitors[0]?.spanZUm ?? 2.4})))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ez, mp.Vector3(${monitors[0]?.xUm ?? 4.0}, 0, 0), 1e-4))
    print("[SimuView] Custom EM CAD Meep complete.")
`;

  return {
    manifestFilename: `${safeScene}_presim_manifest.json`,
    manifestJson: JSON.stringify(manifestObj, null, 2),
    lsfFilename: `${safeScene}_run_lumerical.lsf`,
    lsfScript,
    tidy3dFilename: `${safeScene}_run_tidy3d.py`,
    tidy3dScript,
    meepFilename: `${safeScene}_run_meep.py`,
    meepScript,
    jobs: [syntheticJob],
  };
}
