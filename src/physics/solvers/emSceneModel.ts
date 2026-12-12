/**
 * Composable Lumerical-Style EM Scene Object Tree & Asynchronous Parameter Sweep Engine
 *
 * Pure TypeScript data model and solver orchestrator for SimuView's EM Simulator:
 *   - Composable hierarchy of Structures, Solver Regions (6-face BCs), Sources,
 *     DFT/Mode/Far-Field Monitors, and Local Mesh Overrides.
 *   - Non-blocking, cancellable parameter sweeps backed by real 2D FDE + Laplace
 *     and 2.5D Crank-Nicolson BPM solvers.
 */

import type { CircuitNode } from '../../circuit/circuitSchema';
import type { FdtdBox3DUm } from '../../types/optics';
import {
  getMaterialById,
  type ChipMaterialStack,
  type CrystalCut,
} from '../materials/materialLibrary';
import { solveBpmDevice, type BpmConfig } from './bpmMmiSolver';
import { solveFdeCrossSection, type FdeCrossSectionConfig } from './fdeModeSolver';
import type { SweepWorkerMessage, SweepWorkerRequest } from '../cosim/cosimWorker';

// ── 1. Lumerical-Style Objects Tree Data Model ───────────────────────────────

export type EmObjectKind =
  | 'structure'
  | 'solver-region'
  | 'source'
  | 'monitor'
  | 'mesh-override';

export type EmStructureShape =
  | 'rect'
  | 'waveguide'
  | 'taper'
  | 'ring'
  | 'grating'
  | 'fiber'
  | 'electrode'
  | 'etch';

export type EmBoundaryCondition =
  | 'PML'
  | 'PEC'
  | 'PMC'
  | 'Periodic'
  | 'Symmetric'
  | 'Anti-Symmetric';

export type EmSourceKind =
  | 'mode-source'
  | 'gaussian-beam'
  | 'plane-wave'
  | 'dipole';

export type EmMonitorKind =
  | 'dft-field-power'
  | 'mode-expansion'
  | 'time-monitor'
  | 'index-monitor'
  | 'far-field';

export type EmAxis = 'x' | 'y' | 'z';

export interface EmSceneObjectBase {
  id: string;
  kind: EmObjectKind;
  name: string;
  enabled: boolean;
  xUm: number;
  yUm: number;
  zUm: number;
  spanXUm: number;
  spanYUm: number;
  spanZUm: number;
  colorHex?: string;
}

export interface EmStructureObject extends EmSceneObjectBase {
  kind: 'structure';
  shape: EmStructureShape;
  materialId: string;
  crystalCut?: CrystalCut;
  meshOrder: number;
  customN?: number;
}

export interface EmSolverRegionObject extends EmSceneObjectBase {
  kind: 'solver-region';
  solverType: 'FDTD-3D' | 'FDE-2D' | 'BPM-2.5D';
  meshAccuracy: number;
  dxUm: number;
  dyUm: number;
  dzUm: number;
  autoShutoff: number;
  bcXMin: EmBoundaryCondition;
  bcXMax: EmBoundaryCondition;
  bcYMin: EmBoundaryCondition;
  bcYMax: EmBoundaryCondition;
  bcZMin: EmBoundaryCondition;
  bcZMax: EmBoundaryCondition;
}

export interface EmSourceObject extends EmSceneObjectBase {
  kind: 'source';
  sourceKind: EmSourceKind;
  injectionAxis: '+x' | '-x' | '+y' | '-y' | '+z' | '-z';
  polarization: 'TE' | 'TM';
  wavelengthStartNm: number;
  wavelengthStopNm: number;
  amplitude: number;
}

export interface EmMonitorObject extends EmSceneObjectBase {
  kind: 'monitor';
  monitorKind: EmMonitorKind;
  normalAxis: EmAxis;
  freqPoints: number;
  recordFields: boolean;
  recordPower: boolean;
}

export interface EmMeshOverrideObject extends EmSceneObjectBase {
  kind: 'mesh-override';
  dxUm: number;
  dyUm: number;
  dzUm: number;
}

export type EmSceneObject =
  | EmStructureObject
  | EmSolverRegionObject
  | EmSourceObject
  | EmMonitorObject
  | EmMeshOverrideObject;

// ── Scene Construction Helpers ───────────────────────────────────────────────

function readNumericParam(
  node: CircuitNode | null | undefined,
  key: string,
  fallback: number,
): number {
  const fromParams = node?.params?.[key];
  if (typeof fromParams === 'number' && Number.isFinite(fromParams)) {
    return fromParams;
  }
  const fromPhysics = node?.physics?.[key];
  if (typeof fromPhysics === 'number' && Number.isFinite(fromPhysics)) {
    return fromPhysics;
  }
  return fallback;
}

function materialColorHex(materialId: string, fallback: string): string {
  return getMaterialById(materialId)?.visual.colorHex ?? fallback;
}

/**
 * Builds a realistic, immediately editable Lumerical-style scene object tree
 * synchronized to the active material stack, wavelength, selected circuit node,
 * and optional 3D FDTD bounding box.
 */
export function buildEmSceneFromContext(opts: {
  materialStack: ChipMaterialStack;
  wavelengthNm: number;
  targetNode?: CircuitNode | null;
  fdtdBox3D?: FdtdBox3DUm;
}): EmSceneObject[] {
  const { materialStack, wavelengthNm, targetNode, fdtdBox3D } = opts;
  const objects: EmSceneObject[] = [];

  const part = targetNode?.partNumber ?? '';
  const isFiber = part === 'GEN-FIBER' || part === 'UHNA3' || part.includes('SMF');
  const isMmi =
    part === 'GEN-MMI' ||
    part === 'PIC-MMI-1X2' ||
    targetNode?.primitiveType === 'mmi-splitter';
  const isEo =
    part === 'GEN-EO-SHIFTER' ||
    part === 'PIC-TFLN-EO' ||
    targetNode?.primitiveType === 'eo-phase-shifter';

  const pol: 'TE' | 'TM' = materialStack.polarization === 'TM' ? 'TM' : 'TE';
  const wlStart = Math.max(1200, Math.round(wavelengthNm - 30));
  const wlStop = Math.min(1750, Math.round(wavelengthNm + 30));

  // Default simulation domain (overridden by fdtdBox3D when enabled)
  const regionCenterX = fdtdBox3D?.enabled ? fdtdBox3D.centerXUm : 0;
  const regionCenterY = fdtdBox3D?.enabled ? fdtdBox3D.centerYUm : 0.25;
  const regionCenterZ = fdtdBox3D?.enabled ? fdtdBox3D.centerZUm : 0;
  const regionSpanX = fdtdBox3D?.enabled ? Math.max(2, fdtdBox3D.sizeXUm) : isMmi ? 46 : 24;
  const regionSpanY = fdtdBox3D?.enabled ? Math.max(1.2, fdtdBox3D.sizeYUm) : 5.0;
  const regionSpanZ = fdtdBox3D?.enabled ? Math.max(1.5, fdtdBox3D.sizeZUm) : isMmi ? 12 : 8.0;

  if (isFiber) {
    const coreDiam = readNumericParam(targetNode, 'coreDiameterUm', 8.2);
    const cladDiam = readNumericParam(targetNode, 'claddingDiameterUm', 125);
    const nCore = readNumericParam(targetNode, 'nCore', 1.45);
    const nClad = readNumericParam(targetNode, 'nClad', 1.444);

    objects.push({
      id: 'struct-fiber-clad',
      kind: 'structure',
      name: 'Fiber Cladding (SiO2)',
      enabled: true,
      shape: 'fiber',
      materialId: materialStack.box.materialId || 'sio2-thermal',
      meshOrder: 3,
      customN: nClad,
      xUm: 0,
      yUm: 0,
      zUm: 0,
      spanXUm: Math.max(30, regionSpanX + 6),
      spanYUm: cladDiam,
      spanZUm: cladDiam,
      colorHex: '#64748b',
    });

    objects.push({
      id: 'struct-fiber-core',
      kind: 'structure',
      name: `Fiber Core (Ø${coreDiam.toFixed(1)} µm)`,
      enabled: true,
      shape: 'fiber',
      materialId: 'sio2-thermal',
      meshOrder: 2,
      customN: nCore,
      xUm: 0,
      yUm: 0,
      zUm: 0,
      spanXUm: Math.max(30, regionSpanX + 6),
      spanYUm: coreDiam,
      spanZUm: coreDiam,
      colorHex: '#38bdf8',
    });
  } else {
    const boxThick = materialStack.box.thicknessUm ?? 2.0;
    const eoThick =
      materialStack.eoFilm.materialId !== 'none'
        ? (materialStack.eoFilm.thicknessUm ?? 0.3)
        : 0;
    const coreThick = readNumericParam(
      targetNode,
      'coreThicknessUm',
      materialStack.core.thicknessUm ?? 0.3,
    );
    const coreWidth = readNumericParam(targetNode, 'coreWidthUm', isMmi ? 1.0 : 0.8);
    const topCladThick = readNumericParam(
      targetNode,
      'claddingThicknessUm',
      materialStack.topCladding.thicknessUm ?? 2.0,
    );
    const customCoreN = targetNode?.params?.nCore;
    const customCladN = targetNode?.params?.nClad;
    const chipSpanX = Math.max(36, regionSpanX + 8);
    const chipSpanZ = Math.max(24, regionSpanZ + 8);

    // 1. Handle Substrate (y < -boxThick)
    objects.push({
      id: 'struct-substrate',
      kind: 'structure',
      name: 'Handle Substrate',
      enabled: true,
      shape: 'rect',
      materialId: materialStack.substrate.materialId,
      crystalCut: materialStack.substrate.crystalCut,
      meshOrder: 5,
      xUm: 0,
      yUm: -boxThick - 2.0,
      zUm: 0,
      spanXUm: chipSpanX,
      spanYUm: 4.0,
      spanZUm: chipSpanZ,
      colorHex: materialColorHex(materialStack.substrate.materialId, '#8b5e3c'),
    });

    // 2. Buried Oxide (BOX)
    objects.push({
      id: 'struct-box',
      kind: 'structure',
      name: 'BOX Cladding',
      enabled: true,
      shape: 'rect',
      materialId: materialStack.box.materialId,
      crystalCut: materialStack.box.crystalCut,
      meshOrder: 4,
      customN: typeof customCladN === 'number' ? customCladN : undefined,
      xUm: 0,
      yUm: -boxThick * 0.5,
      zUm: 0,
      spanXUm: chipSpanX,
      spanYUm: boxThick,
      spanZUm: chipSpanZ,
      colorHex: materialColorHex(materialStack.box.materialId, '#334155'),
    });

    // 3. Optional Electro-Optic Film (e.g. TFLN slab between BOX and Core)
    if (eoThick > 0.01) {
      objects.push({
        id: 'struct-eo-film',
        kind: 'structure',
        name: 'TFLN EO Film',
        enabled: true,
        shape: 'rect',
        materialId: materialStack.eoFilm.materialId,
        crystalCut: materialStack.eoFilm.crystalCut ?? 'x-cut',
        meshOrder: 3,
        xUm: 0,
        yUm: eoThick * 0.5,
        zUm: 0,
        spanXUm: chipSpanX,
        spanYUm: eoThick,
        spanZUm: chipSpanZ,
        colorHex: materialColorHex(materialStack.eoFilm.materialId, '#d4af37'),
      });
    }

    // 4. Waveguide Core / MMI Cavity
    const coreCenterY = eoThick + coreThick * 0.5;
    if (isMmi) {
      const mmiW = readNumericParam(targetNode, 'mmiWidthUm', 6.0);
      const mmiL = readNumericParam(targetNode, 'mmiLengthUm', 38.5);
      objects.push({
        id: 'struct-mmi-cavity',
        kind: 'structure',
        name: `MMI Cavity (${mmiW.toFixed(1)}×${mmiL.toFixed(1)} µm)`,
        enabled: true,
        shape: 'waveguide',
        materialId: materialStack.core.materialId,
        crystalCut: materialStack.core.crystalCut,
        meshOrder: 2,
        customN: typeof customCoreN === 'number' ? customCoreN : undefined,
        xUm: 0,
        yUm: coreCenterY,
        zUm: 0,
        spanXUm: mmiL,
        spanYUm: coreThick,
        spanZUm: mmiW,
        colorHex: materialColorHex(materialStack.core.materialId, '#818cf8'),
      });
    } else {
      objects.push({
        id: 'struct-wg-core',
        kind: 'structure',
        name: targetNode?.label
          ? `${targetNode.label} Core`
          : `Waveguide Core (${coreWidth.toFixed(2)}×${coreThick.toFixed(2)} µm)`,
        enabled: true,
        shape: 'waveguide',
        materialId: materialStack.core.materialId,
        crystalCut: materialStack.core.crystalCut,
        meshOrder: 2,
        customN: typeof customCoreN === 'number' ? customCoreN : undefined,
        xUm: 0,
        yUm: coreCenterY,
        zUm: 0,
        spanXUm: chipSpanX,
        spanYUm: coreThick,
        spanZUm: coreWidth,
        colorHex: materialColorHex(materialStack.core.materialId, '#818cf8'),
      });
    }

    // 5. Top Cladding
    if (materialStack.topCladding.materialId !== 'air' && topCladThick > 0.05) {
      objects.push({
        id: 'struct-top-clad',
        kind: 'structure',
        name: 'Top Oxide Cladding',
        enabled: true,
        shape: 'rect',
        materialId: materialStack.topCladding.materialId,
        crystalCut: materialStack.topCladding.crystalCut,
        meshOrder: 4,
        customN: typeof customCladN === 'number' ? customCladN : undefined,
        xUm: 0,
        yUm: eoThick + topCladThick * 0.5,
        zUm: 0,
        spanXUm: chipSpanX,
        spanYUm: topCladThick,
        spanZUm: chipSpanZ,
        colorHex: materialColorHex(materialStack.topCladding.materialId, '#475569'),
      });
    }

    // 6. Coplanar Metal Electrodes (if enabled on stack or EO shifter node)
    if (materialStack.electrode !== 'none' || isEo) {
      const gapUm = readNumericParam(targetNode, 'electrodeGapUm', 6.5);
      const elecMat = materialStack.electrode === 'tin' ? 'tin-heater' : 'au-gold';
      const elecColor = materialStack.electrode === 'tin' ? '#d97706' : '#f59e0b';
      const elecW = 3.0;
      const elecH = 0.4;
      const elecY = eoThick + coreThick + 0.45;
      const halfCenterZ = gapUm * 0.5 + elecW * 0.5;

      objects.push({
        id: 'struct-elec-left',
        kind: 'structure',
        name: 'GSG Electrode (-Z)',
        enabled: true,
        shape: 'electrode',
        materialId: elecMat,
        meshOrder: 1,
        xUm: 0,
        yUm: elecY,
        zUm: -halfCenterZ,
        spanXUm: chipSpanX * 0.85,
        spanYUm: elecH,
        spanZUm: elecW,
        colorHex: elecColor,
      });

      objects.push({
        id: 'struct-elec-right',
        kind: 'structure',
        name: 'GSG Electrode (+Z)',
        enabled: true,
        shape: 'electrode',
        materialId: elecMat,
        meshOrder: 1,
        xUm: 0,
        yUm: elecY,
        zUm: halfCenterZ,
        spanXUm: chipSpanX * 0.85,
        spanYUm: elecH,
        spanZUm: elecW,
        colorHex: elecColor,
      });
    }
  }

  // 7. Solver Region (with 6-face PML boundary conditions)
  const solverType: EmSolverRegionObject['solverType'] = isMmi
    ? 'BPM-2.5D'
    : isFiber
      ? 'FDE-2D'
      : 'FDTD-3D';
  objects.push({
    id: 'solver-region-main',
    kind: 'solver-region',
    name: `${solverType} Solver Region`,
    enabled: true,
    solverType,
    meshAccuracy: 3,
    dxUm: 0.05,
    dyUm: 0.05,
    dzUm: 0.05,
    autoShutoff: 1e-5,
    bcXMin: 'PML',
    bcXMax: 'PML',
    bcYMin: 'PML',
    bcYMax: 'PML',
    bcZMin: 'PML',
    bcZMax: 'PML',
    xUm: regionCenterX,
    yUm: regionCenterY,
    zUm: regionCenterZ,
    spanXUm: regionSpanX,
    spanYUm: regionSpanY,
    spanZUm: regionSpanZ,
    colorHex: '#22d3ee',
  });

  // 8. Mode Source
  objects.push({
    id: 'source-mode-in',
    kind: 'source',
    name: `Mode Source (${pol})`,
    enabled: true,
    sourceKind: 'mode-source',
    injectionAxis: '+x',
    polarization: pol,
    wavelengthStartNm: wlStart,
    wavelengthStopNm: wlStop,
    amplitude: 1.0,
    xUm: regionCenterX - regionSpanX * 0.38,
    yUm: regionCenterY,
    zUm: regionCenterZ,
    spanXUm: 0.1,
    spanYUm: Math.min(regionSpanY * 0.75, 3.0),
    spanZUm: Math.min(regionSpanZ * 0.65, 3.5),
    colorHex: '#f43f5e',
  });

  // 9. Monitors (Reflection, Transmission, Index, Far-Field)
  objects.push({
    id: 'monitor-refl',
    kind: 'monitor',
    name: 'Input Reflection DFT',
    enabled: true,
    monitorKind: 'dft-field-power',
    normalAxis: 'x',
    freqPoints: 25,
    recordFields: true,
    recordPower: true,
    xUm: regionCenterX - regionSpanX * 0.44,
    yUm: regionCenterY,
    zUm: regionCenterZ,
    spanXUm: 0.05,
    spanYUm: regionSpanY * 0.85,
    spanZUm: regionSpanZ * 0.85,
    colorHex: '#eab308',
  });

  objects.push({
    id: 'monitor-trans',
    kind: 'monitor',
    name: 'Output Transmission Mode',
    enabled: true,
    monitorKind: 'mode-expansion',
    normalAxis: 'x',
    freqPoints: 25,
    recordFields: true,
    recordPower: true,
    xUm: regionCenterX + regionSpanX * 0.42,
    yUm: regionCenterY,
    zUm: regionCenterZ,
    spanXUm: 0.05,
    spanYUm: regionSpanY * 0.85,
    spanZUm: regionSpanZ * 0.85,
    colorHex: '#10b981',
  });

  objects.push({
    id: 'monitor-index',
    kind: 'monitor',
    name: 'XY Cross-Section Index',
    enabled: true,
    monitorKind: 'index-monitor',
    normalAxis: 'z',
    freqPoints: 1,
    recordFields: false,
    recordPower: false,
    xUm: regionCenterX,
    yUm: regionCenterY,
    zUm: regionCenterZ,
    spanXUm: regionSpanX * 0.9,
    spanYUm: regionSpanY * 0.9,
    spanZUm: 0.05,
    colorHex: '#a855f7',
  });

  objects.push({
    id: 'monitor-farfield',
    kind: 'monitor',
    name: 'Far-Field NTFF Projection',
    enabled: true,
    monitorKind: 'far-field',
    normalAxis: 'x',
    freqPoints: 11,
    recordFields: true,
    recordPower: true,
    xUm: regionCenterX + regionSpanX * 0.46,
    yUm: regionCenterY,
    zUm: regionCenterZ,
    spanXUm: 0.05,
    spanYUm: regionSpanY * 0.9,
    spanZUm: regionSpanZ * 0.9,
    colorHex: '#38bdf8',
  });

  // 10. Local Mesh Override on Core
  objects.push({
    id: 'mesh-override-core',
    kind: 'mesh-override',
    name: 'Core Fine Mesh Override',
    enabled: true,
    dxUm: 0.025,
    dyUm: 0.02,
    dzUm: 0.025,
    xUm: regionCenterX,
    yUm: regionCenterY,
    zUm: regionCenterZ,
    spanXUm: Math.min(regionSpanX * 0.6, 12.0),
    spanYUm: 1.2,
    spanZUm: 2.0,
    colorHex: '#fb923c',
  });

  return objects;
}

/**
 * Factory for adding a new default object to the Objects Tree.
 */
export function createDefaultEmObject(
  kind: EmObjectKind,
  existingCount: number,
): EmSceneObject {
  const idx = existingCount + 1;
  const suffix = `${Date.now().toString(36)}-${idx}`;

  switch (kind) {
    case 'structure':
      return {
        id: `struct-${suffix}`,
        kind: 'structure',
        name: `Waveguide Structure ${idx}`,
        enabled: true,
        shape: 'waveguide',
        materialId: 'sin-lpcvd',
        meshOrder: 2,
        xUm: 0,
        yUm: 0.2,
        zUm: 0,
        spanXUm: 10.0,
        spanYUm: 0.3,
        spanZUm: 0.8,
        colorHex: '#818cf8',
      };

    case 'solver-region':
      return {
        id: `solver-${suffix}`,
        kind: 'solver-region',
        name: `FDTD Region ${idx}`,
        enabled: true,
        solverType: 'FDTD-3D',
        meshAccuracy: 3,
        dxUm: 0.05,
        dyUm: 0.05,
        dzUm: 0.05,
        autoShutoff: 1e-5,
        bcXMin: 'PML',
        bcXMax: 'PML',
        bcYMin: 'PML',
        bcYMax: 'PML',
        bcZMin: 'PML',
        bcZMax: 'PML',
        xUm: 0,
        yUm: 0.25,
        zUm: 0,
        spanXUm: 16.0,
        spanYUm: 4.5,
        spanZUm: 6.0,
        colorHex: '#22d3ee',
      };

    case 'source':
      return {
        id: `source-${suffix}`,
        kind: 'source',
        name: `Mode Source ${idx}`,
        enabled: true,
        sourceKind: 'mode-source',
        injectionAxis: '+x',
        polarization: 'TE',
        wavelengthStartNm: 1520,
        wavelengthStopNm: 1580,
        amplitude: 1.0,
        xUm: -6.0,
        yUm: 0.25,
        zUm: 0,
        spanXUm: 0.1,
        spanYUm: 2.5,
        spanZUm: 3.0,
        colorHex: '#f43f5e',
      };

    case 'monitor':
      return {
        id: `monitor-${suffix}`,
        kind: 'monitor',
        name: `DFT Monitor ${idx}`,
        enabled: true,
        monitorKind: 'dft-field-power',
        normalAxis: 'x',
        freqPoints: 25,
        recordFields: true,
        recordPower: true,
        xUm: 6.0,
        yUm: 0.25,
        zUm: 0,
        spanXUm: 0.05,
        spanYUm: 3.5,
        spanZUm: 4.5,
        colorHex: '#10b981',
      };

    case 'mesh-override':
      return {
        id: `mesh-${suffix}`,
        kind: 'mesh-override',
        name: `Mesh Override ${idx}`,
        enabled: true,
        dxUm: 0.025,
        dyUm: 0.02,
        dzUm: 0.025,
        xUm: 0,
        yUm: 0.25,
        zUm: 0,
        spanXUm: 6.0,
        spanYUm: 1.2,
        spanZUm: 2.0,
        colorHex: '#fb923c',
      };
  }
}

// ── 2. Asynchronous Parameter Sweep Engine ───────────────────────────────────

export type EmSweepParamKey =
  | 'coreWidthUm'
  | 'coreThicknessUm'
  | 'gapZUm'
  | 'mmiLengthUm'
  | 'mmiWidthUm'
  | 'wavelengthNm'
  | 'electrodeGapUm';

export interface EmSweepConfig {
  paramKey: EmSweepParamKey;
  start: number;
  stop: number;
  steps: number;
  metric: 'insertionLossDb' | 'nEff' | 'vPiVolts' | 'couplingLossDb';
}

export interface EmSweepPoint {
  paramValue: number;
  insertionLossDb: number;
  transmissionFrac: number;
  nEff?: number;
  vPiVolts?: number;
  couplingLossDb?: number;
}

export interface EmSweepResult {
  config: EmSweepConfig;
  points: EmSweepPoint[];
  optimalPoint: EmSweepPoint;
  durationMs: number;
}

function yieldMacrotask(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

function selectOptimalPoint(
  points: EmSweepPoint[],
  metric: EmSweepConfig['metric'],
): EmSweepPoint {
  if (points.length === 0) {
    return { paramValue: 0, insertionLossDb: 0, transmissionFrac: 1 };
  }
  let best = points[0];
  for (let i = 1; i < points.length; i += 1) {
    const p = points[i];
    if (metric === 'nEff') {
      if ((p.nEff ?? -Infinity) > (best.nEff ?? -Infinity)) {
        best = p;
      }
    } else if (metric === 'vPiVolts') {
      if ((p.vPiVolts ?? Infinity) < (best.vPiVolts ?? Infinity)) {
        best = p;
      }
    } else if (metric === 'couplingLossDb') {
      const pVal = p.couplingLossDb ?? p.insertionLossDb;
      const bVal = best.couplingLossDb ?? best.insertionLossDb;
      if (pVal < bVal) {
        best = p;
      }
    } else {
      // 'insertionLossDb': lower loss is better
      if (p.insertionLossDb < best.insertionLossDb) {
        best = p;
      }
    }
  }
  return best;
}

/**
 * Executes a non-blocking, cancellable electromagnetic parameter sweep using
 * SimuView's real 2D FDE (+ Electrostatic Laplace) or 2.5D Crank-Nicolson BPM solvers.
 */
export async function runEmParameterSweep(
  config: EmSweepConfig,
  context: {
    materialStack: ChipMaterialStack;
    wavelengthNm: number;
    baseFdeConfig: FdeCrossSectionConfig;
    baseBpmConfig: BpmConfig;
  },
  callbacks?: {
    onProgress?: (done: number, total: number, latest: EmSweepPoint) => void;
    shouldCancel?: () => boolean;
  },
): Promise<EmSweepResult> {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const totalSteps = Math.max(2, Math.min(101, Math.round(config.steps)));
  const points: EmSweepPoint[] = [];

  const useBpm =
    config.paramKey === 'mmiLengthUm' ||
    config.paramKey === 'mmiWidthUm' ||
    (config.paramKey === 'wavelengthNm' && config.metric === 'insertionLossDb');

  for (let i = 0; i < totalSteps; i += 1) {
    if (callbacks?.shouldCancel?.()) {
      break;
    }

    const frac = totalSteps === 1 ? 0 : i / (totalSteps - 1);
    const val = config.start + frac * (config.stop - config.start);
    let point: EmSweepPoint;

    if (useBpm) {
      const bpmCfg: BpmConfig = {
        ...context.baseBpmConfig,
        wavelengthNm:
          config.paramKey === 'wavelengthNm' ? val : context.baseBpmConfig.wavelengthNm,
        mmiLengthUm:
          config.paramKey === 'mmiLengthUm' ? Math.max(4, val) : context.baseBpmConfig.mmiLengthUm,
        mmiWidthUm:
          config.paramKey === 'mmiWidthUm' ? Math.max(2, val) : context.baseBpmConfig.mmiWidthUm,
        portOffsetUm:
          config.paramKey === 'mmiWidthUm'
            ? Math.max(0.5, val * 0.25)
            : context.baseBpmConfig.portOffsetUm,
      };
      const sol = solveBpmDevice(bpmCfg);
      point = {
        paramValue: val,
        insertionLossDb: sol.excessLossDb,
        transmissionFrac: Math.max(0, Math.min(1, sol.totalTransmission)),
      };
    } else {
      const needsElectrostatic =
        config.paramKey === 'electrodeGapUm' || config.metric === 'vPiVolts';
      const baseKind = needsElectrostatic ? 'tfln-hybrid-eo' : context.baseFdeConfig.kind;
      const customWg = context.baseFdeConfig.customWaveguide
        ? {
            ...context.baseFdeConfig.customWaveguide,
            coreWidthUm:
              config.paramKey === 'coreWidthUm'
                ? Math.max(0.15, val)
                : context.baseFdeConfig.customWaveguide.coreWidthUm,
            coreThicknessUm:
              config.paramKey === 'coreThicknessUm'
                ? Math.max(0.08, val)
                : context.baseFdeConfig.customWaveguide.coreThicknessUm,
          }
        : undefined;

      const fdeCfg: FdeCrossSectionConfig = {
        ...context.baseFdeConfig,
        kind: baseKind,
        materialStack: context.materialStack,
        wavelengthNm:
          config.paramKey === 'wavelengthNm' ? val : context.wavelengthNm,
        coreWidthUm:
          config.paramKey === 'coreWidthUm'
            ? Math.max(0.15, val)
            : context.baseFdeConfig.coreWidthUm,
        coreHeightUm:
          config.paramKey === 'coreThicknessUm'
            ? Math.max(0.08, val)
            : context.baseFdeConfig.coreHeightUm,
        fiberGapZUm:
          config.paramKey === 'gapZUm'
            ? Math.max(0, val)
            : context.baseFdeConfig.fiberGapZUm,
        electrodeGapUm:
          config.paramKey === 'electrodeGapUm'
            ? Math.max(1.5, val)
            : context.baseFdeConfig.electrodeGapUm,
        customWaveguide: customWg,
      };

      const sol = solveFdeCrossSection(fdeCfg);
      const couplingLossDb = sol.fiberOverlap.totalCouplingLossDb;
      const transmissionFrac = Math.max(0, Math.min(1, Math.pow(10, -couplingLossDb / 10)));
      point = {
        paramValue: val,
        insertionLossDb: couplingLossDb,
        transmissionFrac,
        nEff: sol.modes[0]?.nEff,
        vPiVolts: sol.electrostatic?.vPiVolts,
        couplingLossDb,
      };
    }

    points.push(point);
    callbacks?.onProgress?.(i + 1, totalSteps, point);

    // Yield between points so the UI stays 60 fps responsive and cancellable
    if (i < totalSteps - 1) {
      await yieldMacrotask();
    }
  }

  const durationMs =
    (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

  return {
    config: { ...config, steps: totalSteps },
    points,
    optimalPoint: selectOptimalPoint(points, config.metric),
    durationMs,
  };
}

/**
 * Executes an electromagnetic parameter sweep off the main UI thread inside
 * `cosimWorker.ts` when Web Workers are available, with automatic fallback to
 * `runEmParameterSweep` in headless/Node.js environments.
 */
export function runEmParameterSweepInWorker(
  config: EmSweepConfig,
  context: {
    materialStack: ChipMaterialStack;
    wavelengthNm: number;
    baseFdeConfig: FdeCrossSectionConfig;
    baseBpmConfig: BpmConfig;
  },
  callbacks?: {
    onProgress?: (done: number, total: number, latest: EmSweepPoint) => void;
    shouldCancel?: () => boolean;
    signal?: AbortSignal;
  },
): Promise<EmSweepResult> {
  if (typeof Worker === 'undefined') {
    return runEmParameterSweep(config, context, {
      onProgress: callbacks?.onProgress,
      shouldCancel: () => Boolean(callbacks?.shouldCancel?.() || callbacks?.signal?.aborted),
    });
  }

  let worker: Worker;
  try {
    worker = new Worker(new URL('../cosim/cosimWorker.ts', import.meta.url), {
      type: 'module',
    });
  } catch {
    return runEmParameterSweep(config, context, {
      onProgress: callbacks?.onProgress,
      shouldCancel: () => Boolean(callbacks?.shouldCancel?.() || callbacks?.signal?.aborted),
    });
  }

  const runId = `sweep-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

  return new Promise<EmSweepResult>((resolve, reject) => {
    let settled = false;
    let cancelSent = false;
    let cancelPollTimer: ReturnType<typeof setInterval> | null = null;

    const cleanup = () => {
      if (cancelPollTimer !== null) {
        clearInterval(cancelPollTimer);
        cancelPollTimer = null;
      }
      if (callbacks?.signal) {
        callbacks.signal.removeEventListener('abort', sendCancel);
      }
      worker.onmessage = null;
      worker.onerror = null;
      try {
        worker.terminate();
      } catch {
        // Ignore termination errors
      }
    };

    const sendCancel = () => {
      if (settled || cancelSent) return;
      cancelSent = true;
      try {
        worker.postMessage({
          type: 'cancel-sweep',
          runId,
        } satisfies SweepWorkerRequest);
      } catch {
        // Worker may already be closed
      }
    };

    if (callbacks?.signal) {
      if (callbacks.signal.aborted) {
        cleanup();
        resolve({
          config: { ...config, steps: Math.max(2, Math.min(101, Math.round(config.steps))) },
          points: [],
          optimalPoint: { paramValue: config.start, insertionLossDb: 0, transmissionFrac: 1 },
          durationMs: 0,
        });
        return;
      }
      callbacks.signal.addEventListener('abort', sendCancel, { once: true });
    }

    if (callbacks?.shouldCancel) {
      cancelPollTimer = setInterval(() => {
        if (callbacks.shouldCancel?.()) {
          sendCancel();
        }
      }, 50);
    }

    worker.onmessage = (ev: MessageEvent<SweepWorkerMessage>) => {
      const msg = ev.data;
      if (!msg || msg.runId !== runId) return;

      if (msg.type === 'sweep-progress') {
        callbacks?.onProgress?.(msg.done, msg.total, msg.latest);
        if (callbacks?.shouldCancel?.() || callbacks?.signal?.aborted) {
          sendCancel();
        }
      } else if (msg.type === 'sweep-complete') {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(msg.result);
      } else if (msg.type === 'sweep-error') {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error(msg.message));
      }
    };

    worker.onerror = (ev: ErrorEvent) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error(ev.message || 'Parameter sweep worker error'));
    };

    worker.postMessage({
      type: 'run-sweep',
      runId,
      config,
      materialStack: context.materialStack,
      wavelengthNm: context.wavelengthNm,
      baseFdeConfig: context.baseFdeConfig,
      baseBpmConfig: context.baseBpmConfig,
    } satisfies SweepWorkerRequest);
  });
}
