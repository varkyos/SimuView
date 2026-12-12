import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  Database,
  Download,
  FileCode2,
  Layers,
  Package,
  Sparkles,
  Trash2,
  Upload,
  X,
  Zap,
} from 'lucide-react';
import { getCatalogItem } from '../catalog';
import { resolveNodePhysics } from '../catalog/skinPresets';
import type { SimuViewCircuit } from '../circuit/circuitSchema';
import {
  generateLinkBudgetMarkdown,
  generateThorlabsBomCsv,
  triggerTextDownload,
} from '../circuit/labExports';
import type {
  CanonicalCompactModel,
  CouplingSweepCompactModel,
  FarFieldCompactModel,
  ModeFdeCompactModel,
  SMatrixCompactModel,
  TflnBindingRole,
} from '../physics/cosim/compactModel';
import {
  bindCompactModelToNode,
  bindCompactModelToTflnRole,
  bindCompactModelToTransition,
  clearCompiledCompactCache,
  deleteExternalCompactModel,
  getAllTflnRoleBindings,
  getCompactRegistryVersion,
  getNodeBoundModelId,
  getTransitionBoundModelId,
  listAllCompactModels,
  listCompiledCompactModels,
  listExternalCompactModels,
  registerExternalCompactModel,
  subscribeCompactModelRegistry,
  unbindCompactModelFromTransition,
} from '../physics/cosim/compactModelRegistry';
import type { CoSimRunReport } from '../physics/cosim/coSimulationEngine';
import {
  createSampleLumerical3dMmiDat,
  createSampleTidy3dEmitterJson,
  createSampleTidy3dTflnModeCsv,
  exportCompactModelToJson,
  exportSMatrixToTouchstone,
  LUMERICAL_EXPORT_LSF_SCRIPT,
  parseAndAutoMatchBatch,
  parseExternalSimulationFile,
  TIDY3D_EXPORT_PYTHON_SCRIPT,
  type BatchImportItem,
} from '../physics/cosim/universalImporter';
import {
  analyzeCircuitSimRequirements,
  generatePreSimPackage,
} from '../physics/cosim/preSimPackageGenerator';
import { createDefaultChipMaterialStack } from '../physics/materials/materialLibrary';
import {
  registerLumericalCsv,
  registerNumericalTable,
} from '../physics/numerical/numericalTableRegistry';
import {
  parseGenericLumericalCsv,
  parseNumericalFile,
} from '../physics/numerical/sParamParser';
import {
  evaluateUhna3Coupling,
  sampleUhna3AlignCurve,
  sampleUhna3GapCurve,
} from '../physics/numerical/uhna3CouplingPreset';
import { cAbs2 } from '../physics/solver/complex';
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';
import type { OpticalParams } from '../types/optics';

export type StudioTab = 'import' | 'presim' | 'cosim' | 'scripts' | 'uhna3';
type PreSimPreviewTab = 'manifest' | 'lsf' | 'tidy3d' | 'meep';

export interface LumericalDataModalProps {
  isOpen: boolean;
  circuit: SimuViewCircuit;
  params: OpticalParams;
  initialTab?: StudioTab;
  solverResult?: CircuitSolverResult;
  lastCoSimReport?: CoSimRunReport | null;
  onRunFullCoSim?: (forceRecompute?: boolean) => void;
  onApplyExternalBindings?: () => void;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onClose: () => void;
}

const TFLN_ROLES: Array<{
  role: Exclude<TflnBindingRole, 'none'>;
  label: string;
  accepts: CanonicalCompactModel['kind'];
}> = [
  { role: 'mmi-1x2', label: 'TFLN 1×16 Tree · 1×2 MMI Stage', accepts: 's-matrix' },
  { role: 'tfln-eo', label: 'TFLN Hybrid EO Phase Shifter', accepts: 'mode-fde' },
  { role: 'upper-wg', label: 'Upper 1.0 µm Si₃N₄ Routing WG', accepts: 'mode-fde' },
  { role: 'buried-wg', label: 'Buried 0.5 µm Si₃N₄ Corridor WG', accepts: 'mode-fde' },
  { role: 'emitter-farfield', label: 'OPA 4×4 Emitter Far-Field NTFF', accepts: 'far-field' },
];

export const LumericalDataModal: React.FC<LumericalDataModalProps> = ({
  isOpen,
  circuit,
  params,
  initialTab,
  solverResult,
  lastCoSimReport,
  onRunFullCoSim,
  onApplyExternalBindings,
  onUpdateParams,
  onClose,
}) => {
  const [activeTab, setActiveTab] = useState<StudioTab>(initialTab ?? 'import');
  const [regVer, setRegVer] = useState(() => getCompactRegistryVersion());
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [uploadStatus, setUploadStatus] = useState<{ ok: boolean; msg: string } | null>(null);
  const [batchItems, setBatchItems] = useState<BatchImportItem[]>([]);
  const [isDragOver, setIsDragOver] = useState(false);
  const [copiedScript, setCopiedScript] = useState<'tidy3d' | 'lumerical' | 'presim' | null>(null);
  const [preSimPreviewTab, setPreSimPreviewTab] = useState<PreSimPreviewTab>('lsf');
  const [jobSelectionOverrides, setJobSelectionOverrides] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (isOpen && initialTab) {
      setActiveTab(initialTab);
    }
  }, [isOpen, initialTab]);

  // Built-in UHNA3 state
  const [widthUm, setWidthUm] = useState(3.5);
  const [indexMedium, setIndexMedium] = useState<'air' | 'gel'>('air');
  const [uhna3TargetConnId, setUhna3TargetConnId] = useState<string>('');
  const [uhna3ApplyMsg, setUhna3ApplyMsg] = useState<string | null>(null);
  const [selectedBindNodeId, setSelectedBindNodeId] = useState<string>('');
  const [selectedBindConnId, setSelectedBindConnId] = useState<string>('');
  const gapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const alignCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return subscribeCompactModelRegistry(() => {
      setRegVer(getCompactRegistryVersion());
    });
  }, []);

  const externalModels = useMemo(() => {
    void regVer;
    return listExternalCompactModels();
  }, [regVer]);

  const externalModelIds = useMemo(
    () => new Set(externalModels.map((m) => m.id)),
    [externalModels],
  );

  const compiledModels = useMemo(() => {
    void regVer;
    return listCompiledCompactModels();
  }, [regVer]);

  const allModels = useMemo(() => {
    void regVer;
    return listAllCompactModels();
  }, [regVer]);

  const selectedModel = useMemo(
    () => allModels.find((m) => m.id === selectedModelId) ?? allModels[0] ?? null,
    [allModels, selectedModelId],
  );

  const tflnBindings = useMemo(() => {
    void regVer;
    return getAllTflnRoleBindings();
  }, [regVer]);

  const opticalNodes = useMemo(() => {
    return circuit.nodes
      .map((node) => {
        const item = getCatalogItem(node.partNumber);
        if (!item || item.opticalBehavior === 'passive-mount') return null;
        const resolved = resolveNodePhysics(node, item);
        return { node, item, primitiveType: resolved.primitiveType };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [circuit.nodes]);

  const connectionOptions = useMemo(() => {
    const nodeLabelById = new Map<string, string>();
    for (const n of circuit.nodes) {
      nodeLabelById.set(n.id, n.label?.trim() || n.partNumber);
    }
    return circuit.connections.map((conn) => {
      const fromLabel = nodeLabelById.get(conn.fromNodeId) ?? conn.fromNodeId;
      const toLabel = nodeLabelById.get(conn.toNodeId) ?? conn.toNodeId;
      const isFiberChip =
        conn.medium === 'fiber-uhna3' ||
        conn.fromPortId.includes('fiber') ||
        conn.toPortId.includes('edge');
      return {
        conn,
        isFiberChip,
        label: `${fromLabel} → ${toLabel} (${conn.medium})`,
      };
    });
  }, [circuit.nodes, circuit.connections]);

  const defaultUhna3ConnId = useMemo(() => {
    const preferred = connectionOptions.find((c) => c.isFiberChip);
    return preferred?.conn.id ?? connectionOptions[0]?.conn.id ?? '';
  }, [connectionOptions]);

  const activeUhna3ConnId =
    uhna3TargetConnId && connectionOptions.some((c) => c.conn.id === uhna3TargetConnId)
      ? uhna3TargetConnId
      : defaultUhna3ConnId;

  const activeBindNodeId =
    selectedBindNodeId && opticalNodes.some((o) => o.node.id === selectedBindNodeId)
      ? selectedBindNodeId
      : opticalNodes[0]?.node.id ?? '';

  const activeBindConnId =
    selectedBindConnId && connectionOptions.some((c) => c.conn.id === selectedBindConnId)
      ? selectedBindConnId
      : defaultUhna3ConnId;

  const activeMaterialStack = useMemo(
    () => params.chipMaterialStack ?? createDefaultChipMaterialStack(),
    [params.chipMaterialStack],
  );

  const simRequirements = useMemo(() => {
    void regVer;
    return analyzeCircuitSimRequirements(circuit, activeMaterialStack, params.wavelengthNm ?? 1550);
  }, [circuit, activeMaterialStack, params.wavelengthNm, regVer]);

  const effectiveSelectedJobIds = useMemo(() => {
    const anyMissing = simRequirements.some((r) => r.status !== 'verified');
    return simRequirements
      .filter((r) => {
        if (r.jobId in jobSelectionOverrides) {
          return jobSelectionOverrides[r.jobId];
        }
        return anyMissing ? r.status !== 'verified' : true;
      })
      .map((r) => r.jobId);
  }, [simRequirements, jobSelectionOverrides]);

  const preSimBundle = useMemo(() => {
    void regVer;
    return generatePreSimPackage(
      circuit,
      activeMaterialStack,
      params,
      effectiveSelectedJobIds,
    );
  }, [circuit, activeMaterialStack, params, effectiveSelectedJobIds, regVer]);

  const gapCurve = useMemo(() => sampleUhna3GapCurve(widthUm), [widthUm]);
  const alignCurve = useMemo(() => sampleUhna3AlignCurve(widthUm), [widthUm]);
  const currentUhna3 = useMemo(
    () =>
      evaluateUhna3Coupling({
        waveguideWidthUm: widthUm,
        dxUm: params.alignmentDxUm,
        dyUm: params.alignmentDyUm,
        gapZUm: params.alignmentGapZUm,
        indexMedium,
        fpBound: 'avg',
      }),
    [widthUm, params.alignmentDxUm, params.alignmentDyUm, params.alignmentGapZUm, indexMedium],
  );

  // Draw selected Compact Model preview plot
  useEffect(() => {
    if (!isOpen || activeTab !== 'import' || !selectedModel) return;
    const canvas = previewCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle dark instrument grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i += 1) {
      const y = (h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(32, y);
      ctx.lineTo(w - 10, y);
      ctx.stroke();
    }

    const padL = 34;
    const padR = 12;
    const padT = 14;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.font = '10px monospace';
    ctx.fillStyle = '#94a3b8';

    if (selectedModel.kind === 's-matrix') {
      const sm = selectedModel as SMatrixCompactModel;
      const pts = sm.samples;
      if (pts.length === 0) return;
      const minLam = pts[0].wavelengthNm;
      const maxLam = Math.max(minLam + 1, pts[pts.length - 1].wavelengthNm);
      const toX = (lam: number) =>
        padL + (pts.length === 1 ? plotW * 0.5 : ((lam - minLam) / (maxLam - minLam)) * plotW);
      const toYDb = (db: number) => padT + (Math.min(0, Math.max(-35, db)) / -35) * plotH;

      const drawCurve = (color: string, fn: (s: (typeof pts)[number]) => number) => {
        ctx.beginPath();
        pts.forEach((s, i) => {
          const x = toX(s.wavelengthNm);
          const y = toYDb(fn(s));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.9;
        ctx.stroke();
      };

      // S21 (cyan), S31 if 3-port (pink), S11 (amber dashed)
      drawCurve('#38bdf8', (s) => 10 * Math.log10(Math.max(1e-4, cAbs2(s.matrix[1]?.[0] ?? { re: 0, im: 0 }))));
      if (sm.portCount >= 3) {
        drawCurve('#f472b6', (s) => 10 * Math.log10(Math.max(1e-4, cAbs2(s.matrix[2]?.[0] ?? { re: 0, im: 0 }))));
      }
      ctx.setLineDash([4, 3]);
      drawCurve('#f59e0b', (s) => 10 * Math.log10(Math.max(1e-4, cAbs2(s.matrix[0]?.[0] ?? { re: 0, im: 0 }))));
      ctx.setLineDash([]);

      ctx.fillText('0 dB', 4, padT + 4);
      ctx.fillText('-35', 6, h - padB);
      ctx.fillText(`${minLam.toFixed(0)} nm`, padL, h - 6);
      ctx.fillText(`${maxLam.toFixed(0)} nm`, w - 52, h - 6);
      ctx.fillStyle = '#38bdf8';
      ctx.fillText('S21', w - 98, 12);
      if (sm.portCount >= 3) {
        ctx.fillStyle = '#f472b6';
        ctx.fillText('S31', w - 68, 12);
      }
      ctx.fillStyle = '#f59e0b';
      ctx.fillText('S11', w - 38, 12);
    } else if (selectedModel.kind === 'far-field') {
      const ff = selectedModel as FarFieldCompactModel;
      ctx.beginPath();
      ff.pattern121.forEach((v, i) => {
        const x = padL + (i / 120) * plotW;
        const y = padT + (1 - Math.max(0, Math.min(1, v))) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = '#ff4d88';
      ctx.lineWidth = 2.0;
      ctx.stroke();

      // -3 dB line
      const y3 = padT + 0.5 * plotH;
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, y3);
      ctx.lineTo(w - padR, y3);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillText('1.0', 8, padT + 4);
      ctx.fillText('0.5', 8, y3 + 3);
      ctx.fillText('-60°', padL, h - 6);
      ctx.fillText('0°', padL + plotW * 0.5 - 6, h - 6);
      ctx.fillText('+60°', w - 34, h - 6);
    } else if (selectedModel.kind === 'mode-fde') {
      const fde = selectedModel as ModeFdeCompactModel;
      const pts = fde.samples;
      if (pts.length === 0) return;
      const minLam = pts[0].wavelengthNm;
      const maxLam = Math.max(minLam + 1, pts[pts.length - 1].wavelengthNm);
      const nVals = pts.map((p) => p.nEff);
      const nMin = Math.min(...nVals) - 0.005;
      const nMax = Math.max(...nVals) + 0.005;

      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = padL + (pts.length === 1 ? plotW * 0.5 : ((p.wavelengthNm - minLam) / (maxLam - minLam)) * plotW);
        const y = padT + (1 - (p.nEff - nMin) / Math.max(1e-4, nMax - nMin)) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 2.0;
      ctx.stroke();

      ctx.fillText(nMax.toFixed(3), 2, padT + 4);
      ctx.fillText(nMin.toFixed(3), 2, h - padB);
      ctx.fillText(`${minLam.toFixed(0)} nm`, padL, h - 6);
      ctx.fillText(`${maxLam.toFixed(0)} nm`, w - 52, h - 6);
      ctx.fillStyle = '#34d399';
      ctx.fillText('n_eff(λ)', w - 62, 12);
    }
  }, [isOpen, activeTab, selectedModel]);

  // Draw Built-in UHNA3 Working Distance Sweep (Gap_z)
  useEffect(() => {
    if (!isOpen || activeTab !== 'uhna3') return;
    const canvas = gapCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const maxLoss = 18;
    const toX = (g: number) => (g / 25) * (w - 20) + 10;
    const toY = (db: number) => h - 14 - (Math.min(maxLoss, db) / maxLoss) * (h - 24);

    ctx.beginPath();
    gapCurve.forEach((pt, i) => {
      const x = toX(pt.gapZUm);
      const y = toY(pt.airMaxDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    for (let i = gapCurve.length - 1; i >= 0; i -= 1) {
      ctx.lineTo(toX(gapCurve[i].gapZUm), toY(gapCurve[i].airMinDb));
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 59, 127, 0.20)';
    ctx.fill();

    ctx.beginPath();
    gapCurve.forEach((pt, i) => {
      const x = toX(pt.gapZUm);
      const y = toY(pt.airAvgDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#ff4d88';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.beginPath();
    gapCurve.forEach((pt, i) => {
      const x = toX(pt.gapZUm);
      const y = toY(pt.gelDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    const cx = toX(params.alignmentGapZUm);
    const cy = toY(currentUhna3.lossDb);
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#fbbf24';
    ctx.fill();
  }, [isOpen, activeTab, gapCurve, params.alignmentGapZUm, currentUhna3.lossDb]);

  // Draw Built-in UHNA3 Alignment Tolerance
  useEffect(() => {
    if (!isOpen || activeTab !== 'uhna3') return;
    const canvas = alignCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const toX = (off: number) => ((off + 2.5) / 5.0) * (w - 20) + 10;
    const toYLoss = (db: number) => h - 14 - (Math.min(12, db) / 12) * (h - 24);
    const toYTe1 = (pct: number) => h - 14 - (Math.min(20, pct) / 20) * (h - 24);

    ctx.beginPath();
    alignCurve.forEach((pt, i) => {
      const x = toX(pt.offsetUm);
      const y = toYLoss(pt.deltaDxDb);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.beginPath();
    alignCurve.forEach((pt, i) => {
      const x = toX(pt.offsetUm);
      const y = toYTe1(pt.te1Pct);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    const cx = toX(params.alignmentDxUm);
    ctx.strokeStyle = 'rgba(255,255,255,0.6)';
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(cx, 6);
    ctx.lineTo(cx, h - 12);
    ctx.stroke();
    ctx.setLineDash([]);
  }, [isOpen, activeTab, alignCurve, params.alignmentDxUm]);

  if (!isOpen) return null;

  const ingestText = (fileName: string, text: string) => {
    const res = parseExternalSimulationFile(fileName, text);
    if (res.ok && res.model) {
      registerExternalCompactModel(res.model);
      setSelectedModelId(res.model.id);
      setUploadStatus({ ok: true, msg: res.summary });

      // Also register in legacy transition registry if CSV or 2-port S-param so connection transitions see it
      if (fileName.toLowerCase().endsWith('.csv')) {
        const legacyCsv = parseGenericLumericalCsv(text, fileName);
        if (legacyCsv) registerLumericalCsv(legacyCsv);
      } else {
        const legacyTbl = parseNumericalFile(fileName, text);
        if (legacyTbl) registerNumericalTable(legacyTbl);
      }
      return;
    }
    setUploadStatus({ ok: false, msg: res.error ?? `Failed to parse "${fileName}".` });
  };

  const readFileAsText = (file: File): Promise<{ name: string; content: string }> =>
    new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => {
        resolve({
          name: file.name,
          content: typeof reader.result === 'string' ? reader.result : '',
        });
      };
      reader.onerror = () => resolve({ name: file.name, content: '' });
      reader.readAsText(file);
    });

  const handleFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;

    const loaded = await Promise.all(files.map(readFileAsText));
    const batch = parseAndAutoMatchBatch(loaded, circuit);

    // Single file with no auto-match target keeps direct immediate ingest behavior
    if (batch.length === 1 && !batch[0].autoMatchTarget) {
      setBatchItems([]);
      ingestText(loaded[0].name, loaded[0].content);
      return;
    }

    // Multi-file drop OR auto-matched SimuView Pre-Sim output -> show batch review & 1-click apply
    setBatchItems(batch);
    const okCount = batch.filter((b) => b.parseResult.ok).length;
    const matchedCount = batch.filter((b) => b.parseResult.ok && b.autoMatchTarget).length;
    setUploadStatus({
      ok: okCount > 0,
      msg: `Parsed ${okCount}/${batch.length} files (${matchedCount} auto-matched to circuit targets). Review below and click Apply.`,
    });
  };

  const handleApplyBatch = () => {
    let registered = 0;
    let bound = 0;
    let lastId: string | null = null;

    for (const item of batchItems) {
      if (!item.parseResult.ok || !item.parseResult.model) continue;
      const model = item.parseResult.model;
      registerExternalCompactModel(model);
      registered += 1;
      lastId = model.id;

      if (item.autoMatchTarget) {
        if (item.autoMatchTarget.targetType === 'node') {
          bindCompactModelToNode(item.autoMatchTarget.targetId, model.id);
          bound += 1;
        } else if (item.autoMatchTarget.targetType === 'transition') {
          bindCompactModelToTransition(
            item.autoMatchTarget.targetId,
            item.autoMatchTarget.connectionEnd ?? 'end',
            model.id,
          );
          bound += 1;
        }
      }
    }

    if (lastId) setSelectedModelId(lastId);
    onApplyExternalBindings?.();
    setBatchItems([]);
    setUploadStatus({
      ok: registered > 0,
      msg: `Applied ${registered} compact model${registered === 1 ? '' : 's'} (${bound} auto-bound to circuit components/links).`,
    });
  };

  const handleBindRole = (role: Exclude<TflnBindingRole, 'none'>, modelId: string | null) => {
    bindCompactModelToTflnRole(role, modelId);
    onApplyExternalBindings?.();
  };

  const handleCopyScript = async (which: 'tidy3d' | 'lumerical') => {
    const text = which === 'tidy3d' ? TIDY3D_EXPORT_PYTHON_SCRIPT : LUMERICAL_EXPORT_LSF_SCRIPT;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedScript(which);
      window.setTimeout(() => setCopiedScript(null), 2000);
    } catch {
      // Fallback download if clipboard blocked in iframe
      triggerTextDownload(
        which === 'tidy3d' ? 'simuview_tidy3d_bridge.py' : 'simuview_lumerical_bridge.lsf',
        text,
        'text/plain',
      );
    }
  };

  const getPreSimPreviewPayload = (): { filename: string; content: string; mime: string } => {
    switch (preSimPreviewTab) {
      case 'manifest':
        return {
          filename: preSimBundle.manifestFilename,
          content: preSimBundle.manifestJson,
          mime: 'application/json',
        };
      case 'tidy3d':
        return {
          filename: preSimBundle.tidy3dFilename,
          content: preSimBundle.tidy3dScript,
          mime: 'text/plain',
        };
      case 'meep':
        return {
          filename: preSimBundle.meepFilename,
          content: preSimBundle.meepScript,
          mime: 'text/plain',
        };
      case 'lsf':
      default:
        return {
          filename: preSimBundle.lsfFilename,
          content: preSimBundle.lsfScript,
          mime: 'text/plain',
        };
    }
  };

  const handleCopyPreSimPreview = async () => {
    const payload = getPreSimPreviewPayload();
    try {
      await navigator.clipboard.writeText(payload.content);
      setCopiedScript('presim');
      window.setTimeout(() => setCopiedScript(null), 2000);
    } catch {
      triggerTextDownload(payload.filename, payload.content, payload.mime);
    }
  };

  return (
    <div
      role="dialog"
      aria-label="External Simulation Data & Co-Simulation Studio"
      className="ext-modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="hud-glass ext-modal-shell">
        {/* Header */}
        <div className="ext-modal-header">
          <div className="ext-modal-title-group">
            <Database size={16} className="hud-accent-cyan" />
            <div>
              <strong style={{ fontSize: 13.5 }}>
                External Simulation Studio (Lumerical · Tidy3D · Touchstone)
              </strong>
              <div className="ext-modal-sub">
                Standardized compact-model parser &amp; Two-Tier Maxwell Co-Simulation bridge
              </div>
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {onRunFullCoSim && (
              <button
                type="button"
                className="hud-cosim-btn is-ready"
                onClick={() => onRunFullCoSim(false)}
              >
                <Zap size={12} />
                <span>Run Full Co-Sim</span>
              </button>
            )}
            <button
              type="button"
              className="hud-icon-btn"
              onClick={onClose}
              aria-label="Close External Simulation Studio"
            >
              <X size={15} />
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="ext-tab-bar" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'import'}
            className={`ext-tab-btn${activeTab === 'import' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('import')}
          >
            <Upload size={13} />
            <span>Import &amp; Bind ({allModels.length})</span>
          </button>
          <button
            type="button"
            role="tab"
            data-testid="ext-tab-presim"
            aria-selected={activeTab === 'presim'}
            className={`ext-tab-btn${activeTab === 'presim' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('presim')}
          >
            <Package size={13} />
            <span>
              Pre-Sim &amp; Manifest ({simRequirements.filter((r) => r.status !== 'verified').length})
            </span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'cosim'}
            className={`ext-tab-btn${activeTab === 'cosim' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('cosim')}
          >
            <Cpu size={13} />
            <span>Co-Sim Pipeline</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'scripts'}
            className={`ext-tab-btn${activeTab === 'scripts' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('scripts')}
          >
            <Code2 size={13} />
            <span>Tidy3D / Lumerical Scripts</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'uhna3'}
            className={`ext-tab-btn${activeTab === 'uhna3' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('uhna3')}
          >
            <Layers size={13} />
            <span>UHNA3 &amp; Lab Exports</span>
          </button>
        </div>

        {/* TAB 1: Universal Import & Binding */}
        {activeTab === 'import' && (
          <div className="ext-tab-body">
            {/* Dropzone + Quick Sample Loaders */}
            <div
              className={`ext-dropzone${isDragOver ? ' is-drag' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragOver(false);
                if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                  void handleFiles(e.dataTransfer.files);
                }
              }}
            >
              <div className="ext-dropzone-left">
                <Upload size={16} className="hud-accent-cyan" />
                <div>
                  <div style={{ fontSize: 12.5, fontWeight: 600 }}>
                    Drop one or multiple Lumerical, Tidy3D, Meep, or Touchstone exports
                  </div>
                  <div className="ext-muted">
                    Auto-parses <code>.dat</code>, <code>.s1p–.s4p</code>, <code>.json</code>, and{' '}
                    <code>.csv/.txt</code> — automatically matches Pre-Sim outputs to circuit nodes
                    &amp; fiber-to-chip links!
                  </div>
                </div>
              </div>
              <div className="ext-dropzone-actions">
                <button
                  type="button"
                  className="hud-icon-btn"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload size={13} />
                  <span>Choose Files</span>
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept=".dat,.s1p,.s2p,.s3p,.s4p,.json,.csv,.txt"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      void handleFiles(e.target.files);
                    }
                    e.target.value = '';
                  }}
                />
              </div>
            </div>

            {/* Multi-File Batch Auto-Match Banner */}
            {batchItems.length > 0 && (
              <div className="presim-batch-list">
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    gap: 8,
                    marginBottom: 6,
                    flexWrap: 'wrap',
                  }}
                >
                  <strong style={{ fontSize: 12 }}>
                    Batch Import Preview ({batchItems.length} file{batchItems.length === 1 ? '' : 's'})
                  </strong>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      type="button"
                      className="ext-mini-btn is-bound"
                      data-testid="ext-apply-batch-btn"
                      onClick={handleApplyBatch}
                    >
                      <CheckCircle2 size={11} /> Apply All Matched Results
                    </button>
                    <button
                      type="button"
                      className="ext-mini-btn"
                      onClick={() => setBatchItems([])}
                    >
                      Dismiss
                    </button>
                  </div>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  {batchItems.map((item, idx) => (
                    <div
                      key={`${item.fileName}-${idx}`}
                      className="hud-mono"
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: 8,
                        fontSize: 11,
                        padding: '4px 6px',
                        borderRadius: 5,
                        background: 'rgba(15, 23, 42, 0.72)',
                      }}
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                        {item.parseResult.ok ? (
                          <CheckCircle2 size={12} style={{ color: '#34d399', flexShrink: 0 }} />
                        ) : (
                          <AlertTriangle size={12} style={{ color: '#f87171', flexShrink: 0 }} />
                        )}
                        <strong style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {item.fileName}
                        </strong>
                        <span className="ext-badge is-kind">{item.parseResult.detectedFormat}</span>
                      </span>
                      <span
                        style={{
                          color: item.matchedLabel
                            ? '#34d399'
                            : item.parseResult.ok
                              ? '#94a3b8'
                              : '#f87171',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {item.parseResult.ok
                          ? item.matchedLabel
                            ? `Auto-matched → ${item.matchedLabel}`
                            : 'Library only (no target tag)'
                          : item.parseResult.error ?? 'Parse failed'}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* 1-Click Benchmark External Datasets */}
            <div className="ext-sample-row">
              <span className="ext-muted" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Sparkles size={12} /> Try real external formats:
              </span>
              <button
                type="button"
                className="ext-sample-btn"
                onClick={() =>
                  ingestText('Lumerical_3D_FDTD_MMI_1x2.dat', createSampleLumerical3dMmiDat())
                }
              >
                + Lumerical 3D MMI (.dat)
              </button>
              <button
                type="button"
                className="ext-sample-btn"
                onClick={() =>
                  ingestText('Tidy3D_3D_Emitter_NTFF.json', createSampleTidy3dEmitterJson())
                }
              >
                + Tidy3D 3D Emitter Far-Field (.json)
              </button>
              <button
                type="button"
                className="ext-sample-btn"
                onClick={() =>
                  ingestText('Tidy3D_TFLN_Hybrid_Mode.csv', createSampleTidy3dTflnModeCsv())
                }
              >
                + Tidy3D TFLN ModeSolver (.csv)
              </button>
            </div>

            {uploadStatus && (
              <div className={`ext-status-banner${uploadStatus.ok ? ' is-ok' : ' is-err'}`}>
                {uploadStatus.ok ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
                <span>{uploadStatus.msg}</span>
              </div>
            )}

            {/* 2-Column Library + Inspector / Binder */}
            <div className="ext-split-grid">
              {/* Left: Model Library */}
              <div className="ext-panel">
                <div className="ext-panel-title">
                  Compact Model Library ({externalModels.length} external · {compiledModels.length}{' '}
                  Maxwell cache)
                </div>
                {allModels.length === 0 ? (
                  <div className="ext-empty">
                    No models loaded yet. Import a Lumerical/Tidy3D file above, load a sample, or
                    click <strong>Sim All</strong> to compile Tier-1 Maxwell models.
                  </div>
                ) : (
                  <div className="ext-model-list">
                    {allModels.map((m) => {
                      const isExt = !m.source.startsWith('simuview-');
                      const isRemovable = externalModelIds.has(m.id);
                      const isSel = selectedModel?.id === m.id;
                      return (
                        <div
                          key={m.id}
                          role="button"
                          tabIndex={0}
                          className={`ext-model-row${isSel ? ' is-selected' : ''}`}
                          onClick={() => setSelectedModelId(m.id)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') setSelectedModelId(m.id);
                          }}
                        >
                          <div style={{ minWidth: 0 }}>
                            <div className="ext-model-name">{m.name}</div>
                            <div className="ext-model-meta hud-mono">
                              <span className={`ext-badge ${isExt ? 'is-ext' : 'is-maxwell'}`}>
                                {m.source.replace('simuview-', '').toUpperCase()}
                              </span>
                              <span className="ext-badge is-kind">{m.kind}</span>
                              <span>
                                {m.wavelengthRangeNm[0].toFixed(0)}–{m.wavelengthRangeNm[1].toFixed(0)} nm
                              </span>
                            </div>
                          </div>
                          {isRemovable && (
                            <button
                              type="button"
                              className="ext-del-btn"
                              title="Remove saved model"
                              onClick={(e) => {
                                e.stopPropagation();
                                deleteExternalCompactModel(m.id);
                              }}
                            >
                              <Trash2 size={12} />
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Right: Preview + QA Diagnostics + Bindings */}
              <div className="ext-panel">
                {selectedModel ? (
                  <>
                    <div className="ext-panel-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span>{selectedModel.name}</span>
                      <div style={{ display: 'flex', gap: 6 }}>
                        {selectedModel.kind === 's-matrix' && (
                          <button
                            type="button"
                            className="ext-mini-btn"
                            onClick={() =>
                              triggerTextDownload(
                                `${selectedModel.name}.s${(selectedModel as SMatrixCompactModel).portCount}p`,
                                exportSMatrixToTouchstone(selectedModel as SMatrixCompactModel),
                                'text/plain',
                              )
                            }
                          >
                            <Download size={11} /> .s{(selectedModel as SMatrixCompactModel).portCount}p
                          </button>
                        )}
                        <button
                          type="button"
                          className="ext-mini-btn"
                          onClick={() =>
                            triggerTextDownload(
                              `${selectedModel.name}.simuview.json`,
                              exportCompactModelToJson(selectedModel),
                              'application/json',
                            )
                          }
                        >
                          <Download size={11} /> .json
                        </button>
                      </div>
                    </div>

                    <div className="ext-muted hud-mono" style={{ marginBottom: 8 }}>
                      {selectedModel.originDetail}
                    </div>

                    {selectedModel.kind !== 'coupling-sweep' && (
                      <canvas
                        ref={previewCanvasRef}
                        width={360}
                        height={130}
                        className="ext-preview-canvas"
                      />
                    )}

                    {/* Physics QA Telemetry Strip */}
                    <div className="ext-qa-grid hud-mono">
                      {selectedModel.diagnostics.lossAt1550Db !== undefined && (
                        <div className="ext-qa-cell">
                          <span>Loss @1550</span>
                          <strong>{selectedModel.diagnostics.lossAt1550Db.toFixed(2)} dB</strong>
                        </div>
                      )}
                      {selectedModel.diagnostics.returnLossAt1550Db !== undefined && (
                        <div className="ext-qa-cell">
                          <span>Return Loss</span>
                          <strong>{selectedModel.diagnostics.returnLossAt1550Db.toFixed(1)} dB</strong>
                        </div>
                      )}
                      {selectedModel.diagnostics.splitImbalanceDb !== undefined && (
                        <div className="ext-qa-cell">
                          <span>Imbalance</span>
                          <strong>{selectedModel.diagnostics.splitImbalanceDb.toFixed(2)} dB</strong>
                        </div>
                      )}
                      {selectedModel.diagnostics.bandwidth3dB !== undefined && (
                        <div className="ext-qa-cell">
                          <span>{selectedModel.kind === 'far-field' ? '3-dB Beamwidth' : '3-dB BW'}</span>
                          <strong>
                            {selectedModel.diagnostics.bandwidth3dB.toFixed(1)}
                            {selectedModel.kind === 'far-field' ? '°' : ' nm'}
                          </strong>
                        </div>
                      )}
                      {selectedModel.diagnostics.maxPassivity !== undefined && (
                        <div className="ext-qa-cell">
                          <span>Passivity Σ|S|²</span>
                          <strong
                            style={{
                              color: selectedModel.diagnostics.isPassive ? '#34d399' : '#fbbf24',
                            }}
                          >
                            {selectedModel.diagnostics.maxPassivity.toFixed(3)}
                          </strong>
                        </div>
                      )}
                      {selectedModel.kind === 'mode-fde' && (selectedModel as ModeFdeCompactModel).eo && (
                        <div className="ext-qa-cell">
                          <span>EO Vπ</span>
                          <strong>
                            {(selectedModel as ModeFdeCompactModel).eo!.vPiVolts.toFixed(2)} V
                          </strong>
                        </div>
                      )}
                    </div>

                    {selectedModel.diagnostics.warnings.map((w, idx) => (
                      <div key={idx} className="ext-warn-line">
                        <AlertTriangle size={12} /> <span>{w}</span>
                      </div>
                    ))}

                    {/* Bind to TFLN 4×4 OPA Architecture Roles */}
                    <div className="ext-bind-section">
                      <div className="ext-panel-title">Bind to TFLN 4×4 OPA Subsystem</div>
                      {TFLN_ROLES.filter((r) => r.accepts === selectedModel.kind).map((r) => {
                        const isBound = tflnBindings[r.role] === selectedModel.id;
                        return (
                          <div key={r.role} className="ext-bind-row">
                            <span>{r.label}</span>
                            <button
                              type="button"
                              className={`ext-mini-btn${isBound ? ' is-bound' : ''}`}
                              onClick={() => handleBindRole(r.role, isBound ? null : selectedModel.id)}
                            >
                              {isBound ? '✓ Bound (Click to Unbind)' : 'Bind to 4×4 OPA'}
                            </button>
                          </div>
                        );
                      })}
                    </div>

                    {/* Bind to Any Optical Circuit Node */}
                    {opticalNodes.length > 0 && (
                      <div className="ext-bind-section">
                        <div className="ext-panel-title">Bind to Any Optical Node</div>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center', marginBottom: 6 }}>
                          <select
                            className="designer-select"
                            style={{ flex: 1, minWidth: 0 }}
                            value={activeBindNodeId}
                            onChange={(e) => setSelectedBindNodeId(e.target.value)}
                          >
                            {opticalNodes.map(({ node, primitiveType }) => {
                              const boundId = getNodeBoundModelId(node.id);
                              const mark = boundId === selectedModel.id ? ' ✓' : '';
                              return (
                                <option key={node.id} value={node.id}>
                                  {node.label?.trim() || node.partNumber} ({primitiveType}){mark}
                                </option>
                              );
                            })}
                          </select>
                          {(() => {
                            const isBound = activeBindNodeId
                              ? getNodeBoundModelId(activeBindNodeId) === selectedModel.id
                              : false;
                            return (
                              <button
                                type="button"
                                className={`ext-mini-btn${isBound ? ' is-bound' : ''}`}
                                disabled={!activeBindNodeId}
                                onClick={() => {
                                  if (!activeBindNodeId) return;
                                  bindCompactModelToNode(
                                    activeBindNodeId,
                                    isBound ? null : selectedModel.id,
                                  );
                                  onApplyExternalBindings?.();
                                }}
                              >
                                {isBound ? '✓ Bound (Unbind)' : 'Bind Node'}
                              </button>
                            );
                          })()}
                        </div>
                        {opticalNodes
                          .filter(({ node }) => getNodeBoundModelId(node.id) === selectedModel.id)
                          .map(({ node, primitiveType }) => (
                            <div key={node.id} className="ext-bind-row">
                              <span>
                                {node.label?.trim() || node.partNumber}{' '}
                                <span className="ext-muted">({primitiveType})</span>
                              </span>
                              <button
                                type="button"
                                className="ext-mini-btn is-bound"
                                onClick={() => {
                                  bindCompactModelToNode(node.id, null);
                                  onApplyExternalBindings?.();
                                }}
                              >
                                ✓ Bound (Unbind)
                              </button>
                            </div>
                          ))}
                      </div>
                    )}

                    {/* Bind to Fiber→Chip / Wire Connection */}
                    {connectionOptions.length > 0 && (
                      <div className="ext-bind-section">
                        <div className="ext-panel-title">Bind to Fiber→Chip / Wire Connection</div>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center', marginBottom: 6 }}>
                          <select
                            className="designer-select"
                            style={{ flex: 1, minWidth: 0 }}
                            value={activeBindConnId}
                            onChange={(e) => setSelectedBindConnId(e.target.value)}
                          >
                            {connectionOptions.map(({ conn, label }) => {
                              const boundId = getTransitionBoundModelId(conn.id, 'end');
                              const mark = boundId === selectedModel.id ? ' ✓' : '';
                              return (
                                <option key={conn.id} value={conn.id}>
                                  {label}
                                  {mark}
                                </option>
                              );
                            })}
                          </select>
                          {(() => {
                            const isBound = activeBindConnId
                              ? getTransitionBoundModelId(activeBindConnId, 'end') === selectedModel.id
                              : false;
                            return (
                              <button
                                type="button"
                                className={`ext-mini-btn${isBound ? ' is-bound' : ''}`}
                                disabled={!activeBindConnId}
                                onClick={() => {
                                  if (!activeBindConnId) return;
                                  if (isBound) {
                                    unbindCompactModelFromTransition(activeBindConnId, 'end');
                                  } else {
                                    bindCompactModelToTransition(activeBindConnId, 'end', selectedModel.id);
                                  }
                                  onApplyExternalBindings?.();
                                }}
                              >
                                {isBound ? '✓ Linked (Unlink)' : 'Bind Link'}
                              </button>
                            );
                          })()}
                        </div>
                        {connectionOptions
                          .filter(({ conn }) => getTransitionBoundModelId(conn.id, 'end') === selectedModel.id)
                          .map(({ conn, label }) => (
                            <div key={conn.id} className="ext-bind-row">
                              <span>{label}</span>
                              <button
                                type="button"
                                className="ext-mini-btn is-bound"
                                onClick={() => {
                                  unbindCompactModelFromTransition(conn.id, 'end');
                                  onApplyExternalBindings?.();
                                }}
                              >
                                ✓ Linked (Unlink)
                              </button>
                            </div>
                          ))}
                      </div>
                    )}
                  </>
                ) : (
                  <div className="ext-empty">Select a compact model to inspect QA &amp; bindings.</div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB: Pre-Sim Package & Manifest Exporter */}
        {activeTab === 'presim' && (
          <div className="ext-tab-body">
            {/* Readiness Checklist */}
            <div className="ext-panel" style={{ marginBottom: 10 }}>
              <div
                className="ext-panel-title"
                style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}
              >
                <span>
                  Circuit Simulation Readiness Checklist ({simRequirements.filter((r) => r.status === 'verified').length}/
                  {simRequirements.length} verified · {effectiveSelectedJobIds.length} selected for export)
                </span>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    type="button"
                    className="ext-mini-btn"
                    onClick={() => {
                      const next: Record<string, boolean> = {};
                      for (const r of simRequirements) next[r.jobId] = r.status !== 'verified';
                      setJobSelectionOverrides(next);
                    }}
                  >
                    Select Missing
                  </button>
                  <button
                    type="button"
                    className="ext-mini-btn"
                    onClick={() => {
                      const next: Record<string, boolean> = {};
                      for (const r of simRequirements) next[r.jobId] = true;
                      setJobSelectionOverrides(next);
                    }}
                  >
                    Select All
                  </button>
                </div>
              </div>

              {simRequirements.length === 0 ? (
                <div className="ext-empty">
                  No optical components or transitions found in the active circuit.
                </div>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table className="presim-table">
                    <thead>
                      <tr>
                        <th style={{ width: 28 }}>Run</th>
                        <th>Component / Interface</th>
                        <th>Solver</th>
                        <th>Status</th>
                        <th>Expected Drop-Back File</th>
                      </tr>
                    </thead>
                    <tbody>
                      {simRequirements.map((req) => {
                        const checked = effectiveSelectedJobIds.includes(req.jobId);
                        return (
                          <tr key={req.jobId}>
                            <td>
                              <input
                                type="checkbox"
                                checked={checked}
                                aria-label={`Include ${req.label} in pre-sim package`}
                                onChange={(e) =>
                                  setJobSelectionOverrides((prev) => ({
                                    ...prev,
                                    [req.jobId]: e.target.checked,
                                  }))
                                }
                              />
                            </td>
                            <td>
                              <div style={{ fontWeight: 600 }}>{req.label}</div>
                              <div className="ext-muted hud-mono" style={{ fontSize: 10 }}>
                                {req.partNumber} · {req.targetType}
                              </div>
                            </td>
                            <td className="hud-mono">
                              <span className="ext-badge is-kind">{req.recommendedSolver}</span>
                            </td>
                            <td>
                              {req.status === 'verified' ? (
                                <span
                                  className="presim-badge-ok"
                                  title={req.boundModelLabel ?? 'Verified compact model bound'}
                                >
                                  Verified
                                </span>
                              ) : (
                                <span className="presim-badge-warn">
                                  {req.status === 'stale' ? 'Stale' : 'Needs Sim'}
                                </span>
                              )}
                            </td>
                            <td className="hud-mono" style={{ fontSize: 10.5, color: '#7dd3fc' }}>
                              {req.expectedOutputFile}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* Download Buttons + Live Code Preview */}
            <div className="ext-panel">
              <div
                className="ext-panel-title"
                style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}
              >
                <span>Turnkey External Pre-Sim Package ({preSimBundle.jobs.length} jobs)</span>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="ext-mini-btn is-bound"
                    onClick={() =>
                      triggerTextDownload(
                        preSimBundle.manifestFilename,
                        preSimBundle.manifestJson,
                        'application/json',
                      )
                    }
                  >
                    <Download size={11} /> Manifest (.json)
                  </button>
                  <button
                    type="button"
                    className="ext-mini-btn is-bound"
                    onClick={() =>
                      triggerTextDownload(
                        preSimBundle.lsfFilename,
                        preSimBundle.lsfScript,
                        'text/plain',
                      )
                    }
                  >
                    <Download size={11} /> Lumerical (.lsf)
                  </button>
                  <button
                    type="button"
                    className="ext-mini-btn is-bound"
                    onClick={() =>
                      triggerTextDownload(
                        preSimBundle.tidy3dFilename,
                        preSimBundle.tidy3dScript,
                        'text/plain',
                      )
                    }
                  >
                    <Download size={11} /> Tidy3D (.py)
                  </button>
                  <button
                    type="button"
                    className="ext-mini-btn is-bound"
                    onClick={() =>
                      triggerTextDownload(
                        preSimBundle.meepFilename,
                        preSimBundle.meepScript,
                        'text/plain',
                      )
                    }
                  >
                    <Download size={11} /> Meep (.py)
                  </button>
                  <button
                    type="button"
                    className="ext-mini-btn"
                    onClick={handleCopyPreSimPreview}
                  >
                    <Copy size={11} /> {copiedScript === 'presim' ? 'Copied!' : 'Copy Script'}
                  </button>
                </div>
              </div>

              <div className="presim-code-tabs" role="tablist">
                {(
                  [
                    { id: 'manifest', label: 'Manifest JSON' },
                    { id: 'lsf', label: 'Lumerical .lsf' },
                    { id: 'tidy3d', label: 'Tidy3D .py' },
                    { id: 'meep', label: 'Meep .py' },
                  ] as Array<{ id: PreSimPreviewTab; label: string }>
                ).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    aria-selected={preSimPreviewTab === t.id}
                    className={`ext-mini-btn${preSimPreviewTab === t.id ? ' is-bound' : ''}`}
                    onClick={() => setPreSimPreviewTab(t.id)}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              <pre className="ext-code-block" style={{ maxHeight: 240 }}>
                {getPreSimPreviewPayload().content}
              </pre>
            </div>
          </div>
        )}

        {/* TAB 2: Co-Simulation Pipeline Report & Cache */}
        {activeTab === 'cosim' && (
          <div className="ext-tab-body">
            <div className="ext-panel">
              <div
                className="ext-panel-title"
                style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
              >
                <span>Two-Tier Co-Simulation Pipeline</span>
                <div style={{ display: 'flex', gap: 8 }}>
                  {onRunFullCoSim && (
                    <button
                      type="button"
                      className="ext-mini-btn is-bound"
                      onClick={() => onRunFullCoSim(true)}
                    >
                      <Zap size={11} /> Force Re-Solve All
                    </button>
                  )}
                  <button
                    type="button"
                    className="ext-mini-btn"
                    onClick={() => clearCompiledCompactCache()}
                  >
                    <Trash2 size={11} /> Clear Maxwell Cache
                  </button>
                </div>
              </div>
              <p className="ext-muted" style={{ margin: '0 0 10px', lineHeight: 1.5 }}>
                <strong>Tier 1 (Web Worker Maxwell Solvers):</strong> Deduplicates identical chip
                geometries by hash and solves 2D FDE + Laplace, 2.5D BPM, and 2D Yee FDTD off the
                UI thread—honoring any pinned Lumerical/Tidy3D imports first.
                <br />
                <strong>Tier 2 (60 fps Optical Bench Solver):</strong> Consumes cached complex
                S-matrices, mode indices, and NTFF emitter patterns alongside Jones/ABCD bench
                optics to update the 3D VRC4 screen, Far-Field Monitor, and Power Meter instantly.
              </p>

              {lastCoSimReport ? (
                <>
                  <div className="ext-qa-grid hud-mono" style={{ marginBottom: 10 }}>
                    <div className="ext-qa-cell">
                      <span>Total Wall Time</span>
                      <strong>{Math.round(lastCoSimReport.totalElapsedMs)} ms</strong>
                    </div>
                    <div className="ext-qa-cell">
                      <span>Maxwell Solved</span>
                      <strong>{lastCoSimReport.solvedCount}</strong>
                    </div>
                    <div className="ext-qa-cell">
                      <span>Cache Hits</span>
                      <strong>{lastCoSimReport.cacheHitCount}</strong>
                    </div>
                    <div className="ext-qa-cell">
                      <span>External Imports</span>
                      <strong>{lastCoSimReport.externalCount}</strong>
                    </div>
                  </div>
                  <div className="ext-stage-table">
                    {lastCoSimReport.stages.map((st, idx) => (
                      <div key={idx} className="ext-stage-row hud-mono">
                        <span
                          className={`ext-badge ${
                            st.source === 'external-import'
                              ? 'is-ext'
                              : st.source === 'cache-hit'
                                ? 'is-kind'
                                : 'is-maxwell'
                          }`}
                        >
                          {st.source}
                        </span>
                        <span className="ext-stage-name">{st.label}</span>
                        <span className="ext-stage-metric">{st.summaryMetric}</span>
                        <span className="ext-muted">{Math.round(st.elapsedMs)} ms</span>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <div className="ext-empty">
                  No full co-simulation run yet in this session. Click{' '}
                  <strong>Run Full Co-Sim</strong> in the top bar to compile all on-chip devices.
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 3: Turnkey Tidy3D Python & Lumerical LSF Bridge Scripts */}
        {activeTab === 'scripts' && (
          <div className="ext-tab-body">
            <div className="ext-split-grid">
              <div className="ext-panel">
                <div
                  className="ext-panel-title"
                  style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <FileCode2 size={13} className="hud-accent-cyan" /> Tidy3D Python Bridge (.py)
                  </span>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      type="button"
                      className="ext-mini-btn"
                      onClick={() => handleCopyScript('tidy3d')}
                    >
                      <Copy size={11} /> {copiedScript === 'tidy3d' ? 'Copied!' : 'Copy'}
                    </button>
                    <button
                      type="button"
                      className="ext-mini-btn"
                      onClick={() =>
                        triggerTextDownload(
                          'simuview_tidy3d_bridge.py',
                          TIDY3D_EXPORT_PYTHON_SCRIPT,
                          'text/plain',
                        )
                      }
                    >
                      <Download size={11} /> .py
                    </button>
                  </div>
                </div>
                <pre className="ext-code-block">{TIDY3D_EXPORT_PYTHON_SCRIPT}</pre>
              </div>

              <div className="ext-panel">
                <div
                  className="ext-panel-title"
                  style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <FileCode2 size={13} className="hud-accent-cyan" /> Lumerical LSF Bridge (.lsf)
                  </span>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      type="button"
                      className="ext-mini-btn"
                      onClick={() => handleCopyScript('lumerical')}
                    >
                      <Copy size={11} /> {copiedScript === 'lumerical' ? 'Copied!' : 'Copy'}
                    </button>
                    <button
                      type="button"
                      className="ext-mini-btn"
                      onClick={() =>
                        triggerTextDownload(
                          'simuview_lumerical_bridge.lsf',
                          LUMERICAL_EXPORT_LSF_SCRIPT,
                          'text/plain',
                        )
                      }
                    >
                      <Download size={11} /> .lsf
                    </button>
                  </div>
                </div>
                <pre className="ext-code-block">{LUMERICAL_EXPORT_LSF_SCRIPT}</pre>
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: Built-in UHNA3 Edge Coupler Curves + Lab BOM/Markdown Exports */}
        {activeTab === 'uhna3' && (
          <div className="ext-tab-body">
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center', marginBottom: 10 }}>
              <button
                type="button"
                className="hud-icon-btn"
                onClick={() =>
                  triggerTextDownload(
                    `${circuit.id}-bom.csv`,
                    generateThorlabsBomCsv(circuit, getCatalogItem),
                    'text/csv',
                  )
                }
              >
                <Download size={13} />
                <span>Thorlabs BOM (.csv)</span>
              </button>
              {solverResult && (
                <button
                  type="button"
                  className="hud-icon-btn"
                  onClick={() =>
                    triggerTextDownload(
                      `${circuit.id}-link-budget.md`,
                      generateLinkBudgetMarkdown(circuit, solverResult),
                      'text/markdown',
                    )
                  }
                >
                  <Download size={13} />
                  <span>Link Budget (.md)</span>
                </button>
              )}
            </div>

            <div className="ext-panel">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <strong style={{ fontSize: 12.5 }}>
                  Built-in Lumerical FDE: UHNA3 → Si₃N₄ Edge Coupler
                </strong>
                <span className="hud-mono" style={{ fontSize: 11.5, color: '#fbbf24' }}>
                  Loss: {currentUhna3.lossDb.toFixed(2)} dB · Overlap: {currentUhna3.overlapPct.toFixed(1)}% · TE1:{' '}
                  {currentUhna3.te1ExcitationPct.toFixed(1)}%
                </span>
              </div>

              <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap', marginBottom: 10, fontSize: 12 }}>
                <label>
                  SiN Width: <strong className="hud-mono">{widthUm.toFixed(1)} µm</strong>
                  <input
                    type="range"
                    min={2.0}
                    max={4.5}
                    step={0.5}
                    value={widthUm}
                    onChange={(e) => setWidthUm(Number(e.target.value))}
                    style={{ marginLeft: 8, verticalAlign: 'middle' }}
                  />
                </label>
                <button
                  type="button"
                  className={`hud-seg-btn${indexMedium === 'air' ? ' is-active' : ''}`}
                  onClick={() => setIndexMedium('air')}
                >
                  Air Gap (FP)
                </button>
                <button
                  type="button"
                  className={`hud-seg-btn${indexMedium === 'gel' ? ' is-active is-cyan' : ''}`}
                  onClick={() => setIndexMedium('gel')}
                >
                  Index Gel
                </button>
                <button
                  type="button"
                  className="hud-icon-btn"
                  onClick={() =>
                    onUpdateParams({ alignmentDxUm: 0, alignmentDyUm: 0, alignmentGapZUm: 0 })
                  }
                >
                  Zero Alignment
                </button>
              </div>

              {/* 1-Click Apply UHNA3 Curve to Fiber→Chip Link */}
              {connectionOptions.length > 0 && (
                <div
                  style={{
                    display: 'flex',
                    gap: 8,
                    alignItems: 'center',
                    flexWrap: 'wrap',
                    padding: '8px 10px',
                    marginBottom: 10,
                    borderRadius: 6,
                    background: 'rgba(15, 23, 42, 0.72)',
                    border: '1px solid rgba(56, 189, 248, 0.28)',
                  }}
                >
                  <select
                    className="designer-select"
                    style={{ flex: 1, minWidth: 180 }}
                    value={activeUhna3ConnId}
                    onChange={(e) => {
                      setUhna3TargetConnId(e.target.value);
                      setUhna3ApplyMsg(null);
                    }}
                  >
                    {connectionOptions.map(({ conn, label }) => (
                      <option key={conn.id} value={conn.id}>
                        {label}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="ext-mini-btn is-bound"
                    disabled={!activeUhna3ConnId}
                    onClick={() => {
                      if (!activeUhna3ConnId) return;
                      const rows = gapCurve.map((pt) => [
                        pt.gapZUm,
                        indexMedium === 'gel' ? pt.gelDb : pt.airAvgDb,
                        pt.airMinDb,
                        pt.airMaxDb,
                      ]);
                      const model: CouplingSweepCompactModel = {
                        id: `uhna3-fde-w${widthUm}-${indexMedium}-${Date.now()}`,
                        name: `UHNA3→SiN w=${widthUm.toFixed(1)}µm (${indexMedium === 'gel' ? 'Gel' : 'Air+FP'})`,
                        kind: 'coupling-sweep',
                        source: 'lumerical',
                        originDetail: `Built-in Lumerical FDE UHNA3 preset (w=${widthUm.toFixed(1)} µm, ${indexMedium}, gap=${params.alignmentGapZUm.toFixed(1)} µm)`,
                        wavelengthRangeNm: [1520, 1580],
                        headers: ['gap_z_um', 'loss_db', 'fp_min_db', 'fp_max_db'],
                        rows,
                        axisColumns: ['gap_z_um'],
                        lossColumns: ['loss_db'],
                        nominalLossDb: currentUhna3.lossDb,
                        diagnostics: {
                          lossAt1550Db: currentUhna3.lossDb,
                          warnings: [],
                        },
                        createdAt: Date.now(),
                      };
                      registerExternalCompactModel(model);
                      bindCompactModelToTransition(activeUhna3ConnId, 'end', model.id);
                      onApplyExternalBindings?.();
                      const connInfo = connectionOptions.find((c) => c.conn.id === activeUhna3ConnId);
                      setUhna3ApplyMsg(
                        `Linked ${model.name} (${currentUhna3.lossDb.toFixed(2)} dB) → ${connInfo?.label ?? activeUhna3ConnId}`,
                      );
                    }}
                  >
                    <Zap size={11} />
                    Apply UHNA3 Curve to Fiber→Chip Link
                  </button>
                  {uhna3ApplyMsg && (
                    <span className="hud-mono" style={{ fontSize: 11, color: '#34d399', width: '100%' }}>
                      ✓ {uhna3ApplyMsg}
                    </span>
                  )}
                </div>
              )}

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                <div>
                  <div className="ext-muted" style={{ marginBottom: 4 }}>
                    Working Distance Sweep (Gap z: 0–25 µm · Pink=Air+FP, Blue=Gel)
                  </div>
                  <canvas
                    ref={gapCanvasRef}
                    width={340}
                    height={140}
                    className="ext-preview-canvas"
                  />
                </div>
                <div>
                  <div className="ext-muted" style={{ marginBottom: 4 }}>
                    Alignment Tolerance z=0 (±2.5 µm · Green=ΔLoss, Amber=TE1 %)
                  </div>
                  <canvas
                    ref={alignCanvasRef}
                    width={340}
                    height={140}
                    className="ext-preview-canvas"
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
