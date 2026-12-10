import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  Copy,
  ExternalLink,
  FlaskConical,
  Link2,
  RotateCcw,
  RotateCw,
  Sliders,
  Trash2,
  Unlink,
  Upload,
} from 'lucide-react';
import {
  getCatalogByCategory,
  getCatalogItem,
  getSwappableParts,
  type ThorlabsCatalogItem,
} from '../catalog';
import { resolveNodePhysics } from '../catalog/skinPresets';
import {
  CONNECTION_MEDIUMS,
  type CircuitConnection,
  type CircuitNode,
  type CompiledCircuitScene,
  type ConnectionMedium,
  type SimuViewCircuit,
} from '../circuit';
import { PRIMITIVE_SPECS } from '../physics/primitives';
import {
  createDefaultAnalyticTransition,
  createDefaultUhna3Transition,
  type TransitionModelMode,
} from '../physics/transitions';
import { generateLsfScript } from '../physics/numerical/lsfGenerator';
import { parseNumericalFile } from '../physics/numerical/sParamParser';
import {
  listNumericalTables,
  registerNumericalTable,
} from '../physics/numerical/numericalTableRegistry';
import type { CanonicalCompactModel } from '../physics/cosim/compactModel';
import {
  bindCompactModelToNode,
  bindCompactModelToTransition,
  getCompactModelById,
  getCompactRegistryVersion,
  getNodeBoundModelId,
  getTransitionBoundModelId,
  listAllCompactModels,
  registerExternalCompactModel,
  resolveActiveNodeCompactModel,
  resolveTransitionCompactModel,
  subscribeCompactModelRegistry,
  unbindCompactModelFromTransition,
  type TransitionEnd,
} from '../physics/cosim/compactModelRegistry';
import { computeNodeGeometryHash } from '../physics/cosim/coSimulationEngine';
import { parseExternalSimulationFile } from '../physics/cosim/universalImporter';
import {
  getMediumColor,
  getMediumLabel,
  getPortColor,
  getPortTypeLabel,
  renderCatalogIconSVG,
} from './symbolRenderer2D';

export interface NodeInspector2DProps {
  circuit: SimuViewCircuit;
  compiled: CompiledCircuitScene;
  selectedNodeId: string | null;
  selectedConnectionId: string | null;
  onUpdateNode: (nodeId: string, patch: Partial<CircuitNode>) => void;
  onSwapNodePart: (nodeId: string, newPartNumber: string) => void;
  onDuplicateNode: (nodeId: string) => void;
  onDeleteNode: (nodeId: string) => void;
  onUpdateConnection: (
    connectionId: string,
    patch: Partial<CircuitConnection>
  ) => void;
  onReverseConnection: (connectionId: string) => void;
  onDeleteConnection: (connectionId: string) => void;
  onUpdateCircuitMeta: (
    patch: Partial<Pick<SimuViewCircuit, 'name' | 'description' | 'breadboardPart'>>
  ) => void;
  onOpenPhysicsLab?: (node: CircuitNode) => void;
  onOpenImportModal?: () => void;
}

function formatModelSourceTag(source: CanonicalCompactModel['source']): string {
  switch (source) {
    case 'simuview-fdtd':
      return 'FDTD';
    case 'simuview-fde':
      return 'FDE';
    case 'simuview-bpm':
      return 'BPM';
    case 'lumerical':
      return 'LUM';
    case 'tidy3d':
      return 'T3D';
    case 'touchstone':
      return 'SNP';
    case 'csv':
      return 'CSV';
    case 'canonical-json':
      return 'SIM';
  }
}

function formatModelOptionLabel(m: CanonicalCompactModel): string {
  const loss =
    m.diagnostics.lossAt1550Db !== undefined
      ? ` · ${m.diagnostics.lossAt1550Db.toFixed(2)} dB`
      : '';
  return `[${formatModelSourceTag(m.source)}] ${m.name} (${m.kind}${loss})`;
}

function formatPower(powerMw: number): string {
  if (!Number.isFinite(powerMw) || powerMw <= 1e-6) return '0.00 mW';
  if (powerMw >= 10) return `${powerMw.toFixed(1)} mW`;
  if (powerMw >= 1) return `${powerMw.toFixed(2)} mW`;
  return `${(powerMw * 1000).toFixed(0)} µW`;
}

function formatDbm(powerMw: number): string {
  if (!Number.isFinite(powerMw) || powerMw <= 1e-6) return '−∞ dBm';
  const dbm = 10 * Math.log10(powerMw);
  return `${dbm >= 0 ? '+' : ''}${dbm.toFixed(1)} dBm`;
}

function normalizeDeg(deg: number): number {
  const wrapped = ((deg % 360) + 360) % 360;
  return Math.round(wrapped * 10) / 10;
}

export const NodeInspector2D: React.FC<NodeInspector2DProps> = ({
  circuit,
  compiled,
  selectedNodeId,
  selectedConnectionId,
  onUpdateNode,
  onSwapNodePart,
  onDuplicateNode,
  onDeleteNode,
  onUpdateConnection,
  onReverseConnection,
  onDeleteConnection,
  onUpdateCircuitMeta,
  onOpenPhysicsLab,
  onOpenImportModal,
}) => {
  const breadboards = useMemo(() => getCatalogByCategory('breadboards'), []);
  const [regVer, setRegVer] = useState(() => getCompactRegistryVersion());
  const [inlineImportMsg, setInlineImportMsg] = useState<string | null>(null);
  const inlineNodeFileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return subscribeCompactModelRegistry(() => {
      setRegVer(getCompactRegistryVersion());
    });
  }, []);

  const allCompactModels = useMemo(() => {
    void regVer;
    return listAllCompactModels();
  }, [regVer]);

  const selectedNode = useMemo(
    () =>
      selectedNodeId
        ? circuit.nodes.find((n) => n.id === selectedNodeId) ?? null
        : null,
    [circuit.nodes, selectedNodeId]
  );

  const selectedItem = useMemo(
    () => (selectedNode ? getCatalogItem(selectedNode.partNumber) ?? null : null),
    [selectedNode]
  );

  const compiledSelectedNode = useMemo(
    () =>
      selectedNodeId
        ? compiled.nodes.find((cn) => cn.node.id === selectedNodeId) ?? null
        : null,
    [compiled.nodes, selectedNodeId]
  );

  const swappableOptions = useMemo<ThorlabsCatalogItem[]>(() => {
    if (!selectedItem) return [];
    const base = getSwappableParts(selectedItem.partNumber);
    const seen = new Set<string>([
      selectedItem.partNumber,
      ...base.map((b) => b.partNumber),
    ]);
    const extras: ThorlabsCatalogItem[] = [];

    // Allow 1-click swapping across all detector-category receivers (PM400 <-> DET01CFC <-> VRC4 <-> CS165MU)
    if (selectedItem.category === 'detectors') {
      for (const det of getCatalogByCategory('detectors')) {
        if (!seen.has(det.partNumber)) {
          seen.add(det.partNumber);
          extras.push(det);
        }
      }
    }

    return [selectedItem, ...base, ...extras];
  }, [selectedItem]);

  const selectedConnection = useMemo(
    () =>
      selectedConnectionId
        ? circuit.connections.find((c) => c.id === selectedConnectionId) ?? null
        : null,
    [circuit.connections, selectedConnectionId]
  );

  const compiledSelectedSegment = useMemo(
    () =>
      selectedConnectionId
        ? compiled.segments.find((s) => s.connectionId === selectedConnectionId) ?? null
        : null,
    [compiled.segments, selectedConnectionId]
  );

  // -------------------------------------------------------------------------
  // 1. Node Inspector View
  // -------------------------------------------------------------------------
  if (selectedNode && selectedItem) {
    const powerMw = compiledSelectedNode?.receivedPowerMw ?? 0;

    return (
      <aside className="designer-inspector" aria-label="Component Inspector">
        <div className="designer-panel-header">
          <span className="designer-panel-title">
            <Sliders size={13} />
            Component Inspector
          </span>
          <span className="designer-count-pill designer-mono">
            {selectedItem.partNumber}
          </span>
        </div>

        <div className="designer-inspector-body">
          {/* Component Hero */}
          <div className="designer-insp-card">
            <div className="designer-insp-hero">
              <div className="designer-card-icon">
                {renderCatalogIconSVG(selectedItem, 32)}
              </div>
              <div style={{ minWidth: 0, flex: 1 }}>
                <div className="designer-insp-title">{selectedItem.shortName}</div>
                <div className="designer-insp-sub">{selectedItem.subcategory}</div>
              </div>
            </div>

            {selectedItem.opticalBehavior !== 'passive-mount' && (
              <div
                className={`designer-power-pill designer-mono${powerMw <= 1e-6 ? ' is-zero' : ''}`}
              >
                <span>
                  {selectedItem.opticalBehavior === 'source'
                    ? 'Emit Power'
                    : 'Optical Power'}
                </span>
                <strong>
                  {formatPower(powerMw)} · {formatDbm(powerMw)}
                </strong>
              </div>
            )}
          </div>

          {/* 1-Click Thorlabs Part Swapper */}
          <div className="designer-insp-card">
            <div className="designer-field">
              <label className="designer-field-label" htmlFor="swap-part-select">
                Swap Thorlabs Part
              </label>
              <select
                id="swap-part-select"
                className="designer-select"
                value={selectedNode.partNumber}
                onChange={(e) => onSwapNodePart(selectedNode.id, e.target.value)}
                disabled={swappableOptions.length <= 1}
              >
                {swappableOptions.map((opt) => (
                  <option key={opt.partNumber} value={opt.partNumber}>
                    {opt.partNumber} — {opt.shortName}
                  </option>
                ))}
              </select>
            </div>

            <div className="designer-field">
              <label className="designer-field-label" htmlFor="node-label-input">
                Custom Label
              </label>
              <input
                id="node-label-input"
                type="text"
                className="designer-input"
                value={selectedNode.label ?? ''}
                placeholder={selectedItem.shortName}
                onChange={(e) =>
                  onUpdateNode(selectedNode.id, { label: e.target.value })
                }
              />
            </div>
          </div>

          {/* Transform (X, Z, Rotation) */}
          <div className="designer-insp-card">
            <div className="designer-grid-2">
              <div className="designer-field">
                <label className="designer-field-label" htmlFor="node-x-input">
                  X (mm)
                </label>
                <input
                  id="node-x-input"
                  type="number"
                  step={1}
                  className="designer-input designer-mono"
                  value={Math.round(selectedNode.positionMm.x * 10) / 10}
                  onChange={(e) => {
                    const val = parseFloat(e.target.value);
                    if (Number.isFinite(val)) {
                      onUpdateNode(selectedNode.id, {
                        positionMm: { ...selectedNode.positionMm, x: val },
                      });
                    }
                  }}
                />
              </div>
              <div className="designer-field">
                <label className="designer-field-label" htmlFor="node-z-input">
                  Z (mm)
                </label>
                <input
                  id="node-z-input"
                  type="number"
                  step={1}
                  className="designer-input designer-mono"
                  value={Math.round(selectedNode.positionMm.z * 10) / 10}
                  onChange={(e) => {
                    const val = parseFloat(e.target.value);
                    if (Number.isFinite(val)) {
                      onUpdateNode(selectedNode.id, {
                        positionMm: { ...selectedNode.positionMm, z: val },
                      });
                    }
                  }}
                />
              </div>
            </div>

            <div className="designer-field">
              <label className="designer-field-label" htmlFor="node-rot-input">
                <RotateCw size={10} style={{ verticalAlign: '-1px', marginRight: 4 }} />
                Rotation (°)
              </label>
              <input
                id="node-rot-input"
                type="number"
                step={5}
                className="designer-input designer-mono"
                value={Math.round(selectedNode.rotationDeg * 10) / 10}
                onChange={(e) => {
                  const val = parseFloat(e.target.value);
                  if (Number.isFinite(val)) {
                    onUpdateNode(selectedNode.id, {
                      rotationDeg: normalizeDeg(val),
                    });
                  }
                }}
              />
            </div>

            <div className="designer-rot-row">
              {[-90, -45, 45, 90].map((delta) => (
                <button
                  key={delta}
                  type="button"
                  className="designer-rot-btn"
                  onClick={() =>
                    onUpdateNode(selectedNode.id, {
                      rotationDeg: normalizeDeg(selectedNode.rotationDeg + delta),
                    })
                  }
                >
                  {delta > 0 ? `+${delta}°` : `${delta}°`}
                </button>
              ))}
            </div>
          </div>

          {/* Optical Ports Summary */}
          {selectedItem.ports.length > 0 && (
            <div className="designer-insp-card">
              <span className="designer-field-label">
                Optical Ports ({selectedItem.ports.length})
              </span>
              <div className="designer-port-list">
                {selectedItem.ports.map((port) => {
                  const wired = circuit.connections.some(
                    (c) =>
                      (c.fromNodeId === selectedNode.id && c.fromPortId === port.id) ||
                      (c.toNodeId === selectedNode.id && c.toPortId === port.id)
                  );
                  return (
                    <div key={port.id} className="designer-port-row">
                      <div className="designer-port-row-left">
                        <span
                          className="designer-card-dot"
                          style={{ background: getPortColor(port.type) }}
                        />
                        <span className="designer-port-name" title={port.label}>
                          {port.id}
                        </span>
                      </div>
                      <span className="designer-port-type designer-mono">
                        {getPortTypeLabel(port.type)}
                        {wired ? ' · Wired' : ''}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Generic / Custom Component Parameters Editor */}
          {selectedItem.paramSpecs && selectedItem.paramSpecs.length > 0 && (() => {
            const specs = selectedItem.paramSpecs;
            const handleResetDefaults = () => {
              const resetParams: Record<string, number | string | boolean> = {
                ...(selectedNode.params ?? {}),
              };
              const resetPhysics: Record<string, number | string | boolean> = {
                ...(selectedNode.physics ?? {}),
              };
              for (const s of specs) {
                resetParams[s.key] = s.defaultValue;
                resetPhysics[s.key] = s.defaultValue;
              }
              onUpdateNode(selectedNode.id, {
                params: resetParams,
                physics: resetPhysics,
              });
            };

            return (
              <div className="designer-insp-card dsg-param-specs-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                  <span className="designer-field-label" style={{ marginBottom: 0 }}>
                    Component Parameters (Customizable)
                  </span>
                  <button
                    type="button"
                    className="dsg-vendor-toggle"
                    onClick={handleResetDefaults}
                    title="Reset all parameters to default values"
                  >
                    <RotateCcw size={10} />
                    Reset Defaults
                  </button>
                </div>

                {specs.map((spec) => {
                  const rawParam = selectedNode.params?.[spec.key];
                  const rawPhys = selectedNode.physics?.[spec.key];
                  const val =
                    typeof rawParam === 'number' && Number.isFinite(rawParam)
                      ? rawParam
                      : typeof rawPhys === 'number' && Number.isFinite(rawPhys)
                        ? rawPhys
                        : spec.defaultValue;

                  const updateVal = (num: number) => {
                    if (!Number.isFinite(num)) return;
                    onUpdateNode(selectedNode.id, {
                      params: { ...(selectedNode.params ?? {}), [spec.key]: num },
                      physics: { ...(selectedNode.physics ?? {}), [spec.key]: num },
                    });
                  };

                  return (
                    <div key={spec.key} className="dsg-param-spec-row" title={spec.description}>
                      <div className="dsg-param-spec-head">
                        <span className="dsg-param-spec-label">{spec.label}</span>
                        <div className="dsg-param-spec-input-wrap">
                          <input
                            type="number"
                            className="dsg-param-num-input designer-mono"
                            min={spec.min}
                            max={spec.max}
                            step={spec.step}
                            value={val}
                            aria-label={spec.label}
                            onChange={(e) => {
                              const parsed = parseFloat(e.target.value);
                              if (Number.isFinite(parsed)) updateVal(parsed);
                            }}
                          />
                          {spec.unit && (
                            <span className="dsg-param-spec-unit designer-mono">{spec.unit}</span>
                          )}
                        </div>
                      </div>
                      <input
                        type="range"
                        min={spec.min}
                        max={spec.max}
                        step={spec.step}
                        value={Math.min(spec.max, Math.max(spec.min, val))}
                        onChange={(e) => {
                          const parsed = parseFloat(e.target.value);
                          if (Number.isFinite(parsed)) updateVal(parsed);
                        }}
                      />
                    </div>
                  );
                })}

                {onOpenPhysicsLab && selectedItem.opticalBehavior !== 'passive-mount' && (
                  <button
                    type="button"
                    className="designer-btn is-primary"
                    style={{ width: '100%', marginTop: 4 }}
                    onClick={() => onOpenPhysicsLab(selectedNode)}
                  >
                    <FlaskConical size={12} />
                    Simulate in Physics Lab
                  </button>
                )}
              </div>
            );
          })()}

          {/* Physics Source / Simulation Link (ALL Optical Nodes) */}
          {selectedItem.opticalBehavior !== 'passive-mount' && (() => {
            const resolved = resolveNodePhysics(selectedNode, selectedItem);
            const hash = computeNodeGeometryHash(
              selectedNode,
              resolved.primitiveType,
              resolved.physics,
              { wavelengthNm: 1550 },
            );
            const active = resolveActiveNodeCompactModel(selectedNode.id, hash);
            const boundId = getNodeBoundModelId(selectedNode.id) ?? '';
            const boundModel = boundId ? getCompactModelById(boundId) : undefined;
            const badgeText = boundModel
              ? boundModel.source.startsWith('simuview-')
                ? 'Sim-Linked'
                : 'External'
              : active.backing === 'maxwell-cached'
                ? 'Maxwell'
                : active.backing === 'stale'
                  ? 'Stale'
                  : 'Analytic';
            const badgeColor = boundModel
              ? boundModel.source.startsWith('simuview-')
                ? '#34d399'
                : '#38bdf8'
              : active.backing === 'maxwell-cached'
                ? '#34d399'
                : active.backing === 'stale'
                  ? '#fbbf24'
                  : '#94a3b8';

            return (
              <div className="designer-insp-card dsg-backing-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <span className="designer-field-label" style={{ marginBottom: 0 }}>
                    Physics Source / Simulation Link
                  </span>
                  <span
                    className="designer-mono"
                    style={{
                      fontSize: 10.5,
                      fontWeight: 700,
                      color: badgeColor,
                      padding: '1px 6px',
                      borderRadius: 4,
                      background: 'rgba(15, 23, 42, 0.85)',
                      border: `1px solid ${badgeColor}55`,
                    }}
                  >
                    {badgeText}
                  </span>
                </div>

                <div className="designer-field" style={{ marginBottom: 6 }}>
                  <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
                    <select
                      className="designer-select"
                      style={{ flex: 1, minWidth: 0 }}
                      value={boundId}
                      onChange={(e) => {
                        bindCompactModelToNode(
                          selectedNode.id,
                          e.target.value ? e.target.value : null,
                        );
                        setInlineImportMsg(null);
                      }}
                    >
                      <option value="">
                        {allCompactModels.length === 0
                          ? 'Auto (Analytic) — No saved simulations yet'
                          : 'Auto (Maxwell Co-Sim / Analytic)'}
                      </option>
                      {allCompactModels.map((m) => (
                        <option key={m.id} value={m.id}>
                          {formatModelOptionLabel(m)}
                        </option>
                      ))}
                    </select>
                    {boundId && (
                      <button
                        type="button"
                        className="designer-btn"
                        style={{ padding: '4px 7px', flexShrink: 0 }}
                        title="Unlink simulation model"
                        onClick={() => {
                          bindCompactModelToNode(selectedNode.id, null);
                          setInlineImportMsg(null);
                        }}
                      >
                        <Unlink size={12} />
                      </button>
                    )}
                  </div>
                </div>

                {boundModel && (
                  <div
                    className="designer-insp-sub designer-mono"
                    style={{ fontSize: 10.5, marginBottom: 6, color: '#cbd5e1' }}
                  >
                    Active: {boundModel.name}
                    {boundModel.diagnostics.lossAt1550Db !== undefined
                      ? ` · ${boundModel.diagnostics.lossAt1550Db.toFixed(2)} dB`
                      : ''}
                  </div>
                )}

                {inlineImportMsg && (
                  <div
                    className="designer-insp-sub"
                    style={{ fontSize: 10.5, marginBottom: 6, color: '#38bdf8' }}
                  >
                    {inlineImportMsg}
                  </div>
                )}

                <div className="dsg-backing-actions">
                  {onOpenPhysicsLab && (
                    <button
                      type="button"
                      className="designer-btn is-primary"
                      onClick={() => onOpenPhysicsLab(selectedNode)}
                    >
                      <FlaskConical size={12} />
                      Simulate in Physics Lab
                    </button>
                  )}
                  <button
                    type="button"
                    className="designer-btn"
                    onClick={() => {
                      if (onOpenImportModal) {
                        onOpenImportModal();
                      } else {
                        inlineNodeFileRef.current?.click();
                      }
                    }}
                  >
                    <Upload size={12} />
                    Import File
                  </button>
                  <input
                    ref={inlineNodeFileRef}
                    type="file"
                    accept=".dat,.s1p,.s2p,.s3p,.s4p,.json,.csv,.txt"
                    style={{ display: 'none' }}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      const reader = new FileReader();
                      reader.onload = () => {
                        const txt = typeof reader.result === 'string' ? reader.result : '';
                        const parsed = parseExternalSimulationFile(file.name, txt);
                        if (parsed.ok && parsed.model) {
                          registerExternalCompactModel(parsed.model);
                          bindCompactModelToNode(selectedNode.id, parsed.model.id);
                          setInlineImportMsg(`Linked "${parsed.model.name}"`);
                        } else {
                          setInlineImportMsg(parsed.error ?? `Could not parse ${file.name}`);
                        }
                      };
                      reader.readAsText(file);
                      e.target.value = '';
                    }}
                  />
                </div>
              </div>
            );
          })()}

          {/* Physics Primitive Parameters & LSF Export */}
          {(() => {
            const resolved = resolveNodePhysics(selectedNode, selectedItem);
            const spec = PRIMITIVE_SPECS[resolved.primitiveType];
            const hasCustomSpecs = Boolean(selectedItem.paramSpecs && selectedItem.paramSpecs.length > 0);
            if (!spec || spec.parameters.length === 0) return null;
            return (
              <div className="designer-insp-card">
                <span className="designer-field-label">
                  {hasCustomSpecs ? `Lumerical Export (${spec.title})` : `Physics (${spec.title})`}
                </span>
                {!hasCustomSpecs && spec.parameters.map((p) => {
                  const val =
                    typeof resolved.physics[p.key] === 'number'
                      ? (resolved.physics[p.key] as number)
                      : p.defaultValue;
                  return (
                    <div key={p.key} className="designer-field">
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
                        <span>{p.label}</span>
                        <span className="designer-mono">
                          {val} {p.unit}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={p.min}
                        max={p.max}
                        step={p.step}
                        value={Math.min(p.max, Math.max(p.min, val))}
                        onChange={(e) => {
                          const num = parseFloat(e.target.value);
                          if (Number.isFinite(num)) {
                            onUpdateNode(selectedNode.id, {
                              params: { ...(selectedNode.params ?? {}), [p.key]: num },
                              physics: { ...(selectedNode.physics ?? {}), [p.key]: num },
                            });
                          }
                        }}
                      />
                    </div>
                  );
                })}
                <button
                  type="button"
                  className="designer-btn"
                  style={{ width: '100%', marginTop: 6 }}
                  onClick={() => {
                    const { filename, content } = generateLsfScript(
                      resolved.primitiveType,
                      selectedNode
                    );
                    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = filename;
                    a.click();
                    setTimeout(() => URL.revokeObjectURL(url), 1000);
                  }}
                >
                  Export Lumerical .lsf
                </button>
              </div>
            );
          })()}

          {/* Description & External Thorlabs Link */}
          <div className="designer-insp-card">
            <span className="designer-field-label">Hardware Specs</span>
            <div className="designer-insp-sub" style={{ lineHeight: 1.45 }}>
              {selectedItem.description}
            </div>
            <div className="designer-insp-sub designer-mono">
              Footprint: {selectedItem.footprintMm.width} ×{' '}
              {selectedItem.footprintMm.depth} × {selectedItem.footprintMm.height} mm
            </div>
            <a
              href={selectedItem.thorlabsUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="designer-ext-link"
            >
              Thorlabs {selectedItem.partNumber}
              <ExternalLink size={12} />
            </a>
          </div>

          {/* Actions */}
          <div className="designer-grid-2">
            <button
              type="button"
              className="designer-btn"
              onClick={() => onDuplicateNode(selectedNode.id)}
            >
              <Copy size={13} />
              Duplicate
            </button>
            <button
              type="button"
              className="designer-btn is-danger"
              onClick={() => onDeleteNode(selectedNode.id)}
            >
              <Trash2 size={13} />
              Delete
            </button>
          </div>
        </div>
      </aside>
    );
  }

  // -------------------------------------------------------------------------
  // 2. Wire / Connection Inspector View
  // -------------------------------------------------------------------------
  if (selectedConnection) {
    const fromNode = circuit.nodes.find((n) => n.id === selectedConnection.fromNodeId);
    const toNode = circuit.nodes.find((n) => n.id === selectedConnection.toNodeId);
    const segPowerMw = compiledSelectedSegment?.powerMw ?? 0;

    return (
      <aside className="designer-inspector" aria-label="Optical Link Inspector">
        <div className="designer-panel-header">
          <span className="designer-panel-title">
            <Link2 size={13} />
            Optical Link
          </span>
          <span className="designer-count-pill designer-mono">Wire</span>
        </div>

        <div className="designer-inspector-body">
          <div className="designer-insp-card">
            <span className="designer-field-label">Endpoints</span>
            <div className="designer-port-list">
              <div className="designer-port-row">
                <span className="designer-port-name">
                  {fromNode?.label || fromNode?.partNumber || selectedConnection.fromNodeId}
                </span>
                <span className="designer-port-type designer-mono">
                  .{selectedConnection.fromPortId}
                </span>
              </div>
              <div className="designer-port-row">
                <span className="designer-port-name">
                  {toNode?.label || toNode?.partNumber || selectedConnection.toNodeId}
                </span>
                <span className="designer-port-type designer-mono">
                  .{selectedConnection.toPortId}
                </span>
              </div>
            </div>

            <div
              className={`designer-power-pill designer-mono${segPowerMw <= 1e-6 ? ' is-zero' : ''}`}
            >
              <span>Branch Power</span>
              <strong>
                {formatPower(segPowerMw)} · {formatDbm(segPowerMw)}
              </strong>
            </div>
          </div>

          <div className="designer-insp-card">
            <span className="designer-field-label">Transmission Medium</span>
            <div className="designer-medium-list">
              {CONNECTION_MEDIUMS.map((medium: ConnectionMedium) => (
                <button
                  key={medium}
                  type="button"
                  className={`designer-medium-btn${selectedConnection.medium === medium ? ' is-active' : ''}`}
                  onClick={() =>
                    onUpdateConnection(selectedConnection.id, { medium })
                  }
                >
                  <span
                    className="designer-card-dot"
                    style={{ background: getMediumColor(medium) }}
                  />
                  <span>{getMediumLabel(medium)}</span>
                </button>
              ))}
            </div>
          </div>

          {(['end', 'start'] as TransitionEnd[]).map((end) => {
            const isEntry = end === 'end';
            const transField = isEntry ? 'transitionEnd' : 'transitionStart';
            const transModel = isEntry
              ? selectedConnection.transitionEnd
              : selectedConnection.transitionStart;
            const boundModelId = getTransitionBoundModelId(selectedConnection.id, end) ?? '';
            const boundModel = resolveTransitionCompactModel(selectedConnection.id, end);
            const endpointLabel = isEntry
              ? `Entry → ${toNode?.label || toNode?.partNumber || selectedConnection.toNodeId}`
              : `Exit ${fromNode?.label || fromNode?.partNumber || selectedConnection.fromNodeId} →`;
            const badgeText = boundModel
              ? boundModel.source.startsWith('simuview-')
                ? 'Sim-Linked'
                : 'External'
              : 'Fallback';
            const badgeColor = boundModel
              ? boundModel.source.startsWith('simuview-')
                ? '#34d399'
                : '#38bdf8'
              : '#94a3b8';

            return (
              <div key={end} className="designer-insp-card dsg-backing-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <span className="designer-field-label" style={{ marginBottom: 0 }}>
                    {isEntry ? 'Target Entry Interface' : 'Source Exit Interface'}
                  </span>
                  <span
                    className="designer-mono"
                    style={{
                      fontSize: 10,
                      fontWeight: 700,
                      color: badgeColor,
                      padding: '1px 6px',
                      borderRadius: 4,
                      background: 'rgba(15, 23, 42, 0.85)',
                      border: `1px solid ${badgeColor}55`,
                    }}
                  >
                    {badgeText}
                  </span>
                </div>
                <div className="designer-insp-sub" style={{ marginBottom: 6, fontSize: 11 }}>
                  {endpointLabel}
                </div>

                {/* Unified Linked Simulation Model Dropdown */}
                <div className="designer-field" style={{ marginBottom: 8 }}>
                  <label className="designer-field-label">Linked Simulation Model</label>
                  <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
                    <select
                      className="designer-select"
                      style={{ flex: 1, minWidth: 0 }}
                      value={boundModelId}
                      onChange={(e) => {
                        const val = e.target.value;
                        if (val) {
                          bindCompactModelToTransition(selectedConnection.id, end, val);
                        } else {
                          unbindCompactModelFromTransition(selectedConnection.id, end);
                        }
                      }}
                    >
                      <option value="">
                        {allCompactModels.length === 0
                          ? 'None — Use fallback coupling model'
                          : 'None (Use fallback coupling model)'}
                      </option>
                      {allCompactModels.map((m) => (
                        <option key={m.id} value={m.id}>
                          {formatModelOptionLabel(m)}
                        </option>
                      ))}
                    </select>
                    {boundModelId && (
                      <button
                        type="button"
                        className="designer-btn"
                        style={{ padding: '4px 7px', flexShrink: 0 }}
                        title="Unlink simulation model"
                        onClick={() => unbindCompactModelFromTransition(selectedConnection.id, end)}
                      >
                        <Unlink size={12} />
                      </button>
                    )}
                  </div>
                </div>

                {/* Fallback Coupling Model */}
                <div style={{ opacity: boundModel ? 0.55 : 1 }}>
                  <span className="designer-field-label" style={{ display: 'block', marginBottom: 2 }}>
                    Transition Model (Coupling)
                  </span>
                  <div className="designer-insp-sub" style={{ fontSize: 10, marginBottom: 5 }}>
                    Fallback when no simulation model is linked
                  </div>
                  <select
                    className="designer-select"
                    value={transModel?.mode ?? 'analytic'}
                    onChange={(e) => {
                      const mode = e.target.value as TransitionModelMode;
                      if (mode === 'numerical-table') {
                        onUpdateConnection(selectedConnection.id, {
                          [transField]: createDefaultUhna3Transition(3.5),
                        });
                      } else if (mode === 'manual') {
                        onUpdateConnection(selectedConnection.id, {
                          [transField]: {
                            mode: 'manual',
                            manual: { insertionLossDb: 1.5, returnLossDb: 45 },
                          },
                        });
                      } else {
                        onUpdateConnection(selectedConnection.id, {
                          [transField]: createDefaultAnalyticTransition(1.46, true),
                        });
                      }
                    }}
                  >
                    <option value="analytic">Analytic Gaussian + Fresnel</option>
                    <option value="numerical-table">Numerical Table (Lumerical)</option>
                    <option value="manual">Manual Override (dB)</option>
                  </select>

                  {transModel?.mode === 'numerical-table' && (
                    <div style={{ marginTop: 8 }}>
                      <label className="designer-field-label">Lookup Table</label>
                      <select
                        className="designer-select"
                        value={transModel.numerical?.tableId ?? ''}
                        onChange={(e) =>
                          onUpdateConnection(selectedConnection.id, {
                            [transField]: {
                              ...transModel,
                              numerical: {
                                ...transModel.numerical!,
                                tableId: e.target.value,
                              },
                            },
                          })
                        }
                      >
                        {listNumericalTables().map((t) => (
                          <option key={t.id} value={t.id}>
                            {t.name}
                          </option>
                        ))}
                      </select>
                      <label className="designer-field-label" style={{ marginTop: 6 }}>
                        Import .dat / .s2p / .csv
                      </label>
                      <input
                        type="file"
                        accept=".dat,.s1p,.s2p,.s4p,.csv"
                        style={{ fontSize: 11, width: '100%' }}
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          const reader = new FileReader();
                          reader.onload = () => {
                            const txt = typeof reader.result === 'string' ? reader.result : '';
                            const parsed = parseNumericalFile(file.name, txt);
                            if (parsed) {
                              registerNumericalTable(parsed);
                              onUpdateConnection(selectedConnection.id, {
                                [transField]: {
                                  mode: 'numerical-table',
                                  numerical: {
                                    ...(transModel.numerical ??
                                      createDefaultUhna3Transition(3.5).numerical!),
                                    tableId: parsed.id,
                                  },
                                },
                              });
                            }
                          };
                          reader.readAsText(file);
                        }}
                      />
                    </div>
                  )}

                  {transModel?.mode === 'manual' && (
                    <div className="designer-field" style={{ marginTop: 8 }}>
                      <label className="designer-field-label">Insertion Loss (dB)</label>
                      <input
                        type="number"
                        step={0.1}
                        min={0}
                        max={40}
                        className="designer-input designer-mono"
                        value={transModel.manual?.insertionLossDb ?? 1.5}
                        onChange={(e) => {
                          const val = parseFloat(e.target.value);
                          if (Number.isFinite(val)) {
                            onUpdateConnection(selectedConnection.id, {
                              [transField]: {
                                mode: 'manual',
                                manual: {
                                  insertionLossDb: Math.max(0, val),
                                  returnLossDb: transModel.manual?.returnLossDb ?? 45,
                                },
                              },
                            });
                          }
                        }}
                      />
                    </div>
                  )}
                </div>
              </div>
            );
          })}

          <div className="designer-grid-2">
            <button
              type="button"
              className="designer-btn"
              onClick={() => onReverseConnection(selectedConnection.id)}
              title="Swap wire endpoints"
            >
              <ArrowLeftRight size={13} />
              Reverse
            </button>
            <button
              type="button"
              className="designer-btn is-danger"
              onClick={() => onDeleteConnection(selectedConnection.id)}
            >
              <Trash2 size={13} />
              Delete Wire
            </button>
          </div>
        </div>
      </aside>
    );
  }

  // -------------------------------------------------------------------------
  // 3. Circuit Overview Inspector (Nothing Selected)
  // -------------------------------------------------------------------------
  return (
    <aside className="designer-inspector" aria-label="Circuit Inspector">
      <div className="designer-panel-header">
        <span className="designer-panel-title">
          <Sliders size={13} />
          Bench Inspector
        </span>
        <span className="designer-count-pill designer-mono">
          {compiled.breadboard.partNumber}
        </span>
      </div>

      <div className="designer-inspector-body">
        <div className="designer-insp-card">
          <div className="designer-field">
            <label className="designer-field-label" htmlFor="circuit-name-input">
              Circuit Name
            </label>
            <input
              id="circuit-name-input"
              type="text"
              className="designer-input"
              value={circuit.name}
              onChange={(e) => onUpdateCircuitMeta({ name: e.target.value })}
            />
          </div>

          <div className="designer-field">
            <label className="designer-field-label" htmlFor="circuit-bb-select">
              Optical Breadboard
            </label>
            <select
              id="circuit-bb-select"
              className="designer-select"
              value={circuit.breadboardPart}
              onChange={(e) =>
                onUpdateCircuitMeta({ breadboardPart: e.target.value })
              }
            >
              {breadboards.map((bb) => (
                <option key={bb.partNumber} value={bb.partNumber}>
                  {bb.partNumber} — {bb.footprintMm.width}×{bb.footprintMm.depth} mm
                </option>
              ))}
            </select>
          </div>

          <div className="designer-field">
            <label className="designer-field-label" htmlFor="circuit-desc-input">
              Notes
            </label>
            <textarea
              id="circuit-desc-input"
              className="designer-textarea"
              value={circuit.description}
              onChange={(e) =>
                onUpdateCircuitMeta({ description: e.target.value })
              }
              placeholder="Bench configuration notes..."
            />
          </div>
        </div>

        {/* Live Telemetry & Graph Stats */}
        <div className="designer-insp-card">
          <span className="designer-field-label">Live Bench Summary</span>
          <div className="designer-stat-grid">
            <div className="designer-stat-box">
              <span className="designer-stat-key">Components</span>
              <span className="designer-stat-val designer-mono">
                {circuit.nodes.length}
              </span>
            </div>
            <div className="designer-stat-box">
              <span className="designer-stat-key">Optical Links</span>
              <span className="designer-stat-val designer-mono">
                {circuit.connections.length}
              </span>
            </div>
            <div className="designer-stat-box">
              <span className="designer-stat-key">Beam Axis</span>
              <span className="designer-stat-val designer-mono">
                {circuit.opticalAxisHeightMm} mm
              </span>
            </div>
            <div className="designer-stat-box">
              <span className="designer-stat-key">Detected</span>
              <span
                className="designer-stat-val designer-mono"
                style={{
                  color: compiled.detectedPowerMw > 0 ? '#34d399' : '#94a3b8',
                }}
              >
                {formatPower(compiled.detectedPowerMw)}
              </span>
            </div>
          </div>
        </div>

        {/* Compiler Warnings */}
        <div className="designer-insp-card">
          <span className="designer-field-label">Compiler Validation</span>
          {compiled.warnings.length === 0 ? (
            <div className="designer-ok-banner">
              <CheckCircle2 size={14} style={{ flexShrink: 0 }} />
              <span>Optical graph valid &amp; ready for 3D SimuView.</span>
            </div>
          ) : (
            <div className="designer-warning-list">
              {compiled.warnings.map((warn, idx) => (
                <div key={idx} className="designer-warning-item">
                  <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 1 }} />
                  <span>{warn}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Shortcuts Reference */}
        <div className="designer-insp-card">
          <span className="designer-field-label">Shortcuts</span>
          <div className="designer-kbd-grid">
            <div className="designer-kbd-row">
              <span>Rotate part ±45°</span>
              <span>
                <kbd className="designer-kbd">R</kbd> /{' '}
                <kbd className="designer-kbd">⇧R</kbd>
              </span>
            </div>
            <div className="designer-kbd-row">
              <span>Delete selected</span>
              <kbd className="designer-kbd">Del</kbd>
            </div>
            <div className="designer-kbd-row">
              <span>Undo / Redo</span>
              <span>
                <kbd className="designer-kbd">Ctrl+Z</kbd> /{' '}
                <kbd className="designer-kbd">Y</kbd>
              </span>
            </div>
            <div className="designer-kbd-row">
              <span>Wire ports</span>
              <kbd className="designer-kbd">Click Port</kbd>
            </div>
            <div className="designer-kbd-row">
              <span>Pan / Zoom</span>
              <kbd className="designer-kbd">Drag / Wheel</kbd>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
};
