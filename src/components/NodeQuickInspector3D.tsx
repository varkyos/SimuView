import React, { useMemo, useSyncExternalStore } from 'react';
import { Cpu, Database, ExternalLink, Link2, PenTool, Sigma, SlidersHorizontal, X } from 'lucide-react';
import { getCatalogItem } from '../catalog';
import { resolveNodePhysics } from '../catalog/skinPresets';
import type { CircuitNode, SimuViewCircuit } from '../circuit/circuitSchema';
import {
  bindCompactModelToNode,
  bindCompactModelToTransition,
  getCompactModelById,
  getCompactRegistryVersion,
  getNodeBoundModelId,
  getTransitionBoundModelId,
  listAllCompactModels,
  subscribeCompactModelRegistry,
  unbindCompactModelFromTransition,
} from '../physics/cosim/compactModelRegistry';
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';

export interface NodeQuickInspector3DProps {
  nodeId: string | null;
  circuit: SimuViewCircuit;
  solverResult?: CircuitSolverResult;
  onClose: () => void;
  onOpenLumerical: () => void;
  onOpenMath: () => void;
  onOpenDesigner: () => void;
  onOpenPhysicsLab?: (node: CircuitNode) => void;
  onOpenTflnConsole?: () => void;
}

export const NodeQuickInspector3D: React.FC<NodeQuickInspector3DProps> = ({
  nodeId,
  circuit,
  solverResult,
  onClose,
  onOpenLumerical,
  onOpenMath,
  onOpenDesigner,
  onOpenPhysicsLab,
  onOpenTflnConsole,
}) => {
  const regVer = useSyncExternalStore(
    subscribeCompactModelRegistry,
    getCompactRegistryVersion,
    getCompactRegistryVersion,
  );

  const allModels = useMemo(() => {
    void regVer;
    return listAllCompactModels();
  }, [regVer]);

  if (!nodeId) return null;
  const node = circuit.nodes.find((n) => n.id === nodeId);
  if (!node) return null;
  const item = getCatalogItem(node.partNumber);
  const primitiveType = item ? resolveNodePhysics(node, item).primitiveType : null;
  const powerMw = solverResult?.nodePowerMw[node.id] ?? 0;
  const powerDbm = powerMw > 1e-9 ? (10 * Math.log10(powerMw)).toFixed(2) : '−∞';
  const lossMetrics = solverResult?.nodeLossMetrics?.[node.id];

  const boundModelId = getNodeBoundModelId(node.id) ?? '';
  const boundModel = boundModelId ? getCompactModelById(boundModelId) : undefined;
  const isExternalBound = Boolean(boundModel && !boundModel.source.startsWith('simuview-'));
  const isSimBound = Boolean(boundModel && boundModel.source.startsWith('simuview-'));

  const mechanismText = lossMetrics?.outputMechanism ?? '';
  const isMaxwellAuto =
    !boundModel && /maxwell|fde|bpm|fdtd|sim:/i.test(mechanismText);

  const backingLabel = isExternalBound
    ? 'External'
    : isSimBound
      ? 'Sim-Linked'
      : isMaxwellAuto
        ? 'Maxwell'
        : 'Analytic';
  const backingClass = isExternalBound
    ? 'is-ext'
    : isSimBound || isMaxwellAuto
      ? 'is-sim'
      : 'is-analytic';

  // Connected interfaces touching this node (e.g., Fiber -> Chip transitions)
  const attachedConnections = circuit.connections
    .filter((c) => c.toNodeId === node.id || c.fromNodeId === node.id)
    .slice(0, 2);

  return (
    <aside
      className="hud-glass"
      aria-label="3D Component Quick Inspector"
      style={{
        position: 'fixed',
        left: 'calc(50% - 144px)',
        top: 56,
        transform: 'translateX(-50%)',
        width: 'min(324px, 92vw)',
        padding: 12,
        borderRadius: 6,
        background: 'rgba(14, 19, 29, 0.96)',
        border: '1px solid rgba(148, 163, 184, 0.2)',
        color: '#e6edf3',
        zIndex: 45,
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        fontSize: 12,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
        <strong style={{ fontSize: 12.5, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {node.label ?? item?.shortName ?? node.partNumber}
        </strong>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
          <span className={`plab-sim-badge hud-mono ${backingClass}`}>
            {backingLabel}
          </span>
          <button type="button" className="hud-icon-btn" onClick={onClose} aria-label="Close 3D Inspector">
            <X size={13} />
          </button>
        </div>
      </div>

      <div className="hud-mono" style={{ fontSize: 11, color: '#58a6ff', display: 'flex', justifyContent: 'space-between', gap: 6 }}>
        <span>{node.partNumber} · {powerMw.toFixed(3)} mW ({powerDbm} dBm)</span>
        {lossMetrics && !lossMetrics.unpowered && (
          <span style={{ color: lossMetrics.outputLossDb > 1.5 ? '#fbbf24' : '#94a3b8' }}>
            IL {lossMetrics.outputLossDb.toFixed(2)} dB
          </span>
        )}
      </div>

      {/* Inline Simulation Model Binding */}
      <div className="nq3d-backing-row">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
          <span style={{ fontSize: 10.5, color: '#94a3b8', fontWeight: 600 }}>
            Link Simulation Model
          </span>
          {boundModel && (
            <span className="hud-mono" style={{ fontSize: 10, color: '#38bdf8', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 150 }} title={boundModel.name}>
              {boundModel.name}
            </span>
          )}
        </div>
        <select
          className="nq3d-backing-select"
          aria-label="Link simulation model to component"
          value={boundModelId}
          onChange={(e) => {
            bindCompactModelToNode(node.id, e.target.value ? e.target.value : null);
          }}
        >
          <option value="">
            {allModels.length > 0
              ? 'Auto (Analytic / Co-Sim Cache)'
              : 'Analytic (Save or import a model to link)'}
          </option>
          {allModels.map((m) => (
            <option key={m.id} value={m.id}>
              [{m.source.replace('simuview-', '').toUpperCase()}] {m.name}
            </option>
          ))}
        </select>

        {attachedConnections.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 2 }}>
            {attachedConnections.map((conn) => {
              const isIncoming = conn.toNodeId === node.id;
              const end = isIncoming ? 'end' : 'start';
              const peerId = isIncoming ? conn.fromNodeId : conn.toNodeId;
              const peer = circuit.nodes.find((n) => n.id === peerId);
              const peerLabel = peer?.label ?? peer?.partNumber ?? peerId;
              const connBoundId = getTransitionBoundModelId(conn.id, end) ?? '';
              return (
                <div key={conn.id} className="nq3d-conn-row">
                  <span className="nq3d-conn-label" title={`${isIncoming ? 'Incoming from' : 'Outgoing to'} ${peerLabel}`}>
                    <Link2 size={10} />
                    <span>{isIncoming ? `From ${peerLabel}` : `To ${peerLabel}`}</span>
                  </span>
                  <select
                    className="nq3d-backing-select"
                    aria-label={`Link coupling model for connection with ${peerLabel}`}
                    value={connBoundId}
                    onChange={(e) => {
                      if (e.target.value) {
                        bindCompactModelToTransition(conn.id, end, e.target.value);
                      } else {
                        unbindCompactModelFromTransition(conn.id, end);
                      }
                    }}
                  >
                    <option value="">Default Coupling</option>
                    {allModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        [{m.source.replace('simuview-', '').toUpperCase()}] {m.name}
                      </option>
                    ))}
                  </select>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {item?.thorlabsUrl && (
        <a
          href={item.thorlabsUrl}
          target="_blank"
          rel="noopener noreferrer"
          style={{ color: '#8b949e', fontSize: 11, display: 'inline-flex', alignItems: 'center', gap: 4, textDecoration: 'none' }}
        >
          Thorlabs Datasheet <ExternalLink size={11} />
        </a>
      )}

      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 2 }}>
        <button type="button" className="hud-icon-btn" onClick={onOpenLumerical}>
          <Database size={12} />
          <span>Link Data</span>
        </button>
        {onOpenPhysicsLab && (
          <button type="button" className="hud-icon-btn" onClick={() => onOpenPhysicsLab(node)}>
            <Cpu size={12} />
            <span>Physics Lab</span>
          </button>
        )}
        {primitiveType === 'opa-array' && onOpenTflnConsole && (
          <button
            type="button"
            className="hud-icon-btn"
            onClick={onOpenTflnConsole}
            data-testid="nq3d-tfln-console-btn"
          >
            <SlidersHorizontal size={12} />
            <span>TFLN 4×4</span>
          </button>
        )}
        <button type="button" className="hud-icon-btn" onClick={onOpenMath}>
          <Sigma size={12} />
          <span>Equations</span>
        </button>
        <button type="button" className="hud-icon-btn" onClick={onOpenDesigner}>
          <PenTool size={12} />
          <span>2D Edit</span>
        </button>
      </div>
    </aside>
  );
};
