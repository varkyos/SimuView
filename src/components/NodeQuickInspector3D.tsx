import React from 'react';
import { Database, ExternalLink, PenTool, Sigma, X } from 'lucide-react';
import { getCatalogItem } from '../catalog';
import type { SimuViewCircuit } from '../circuit/circuitSchema';
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';

export interface NodeQuickInspector3DProps {
  nodeId: string | null;
  circuit: SimuViewCircuit;
  solverResult?: CircuitSolverResult;
  onClose: () => void;
  onOpenLumerical: () => void;
  onOpenMath: () => void;
  onOpenDesigner: () => void;
}

export const NodeQuickInspector3D: React.FC<NodeQuickInspector3DProps> = ({
  nodeId,
  circuit,
  solverResult,
  onClose,
  onOpenLumerical,
  onOpenMath,
  onOpenDesigner,
}) => {
  if (!nodeId) return null;
  const node = circuit.nodes.find((n) => n.id === nodeId);
  if (!node) return null;
  const item = getCatalogItem(node.partNumber);
  const powerMw = solverResult?.nodePowerMw[node.id] ?? 0;
  const powerDbm = powerMw > 1e-9 ? (10 * Math.log10(powerMw)).toFixed(2) : '−∞';

  return (
    <aside
      className="hud-glass"
      aria-label="3D Component Quick Inspector"
      style={{
        position: 'fixed',
        left: '50%',
        top: 96,
        transform: 'translateX(-50%)',
        width: 'min(290px, 90vw)',
        padding: 12,
        borderRadius: 10,
        color: '#e2e8f0',
        zIndex: 45,
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        fontSize: 12,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <strong style={{ fontSize: 12.5 }}>{node.label ?? item?.shortName ?? node.partNumber}</strong>
        <button type="button" className="hud-icon-btn" onClick={onClose} aria-label="Close 3D Inspector">
          <X size={13} />
        </button>
      </div>

      <div className="hud-mono" style={{ fontSize: 11, color: '#38bdf8' }}>
        {node.partNumber} · {powerMw.toFixed(3)} mW ({powerDbm} dBm)
      </div>

      {item?.thorlabsUrl && (
        <a
          href={item.thorlabsUrl}
          target="_blank"
          rel="noopener noreferrer"
          style={{ color: '#94a3b8', fontSize: 11, display: 'inline-flex', alignItems: 'center', gap: 4 }}
        >
          Thorlabs Datasheet <ExternalLink size={11} />
        </a>
      )}

      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 2 }}>
        <button type="button" className="hud-icon-btn" onClick={onOpenLumerical}>
          <Database size={12} />
          <span>Lumerical</span>
        </button>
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
