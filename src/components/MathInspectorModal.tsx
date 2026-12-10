import React, { useState } from 'react';
import { Sigma, X } from 'lucide-react';
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';
import { LatexFormula } from './LatexFormula';

export interface MathInspectorModalProps {
  isOpen: boolean;
  solverResult?: CircuitSolverResult;
  onClose: () => void;
}

export const MathInspectorModal: React.FC<MathInspectorModalProps> = ({
  isOpen,
  solverResult,
  onClose,
}) => {
  const [expandedNodeId, setExpandedNodeId] = useState<string | null>(null);
  if (!isOpen) return null;

  const nodeEntries = solverResult ? Object.values(solverResult.nodeSnapshots) : [];
  const linkEntries = solverResult ? Object.values(solverResult.linkSnapshots) : [];

  return (
    <div
      role="dialog"
      aria-label="Algebraic Equation and Matrix Inspector"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 120,
        background: 'rgba(4, 8, 16, 0.78)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div
        className="hud-glass"
        style={{
          width: 'min(760px, 95vw)',
          maxHeight: '85vh',
          overflowY: 'auto',
          padding: 18,
          borderRadius: 6,
          background: '#0e131d',
          border: '1px solid rgba(148, 163, 184, 0.2)',
          color: '#e6edf3',
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            paddingBottom: 10,
            borderBottom: '1px solid rgba(148, 163, 184, 0.14)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Sigma size={15} color="#58a6ff" />
            <strong style={{ fontSize: 13.5, fontWeight: 600 }}>Algebraic Solver Inspector · (I − C·S(λ)) a = b</strong>
          </div>
          <button type="button" className="hud-icon-btn" onClick={onClose} aria-label="Close Math Inspector">
            <X size={15} />
          </button>
        </div>

        <div style={{ fontSize: 12, color: '#8b949e' }}>
          Mode: <strong className="hud-mono" style={{ color: '#58a6ff' }}>{solverResult?.physicsMode ?? 'realistic'}</strong> ·
          λ = <strong className="hud-mono" style={{ color: '#e6edf3' }}>{solverResult?.wavelengthNm.toFixed(1) ?? '1550.0'} nm</strong> ·
          Detected = <strong className="hud-mono" style={{ color: '#3fb950' }}>{solverResult?.primaryDetectorPowerDbm.toFixed(2) ?? '—'} dBm</strong>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 10 }}>
          {nodeEntries.map((n) => {
            const isExpanded = expandedNodeId === n.nodeId;
            return (
              <div
                key={n.nodeId}
                role="button"
                tabIndex={0}
                aria-expanded={isExpanded}
                onClick={() => setExpandedNodeId(isExpanded ? null : n.nodeId)}
                style={{
                  gridColumn: isExpanded ? '1 / -1' : undefined,
                  background: isExpanded ? '#141b27' : '#111723',
                  border: `1px solid ${isExpanded ? 'rgba(88, 166, 255, 0.55)' : 'rgba(148, 163, 184, 0.14)'}`,
                  borderRadius: 5,
                  padding: isExpanded ? 14 : 10,
                  fontSize: isExpanded ? 13 : 11.5,
                  cursor: 'pointer',
                }}
              >
                <div style={{ fontWeight: 600, marginBottom: 4 }}>
                  {n.label} <span className="hud-mono" style={{ color: '#58a6ff', fontWeight: 500 }}>[{n.primitiveType}]</span>
                </div>
                <div style={{ fontSize: isExpanded ? '1.2em' : '1em' }}>
                  {n.equations.map((eq, i) => (
                    <LatexFormula key={i} tex={eq} displayMode={isExpanded} />
                  ))}
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 6, color: '#8b949e' }}>
                  {Object.entries(n.summaryValues).map(([k, v]) => (
                    <span key={k} className="hud-mono">
                      {k}: <strong style={{ color: '#e6edf3' }}>{v}</strong>
                    </span>
                  ))}
                </div>
              </div>
            );
          })}
        </div>

        {linkEntries.length > 0 && (
          <div>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6, color: '#cbd5e1' }}>Optical Link Transitions</div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11 }}>
              {linkEntries.map((l) => (
                <div
                  key={l.connectionId}
                  className="hud-mono"
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    background: '#111723',
                    border: '1px solid rgba(148, 163, 184, 0.12)',
                    padding: '5px 8px',
                    borderRadius: 4,
                  }}
                >
                  <span>{l.label} ({l.transitionMode})</span>
                  <span>
                    Loss: {l.lossDb.toFixed(2)} dB · φ: {(l.phaseRad / Math.PI).toFixed(2)}π
                    {l.te1Pct !== undefined && l.te1Pct > 0.5 ? ` · TE1: ${l.te1Pct.toFixed(1)}%` : ''}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
