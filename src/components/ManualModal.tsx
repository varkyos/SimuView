import React, { useMemo, useState } from 'react';
import { BookOpen, CheckCircle2, Play, Search, X } from 'lucide-react';
import { PRIMITIVE_SPECS } from '../physics/primitives';
import { GUIDED_LABS } from '../manual/guidedLabs';
import type { OpticalParams, OpticalTelemetry } from '../types/optics';
import { LatexFormula } from './LatexFormula';

export interface ManualModalProps {
  isOpen: boolean;
  params: OpticalParams;
  telemetry: OpticalTelemetry;
  onStartLab: (presetId: string) => void;
  onClose: () => void;
}

export const ManualModal: React.FC<ManualModalProps> = ({
  isOpen,
  params,
  telemetry,
  onStartLab,
  onClose,
}) => {
  const [tab, setTab] = useState<'labs' | 'primitives' | 'lumerical'>('labs');
  const [query, setQuery] = useState('');
  const [expandedPrimitive, setExpandedPrimitive] = useState<string | null>(null);

  const filteredPrimitives = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = Object.values(PRIMITIVE_SPECS);
    if (!q) return list;
    return list.filter(
      (p) =>
        p.title.toLowerCase().includes(q) ||
        p.summary.toLowerCase().includes(q) ||
        p.type.toLowerCase().includes(q)
    );
  }, [query]);

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-label="SimuView Living Manual and Guided Labs"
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
          borderRadius: 12,
          color: '#e2e8f0',
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BookOpen size={16} className="hud-accent-cyan" />
            <strong>SimuView v2.0 · Living Manual &amp; Guided Labs</strong>
          </div>
          <button type="button" className="hud-icon-btn" onClick={onClose} aria-label="Close Manual">
            <X size={15} />
          </button>
        </div>

        <div className="hud-mode-strip" style={{ width: 'fit-content' }}>
          <button
            type="button"
            className={`hud-seg-btn${tab === 'labs' ? ' is-active is-cyan' : ''}`}
            onClick={() => setTab('labs')}
          >
            Guided Labs (4)
          </button>
          <button
            type="button"
            className={`hud-seg-btn${tab === 'primitives' ? ' is-active' : ''}`}
            onClick={() => setTab('primitives')}
          >
            Physics Primitives
          </button>
          <button
            type="button"
            className={`hud-seg-btn${tab === 'lumerical' ? ' is-active is-cyan' : ''}`}
            onClick={() => setTab('lumerical')}
          >
            Lumerical &amp; FDTD
          </button>
        </div>

        {tab === 'labs' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {GUIDED_LABS.map((lab) => {
              const passed = lab.checkPassed(params, telemetry);
              return (
                <div
                  key={lab.id}
                  style={{
                    background: 'rgba(15, 23, 42, 0.7)',
                    border: `1px solid ${passed ? 'rgba(52, 211, 153, 0.5)' : 'rgba(148, 163, 184, 0.2)'}`,
                    borderRadius: 8,
                    padding: 12,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <strong style={{ fontSize: 13 }}>{lab.title}</strong>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      {passed && (
                        <span className="hud-mono" style={{ color: '#34d399', fontSize: 11, display: 'flex', alignItems: 'center', gap: 4 }}>
                          <CheckCircle2 size={13} /> PASS
                        </span>
                      )}
                      <button
                        type="button"
                        className="hud-icon-btn"
                        onClick={() => {
                          onStartLab(lab.presetId);
                          onClose();
                        }}
                      >
                        <Play size={12} />
                        <span>Start Lab</span>
                      </button>
                    </div>
                  </div>
                  <p style={{ fontSize: 12, color: '#94a3b8', margin: '0 0 6px' }}>{lab.summary}</p>
                  <ol style={{ margin: 0, paddingLeft: 18, fontSize: 11.5, color: '#cbd5e1' }}>
                    {lab.steps.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ol>
                </div>
              );
            })}
          </div>
        )}

        {tab === 'primitives' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, background: 'rgba(15,23,42,0.7)', padding: '6px 10px', borderRadius: 6 }}>
              <Search size={14} color="#94a3b8" />
              <input
                type="text"
                placeholder="Search physics primitives (lens, beamsplitter, waveguide...)"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                style={{ background: 'transparent', border: 'none', color: '#e2e8f0', width: '100%', outline: 'none', fontSize: 12 }}
              />
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 8 }}>
              {filteredPrimitives.map((p) => {
                const isExpanded = expandedPrimitive === p.type;
                return (
                  <div
                    key={p.type}
                    role="button"
                    tabIndex={0}
                    aria-expanded={isExpanded}
                    onClick={() => setExpandedPrimitive(isExpanded ? null : p.type)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setExpandedPrimitive(isExpanded ? null : p.type);
                      }
                    }}
                    style={{
                      gridColumn: isExpanded ? '1 / -1' : undefined,
                      background: isExpanded ? 'rgba(15, 23, 42, 0.92)' : 'rgba(15,23,42,0.65)',
                      border: `1px solid ${isExpanded ? 'rgba(56, 189, 248, 0.6)' : 'rgba(148, 163, 184, 0.16)'}`,
                      padding: isExpanded ? 16 : 10,
                      borderRadius: 8,
                      fontSize: isExpanded ? 13 : 11.5,
                      cursor: 'pointer',
                      transition: 'border-color 140ms ease, background 140ms ease',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                      <span style={{ fontWeight: 600, fontSize: isExpanded ? 15 : 12 }}>{p.title}</span>
                      <span className="hud-mono" style={{ fontSize: 10, color: '#64748b' }}>
                        {isExpanded ? 'Click to minimize' : 'Click to expand'}
                      </span>
                    </div>
                    <div style={{ color: '#94a3b8', marginBottom: isExpanded ? 8 : 4 }}>{p.summary}</div>
                    <div style={{ fontSize: isExpanded ? '1.25em' : '1em' }}>
                      {p.equations.map((eq, idx) => (
                        <LatexFormula key={idx} tex={eq} displayMode />
                      ))}
                    </div>
                    {isExpanded && p.parameters.length > 0 && (
                      <div style={{ marginTop: 10, borderTop: '1px solid rgba(148,163,184,0.16)', paddingTop: 8 }}>
                        <div style={{ fontSize: 11, fontWeight: 600, color: '#cbd5e1', marginBottom: 4 }}>Parameters</div>
                        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 6, fontSize: 11 }}>
                          {p.parameters.map((param) => (
                            <div key={param.key} className="hud-mono" style={{ color: '#94a3b8' }}>
                              {param.label}: <span style={{ color: '#e2e8f0' }}>{param.min}–{param.max} {param.unit}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {tab === 'lumerical' && (
          <div style={{ fontSize: 12.5, color: '#cbd5e1', lineHeight: 1.55 }}>
            <p>
              <strong>Post-Lumerical Benchtop Twin:</strong> Lumerical owns Maxwell&apos;s equations (chip-scale mode overlap, edge couplers, S-parameters). SimuView owns the 3D Thorlabs optical table, closed-form bench equations (OPA, Jones, ABCD, MZI), and end-to-end link budgeting.
            </p>
            <p>
              <strong>Drop Any Lumerical File:</strong> Click <em>Lumerical Data</em> in the top HUD to inspect the built-in UHNA3 → SiN edge-coupler curves or drop your own <code>.csv</code>, <code>.dat</code>, or <code>.s2p/.snp</code> files onto chip Input/Output facets.
            </p>
            <p>
              <strong>Lab Exports &amp; Presentation Mode:</strong> Export a complete Thorlabs BOM (<code>.csv</code>) or Link Budget (<code>.md</code>), press <code>H</code> for clean Presentation Mode, or click <em>Capture PNG</em> for publication figures.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
