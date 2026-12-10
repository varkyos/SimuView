import React, { useEffect, useMemo, useState } from 'react';
import { Package, Plus, Search, X } from 'lucide-react';
import {
  CATEGORY_METADATA,
  searchCatalog,
  THORLABS_CATALOG,
  type CatalogCategory,
  type ThorlabsCatalogItem,
} from '../catalog';
import { getGenericCatalogItems } from '../catalog/catalogRegistry';
import { renderCatalogIconSVG } from './symbolRenderer2D';

export interface CatalogBrowserProps {
  onAddPart: (partNumber: string) => void;
  onSelectBreadboard: (partNumber: string) => void;
  activeBreadboardPart: string;
}

type FilterTab = 'all' | CatalogCategory;

const FILTER_PILLS: ReadonlyArray<{ id: FilterTab; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'sources', label: 'Sources' },
  { id: 'optics', label: 'Optics' },
  { id: 'fiber', label: 'Fiber' },
  { id: 'optomechanics', label: 'Optomech' },
  { id: 'stages', label: 'Stages' },
  { id: 'chips', label: 'PIC Chips' },
  { id: 'detectors', label: 'Detectors' },
  { id: 'breadboards', label: 'Tables' },
];

function getGenericParamHint(item: ThorlabsCatalogItem): string | null {
  if (!item.paramSpecs || item.paramSpecs.length === 0) return null;
  const names = item.paramSpecs.slice(0, 3).map((p) => p.label.replace(/\s*\([^)]*\)/g, ''));
  const suffix = item.paramSpecs.length > 3 ? ` +${item.paramSpecs.length - 3}` : '';
  return `Custom: ${names.join(' · ')}${suffix}`;
}

interface ThorlabsManifest {
  availableParts?: string[];
  models?: Record<string, unknown>;
}

export const CatalogBrowser: React.FC<CatalogBrowserProps> = ({
  onAddPart,
  onSelectBreadboard,
  activeBreadboardPart,
}) => {
  const [query, setQuery] = useState('');
  const [activeCategory, setActiveCategory] = useState<FilterTab>('all');
  const [showVendorModels, setShowVendorModels] = useState(false);
  const [availableGlbParts, setAvailableGlbParts] = useState<Set<string>>(() => new Set());

  const genericItems = useMemo(() => getGenericCatalogItems(), []);
  const vendorCount = THORLABS_CATALOG.length - genericItems.length;

  const visibleFilterPills = useMemo(() => {
    if (showVendorModels) return FILTER_PILLS;
    const genericCats = new Set(genericItems.map((i) => i.category));
    return FILTER_PILLS.filter((p) => p.id === 'all' || genericCats.has(p.id));
  }, [showVendorModels, genericItems]);

  // Fetch ./models/thorlabs/manifest.json once on mount to tag real CAD .GLB vs Procedural items
  useEffect(() => {
    let mounted = true;
    fetch('./models/thorlabs/manifest.json')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: ThorlabsManifest | null) => {
        if (!mounted || !data || typeof data !== 'object') return;
        const found = new Set<string>();
        if (Array.isArray(data.availableParts)) {
          for (const part of data.availableParts) {
            if (typeof part === 'string' && part.trim()) {
              found.add(part.trim().toUpperCase());
            }
          }
        }
        if (data.models && typeof data.models === 'object') {
          for (const key of Object.keys(data.models)) {
            if (key.trim()) {
              found.add(key.trim().toUpperCase());
            }
          }
        }
        setAvailableGlbParts(found);
      })
      .catch(() => {
        // Manifest missing or unavailable in dev: default cleanly to Procedural badges
      });

    return () => {
      mounted = false;
    };
  }, []);

  const filteredItems = useMemo<ThorlabsCatalogItem[]>(() => {
    const base = searchCatalog(query, activeCategory);
    return showVendorModels ? base : base.filter((item) => item.isGeneric === true);
  }, [query, activeCategory, showVendorModels]);

  const handleCardClick = (item: ThorlabsCatalogItem) => {
    if (item.category === 'breadboards') {
      onSelectBreadboard(item.partNumber);
    } else {
      onAddPart(item.partNumber);
    }
  };

  const handleDragStart = (
    e: React.DragEvent<HTMLButtonElement>,
    item: ThorlabsCatalogItem
  ) => {
    e.dataTransfer.setData('application/x-simuview-part', item.partNumber);
    e.dataTransfer.setData('text/plain', item.partNumber);
    e.dataTransfer.effectAllowed = 'copy';
  };

  return (
    <aside className="designer-catalog" aria-label="Component Catalog">
      <div className="designer-panel-header">
        <span className="designer-panel-title">
          <Package size={13} />
          {showVendorModels ? 'All Components' : 'Generic Parts'}
        </span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
          <button
            type="button"
            className={`dsg-vendor-toggle${showVendorModels ? ' is-active' : ''}`}
            data-testid="catalog-toggle-vendor"
            onClick={() => {
              setShowVendorModels((prev) => {
                const next = !prev;
                if (!next && activeCategory === 'optomechanics') {
                  setActiveCategory('all');
                }
                return next;
              });
            }}
            title={
              showVendorModels
                ? 'Hide vendor-specific Thorlabs models and show only customizable generic placeholders'
                : 'Also show vendor-specific Thorlabs hardware models'
            }
          >
            {showVendorModels ? 'Generic Only' : `Show Thorlabs (${vendorCount})`}
          </button>
          <span className="designer-count-pill designer-mono">
            {filteredItems.length}/{showVendorModels ? THORLABS_CATALOG.length : genericItems.length}
          </span>
        </div>
      </div>

      <div className="designer-search-wrap">
        <div className="designer-search-box">
          <Search size={13} className="designer-search-icon" />
          <input
            type="text"
            className="designer-search-input"
            placeholder={
              showVendorModels
                ? 'Search generic or Thorlabs part #...'
                : 'Search fiber, lens, waveguide, OPA...'
            }
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search component catalog"
          />
          {query.length > 0 && (
            <button
              type="button"
              className="designer-search-clear"
              onClick={() => setQuery('')}
              aria-label="Clear search"
            >
              <X size={12} />
            </button>
          )}
        </div>
      </div>

      <div className="designer-cat-pills" role="tablist" aria-label="Part categories">
        {visibleFilterPills.map((pill) => (
          <button
            key={pill.id}
            type="button"
            role="tab"
            aria-selected={activeCategory === pill.id}
            className={`designer-cat-pill${activeCategory === pill.id ? ' is-active' : ''}`}
            onClick={() => setActiveCategory(pill.id)}
          >
            {pill.label}
          </button>
        ))}
      </div>

      <div className="designer-catalog-list">
        {filteredItems.length === 0 ? (
          <div className="designer-catalog-empty">
            No {showVendorModels ? '' : 'generic '}parts match &ldquo;{query}&rdquo;.
          </div>
        ) : (
          filteredItems.map((item) => {
            const hasGlb = availableGlbParts.has(item.partNumber.toUpperCase());
            const isBreadboard = item.category === 'breadboards';
            const isActiveBreadboard =
              isBreadboard && item.partNumber === activeBreadboardPart;
            const catMeta = CATEGORY_METADATA[item.category];
            const paramHint = item.isGeneric ? getGenericParamHint(item) : null;

            return (
              <button
                key={item.partNumber}
                type="button"
                className="designer-catalog-card"
                draggable={!isBreadboard}
                onDragStart={(e) => handleDragStart(e, item)}
                onClick={() => handleCardClick(item)}
                title={
                  isBreadboard
                    ? `Switch breadboard to ${item.partNumber} (${item.footprintMm.width}×${item.footprintMm.depth} mm)`
                    : `Click or drag onto breadboard to add ${item.partNumber} — ${item.name}`
                }
                style={
                  isActiveBreadboard
                    ? {
                        borderColor: 'rgba(56, 189, 248, 0.65)',
                        background: 'rgba(14, 165, 233, 0.14)',
                      }
                    : undefined
                }
              >
                <div className="designer-card-icon">
                  {renderCatalogIconSVG(item, 32)}
                </div>
                <div className="designer-card-info">
                  <div className="designer-card-top">
                    <span className="designer-part-num designer-mono">
                      {item.partNumber}
                    </span>
                    {item.isGeneric ? (
                      <span className="dsg-generic-badge">Generic</span>
                    ) : (
                      <span
                        className={`designer-model-badge ${hasGlb ? 'is-glb' : 'is-proc'}`}
                      >
                        {hasGlb ? 'CAD .GLB' : 'Procedural'}
                      </span>
                    )}
                  </div>
                  <div className="designer-card-name">{item.shortName}</div>
                  {paramHint && (
                    <div
                      className="designer-card-meta"
                      style={{ color: '#7dd3fc', fontSize: 9.5, marginTop: 1 }}
                    >
                      {paramHint}
                    </div>
                  )}
                  <div className="designer-card-meta">
                    <span
                      className="designer-card-dot"
                      style={{ background: item.accentColor || catMeta.accentColor }}
                    />
                    <span>{item.subcategory}</span>
                    {isBreadboard ? (
                      <span className="designer-mono">
                        {isActiveBreadboard ? '· Active' : '· Table'}
                      </span>
                    ) : (
                      <span className="designer-mono">
                        · {item.ports.length}p
                      </span>
                    )}
                  </div>
                </div>
                {!isBreadboard && (
                  <Plus
                    size={13}
                    style={{ color: '#64748b', flexShrink: 0 }}
                    aria-hidden
                  />
                )}
              </button>
            );
          })
        )}
      </div>

      <div className="designer-catalog-hint">
        Click or drag any part onto the bench, then customize its parameters in the Inspector.
      </div>
    </aside>
  );
};
