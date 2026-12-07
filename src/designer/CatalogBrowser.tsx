import React, { useEffect, useMemo, useState } from 'react';
import { Package, Plus, Search, X } from 'lucide-react';
import {
  CATEGORY_METADATA,
  searchCatalog,
  THORLABS_CATALOG,
  type CatalogCategory,
  type ThorlabsCatalogItem,
} from '../catalog';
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
];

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
  const [availableGlbParts, setAvailableGlbParts] = useState<Set<string>>(() => new Set());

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
    return searchCatalog(query, activeCategory);
  }, [query, activeCategory]);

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
    <aside className="designer-catalog" aria-label="Thorlabs Hardware Catalog">
      <div className="designer-panel-header">
        <span className="designer-panel-title">
          <Package size={13} />
          Thorlabs Catalog
        </span>
        <span className="designer-count-pill designer-mono">
          {filteredItems.length}/{THORLABS_CATALOG.length}
        </span>
      </div>

      <div className="designer-search-wrap">
        <div className="designer-search-box">
          <Search size={13} className="designer-search-icon" />
          <input
            type="text"
            className="designer-search-input"
            placeholder="Search part #, lens, OPA, PM400..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search Thorlabs catalog"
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
        {FILTER_PILLS.map((pill) => (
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
            No Thorlabs parts match &ldquo;{query}&rdquo;.
          </div>
        ) : (
          filteredItems.map((item) => {
            const hasGlb = availableGlbParts.has(item.partNumber.toUpperCase());
            const isBreadboard = item.category === 'breadboards';
            const isActiveBreadboard =
              isBreadboard && item.partNumber === activeBreadboardPart;
            const catMeta = CATEGORY_METADATA[item.category];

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
                    <span
                      className={`designer-model-badge ${hasGlb ? 'is-glb' : 'is-proc'}`}
                    >
                      {hasGlb ? 'CAD .GLB' : 'Procedural'}
                    </span>
                  </div>
                  <div className="designer-card-name">{item.shortName}</div>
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
        Click any part or drag it directly onto the optical breadboard.
      </div>
    </aside>
  );
};
