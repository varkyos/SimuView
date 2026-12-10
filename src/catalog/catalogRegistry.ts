import { BREADBOARD_ITEMS } from './items/breadboards';
import { CHIP_ITEMS } from './items/chips';
import { DETECTOR_ITEMS } from './items/detectors';
import { FIBER_ITEMS } from './items/fiber';
import { GENERIC_CATALOG_ITEMS } from './items/generics';
import { OPTICS_ITEMS } from './items/optics';
import { OPTOMECHANICS_ITEMS } from './items/optomechanics';
import { SOURCE_ITEMS } from './items/sources';
import { STAGE_ITEMS } from './items/stages';
import type { CatalogCategory, ThorlabsCatalogItem } from './schema';

export const THORLABS_CATALOG: readonly ThorlabsCatalogItem[] = [
  ...GENERIC_CATALOG_ITEMS,
  ...BREADBOARD_ITEMS,
  ...SOURCE_ITEMS,
  ...OPTICS_ITEMS,
  ...FIBER_ITEMS,
  ...OPTOMECHANICS_ITEMS,
  ...STAGE_ITEMS,
  ...CHIP_ITEMS,
  ...DETECTOR_ITEMS,
];

const ITEM_BY_PART_NUMBER = new Map<string, ThorlabsCatalogItem>();
const ITEM_BY_UPPER_PART = new Map<string, ThorlabsCatalogItem>();
const ITEMS_BY_CATEGORY = new Map<CatalogCategory, ThorlabsCatalogItem[]>();

for (const item of THORLABS_CATALOG) {
  ITEM_BY_PART_NUMBER.set(item.partNumber, item);
  ITEM_BY_UPPER_PART.set(item.partNumber.toUpperCase(), item);

  const bucket = ITEMS_BY_CATEGORY.get(item.category);
  if (bucket) {
    bucket.push(item);
  } else {
    ITEMS_BY_CATEGORY.set(item.category, [item]);
  }
}

/**
 * Look up a catalog item by exact or case-insensitive Thorlabs part number.
 */
export function getCatalogItem(partNumber: string): ThorlabsCatalogItem | undefined {
  return (
    ITEM_BY_PART_NUMBER.get(partNumber) ??
    ITEM_BY_UPPER_PART.get(partNumber.trim().toUpperCase())
  );
}

/**
 * Return all generic customizable catalog items.
 */
export function getGenericCatalogItems(): ThorlabsCatalogItem[] {
  return [...GENERIC_CATALOG_ITEMS];
}

/**
 * Return all catalog parts belonging to a given category.
 */
export function getCatalogByCategory(category: CatalogCategory): ThorlabsCatalogItem[] {
  return [...(ITEMS_BY_CATEGORY.get(category) ?? [])];
}

/**
 * Tokenized full-text search across part number, name, shortName, subcategory, and description.
 */
export function searchCatalog(
  query: string,
  category: CatalogCategory | 'all' = 'all'
): ThorlabsCatalogItem[] {
  const pool =
    category === 'all'
      ? THORLABS_CATALOG
      : (ITEMS_BY_CATEGORY.get(category) ?? []);

  const tokens = query
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter((token) => token.length > 0);

  if (tokens.length === 0) {
    return [...pool];
  }

  return pool.filter((item) => {
    const haystack = [
      item.partNumber,
      item.name,
      item.shortName,
      item.subcategory,
      item.description,
      item.category,
    ]
      .join(' ')
      .toLowerCase();

    return tokens.every((token) => haystack.includes(token));
  });
}

function portSignature(item: ThorlabsCatalogItem): string {
  return item.ports.map((p) => `${p.id}:${p.type}`).join('|');
}

/**
 * Return compatible alternative parts for 1-click swapping in the 2D Inspector.
 * Matches parts in the same category with the same optical behavior (and prioritizes
 * identical subcategory / symbol / port signature so existing connections remain valid).
 */
export function getSwappableParts(partNumber: string): ThorlabsCatalogItem[] {
  const current = getCatalogItem(partNumber);
  if (!current) {
    return [];
  }

  const candidates = (ITEMS_BY_CATEGORY.get(current.category) ?? []).filter(
    (item) => item.partNumber !== current.partNumber
  );

  const currentSig = portSignature(current);

  const compatible = candidates.filter((candidate) => {
    // Passive mounts/breadboards/stages swap cleanly within the same subcategory
    if (current.opticalBehavior === 'passive-mount') {
      if (current.category === 'breadboards' || current.category === 'stages') {
        return true;
      }
      return candidate.subcategory === current.subcategory;
    }

    // Active optical parts must share opticalBehavior (except OPA chips can swap with waveguides/chips)
    if (current.category === 'chips') {
      return true;
    }

    // Detectors (power meters, photodiodes, cameras) can swap within detector behavior
    if (candidate.opticalBehavior !== current.opticalBehavior) {
      return false;
    }

    // For pass-through optics & fiber, ensure port compatibility (e.g. lens <-> lens/waveplate/filter, FiberPort <-> Collimator)
    if (current.opticalBehavior === 'pass-through') {
      const samePortSig = portSignature(candidate) === currentSig;
      if (samePortSig) return true;
      return candidate.subcategory === current.subcategory;
    }

    return true;
  });

  // Sort best drop-in replacements first: exact subcategory > exact port signature > exact symbol2D
  return compatible.sort((a, b) => {
    const score = (item: ThorlabsCatalogItem): number => {
      let s = 0;
      if (item.subcategory === current.subcategory) s += 4;
      if (portSignature(item) === currentSig) s += 3;
      if (item.symbol2D === current.symbol2D) s += 2;
      if (item.opticalBehavior === current.opticalBehavior) s += 1;
      return s;
    };
    const diff = score(b) - score(a);
    return diff !== 0 ? diff : a.partNumber.localeCompare(b.partNumber);
  });
}
