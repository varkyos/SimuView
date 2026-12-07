import { BUILTIN_UHNA3_TABLE_ID } from '../transitions';
import type { LumericalCsvDataset, NumericalTable } from './sParamParser';

const tables = new Map<string, NumericalTable>();
const csvDatasets = new Map<string, LumericalCsvDataset>();
const listeners = new Set<() => void>();

export function registerNumericalTable(table: NumericalTable): void {
  tables.set(table.id, table);
  for (const cb of listeners) cb();
}

export function registerLumericalCsv(dataset: LumericalCsvDataset): void {
  csvDatasets.set(dataset.id, dataset);
  for (const cb of listeners) cb();
}

export function getNumericalTable(id: string): NumericalTable | undefined {
  return tables.get(id);
}

export function getLumericalCsv(id: string): LumericalCsvDataset | undefined {
  return csvDatasets.get(id);
}

export function listLumericalCsvs(): LumericalCsvDataset[] {
  return Array.from(csvDatasets.values());
}

export function listNumericalTables(): Array<{ id: string; name: string; builtin: boolean }> {
  const out: Array<{ id: string; name: string; builtin: boolean }> = [
    {
      id: BUILTIN_UHNA3_TABLE_ID,
      name: 'Built-in Lumerical FDE: UHNA3 -> SiN Edge Coupler',
      builtin: true,
    },
  ];
  for (const t of tables.values()) {
    out.push({ id: t.id, name: t.name, builtin: false });
  }
  for (const c of csvDatasets.values()) {
    out.push({ id: c.id, name: `CSV: ${c.name}`, builtin: false });
  }
  return out;
}

export function subscribeNumericalTables(cb: () => void): () => void {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}
