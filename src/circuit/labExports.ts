import type { ThorlabsCatalogItem } from '../catalog';
import type { SimuViewCircuit } from '../circuit/circuitSchema';
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';

export function generateThorlabsBomCsv(
  circuit: SimuViewCircuit,
  getCatalogItem: (partNumber: string) => ThorlabsCatalogItem | undefined
): string {
  const counts = new Map<string, { item: ThorlabsCatalogItem; qty: number }>();

  const addPart = (partNumber: string) => {
    const item = getCatalogItem(partNumber);
    if (!item) return;
    const existing = counts.get(item.partNumber);
    if (existing) {
      existing.qty += 1;
    } else {
      counts.set(item.partNumber, { item, qty: 1 });
    }
  };

  addPart(circuit.breadboardPart);
  for (const node of circuit.nodes) {
    addPart(node.partNumber);
    const item = getCatalogItem(node.partNumber);
    if (item?.mountParts) {
      for (const mp of item.mountParts) {
        addPart(mp);
      }
    }
  }

  const lines = ['Part Number,Name,Category,Qty,Thorlabs URL'];
  for (const { item, qty } of counts.values()) {
    const safeName = `"${item.name.replace(/"/g, '""')}"`;
    lines.push(`${item.partNumber},${safeName},${item.category},${qty},${item.thorlabsUrl}`);
  }
  return lines.join('\n');
}

export function generateLinkBudgetMarkdown(
  circuit: SimuViewCircuit,
  solverResult: CircuitSolverResult
): string {
  const lines: string[] = [
    `# SimuView Optical Link Budget — ${circuit.name}`,
    '',
    `- **Physics Mode:** ${solverResult.physicsMode}`,
    `- **Wavelength:** ${solverResult.wavelengthNm.toFixed(1)} nm`,
    `- **Detected Power:** ${solverResult.primaryDetectorPowerDbm.toFixed(2)} dBm (${solverResult.primaryDetectorPowerMw.toFixed(3)} mW)`,
  ];
  if (solverResult.totalFpUncertaintyDb > 0.01) {
    lines.push(
      `- **Fabry–Pérot Margin:** ±${solverResult.totalFpUncertaintyDb.toFixed(2)} dB (${solverResult.fpWorstPowerDbm.toFixed(2)} to ${solverResult.fpBestPowerDbm.toFixed(2)} dBm)`
    );
  }
  lines.push(
    '',
    '| Stage | Model | Input (dBm) | Output (dBm) | Loss (dB) |',
    '| :--- | :--- | ---: | ---: | ---: |'
  );
  for (const st of solverResult.waterfall) {
    lines.push(
      `| ${st.label} | ${st.modelTag} | ${st.inputDbm.toFixed(2)} | ${st.outputDbm.toFixed(2)} | ${st.lossDb.toFixed(2)} |`
    );
  }
  return lines.join('\n');
}

export function triggerTextDownload(filename: string, content: string, mime = 'text/plain'): void {
  const blob = new Blob([content], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
