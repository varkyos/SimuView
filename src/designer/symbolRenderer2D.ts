import React from 'react';
import type {
  OpticalPortType,
  ThorlabsCatalogItem,
} from '../catalog';
import type { ConnectionMedium } from '../circuit';

const h = React.createElement;

/**
 * Color palette for optical port types in the 2D schematic canvas.
 */
export function getPortColor(portType: OpticalPortType): string {
  switch (portType) {
    case 'free-space':
      return '#ff4d8d';
    case 'fiber-fc':
      return '#f59e0b';
    case 'fiber-edge':
      return '#38bdf8';
    case 'opa-facet':
      return '#ff6b4a';
    case 'sensor':
      return '#34d399';
  }
}

/**
 * Display label for each optical port type.
 */
export function getPortTypeLabel(portType: OpticalPortType): string {
  switch (portType) {
    case 'free-space':
      return 'Free-Space';
    case 'fiber-fc':
      return 'FC/PC Fiber';
    case 'fiber-edge':
      return 'Edge Fiber';
    case 'opa-facet':
      return 'OPA Facet';
    case 'sensor':
      return 'Sensor';
  }
}

/**
 * Stroke / glow color for each connection medium.
 */
export function getMediumColor(medium: ConnectionMedium): string {
  switch (medium) {
    case 'free-space':
      return '#ff3b7f';
    case 'fiber-uhna3':
      return '#38bdf8';
    case 'fiber-smf28':
      return '#f59e0b';
    case 'fiber-pm':
      return '#60a5fa';
  }
}

/**
 * Human-readable label for each connection medium.
 */
export function getMediumLabel(medium: ConnectionMedium): string {
  switch (medium) {
    case 'free-space':
      return 'Free-Space IR Beam';
    case 'fiber-uhna3':
      return 'UHNA3 High-NA Fiber';
    case 'fiber-smf28':
      return 'SMF-28e+ Patch Cable';
    case 'fiber-pm':
      return 'PM1550 PANDA Fiber';
  }
}

/**
 * Pure SVG top-down ISO-10110 / Thorlabs CAD schematic symbol renderer.
 * Draws centered at local (0, 0) in millimeter coordinates scaled to `item.footprintMm`.
 * Local convention: +X right (primary beam propagation), +Z down (front of table).
 */
export function renderSymbol2D(
  item: ThorlabsCatalogItem,
  isSelected: boolean
): React.ReactElement {
  const w = Math.max(item.footprintMm.width, 10);
  const d = Math.max(item.footprintMm.depth, 10);
  const hw = w * 0.5;
  const hd = d * 0.5;

  const accent = item.accentColor || '#38bdf8';
  const bodyStroke = isSelected ? '#ffffff' : '#64748b';
  const bodyStrokeW = isSelected ? 1.5 : 1.05;
  const bodyFill = '#111827';
  const bodyDark = '#0a0f1c';
  const metalFill = '#1e293b';

  const selectionHalo = isSelected
    ? h('rect', {
        key: 'sel-halo',
        x: -hw - 3.5,
        y: -hd - 3.5,
        width: w + 7,
        height: d + 7,
        rx: 4,
        fill: 'rgba(56, 189, 248, 0.08)',
        stroke: '#38bdf8',
        strokeWidth: 1.25,
        strokeDasharray: '4 2.5',
      })
    : null;

  let children: React.ReactNode[];

  switch (item.symbol2D) {
    case 'laser': {
      const ventCount = Math.max(3, Math.min(6, Math.floor(w / 14)));
      const vents: React.ReactNode[] = [];
      for (let i = 0; i < ventCount; i += 1) {
        const vx = -hw + 7 + i * ((w * 0.45) / Math.max(1, ventCount - 1));
        vents.push(
          h('line', {
            key: `v-${i}`,
            x1: vx,
            y1: -hd + 5,
            x2: vx,
            y2: -hd + 11,
            stroke: '#334155',
            strokeWidth: 1.1,
            strokeLinecap: 'round',
          })
        );
      }

      children = [
        // Main laser enclosure
        h('rect', {
          key: 'body',
          x: -hw,
          y: -hd,
          width: w - 4,
          height: d,
          rx: 3.5,
          fill: '#141b2d',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Front faceplate accent strip
        h('rect', {
          key: 'face',
          x: hw - 8,
          y: -hd + 2,
          width: 4,
          height: d - 4,
          rx: 1,
          fill: '#1e293b',
          stroke: accent,
          strokeWidth: 0.7,
        }),
        // Output aperture nozzle at +X
        h('rect', {
          key: 'nozzle',
          x: hw - 4,
          y: -5,
          width: 4,
          height: 10,
          rx: 1,
          fill: '#334155',
          stroke: accent,
          strokeWidth: 0.9,
        }),
        // Mini OLED display bezel on chassis top
        h('rect', {
          key: 'oled',
          x: -hw + 5,
          y: hd - 14,
          width: Math.min(w * 0.46, 26),
          height: 9,
          rx: 1.5,
          fill: '#050811',
          stroke: '#334155',
          strokeWidth: 0.7,
        }),
        h('line', {
          key: 'oled-line',
          x1: -hw + 8,
          y1: hd - 9.5,
          x2: -hw + 5 + Math.min(w * 0.46, 26) - 4,
          y2: hd - 9.5,
          stroke: accent,
          strokeWidth: 1.3,
          strokeLinecap: 'round',
        }),
        // Ventilation slots
        ...vents,
        // ISO laser emission arrow inside chassis
        h('line', {
          key: 'arrow-shaft',
          x1: -hw * 0.25,
          y1: 0,
          x2: hw - 6,
          y2: 0,
          stroke: accent,
          strokeWidth: 1.5,
        }),
        h('polygon', {
          key: 'arrow-head',
          points: `${hw - 3},0 ${hw - 10},-3.6 ${hw - 10},3.6`,
          fill: accent,
        }),
        // Laser starburst warning dot
        h('circle', {
          key: 'burst',
          cx: -hw * 0.35,
          cy: 0,
          r: 2.6,
          fill: accent,
          opacity: 0.85,
        }),
      ];
      break;
    }

    case 'hene': {
      const tubeR = Math.min(hd, 14);
      children = [
        // Dual V-clamp mounting rings
        h('rect', {
          key: 'clamp-l',
          x: -hw * 0.58 - 4,
          y: -hd,
          width: 8,
          height: d,
          rx: 1.5,
          fill: '#1e293b',
          stroke: '#475569',
          strokeWidth: 0.9,
        }),
        h('rect', {
          key: 'clamp-r',
          x: hw * 0.42 - 4,
          y: -hd,
          width: 8,
          height: d,
          rx: 1.5,
          fill: '#1e293b',
          stroke: '#475569',
          strokeWidth: 0.9,
        }),
        // Main cylindrical HeNe body
        h('rect', {
          key: 'tube',
          x: -hw,
          y: -tubeR,
          width: w - 4,
          height: tubeR * 2,
          rx: 4,
          fill: '#0f172a',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Specular cylinder highlight line
        h('line', {
          key: 'hi',
          x1: -hw + 6,
          y1: -tubeR + 3.5,
          x2: hw - 10,
          y2: -tubeR + 3.5,
          stroke: 'rgba(226, 232, 240, 0.2)',
          strokeWidth: 1.4,
          strokeLinecap: 'round',
        }),
        // Red aperture bezel
        h('rect', {
          key: 'bezel',
          x: hw - 6,
          y: -6,
          width: 6,
          height: 12,
          rx: 1.5,
          fill: '#334155',
          stroke: accent,
          strokeWidth: 1,
        }),
        // Internal beam arrow
        h('line', {
          key: 'ray',
          x1: -hw * 0.3,
          y1: 0,
          x2: hw - 10,
          y2: 0,
          stroke: accent,
          strokeWidth: 1.5,
        }),
        h('polygon', {
          key: 'ray-head',
          points: `${hw - 7},0 ${hw - 14},-3.2 ${hw - 14},3.2`,
          fill: accent,
        }),
      ];
      break;
    }

    case 'led': {
      const finCount = 5;
      const fins: React.ReactNode[] = [];
      for (let i = 0; i < finCount; i += 1) {
        const fy = -hd + 5 + (i * (d - 10)) / (finCount - 1);
        fins.push(
          h('line', {
            key: `fin-${i}`,
            x1: -hw + 2,
            y1: fy,
            x2: hw * 0.25,
            y2: fy,
            stroke: '#334155',
            strokeWidth: 1.5,
            strokeLinecap: 'round',
          })
        );
      }
      children = [
        // Heatsink enclosure
        h('rect', {
          key: 'sink',
          x: -hw,
          y: -hd + 2,
          width: w * 0.72,
          height: d - 4,
          rx: 3,
          fill: '#131c2e',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        ...fins,
        // SM1 emitter barrel
        h('rect', {
          key: 'barrel',
          x: -hw + w * 0.72,
          y: -hd * 0.5,
          width: w * 0.28,
          height: d * 0.5,
          rx: 1.5,
          fill: metalFill,
          stroke: accent,
          strokeWidth: 1,
        }),
        // LED emitter glow semicircle
        h('path', {
          key: 'dome',
          d: `M ${hw - 4} -5 A 5 5 0 0 1 ${hw - 4} 5 Z`,
          fill: accent,
          opacity: 0.8,
        }),
        // Diverging emission arrow
        h('line', {
          key: 'arrow',
          x1: hw * 0.25,
          y1: 0,
          x2: hw - 5,
          y2: 0,
          stroke: accent,
          strokeWidth: 1.4,
        }),
      ];
      break;
    }

    case 'lens': {
      const lensHalfH = hd - 3;
      const curveX = Math.max(hw * 0.85, 5.5);
      children = [
        // LMR1 mount ring top & bottom retaining tabs
        h('rect', {
          key: 'tab-t',
          x: -hw * 0.65,
          y: -hd,
          width: w * 0.65,
          height: 4,
          rx: 1,
          fill: '#1e293b',
          stroke: bodyStroke,
          strokeWidth: 0.9,
        }),
        h('rect', {
          key: 'tab-b',
          x: -hw * 0.65,
          y: hd - 4,
          width: w * 0.65,
          height: 4,
          rx: 1,
          fill: '#1e293b',
          stroke: bodyStroke,
          strokeWidth: 0.9,
        }),
        // ISO-10110 Biconvex / Plano-Convex optical glass silhouette
        h('path', {
          key: 'glass',
          d: `M 0 ${-lensHalfH} Q ${curveX} 0 0 ${lensHalfH} Q ${-curveX} 0 0 ${-lensHalfH} Z`,
          fill: 'rgba(56, 189, 248, 0.22)',
          stroke: isSelected ? '#ffffff' : accent,
          strokeWidth: isSelected ? 1.6 : 1.35,
        }),
        // Principal optical plane centerline
        h('line', {
          key: 'plane',
          x1: 0,
          y1: -lensHalfH - 1,
          x2: 0,
          y2: lensHalfH + 1,
          stroke: accent,
          strokeWidth: 0.7,
          strokeDasharray: '2 2',
          opacity: 0.75,
        }),
        // ISO lens arrows at tips
        h('path', {
          key: 'tip-t',
          d: `M -3 ${-lensHalfH + 3} L 0 ${-lensHalfH} L 3 ${-lensHalfH + 3}`,
          fill: 'none',
          stroke: accent,
          strokeWidth: 1,
        }),
        h('path', {
          key: 'tip-b',
          d: `M -3 ${lensHalfH - 3} L 0 ${lensHalfH} L 3 ${lensHalfH - 3}`,
          fill: 'none',
          stroke: accent,
          strokeWidth: 1,
        }),
      ];
      break;
    }

    case 'mirror': {
      // Reflects -X incoming (+X dir) into +Z (+Z dir): mirror plane runs from (-r, -r) to (+r, +r)
      // Reflective face points toward (-X, +Z) [bottom-left]; hatched backing on (+X, -Z) [top-right]
      const r = Math.min(hw, hd) - 2;
      const hatches: React.ReactNode[] = [];
      const steps = 5;
      for (let i = 0; i <= steps; i += 1) {
        const t = -0.82 + (i * 1.64) / steps;
        const x0 = t * r;
        const y0 = t * r;
        hatches.push(
          h('line', {
            key: `mh-${i}`,
            x1: x0,
            y1: y0,
            x2: x0 + 4.2,
            y2: y0 - 4.2,
            stroke: '#64748b',
            strokeWidth: 0.9,
          })
        );
      }
      children = [
        // KM100 kinematic L-plate backing behind mirror (+X, -Z quadrant)
        h('polygon', {
          key: 'km100',
          points: `${-r + 2},${-r} ${r},${-r} ${r},${r - 2}`,
          fill: '#131c2e',
          stroke: '#334155',
          strokeWidth: 0.9,
        }),
        // Brass kinematic adjuster screws
        h('circle', {
          key: 'adj-1',
          cx: r - 3.5,
          cy: -r + 3.5,
          r: 2.2,
          fill: '#d97706',
          stroke: '#fef3c7',
          strokeWidth: 0.5,
        }),
        h('circle', {
          key: 'adj-2',
          cx: r - 3.5,
          cy: -1,
          r: 1.8,
          fill: '#b45309',
        }),
        // ISO-10110 hatched backing lines
        ...hatches,
        // Mirror substrate bar
        h('line', {
          key: 'mirror-sub',
          x1: -r,
          y1: -r,
          x2: r,
          y2: r,
          stroke: '#1e293b',
          strokeWidth: 4,
          strokeLinecap: 'round',
        }),
        // Reflective optical face coating
        h('line', {
          key: 'mirror-face',
          x1: -r,
          y1: -r,
          x2: r,
          y2: r,
          stroke: isSelected ? '#ffffff' : accent,
          strokeWidth: 2,
          strokeLinecap: 'round',
        }),
      ];
      break;
    }

    case 'beamsplitter': {
      const s = Math.min(hw, hd) - 1;
      children = [
        // Glass beamsplitter cube
        h('rect', {
          key: 'cube',
          x: -s,
          y: -s,
          width: s * 2,
          height: s * 2,
          rx: 1.5,
          fill: 'rgba(56, 189, 248, 0.14)',
          stroke: isSelected ? '#ffffff' : accent,
          strokeWidth: isSelected ? 1.6 : 1.25,
        }),
        // Diagonal 45° dielectric beamsplitting hypotenuse (-s,-s -> +s,+s)
        h('line', {
          key: 'diag',
          x1: -s + 1,
          y1: -s + 1,
          x2: s - 1,
          y2: s - 1,
          stroke: accent,
          strokeWidth: 1.5,
          strokeDasharray: item.defaultParams?.polarizing ? '3 1.5' : undefined,
        }),
        // Corner glass chamfer highlight
        h('line', {
          key: 'glint',
          x1: -s + 3,
          y1: s - 3,
          x2: -s + 7,
          y2: s - 3,
          stroke: 'rgba(255,255,255,0.35)',
          strokeWidth: 0.9,
          strokeLinecap: 'round',
        }),
      ];
      break;
    }

    case 'polarizer': {
      const halfH = hd - 2;
      children = [
        // LCRM1 rotation ring outer housing
        h('rect', {
          key: 'ring',
          x: -hw,
          y: -halfH,
          width: w,
          height: halfH * 2,
          rx: 3,
          fill: '#151c2f',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Inner polarizer glass element
        h('rect', {
          key: 'elem',
          x: -3,
          y: -halfH + 4,
          width: 6,
          height: (halfH - 4) * 2,
          rx: 1,
          fill: 'rgba(167, 139, 250, 0.25)',
          stroke: accent,
          strokeWidth: 1.1,
        }),
        // Polarization transmission axis double-headed arrow
        h('line', {
          key: 'axis',
          x1: 0,
          y1: -halfH + 6,
          x2: 0,
          y2: halfH - 6,
          stroke: '#f5f3ff',
          strokeWidth: 1.1,
        }),
        h('polygon', {
          key: 'arr-t',
          points: `0,${-halfH + 4} -2.2,${-halfH + 8.5} 2.2,${-halfH + 8.5}`,
          fill: '#f5f3ff',
        }),
        h('polygon', {
          key: 'arr-b',
          points: `0,${halfH - 4} -2.2,${halfH - 8.5} 2.2,${halfH - 8.5}`,
          fill: '#f5f3ff',
        }),
        // Graduated thumbscrew knob on top
        h('circle', {
          key: 'knob',
          cx: 0,
          cy: -halfH - 1.5,
          r: 2.2,
          fill: '#94a3b8',
          stroke: '#0f172a',
          strokeWidth: 0.6,
        }),
      ];
      break;
    }

    case 'waveplate': {
      const halfH = hd - 2;
      children = [
        h('rect', {
          key: 'ring',
          x: -hw,
          y: -halfH,
          width: w,
          height: halfH * 2,
          rx: 2.5,
          fill: '#141e33',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Double parallel quartz retarder lines
        h('line', {
          key: 'q1',
          x1: -2.2,
          y1: -halfH + 3.5,
          x2: -2.2,
          y2: halfH - 3.5,
          stroke: accent,
          strokeWidth: 1.3,
        }),
        h('line', {
          key: 'q2',
          x1: 2.2,
          y1: -halfH + 3.5,
          x2: 2.2,
          y2: halfH - 3.5,
          stroke: accent,
          strokeWidth: 1.3,
        }),
        // Fast-axis diagonal tick
        h('line', {
          key: 'tick',
          x1: -4,
          y1: -4,
          x2: 4,
          y2: 4,
          stroke: '#e0f2fe',
          strokeWidth: 1,
        }),
      ];
      break;
    }

    case 'isolator': {
      children = [
        // Cylindrical Faraday isolator housing
        h('rect', {
          key: 'housing',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 4,
          fill: '#131d2f',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Magnet bands
        h('line', {
          key: 'band-l',
          x1: -hw + 7,
          y1: -hd + 1,
          x2: -hw + 7,
          y2: hd - 1,
          stroke: '#334155',
          strokeWidth: 1.2,
        }),
        h('line', {
          key: 'band-r',
          x1: hw - 7,
          y1: -hd + 1,
          x2: hw - 7,
          y2: hd - 1,
          stroke: '#334155',
          strokeWidth: 1.2,
        }),
        // Bold ISO forward arrow
        h('line', {
          key: 'iso-shaft',
          x1: -hw + 11,
          y1: 0,
          x2: hw - 13,
          y2: 0,
          stroke: accent,
          strokeWidth: 2,
          strokeLinecap: 'round',
        }),
        h('polygon', {
          key: 'iso-head',
          points: `${hw - 9},0 ${hw - 17},-4.5 ${hw - 17},4.5`,
          fill: accent,
        }),
      ];
      break;
    }

    case 'filter': {
      const halfH = hd - 2;
      children = [
        h('rect', {
          key: 'mount',
          x: -hw,
          y: -halfH,
          width: w,
          height: halfH * 2,
          rx: 2,
          fill: '#182234',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        h('rect', {
          key: 'nd',
          x: -2.5,
          y: -halfH + 3,
          width: 5,
          height: (halfH - 3) * 2,
          fill: 'rgba(148, 163, 184, 0.35)',
          stroke: accent,
          strokeWidth: 1,
        }),
        h('line', {
          key: 'diag1',
          x1: -2.5,
          y1: -6,
          x2: 2.5,
          y2: -2,
          stroke: '#cbd5e1',
          strokeWidth: 0.8,
        }),
        h('line', {
          key: 'diag2',
          x1: -2.5,
          y1: 2,
          x2: 2.5,
          y2: 6,
          stroke: '#cbd5e1',
          strokeWidth: 0.8,
        }),
      ];
      break;
    }

    case 'iris': {
      const halfH = hd - 2;
      children = [
        h('rect', {
          key: 'ring',
          x: -hw,
          y: -halfH,
          width: w,
          height: halfH * 2,
          rx: 1.5,
          fill: '#111827',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Top & bottom aperture iris blades leaving optical pinhole gap
        h('line', {
          key: 'blade-t',
          x1: 0,
          y1: -halfH + 1,
          x2: 0,
          y2: -4,
          stroke: '#e2e8f0',
          strokeWidth: 2.2,
          strokeLinecap: 'round',
        }),
        h('line', {
          key: 'blade-b',
          x1: 0,
          y1: 4,
          x2: 0,
          y2: halfH - 1,
          stroke: '#e2e8f0',
          strokeWidth: 2.2,
          strokeLinecap: 'round',
        }),
        // Lever handle sticking out top
        h('line', {
          key: 'lever',
          x1: 0,
          y1: -halfH,
          x2: 3,
          y2: -halfH - 4,
          stroke: '#94a3b8',
          strokeWidth: 1.3,
          strokeLinecap: 'round',
        }),
      ];
      break;
    }

    case 'fiberport': {
      children = [
        // 5-axis FiberPort main anodized flexure cube
        h('rect', {
          key: 'body',
          x: -hw + 2,
          y: -hd,
          width: w - 6,
          height: d,
          rx: 2.5,
          fill: '#172033',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // -X free-space collimating asphere lens arc
        h('path', {
          key: 'asphere',
          d: `M ${-hw + 2} -7 Q ${-hw - 2} 0 ${-hw + 2} 7`,
          fill: 'rgba(56, 189, 248, 0.25)',
          stroke: '#38bdf8',
          strokeWidth: 1.3,
        }),
        // +X brass/gold FC/PC bulkhead connector nose
        h('rect', {
          key: 'fc',
          x: hw - 4,
          y: -4.5,
          width: 4.5,
          height: 9,
          rx: 1,
          fill: '#d97706',
          stroke: '#fcd34d',
          strokeWidth: 0.8,
        }),
        // 3 fine-pitch alignment screw dots
        h('circle', { key: 's1', cx: -1, cy: -hd + 4.5, r: 1.6, fill: '#94a3b8' }),
        h('circle', { key: 's2', cx: -1, cy: hd - 4.5, r: 1.6, fill: '#94a3b8' }),
        h('circle', { key: 's3', cx: 2, cy: 0, r: 1.8, fill: accent }),
      ];
      break;
    }

    case 'fiber-collimator': {
      children = [
        h('rect', {
          key: 'barrel',
          x: -hw + 2,
          y: -hd * 0.75,
          width: w - 6,
          height: d * 0.75,
          rx: 2,
          fill: '#1e293b',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        h('path', {
          key: 'lens',
          d: `M ${-hw + 2} ${-hd * 0.6} Q ${-hw - 1.5} 0 ${-hw + 2} ${hd * 0.6}`,
          fill: 'rgba(56, 189, 248, 0.3)',
          stroke: '#38bdf8',
          strokeWidth: 1.2,
        }),
        h('rect', {
          key: 'fc',
          x: hw - 4,
          y: -3.5,
          width: 4,
          height: 7,
          rx: 1,
          fill: '#d97706',
          stroke: '#fcd34d',
          strokeWidth: 0.7,
        }),
      ];
      break;
    }

    case 'fiber-clamp': {
      children = [
        // V-groove base block
        h('rect', {
          key: 'base',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 2.5,
          fill: '#131d2f',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Machined V-groove rails
        h('line', {
          key: 'vg-t',
          x1: -hw + 2,
          y1: -3.2,
          x2: hw - 2,
          y2: -3.2,
          stroke: '#475569',
          strokeWidth: 1,
        }),
        h('line', {
          key: 'vg-b',
          x1: -hw + 2,
          y1: 3.2,
          x2: hw - 2,
          y2: 3.2,
          stroke: '#475569',
          strokeWidth: 1,
        }),
        // Fiber channel strand
        h('line', {
          key: 'fiber',
          x1: -hw,
          y1: 0,
          x2: hw,
          y2: 0,
          stroke: accent,
          strokeWidth: 1.6,
        }),
        // Magnetic hold-down clamp arm
        h('rect', {
          key: 'arm',
          x: -5,
          y: -hd + 2,
          width: 10,
          height: d - 4,
          rx: 1.5,
          fill: 'rgba(30, 41, 59, 0.85)',
          stroke: '#94a3b8',
          strokeWidth: 0.8,
        }),
      ];
      break;
    }

    case 'fiber-coupler': {
      children = [
        // Fused biconical coupler enclosure
        h('rect', {
          key: 'box',
          x: -hw + 4,
          y: -hd,
          width: w - 8,
          height: d,
          rx: 3,
          fill: '#141c2f',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Y-branching 50:50 optical fiber paths
        h('path', {
          key: 'y-top',
          d: `M ${-hw} 0 L -6 0 C 4 0 8 -8 ${hw} -8`,
          fill: 'none',
          stroke: accent,
          strokeWidth: 1.6,
        }),
        h('path', {
          key: 'y-bot',
          d: `M ${-hw} 0 L -6 0 C 4 0 8 8 ${hw} 8`,
          fill: 'none',
          stroke: accent,
          strokeWidth: 1.6,
        }),
        // Coupling waist dot
        h('circle', {
          key: 'waist',
          cx: -4,
          cy: 0,
          r: 2.4,
          fill: '#fbbf24',
        }),
      ];
      break;
    }

    case 'fiber-paddles': {
      const paddleXs = [-hw * 0.48, 0, hw * 0.48];
      const paddleR = Math.min(hd * 0.68, 16);
      children = [
        // Base rail
        h('rect', {
          key: 'rail',
          x: -hw,
          y: -6,
          width: w,
          height: 12,
          rx: 2.5,
          fill: '#131c2e',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Connecting fiber line
        h('line', {
          key: 'line',
          x1: -hw,
          y1: 0,
          x2: hw,
          y2: 0,
          stroke: accent,
          strokeWidth: 1.3,
        }),
        // 3 Bat-ear polarization controller paddles
        ...paddleXs.map((px, idx) =>
          h('g', { key: `pad-${idx}`, transform: `translate(${px}, 0)` }, [
            h('ellipse', {
              key: 'ear',
              cx: 0,
              cy: 0,
              rx: 8,
              ry: paddleR,
              fill: '#1e293b',
              stroke: isSelected ? '#ffffff' : accent,
              strokeWidth: 1.15,
            }),
            h('ellipse', {
              key: 'coil',
              cx: 0,
              cy: 0,
              rx: 5.5,
              ry: paddleR - 3,
              fill: 'none',
              stroke: '#fbbf24',
              strokeWidth: 1,
              strokeDasharray: '2 1.5',
            }),
          ])
        ),
      ];
      break;
    }

    case 'voa': {
      children = [
        h('rect', {
          key: 'body',
          x: -hw,
          y: -hd * 0.72,
          width: w,
          height: d * 0.72,
          rx: 2.5,
          fill: '#151e30',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Side micrometer barrel
        h('rect', {
          key: 'micro',
          x: -5,
          y: -hd - 2,
          width: 10,
          height: 8,
          rx: 1.5,
          fill: '#334155',
          stroke: '#94a3b8',
          strokeWidth: 0.8,
        }),
        // Variable attenuation arrow symbol
        h('line', {
          key: 'beam',
          x1: -hw + 4,
          y1: 0,
          x2: hw - 4,
          y2: 0,
          stroke: accent,
          strokeWidth: 1.5,
        }),
        h('line', {
          key: 'slash',
          x1: -6,
          y1: 6,
          x2: 6,
          y2: -6,
          stroke: '#f8fafc',
          strokeWidth: 1.2,
        }),
      ];
      break;
    }

    case 'opa-chip': {
      // PIC-OPA chip with -X edge coupler, 1xN binary splitter tree, TiN phase shifters, and parallel +X emitter ticks!
      const is2D = item.partNumber.includes('2D');
      const emitterCount = 8;
      const emitterYs: number[] = [];
      for (let i = 0; i < emitterCount; i += 1) {
        emitterYs.push(-hd + 5 + (i * (d - 10)) / (emitterCount - 1));
      }

      const treePaths: React.ReactNode[] = [
        // Input taper waveguide from -X
        h('line', {
          key: 'wg-in',
          x1: -hw,
          y1: 0,
          x2: -hw + 7,
          y2: 0,
          stroke: '#ff4d8d',
          strokeWidth: 1.4,
        }),
      ];

      // 1->2->4->8 splitter branches
      const mid1X = -hw + 12;
      const mid2X = -hw + 18;
      const shifterX1 = -hw + 19;
      const shifterX2 = hw - 7;

      const level1Ys = [-hd * 0.42, hd * 0.42];
      level1Ys.forEach((y1, idx) => {
        treePaths.push(
          h('path', {
            key: `l1-${idx}`,
            d: `M ${-hw + 7} 0 C ${-hw + 9.5} 0 ${mid1X - 2} ${y1} ${mid1X} ${y1}`,
            fill: 'none',
            stroke: '#34d399',
            strokeWidth: 0.9,
          })
        );
      });

      emitterYs.forEach((ey, idx) => {
        const parentY = idx < emitterCount / 2 ? level1Ys[0] : level1Ys[1];
        treePaths.push(
          h('path', {
            key: `l2-${idx}`,
            d: `M ${mid1X} ${parentY} C ${mid1X + 3} ${parentY} ${mid2X - 2} ${ey} ${mid2X} ${ey}`,
            fill: 'none',
            stroke: '#34d399',
            strokeWidth: 0.75,
          }),
          // Gold TiN thermo-optic phase shifter trace
          h('line', {
            key: `tin-${idx}`,
            x1: shifterX1,
            y1: ey,
            x2: shifterX2,
            y2: ey,
            stroke: '#f59e0b',
            strokeWidth: 1.05,
          }),
          // Parallel +X emitter facet tick
          h('line', {
            key: `em-${idx}`,
            x1: shifterX2,
            y1: ey,
            x2: hw + 1.5,
            y2: ey,
            stroke: '#ff6b4a',
            strokeWidth: 1.15,
          })
        );
      });

      children = [
        // Submount carrier
        h('rect', {
          key: 'submount',
          x: -hw - 1.5,
          y: -hd - 1.5,
          width: w + 3,
          height: d + 3,
          rx: 2.5,
          fill: '#0f172a',
          stroke: '#334155',
          strokeWidth: 0.8,
        }),
        // SOI Silicon Photonic Die
        h('rect', {
          key: 'die',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 1.5,
          fill: '#082022',
          stroke: isSelected ? '#ffffff' : accent,
          strokeWidth: isSelected ? 1.5 : 1.15,
        }),
        ...treePaths,
        // +X Parallel Emitter Facet Bar
        h('line', {
          key: 'facet-bar',
          x1: hw,
          y1: -hd + 2.5,
          x2: hw,
          y2: hd - 2.5,
          stroke: '#ff6b4a',
          strokeWidth: 1.5,
        }),
        // Subtle 2D matrix indicator dots if PIC-OPA-2D
        ...(is2D
          ? [
              h('rect', {
                key: 'badge-2d',
                x: -hw + 2,
                y: -hd + 2,
                width: 9,
                height: 5.5,
                rx: 1,
                fill: 'rgba(52, 211, 153, 0.25)',
                stroke: '#34d399',
                strokeWidth: 0.5,
              }),
            ]
          : []),
      ];
      break;
    }

    case 'wg-chip': {
      children = [
        h('rect', {
          key: 'die',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 1.5,
          fill: '#081f1e',
          stroke: isSelected ? '#ffffff' : accent,
          strokeWidth: isSelected ? 1.5 : 1.15,
        }),
        // Straight glowing silicon strip waveguide
        h('line', {
          key: 'wg',
          x1: -hw,
          y1: 0,
          x2: hw,
          y2: 0,
          stroke: '#34d399',
          strokeWidth: 1.8,
        }),
        // Inverse-taper flares at -X and +X facets
        h('polygon', {
          key: 'taper-l',
          points: `${-hw},-2.2 ${-hw + 5},0 ${-hw},2.2`,
          fill: '#34d399',
        }),
        h('polygon', {
          key: 'taper-r',
          points: `${hw},-2.2 ${hw - 5},0 ${hw},2.2`,
          fill: '#34d399',
        }),
      ];
      break;
    }

    case 'mzi-chip': {
      children = [
        h('rect', {
          key: 'die',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 1.5,
          fill: '#082026',
          stroke: isSelected ? '#ffffff' : accent,
          strokeWidth: isSelected ? 1.5 : 1.15,
        }),
        // MZI upper arm + gold TiN heater
        h('path', {
          key: 'arm-u',
          d: `M ${-hw} 0 L -10 0 C -7 0 -6 -6 -2 -6 L 4 -6 C 8 -6 10 -5 ${hw} -5`,
          fill: 'none',
          stroke: '#2dd4bf',
          strokeWidth: 1.25,
        }),
        h('line', {
          key: 'heater',
          x1: -3,
          y1: -6,
          x2: 5,
          y2: -6,
          stroke: '#f59e0b',
          strokeWidth: 2.2,
          strokeLinecap: 'round',
        }),
        // MZI lower arm
        h('path', {
          key: 'arm-l',
          d: `M ${-hw} 0 L -10 0 C -7 0 -6 6 -2 6 L 4 6 C 8 6 10 5 ${hw} 5`,
          fill: 'none',
          stroke: '#2dd4bf',
          strokeWidth: 1.25,
        }),
      ];
      break;
    }

    case 'mrr-chip': {
      children = [
        h('rect', {
          key: 'die',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 1.5,
          fill: '#071d29',
          stroke: isSelected ? '#ffffff' : accent,
          strokeWidth: isSelected ? 1.5 : 1.15,
        }),
        // Bus waveguide
        h('path', {
          key: 'bus',
          d: `M ${-hw} 0 L -8 0 C -4 0 -4 -4 0 -4 L ${hw} -4`,
          fill: 'none',
          stroke: '#22d3ee',
          strokeWidth: 1.25,
        }),
        // Micro-ring resonator
        h('circle', {
          key: 'ring',
          cx: 1,
          cy: 1.5,
          r: 4.2,
          fill: 'none',
          stroke: '#f59e0b',
          strokeWidth: 1.35,
        }),
        // Drop waveguide
        h('line', {
          key: 'drop',
          x1: -6,
          y1: 6.5,
          x2: hw,
          y2: 6.5,
          stroke: '#22d3ee',
          strokeWidth: 1.15,
        }),
      ];
      break;
    }

    case 'power-meter': {
      const scrW = w * 0.62;
      const scrH = d * 0.56;
      children = [
        // Console tabletop chassis
        h('rect', {
          key: 'chassis',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 5,
          fill: '#131b2c',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // FC/PC optical input collar at -X
        h('rect', {
          key: 'in-port',
          x: -hw - 3,
          y: -5,
          width: 4,
          height: 10,
          rx: 1,
          fill: '#d97706',
          stroke: '#fcd34d',
          strokeWidth: 0.7,
        }),
        // Recessed touchscreen / OLED bezel
        h('rect', {
          key: 'screen',
          x: -scrW * 0.5 + 3,
          y: -scrH * 0.5 - 4,
          width: scrW,
          height: scrH,
          rx: 3,
          fill: '#050a14',
          stroke: '#334155',
          strokeWidth: 0.9,
        }),
        // Simulated live readout bar & trace on console screen
        h('polyline', {
          key: 'trace',
          points: `${-scrW * 0.38 + 3},6 ${-scrW * 0.15 + 3},-4 ${scrW * 0.08 + 3},2 ${scrW * 0.35 + 3},-10`,
          fill: 'none',
          stroke: '#34d399',
          strokeWidth: 1.5,
          strokeLinecap: 'round',
          strokeLinejoin: 'round',
        }),
        h('rect', {
          key: 'bar-bg',
          x: -scrW * 0.38 + 3,
          y: scrH * 0.28 - 4,
          width: scrW * 0.76,
          height: 4,
          rx: 1.5,
          fill: '#1e293b',
        }),
        h('rect', {
          key: 'bar-fg',
          x: -scrW * 0.38 + 3,
          y: scrH * 0.28 - 4,
          width: scrW * 0.54,
          height: 4,
          rx: 1.5,
          fill: accent,
        }),
        // Bottom tactile button strip
        h('circle', { key: 'btn1', cx: -12, cy: hd - 11, r: 2.5, fill: '#334155' }),
        h('circle', { key: 'btn2', cx: 0, cy: hd - 11, r: 2.5, fill: '#334155' }),
        h('circle', { key: 'btn3', cx: 12, cy: hd - 11, r: 2.5, fill: accent }),
      ];
      break;
    }

    case 'detector-head': {
      children = [
        // Anodized photodiode housing
        h('rect', {
          key: 'body',
          x: -hw + 2,
          y: -hd,
          width: w - 4,
          height: d,
          rx: 3,
          fill: '#161d2f',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Active InGaAs sensor window on -X face
        h('rect', {
          key: 'window',
          x: -hw,
          y: -Math.min(hd * 0.55, 8),
          width: 3.5,
          height: Math.min(d * 0.55, 16),
          rx: 1,
          fill: '#34d399',
          opacity: 0.85,
        }),
        // Photodiode ISO schematic triangle + bar
        h('polygon', {
          key: 'diode',
          points: `-4,-5 4,0 -4,5`,
          fill: 'none',
          stroke: accent,
          strokeWidth: 1.2,
        }),
        h('line', {
          key: 'cathode',
          x1: 4,
          y1: -5.5,
          x2: 4,
          y2: 5.5,
          stroke: accent,
          strokeWidth: 1.3,
        }),
        // Rear SMA/BNC jack stub on +X
        h('rect', {
          key: 'sma',
          x: hw - 2,
          y: -3,
          width: 4,
          height: 6,
          rx: 1,
          fill: '#d97706',
        }),
      ];
      break;
    }

    case 'camera': {
      children = [
        // Zelux CMOS camera enclosure
        h('rect', {
          key: 'body',
          x: -hw + 6,
          y: -hd,
          width: w - 8,
          height: d,
          rx: 3,
          fill: '#151c2e',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // C-mount lens barrel on -X
        h('rect', {
          key: 'cmount',
          x: -hw,
          y: -hd * 0.52,
          width: 7,
          height: d * 0.52,
          rx: 1.5,
          fill: '#1e293b',
          stroke: accent,
          strokeWidth: 1,
        }),
        // Sensor focal-plane crosshair inside body
        h('rect', {
          key: 'sensor',
          x: -4,
          y: -7,
          width: 12,
          height: 14,
          rx: 1.5,
          fill: '#081020',
          stroke: accent,
          strokeWidth: 0.9,
        }),
        h('line', {
          key: 'ch-x',
          x1: -2,
          y1: 0,
          x2: 6,
          y2: 0,
          stroke: '#34d399',
          strokeWidth: 0.8,
        }),
        h('line', {
          key: 'ch-y',
          x1: 2,
          y1: -5,
          x2: 2,
          y2: 5,
          stroke: '#34d399',
          strokeWidth: 0.8,
        }),
        // USB3 rear port tab
        h('rect', {
          key: 'usb',
          x: hw - 2,
          y: -4,
          width: 3,
          height: 8,
          rx: 0.8,
          fill: '#38bdf8',
        }),
      ];
      break;
    }

    case 'screen': {
      // VRC4 Far-Field IR Projection Screen (narrow X, wide Z)
      const tickCount = 9;
      const ticks: React.ReactNode[] = [];
      for (let i = 0; i < tickCount; i += 1) {
        const ty = -hd + 10 + (i * (d - 20)) / (tickCount - 1);
        const isCenter = i === Math.floor(tickCount / 2);
        ticks.push(
          h('line', {
            key: `st-${i}`,
            x1: -hw,
            y1: ty,
            x2: isCenter ? -hw + 7 : -hw + 4.5,
            y2: ty,
            stroke: isCenter ? '#ff4d8d' : '#22d3ee',
            strokeWidth: isCenter ? 1.4 : 0.9,
          })
        );
      }
      children = [
        // Dual CF125 end-post base clamps
        h('rect', {
          key: 'clamp-top',
          x: -hw - 3,
          y: -hd - 2,
          width: w + 6,
          height: 8,
          rx: 1.5,
          fill: '#1e293b',
          stroke: '#475569',
          strokeWidth: 0.9,
        }),
        h('rect', {
          key: 'clamp-bot',
          x: -hw - 3,
          y: hd - 6,
          width: w + 6,
          height: 8,
          rx: 1.5,
          fill: '#1e293b',
          stroke: '#475569',
          strokeWidth: 0.9,
        }),
        // Main anodized aluminum target frame
        h('rect', {
          key: 'frame',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 2,
          fill: '#101829',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        // Active IR up-converting phosphor target strip on -X facing face
        h('rect', {
          key: 'phosphor',
          x: -hw,
          y: -hd + 6,
          width: 3.5,
          height: d - 12,
          rx: 1,
          fill: '#22d3ee',
          opacity: 0.85,
        }),
        // Calibrated ±45° angular reticle ticks
        ...ticks,
      ];
      break;
    }

    case 'stage': {
      const isRotary = item.partNumber === 'PR01' || item.subcategory.includes('Rotation');
      const axes = typeof item.defaultParams?.axes === 'number' ? item.defaultParams.axes : 1;
      children = [
        h('rect', {
          key: 'plat',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 3,
          fill: '#14192b',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        ...(isRotary
          ? [
              h('circle', {
                key: 'dial',
                cx: 0,
                cy: 0,
                r: Math.min(hw, hd) - 5,
                fill: '#0b1120',
                stroke: accent,
                strokeWidth: 1.1,
                strokeDasharray: '3 2',
              }),
              h('circle', {
                key: 'bore',
                cx: 0,
                cy: 0,
                r: Math.min(hw, hd) * 0.35,
                fill: bodyDark,
                stroke: '#475569',
                strokeWidth: 0.8,
              }),
            ]
          : [
              // Crossed linear travel rails
              h('rect', {
                key: 'inner',
                x: -hw + 6,
                y: -hd + 6,
                width: w - 12,
                height: d - 12,
                rx: 2,
                fill: '#0e1424',
                stroke: accent,
                strokeWidth: 0.9,
              }),
              h('line', {
                key: 'ax-x',
                x1: -hw + 12,
                y1: 0,
                x2: hw - 12,
                y2: 0,
                stroke: accent,
                strokeWidth: 0.9,
                strokeDasharray: '2.5 2',
              }),
              ...(axes >= 2
                ? [
                    h('line', {
                      key: 'ax-z',
                      x1: 0,
                      y1: -hd + 12,
                      x2: 0,
                      y2: hd - 12,
                      stroke: accent,
                      strokeWidth: 0.9,
                      strokeDasharray: '2.5 2',
                    }),
                  ]
                : []),
            ]),
        // Micrometer drive barrel on +Z edge
        h('rect', {
          key: 'mic-z',
          x: -4,
          y: hd,
          width: 8,
          height: 8,
          rx: 1.5,
          fill: '#475569',
          stroke: '#cbd5e1',
          strokeWidth: 0.7,
        }),
        ...(axes >= 3
          ? [
              h('rect', {
                key: 'mic-x',
                x: hw,
                y: -4,
                width: 8,
                height: 8,
                rx: 1.5,
                fill: '#475569',
                stroke: '#cbd5e1',
                strokeWidth: 0.7,
              }),
            ]
          : []),
      ];
      break;
    }

    case 'post-mount': {
      const r = Math.min(hw, hd) * 0.42;
      children = [
        h('rect', {
          key: 'base',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: Math.min(hw, hd) * 0.35,
          fill: bodyFill,
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        h('circle', {
          key: 'post',
          cx: 0,
          cy: 0,
          r: Math.max(r, 3.2),
          fill: '#1e293b',
          stroke: accent,
          strokeWidth: 1,
        }),
        h('line', {
          key: 'cx',
          x1: -r * 0.65,
          y1: 0,
          x2: r * 0.65,
          y2: 0,
          stroke: '#94a3b8',
          strokeWidth: 0.7,
        }),
        h('line', {
          key: 'cy',
          x1: 0,
          y1: -r * 0.65,
          x2: 0,
          y2: r * 0.65,
          stroke: '#94a3b8',
          strokeWidth: 0.7,
        }),
      ];
      break;
    }

    case 'breadboard':
    default: {
      children = [
        h('rect', {
          key: 'bb',
          x: -hw,
          y: -hd,
          width: w,
          height: d,
          rx: 3,
          fill: '#0f172a',
          stroke: bodyStroke,
          strokeWidth: bodyStrokeW,
        }),
        h('circle', { key: 'h1', cx: -hw * 0.5, cy: -hd * 0.4, r: 2, fill: '#475569' }),
        h('circle', { key: 'h2', cx: 0, cy: -hd * 0.4, r: 2, fill: '#475569' }),
        h('circle', { key: 'h3', cx: hw * 0.5, cy: -hd * 0.4, r: 2, fill: '#475569' }),
        h('circle', { key: 'h4', cx: -hw * 0.5, cy: hd * 0.4, r: 2, fill: '#475569' }),
        h('circle', { key: 'h5', cx: 0, cy: hd * 0.4, r: 2, fill: '#475569' }),
        h('circle', { key: 'h6', cx: hw * 0.5, cy: hd * 0.4, r: 2, fill: '#475569' }),
      ];
      break;
    }
  }

  return h('g', { className: 'designer-symbol-2d' }, selectionHalo, ...children);
}

/**
 * Render a normalized mini SVG preview icon for catalog cards & inspector headers.
 */
export function renderCatalogIconSVG(
  item: ThorlabsCatalogItem,
  size = 34
): React.ReactElement {
  const w = Math.max(item.footprintMm.width, 14);
  const d = Math.max(item.footprintMm.depth, 14);
  const span = Math.max(w, d) * 1.32;
  const half = span * 0.5;

  return h(
    'svg',
    {
      width: size,
      height: size,
      viewBox: `${-half} ${-half} ${span} ${span}`,
      className: 'designer-mini-icon-svg',
      'aria-hidden': true,
    },
    renderSymbol2D(item, false)
  );
}
