import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Download, Pin, RotateCcw, Trash2 } from 'lucide-react';
import { triggerTextDownload } from '../circuit/labExports';

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  xs: number[];
  ys: number[];
  dashed?: boolean;
  unit?: string;
}

export interface ChartMarker {
  x: number;
  y: number;
  label: string;
  color?: string;
}

export interface InteractiveChartCanvasProps {
  title: string;
  xLabel: string;
  yLabel: string;
  series: ChartSeries[];
  markers?: ChartMarker[];
  height?: number;
  allowDbToggle?: boolean;
  defaultDb?: boolean;
  allowPinCompare?: boolean;
  dataTestId?: string;
  csvFilename?: string;
}

interface ViewportBounds {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

interface PinnedRun {
  id: string;
  label: string;
  color: string;
  xs: number[];
  ys: number[];
  unit?: string;
}

const PIN_COLORS = ['#a78bfa', '#f472b6', '#fb923c'] as const;
const PAD_L = 54;
const PAD_R = 16;
const PAD_T = 16;
const PAD_B = 34;

function toDisplayY(val: number, dbMode: boolean): number {
  if (!dbMode) return val;
  return 10 * Math.log10(Math.max(1e-12, Math.abs(val)));
}

function interpolateY(xs: number[], ys: number[], targetX: number): number | null {
  const n = Math.min(xs.length, ys.length);
  if (n === 0) return null;
  if (n === 1) return ys[0];

  // Find nearest segment or closest point
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < n; i += 1) {
    const d = Math.abs(xs[i] - targetX);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
    if (i < n - 1) {
      const x0 = xs[i];
      const x1 = xs[i + 1];
      if ((targetX >= x0 && targetX <= x1) || (targetX >= x1 && targetX <= x0)) {
        const span = x1 - x0;
        if (Math.abs(span) > 1e-12) {
          const t = (targetX - x0) / span;
          return ys[i] + (ys[i + 1] - ys[i]) * t;
        }
      }
    }
  }
  return ys[bestIdx];
}

function formatTick(v: number): string {
  if (!Number.isFinite(v)) return '0';
  const abs = Math.abs(v);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 100) return v.toFixed(1);
  if (abs >= 1) return v.toFixed(2);
  if (abs >= 0.01) return v.toFixed(3);
  if (abs === 0) return '0';
  return v.toExponential(1);
}

export const InteractiveChartCanvas: React.FC<InteractiveChartCanvasProps> = ({
  title,
  xLabel,
  yLabel,
  series,
  markers = [],
  height = 210,
  allowDbToggle = false,
  defaultDb = false,
  allowPinCompare = false,
  dataTestId,
  csvFilename,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [dbMode, setDbMode] = useState(Boolean(allowDbToggle && defaultDb));
  const [pinnedRuns, setPinnedRuns] = useState<PinnedRun[]>([]);
  const [customBounds, setCustomBounds] = useState<ViewportBounds | null>(null);
  const [hoverPx, setHoverPx] = useState<{ x: number; y: number } | null>(null);
  const [canvasWidth, setCanvasWidth] = useState(520);

  const panStateRef = useRef<{
    pointerId: number;
    startClientX: number;
    startClientY: number;
    originBounds: ViewportBounds;
  } | null>(null);

  // Merge active series with pinned comparison overlays
  const allSeries = useMemo<ChartSeries[]>(() => {
    const pinnedAsSeries: ChartSeries[] = pinnedRuns.map((p) => ({
      id: p.id,
      label: p.label,
      color: p.color,
      xs: p.xs,
      ys: p.ys,
      dashed: true,
      unit: p.unit,
    }));
    return [...pinnedAsSeries, ...series];
  }, [series, pinnedRuns]);

  // Compute automatic data bounds
  const autoBounds = useMemo<ViewportBounds>(() => {
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;

    for (const s of allSeries) {
      const n = Math.min(s.xs.length, s.ys.length);
      for (let i = 0; i < n; i += 1) {
        const xv = s.xs[i];
        const yv = toDisplayY(s.ys[i], dbMode);
        if (Number.isFinite(xv)) {
          if (xv < xMin) xMin = xv;
          if (xv > xMax) xMax = xv;
        }
        if (Number.isFinite(yv)) {
          if (yv < yMin) yMin = yv;
          if (yv > yMax) yMax = yv;
        }
      }
    }
    for (const m of markers) {
      const yv = toDisplayY(m.y, dbMode);
      if (Number.isFinite(m.x)) {
        if (m.x < xMin) xMin = m.x;
        if (m.x > xMax) xMax = m.x;
      }
      if (Number.isFinite(yv)) {
        if (yv < yMin) yMin = yv;
        if (yv > yMax) yMax = yv;
      }
    }

    if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) {
      xMin = 0;
      xMax = 1;
    }
    if (Math.abs(xMax - xMin) < 1e-9) {
      xMin -= 0.5;
      xMax += 0.5;
    }

    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = 0;
      yMax = 1;
    }
    const ySpan = Math.abs(yMax - yMin);
    if (ySpan < 1e-9) {
      yMin -= 0.5;
      yMax += 0.5;
    } else {
      const pad = ySpan * 0.1;
      yMin -= pad;
      yMax += pad;
    }

    return { xMin, xMax, yMin, yMax };
  }, [allSeries, markers, dbMode]);

  const activeBounds = customBounds ?? autoBounds;

  // Responsive canvas width via ResizeObserver
  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        if (w > 80) setCanvasWidth(w);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Draw crisp high-DPI chart
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(200, canvasWidth);
    const h = Math.max(120, height);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Background
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    const plotW = Math.max(40, w - PAD_L - PAD_R);
    const plotH = Math.max(40, h - PAD_T - PAD_B);
    const { xMin, xMax, yMin, yMax } = activeBounds;
    const xSpan = Math.max(1e-12, xMax - xMin);
    const ySpan = Math.max(1e-12, yMax - yMin);

    const toPxX = (x: number) => PAD_L + ((x - xMin) / xSpan) * plotW;
    const toPxY = (y: number) => PAD_T + (1 - (y - yMin) / ySpan) * plotH;

    // Gridlines & tick labels
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = '#94a3b8';

    const yTicks = 4;
    for (let i = 0; i <= yTicks; i += 1) {
      const frac = i / yTicks;
      const py = PAD_T + frac * plotH;
      const yVal = yMax - frac * ySpan;
      ctx.beginPath();
      ctx.moveTo(PAD_L, py);
      ctx.lineTo(PAD_L + plotW, py);
      ctx.stroke();

      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatTick(yVal), PAD_L - 6, py);
    }

    const xTicks = 5;
    for (let i = 0; i <= xTicks; i += 1) {
      const frac = i / xTicks;
      const px = PAD_L + frac * plotW;
      const xVal = xMin + frac * xSpan;
      ctx.beginPath();
      ctx.moveTo(px, PAD_T);
      ctx.lineTo(px, PAD_T + plotH);
      ctx.stroke();

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(formatTick(xVal), px, PAD_T + plotH + 5);
    }

    // Plot frame
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.strokeRect(PAD_L, PAD_T, plotW, plotH);

    // Axis labels
    ctx.fillStyle = '#64748b';
    ctx.font = '10px "IBM Plex Sans", -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(xLabel, PAD_L + plotW * 0.5, h - 2);

    ctx.save();
    ctx.translate(12, PAD_T + plotH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(dbMode ? `${yLabel} (dB)` : yLabel, 0, 0);
    ctx.restore();

    // Clip to plot area for series & markers
    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD_L, PAD_T, plotW, plotH);
    ctx.clip();

    // Draw series
    for (const s of allSeries) {
      const n = Math.min(s.xs.length, s.ys.length);
      if (n === 0) continue;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i += 1) {
        const xv = s.xs[i];
        const yv = toDisplayY(s.ys[i], dbMode);
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
        const px = toPxX(xv);
        const py = toPxY(yv);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.dashed ? 1.5 : 2.0;
      ctx.setLineDash(s.dashed ? [5, 4] : []);
      ctx.stroke();
      ctx.setLineDash([]);

      // Small data dots when series has <= 40 points
      if (n <= 40 && !s.dashed) {
        ctx.fillStyle = s.color;
        for (let i = 0; i < n; i += 1) {
          const xv = s.xs[i];
          const yv = toDisplayY(s.ys[i], dbMode);
          if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
          ctx.beginPath();
          ctx.arc(toPxX(xv), toPxY(yv), 2.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Draw markers (e.g. optimal point)
    for (const m of markers) {
      const yv = toDisplayY(m.y, dbMode);
      if (!Number.isFinite(m.x) || !Number.isFinite(yv)) continue;
      const px = toPxX(m.x);
      const py = toPxY(yv);
      const col = m.color ?? '#fbbf24';

      ctx.strokeStyle = `${col}88`;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, PAD_T);
      ctx.lineTo(px, PAD_T + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.strokeStyle = '#070c17';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.font = 'bold 10px "JetBrains Mono", ui-monospace, monospace';
      const labelW = ctx.measureText(m.label).width + 10;
      const lx = Math.min(PAD_L + plotW - labelW - 4, Math.max(PAD_L + 4, px + 8));
      const ly = Math.max(PAD_T + 4, py - 20);
      ctx.fillStyle = 'rgba(7, 12, 23, 0.9)';
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.fillRect(lx, ly, labelW, 16);
      ctx.strokeRect(lx, ly, labelW, 16);
      ctx.fillStyle = col;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(m.label, lx + 5, ly + 8);
    }

    // Hover crosshair + interpolated dots
    if (
      hoverPx &&
      hoverPx.x >= PAD_L &&
      hoverPx.x <= PAD_L + plotW &&
      hoverPx.y >= PAD_T &&
      hoverPx.y <= PAD_T + plotH
    ) {
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hoverPx.x, PAD_T);
      ctx.lineTo(hoverPx.x, PAD_T + plotH);
      ctx.moveTo(PAD_L, hoverPx.y);
      ctx.lineTo(PAD_L + plotW, hoverPx.y);
      ctx.stroke();
      ctx.setLineDash([]);

      const hoverXVal = xMin + ((hoverPx.x - PAD_L) / plotW) * xSpan;
      for (const s of allSeries) {
        const yRaw = interpolateY(s.xs, s.ys, hoverXVal);
        if (yRaw === null || !Number.isFinite(yRaw)) continue;
        const yDisp = toDisplayY(yRaw, dbMode);
        const py = toPxY(yDisp);
        ctx.beginPath();
        ctx.arc(hoverPx.x, py, 3.6, 0, Math.PI * 2);
        ctx.fillStyle = s.color;
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    ctx.restore();
    ctx.restore();
  }, [allSeries, markers, activeBounds, dbMode, hoverPx, canvasWidth, height, xLabel, yLabel]);

  const hoverReadout = useMemo(() => {
    if (!hoverPx) return null;
    const plotW = Math.max(40, canvasWidth - PAD_L - PAD_R);
    const plotH = Math.max(40, height - PAD_T - PAD_B);
    if (
      hoverPx.x < PAD_L ||
      hoverPx.x > PAD_L + plotW ||
      hoverPx.y < PAD_T ||
      hoverPx.y > PAD_T + plotH
    ) {
      return null;
    }
    const xVal =
      activeBounds.xMin +
      ((hoverPx.x - PAD_L) / plotW) * (activeBounds.xMax - activeBounds.xMin);
    const values = allSeries
      .map((s) => {
        const yRaw = interpolateY(s.xs, s.ys, xVal);
        if (yRaw === null || !Number.isFinite(yRaw)) return null;
        return {
          id: s.id,
          label: s.label,
          color: s.color,
          y: toDisplayY(yRaw, dbMode),
          unit: dbMode ? 'dB' : (s.unit ?? ''),
        };
      })
      .filter((v): v is NonNullable<typeof v> => v !== null);
    return { xVal, values };
  }, [hoverPx, canvasWidth, height, activeBounds, allSeries, dbMode]);

  const handleWheel = useCallback(
    (e: React.WheelEvent<HTMLCanvasElement>) => {
      e.preventDefault();
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const plotW = Math.max(40, rect.width - PAD_L - PAD_R);
      const plotH = Math.max(40, rect.height - PAD_T - PAD_B);
      const fx = Math.min(1, Math.max(0, (mx - PAD_L) / plotW));
      const fy = Math.min(1, Math.max(0, 1 - (my - PAD_T) / plotH));

      const factor = e.deltaY < 0 ? 0.85 : 1 / 0.85;
      setCustomBounds((prev) => {
        const b = prev ?? autoBounds;
        const xSpan = b.xMax - b.xMin;
        const ySpan = b.yMax - b.yMin;
        const anchorX = b.xMin + fx * xSpan;
        const anchorY = b.yMin + fy * ySpan;
        const nextXSpan = Math.max(1e-6, xSpan * factor);
        const nextYSpan = Math.max(1e-6, ySpan * factor);
        return {
          xMin: anchorX - fx * nextXSpan,
          xMax: anchorX + (1 - fx) * nextXSpan,
          yMin: anchorY - fy * nextYSpan,
          yMax: anchorY + (1 - fy) * nextYSpan,
        };
      });
    },
    [autoBounds],
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    panStateRef.current = {
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      originBounds: activeBounds,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    setHoverPx({ x: e.clientX - rect.left, y: e.clientY - rect.top });

    const pan = panStateRef.current;
    if (pan && pan.pointerId === e.pointerId) {
      const plotW = Math.max(40, rect.width - PAD_L - PAD_R);
      const plotH = Math.max(40, rect.height - PAD_T - PAD_B);
      const dxData =
        -((e.clientX - pan.startClientX) / plotW) *
        (pan.originBounds.xMax - pan.originBounds.xMin);
      const dyData =
        ((e.clientY - pan.startClientY) / plotH) *
        (pan.originBounds.yMax - pan.originBounds.yMin);
      setCustomBounds({
        xMin: pan.originBounds.xMin + dxData,
        xMax: pan.originBounds.xMax + dxData,
        yMin: pan.originBounds.yMin + dyData,
        yMax: pan.originBounds.yMax + dyData,
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (panStateRef.current?.pointerId === e.pointerId) {
      panStateRef.current = null;
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
    }
  };

  const handlePinRun = () => {
    const primary = series[0];
    if (!primary || primary.xs.length === 0) return;
    setPinnedRuns((prev) => {
      const idx = prev.length;
      const nextPin: PinnedRun = {
        id: `pin-${Date.now()}-${idx}`,
        label: `Pinned #${idx + 1}: ${primary.label}`,
        color: PIN_COLORS[idx % PIN_COLORS.length],
        xs: [...primary.xs],
        ys: [...primary.ys],
        unit: primary.unit,
      };
      return [...prev.slice(-2), nextPin];
    });
  };

  const handleExportCsv = () => {
    if (allSeries.length === 0) return;
    const primary = series[0] ?? allSeries[0];
    const header = [
      xLabel.replace(/,/g, ''),
      ...allSeries.map((s) => `${s.label.replace(/,/g, '')}${dbMode ? ' (dB)' : ''}`),
    ].join(',');
    const rows = primary.xs.map((x, i) => {
      const vals = allSeries.map((s) => {
        const yRaw = i < s.ys.length && s.xs[i] === x ? s.ys[i] : interpolateY(s.xs, s.ys, x);
        if (yRaw === null || !Number.isFinite(yRaw)) return '';
        return toDisplayY(yRaw, dbMode).toFixed(6);
      });
      return [x.toFixed(6), ...vals].join(',');
    });
    const safeName =
      csvFilename ?? `${title.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.csv`;
    triggerTextDownload(safeName, [header, ...rows].join('\n'), 'text/csv');
  };

  return (
    <div
      ref={wrapRef}
      className="ichart-shell"
      data-testid={dataTestId}
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 6,
        padding: '8px 10px',
        borderRadius: 8,
        background: 'rgba(10, 16, 30, 0.86)',
        border: '1px solid rgba(148, 163, 184, 0.2)',
      }}
    >
      {/* Header & Controls */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 6,
          flexWrap: 'wrap',
        }}
      >
        <span style={{ fontSize: 11.5, fontWeight: 700, color: '#e2e8f0' }}>{title}</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
          {allowDbToggle && (
            <button
              type="button"
              className={`ext-mini-btn${dbMode ? ' is-bound' : ''}`}
              onClick={() => {
                setDbMode((prev) => !prev);
                setCustomBounds(null);
              }}
            >
              {dbMode ? 'dB' : 'Linear'}
            </button>
          )}
          {allowPinCompare && (
            <>
              <button
                type="button"
                className="ext-mini-btn"
                onClick={handlePinRun}
                disabled={!series[0] || series[0].xs.length === 0}
                title="Pin current curve as dashed comparison overlay (up to 3)"
              >
                <Pin size={10} /> Pin Run
              </button>
              {pinnedRuns.length > 0 && (
                <button
                  type="button"
                  className="ext-mini-btn"
                  onClick={() => setPinnedRuns([])}
                  title="Clear pinned comparison runs"
                >
                  <Trash2 size={10} /> Clear Pins ({pinnedRuns.length})
                </button>
              )}
            </>
          )}
          {customBounds && (
            <button
              type="button"
              className="ext-mini-btn"
              onClick={() => setCustomBounds(null)}
              title="Reset zoom & pan"
            >
              <RotateCcw size={10} /> Reset Zoom
            </button>
          )}
          <button
            type="button"
            className="ext-mini-btn"
            onClick={handleExportCsv}
            disabled={allSeries.length === 0}
            title="Export plotted data to CSV"
          >
            <Download size={10} /> CSV
          </button>
        </div>
      </div>

      {/* Legend */}
      {allSeries.length > 0 && (
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', fontSize: 10.5 }}>
          {allSeries.map((s) => (
            <span
              key={s.id}
              style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#cbd5e1' }}
            >
              <span
                style={{
                  width: 12,
                  height: 2,
                  background: s.dashed ? 'transparent' : s.color,
                  borderTop: s.dashed ? `2px dashed ${s.color}` : 'none',
                  display: 'inline-block',
                }}
              />
              {s.label}
            </span>
          ))}
        </div>
      )}

      {/* Interactive Canvas + Floating Hover Readout */}
      <div style={{ position: 'relative', width: '100%' }}>
        <canvas
          ref={canvasRef}
          style={{
            display: 'block',
            width: '100%',
            height: `${height}px`,
            borderRadius: 6,
            cursor: 'crosshair',
          }}
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => setHoverPx(null)}
        />
        {hoverReadout && hoverReadout.values.length > 0 && (
          <div
            className="hud-mono"
            style={{
              position: 'absolute',
              top: 6,
              right: 8,
              pointerEvents: 'none',
              padding: '4px 7px',
              borderRadius: 5,
              background: 'rgba(7, 12, 23, 0.92)',
              border: '1px solid rgba(56, 189, 248, 0.35)',
              fontSize: 10,
              color: '#e2e8f0',
              display: 'flex',
              flexDirection: 'column',
              gap: 2,
            }}
          >
            <div style={{ color: '#94a3b8' }}>
              {xLabel}: <strong style={{ color: '#f8fafc' }}>{formatTick(hoverReadout.xVal)}</strong>
            </div>
            {hoverReadout.values.map((v) => (
              <div key={v.id} style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                <span style={{ color: v.color }}>{v.label}</span>
                <strong>
                  {formatTick(v.y)} {v.unit}
                </strong>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
