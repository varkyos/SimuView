import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, Minus, Plus, X } from 'lucide-react';
import {
  getCatalogItem,
  type OpticalPortSpec,
  type OpticalPortType,
} from '../catalog';
import {
  rotateLocalXZ,
  SCENE_TO_MM,
  type CircuitConnection,
  type CircuitNode,
  type CompiledBeamSegment,
  type CompiledCircuitNode,
  type CompiledCircuitScene,
  type ConnectionMedium,
  type SimuViewCircuit,
} from '../circuit';
import type { OpticalParams } from '../types/optics';
import type { CanonicalCompactModel } from '../physics/cosim/compactModel';
import {
  getCompactModelById,
  getCompactRegistryVersion,
  getNodeBoundModelId,
  resolveTransitionCompactModel,
  subscribeCompactModelRegistry,
} from '../physics/cosim/compactModelRegistry';
import {
  getMediumColor,
  getPortColor,
  renderSymbol2D,
} from './symbolRenderer2D';
import type { GridSnapMm } from './DesignerToolbar';

export interface CircuitCanvas2DProps {
  circuit: SimuViewCircuit;
  compiled: CompiledCircuitScene;
  globalParams: OpticalParams;
  gridSnapMm: GridSnapMm;
  selectedNodeId: string | null;
  selectedConnectionId: string | null;
  onSelectNode: (nodeId: string | null) => void;
  onSelectConnection: (connectionId: string | null) => void;
  onBeginNodeDrag: () => void;
  onMoveNodePreview: (nodeId: string, xMm: number, zMm: number) => void;
  onEndNodeDrag: (didMove: boolean) => void;
  onDropPartAt: (partNumber: string, xMm: number, zMm: number) => void;
  onCreateConnection: (
    fromNodeId: string,
    fromPortId: string,
    toNodeId: string,
    toPortId: string,
    medium: ConnectionMedium
  ) => void;
  wiringResetToken: number;
}

interface ViewTransform {
  tx: number;
  ty: number;
  scale: number;
}

interface WiringSource {
  nodeId: string;
  portId: string;
  spec: OpticalPortSpec;
  worldMm: { x: number; z: number };
}

interface DragNodeState {
  nodeId: string;
  pointerId: number;
  startClientX: number;
  startClientY: number;
  originMm: { x: number; z: number };
  didMove: boolean;
}

interface PanState {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  originTx: number;
  originTy: number;
}

function snapCoord(valueMm: number, snapMm: GridSnapMm): number {
  if (snapMm <= 0) return Math.round(valueMm * 10) / 10;
  return Math.round(valueMm / snapMm) * snapMm;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function arePortTypesCompatible(a: OpticalPortType, b: OpticalPortType): boolean {
  if (a === 'sensor' || b === 'sensor') return true;
  if (a === b) return true;
  const fiberA = a === 'fiber-fc' || a === 'fiber-edge';
  const fiberB = b === 'fiber-fc' || b === 'fiber-edge';
  if (fiberA && fiberB) return true;
  if ((a === 'opa-facet' && b === 'free-space') || (a === 'free-space' && b === 'opa-facet')) {
    return true;
  }
  return false;
}

function arePortsCompatible(
  sourceNodeId: string,
  sourcePort: OpticalPortSpec,
  targetNodeId: string,
  targetPort: OpticalPortSpec,
  existingConnections: CircuitConnection[]
): boolean {
  if (sourceNodeId === targetNodeId) return false;
  if (sourcePort.direction === 'out' && targetPort.direction === 'out') return false;
  if (sourcePort.direction === 'in' && targetPort.direction === 'in') return false;
  if (!arePortTypesCompatible(sourcePort.type, targetPort.type)) return false;

  const duplicate = existingConnections.some(
    (c) =>
      (c.fromNodeId === sourceNodeId &&
        c.fromPortId === sourcePort.id &&
        c.toNodeId === targetNodeId &&
        c.toPortId === targetPort.id) ||
      (c.fromNodeId === targetNodeId &&
        c.fromPortId === targetPort.id &&
        c.toNodeId === sourceNodeId &&
        c.toPortId === sourcePort.id)
  );
  return !duplicate;
}

function inferConnectionMedium(
  portA: OpticalPortType,
  portB: OpticalPortType
): ConnectionMedium {
  if (portA === 'fiber-edge' || portB === 'fiber-edge') {
    return 'fiber-uhna3';
  }
  if (portA === 'fiber-fc' || portB === 'fiber-fc') {
    return 'fiber-smf28';
  }
  return 'free-space';
}

/**
 * Convert an array of 2D mm points into a smooth SVG Catmull-Rom cubic Bezier path.
 */
function pointsToSmoothSvgPath(pts: Array<{ x: number; z: number }>, curved: boolean): string {
  if (pts.length === 0) return '';
  if (pts.length === 1) return `M ${pts[0].x.toFixed(2)} ${pts[0].z.toFixed(2)}`;
  if (!curved || pts.length === 2) {
    return pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(2)} ${p.z.toFixed(2)}`)
      .join(' ');
  }

  let d = `M ${pts[0].x.toFixed(2)} ${pts[0].z.toFixed(2)}`;
  for (let i = 0; i < pts.length - 1; i += 1) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];

    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1z = p1.z + (p2.z - p0.z) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2z = p2.z - (p3.z - p1.z) / 6;

    d += ` C ${cp1x.toFixed(2)} ${cp1z.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2z.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.z.toFixed(2)}`;
  }
  return d;
}

/**
 * Sample midpoint position & unit tangent along a polyline (in mm) for arrowheads & power pills.
 */
function samplePolylineMidpoint(pts: Array<{ x: number; z: number }>): {
  x: number;
  z: number;
  angleDeg: number;
  totalLen: number;
} {
  if (pts.length < 2) {
    return { x: pts[0]?.x ?? 0, z: pts[0]?.z ?? 0, angleDeg: 0, totalLen: 0 };
  }

  let totalLen = 0;
  const segLens: number[] = [];
  for (let i = 0; i < pts.length - 1; i += 1) {
    const len = Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].z - pts[i].z);
    segLens.push(len);
    totalLen += len;
  }

  if (totalLen < 1e-3) {
    return { x: pts[0].x, z: pts[0].z, angleDeg: 0, totalLen: 0 };
  }

  const target = totalLen * 0.5;
  let accum = 0;
  for (let i = 0; i < segLens.length; i += 1) {
    if (accum + segLens[i] >= target || i === segLens.length - 1) {
      const localT = segLens[i] > 1e-4 ? (target - accum) / segLens[i] : 0.5;
      const a = pts[i];
      const b = pts[i + 1];
      const x = a.x + (b.x - a.x) * localT;
      const z = a.z + (b.z - a.z) * localT;
      const angleDeg = (Math.atan2(b.z - a.z, b.x - a.x) * 180) / Math.PI;
      return { x, z, angleDeg, totalLen };
    }
    accum += segLens[i];
  }

  return { x: pts[0].x, z: pts[0].z, angleDeg: 0, totalLen };
}

function formatBranchPower(powerMw: number): string {
  if (!Number.isFinite(powerMw) || powerMw <= 1e-5) return '0 mW';
  if (powerMw >= 10) return `${powerMw.toFixed(1)} mW`;
  if (powerMw >= 1) return `${powerMw.toFixed(2)} mW`;
  return `${(powerMw * 1000).toFixed(0)} µW`;
}

function getModelSourcePillTag(source: CanonicalCompactModel['source']): string {
  switch (source) {
    case 'simuview-fdtd':
      return 'FDTD';
    case 'simuview-fde':
      return 'FDE';
    case 'simuview-bpm':
      return 'BPM';
    case 'lumerical':
      return 'LUM';
    case 'tidy3d':
      return 'T3D';
    case 'touchstone':
      return 'SNP';
    case 'csv':
      return 'CSV';
    case 'canonical-json':
      return 'SIM';
  }
}

function getPortWorldMm(
  node: CircuitNode,
  port: OpticalPortSpec
): { x: number; z: number } {
  const rot = rotateLocalXZ(port.offsetMm, node.rotationDeg);
  return {
    x: node.positionMm.x + rot.x,
    z: node.positionMm.z + rot.z,
  };
}

export const CircuitCanvas2D: React.FC<CircuitCanvas2DProps> = ({
  circuit,
  compiled,
  globalParams,
  gridSnapMm,
  selectedNodeId,
  selectedConnectionId,
  onSelectNode,
  onSelectConnection,
  onBeginNodeDrag,
  onMoveNodePreview,
  onEndNodeDrag,
  onDropPartAt,
  onCreateConnection,
  wiringResetToken,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const [view, setView] = useState<ViewTransform>({ tx: 460, ty: 310, scale: 1.15 });
  const [cursorMm, setCursorMm] = useState<{ x: number; z: number } | null>(null);
  const [wiringFrom, setWiringFrom] = useState<WiringSource | null>(null);
  const [hoveredPortKey, setHoveredPortKey] = useState<string | null>(null);
  const [hoveredLabelNodeId, setHoveredLabelNodeId] = useState<string | null>(null);
  const [isPanning, setIsPanning] = useState(false);
  const [regVer, setRegVer] = useState(() => getCompactRegistryVersion());

  const dragNodeRef = useRef<DragNodeState | null>(null);
  const panRef = useRef<PanState | null>(null);

  useEffect(() => {
    return subscribeCompactModelRegistry(() => {
      setRegVer(getCompactRegistryVersion());
    });
  }, []);

  // Cancel active wiring when Escape or external reset token increments
  useEffect(() => {
    setWiringFrom(null);
  }, [wiringResetToken]);

  const bbSpec = useMemo(() => {
    const item = getCatalogItem(circuit.breadboardPart);
    const widthMm = item?.footprintMm.width ?? 600;
    const depthMm = item?.footprintMm.depth ?? 300;
    const holeSpacingMm =
      typeof item?.defaultParams?.holeSpacingMm === 'number'
        ? item.defaultParams.holeSpacingMm
        : 25.4;
    return {
      partNumber: item?.partNumber ?? 'MB1224',
      widthMm,
      depthMm,
      holeSpacingMm,
    };
  }, [circuit.breadboardPart]);

  const fitView = useCallback(() => {
    const el = wrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    const padX = 88;
    const padY = 92;
    const scaleX = (rect.width - padX) / bbSpec.widthMm;
    const scaleY = (rect.height - padY) / bbSpec.depthMm;
    const scale = clamp(Math.min(scaleX, scaleY), 0.35, 2.4);
    setView({
      tx: rect.width * 0.5,
      ty: rect.height * 0.5,
      scale,
    });
  }, [bbSpec.widthMm, bbSpec.depthMm]);

  // Auto-fit when canvas mounts or breadboard size changes
  useEffect(() => {
    fitView();
  }, [fitView]);

  const clientToWorldMm = useCallback(
    (clientX: number, clientY: number): { x: number; z: number } => {
      const svg = svgRef.current;
      if (!svg) return { x: 0, z: 0 };
      const rect = svg.getBoundingClientRect();
      return {
        x: (clientX - rect.left - view.tx) / view.scale,
        z: (clientY - rect.top - view.ty) / view.scale,
      };
    },
    [view]
  );

  // Map external compiled segments by connectionId
  const externalSegmentsByConn = useMemo(() => {
    const map = new Map<string, CompiledBeamSegment>();
    for (const seg of compiled.segments) {
      if (!seg.id.startsWith('internal-')) {
        map.set(seg.connectionId, seg);
      }
    }
    return map;
  }, [compiled.segments]);

  const internalSegments = useMemo(
    () => compiled.segments.filter((s) => s.id.startsWith('internal-')),
    [compiled.segments]
  );

  // Compute OPA steering fan cones for any PIC-OPA chips on the bench
  const opaCones = useMemo(() => {
    const cones: Array<{
      nodeId: string;
      originMm: { x: number; z: number };
      facetNormalDeg: number;
      steerDeg: number;
      coneLenMm: number;
      halfFovDeg: number;
      intensity: number;
      powerMw: number;
    }> = [];

    for (const cNode of compiled.nodes) {
      if (cNode.item.opticalBehavior !== 'opa-emitter') continue;
      const facetPort = cNode.portsWorld['opa-out'];
      if (!facetPort) continue;

      const originMm = {
        x: facetPort.position3D[0] * SCENE_TO_MM,
        z: facetPort.position3D[2] * SCENE_TO_MM,
      };
      const facetNormalDeg =
        (Math.atan2(facetPort.normal3D[2], facetPort.normal3D[0]) * 180) / Math.PI;

      const steerDeg =
        typeof globalParams.steerAzimuthDeg === 'number' &&
        Number.isFinite(globalParams.steerAzimuthDeg)
          ? globalParams.steerAzimuthDeg
          : typeof cNode.node.params?.steerAzimuthDeg === 'number'
            ? cNode.node.params.steerAzimuthDeg
            : 0;

      // Measure distance to connected VRC4 screen if present, else 175 mm
      let coneLenMm = 175;
      if (compiled.opaScreenNode) {
        const scrX = compiled.opaScreenNode.position3D[0] * SCENE_TO_MM;
        const scrZ = compiled.opaScreenNode.position3D[2] * SCENE_TO_MM;
        const dist = Math.hypot(scrX - originMm.x, scrZ - originMm.z);
        if (dist > 25 && dist < 600) {
          coneLenMm = dist - 6;
        }
      }

      const powerMw = cNode.receivedPowerMw ?? 0;
      const maxPower = Math.max(globalParams.laserPowerMw || 10, 1);
      const intensity = clamp(powerMw / maxPower, 0, 1);

      cones.push({
        nodeId: cNode.node.id,
        originMm,
        facetNormalDeg,
        steerDeg,
        coneLenMm,
        halfFovDeg: 24,
        intensity,
        powerMw,
      });
    }

    return cones;
  }, [compiled.nodes, compiled.opaScreenNode, globalParams.steerAzimuthDeg, globalParams.laserPowerMw]);

  // Wheel Zoom (cursor-anchored)
  const handleWheel = (e: React.WheelEvent<SVGSVGElement>) => {
    e.preventDefault();
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    setView((prev) => {
      const nextScale = clamp(prev.scale * factor, 0.25, 4.5);
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: mouseX - (mouseX - prev.tx) * ratio,
        ty: mouseY - (mouseY - prev.ty) * ratio,
      };
    });
  };

  // Canvas background pointerdown -> pan or clear selection/wiring
  const handleSvgPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const isMiddle = e.button === 1;
    const target = e.target as Element;
    const clickedBackground =
      target.getAttribute('data-canvas-bg') === 'true' || target === svgRef.current;

    if (isMiddle || (e.button === 0 && clickedBackground)) {
      if (e.button === 0 && clickedBackground) {
        if (wiringFrom) {
          setWiringFrom(null);
          return;
        }
        onSelectNode(null);
        onSelectConnection(null);
      }

      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic/non-active pointer capture errors
      }
      panRef.current = {
        pointerId: e.pointerId,
        startClientX: e.clientX,
        startClientY: e.clientY,
        originTx: view.tx,
        originTy: view.ty,
      };
      setIsPanning(true);
    }
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const world = clientToWorldMm(e.clientX, e.clientY);
    setCursorMm(world);

    const pan = panRef.current;
    if (pan && pan.pointerId === e.pointerId) {
      const nextTx = pan.originTx + (e.clientX - pan.startClientX);
      const nextTy = pan.originTy + (e.clientY - pan.startClientY);
      setView((prev) => ({
        ...prev,
        tx: nextTx,
        ty: nextTy,
      }));
      return;
    }

    if (dragNodeRef.current && dragNodeRef.current.pointerId === e.pointerId) {
      const dxMm = (e.clientX - dragNodeRef.current.startClientX) / view.scale;
      const dyMm = (e.clientY - dragNodeRef.current.startClientY) / view.scale;
      if (Math.hypot(dxMm, dyMm) > 0.8) {
        dragNodeRef.current.didMove = true;
      }
      const nextX = snapCoord(dragNodeRef.current.originMm.x + dxMm, gridSnapMm);
      const nextZ = snapCoord(dragNodeRef.current.originMm.z + dyMm, gridSnapMm);
      onMoveNodePreview(dragNodeRef.current.nodeId, nextX, nextZ);
    }
  };

  const handleSvgPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (panRef.current && panRef.current.pointerId === e.pointerId) {
      panRef.current = null;
      setIsPanning(false);
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore release errors
      }
    }

    if (dragNodeRef.current && dragNodeRef.current.pointerId === e.pointerId) {
      const moved = dragNodeRef.current.didMove;
      dragNodeRef.current = null;
      onEndNodeDrag(moved);
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore release errors
      }
    }
  };

  const handleNodePointerDown = (
    e: React.PointerEvent<SVGGElement>,
    node: CircuitNode
  ) => {
    if (e.button !== 0) return;
    e.stopPropagation();

    if (wiringFrom) {
      // Clicking a node body while wiring cancels wiring rather than dragging
      setWiringFrom(null);
      return;
    }

    onSelectConnection(null);
    onSelectNode(node.id);
    onBeginNodeDrag();

    if (svgRef.current) {
      try {
        svgRef.current.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic/non-active pointer capture errors
      }
    }

    dragNodeRef.current = {
      nodeId: node.id,
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      originMm: { ...node.positionMm },
      didMove: false,
    };
  };

  const handlePortClick = (
    e: React.MouseEvent<SVGGElement>,
    node: CircuitNode,
    port: OpticalPortSpec
  ) => {
    e.stopPropagation();

    const worldMm = getPortWorldMm(node, port);

    if (!wiringFrom) {
      onSelectNode(node.id);
      onSelectConnection(null);
      setWiringFrom({ nodeId: node.id, portId: port.id, spec: port, worldMm });
      return;
    }

    // Clicking the same port cancels wiring
    if (wiringFrom.nodeId === node.id && wiringFrom.portId === port.id) {
      setWiringFrom(null);
      return;
    }

    // Complete connection if compatible
    if (
      arePortsCompatible(
        wiringFrom.nodeId,
        wiringFrom.spec,
        node.id,
        port,
        circuit.connections
      )
    ) {
      const reverseOrder =
        wiringFrom.spec.direction === 'in' && port.direction !== 'in';
      const fromNodeId = reverseOrder ? node.id : wiringFrom.nodeId;
      const fromPortId = reverseOrder ? port.id : wiringFrom.portId;
      const toNodeId = reverseOrder ? wiringFrom.nodeId : node.id;
      const toPortId = reverseOrder ? wiringFrom.portId : port.id;
      const medium = inferConnectionMedium(wiringFrom.spec.type, port.type);

      onCreateConnection(fromNodeId, fromPortId, toNodeId, toPortId, medium);
      setWiringFrom(null);
    } else {
      // Otherwise switch active wiring anchor to the clicked port
      setWiringFrom({ nodeId: node.id, portId: port.id, spec: port, worldMm });
    }
  };

  // Drag-and-drop from CatalogBrowser
  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    if (
      e.dataTransfer.types.includes('application/x-simuview-part') ||
      e.dataTransfer.types.includes('text/plain')
    ) {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const partNumber =
      e.dataTransfer.getData('application/x-simuview-part') ||
      e.dataTransfer.getData('text/plain');
    if (!partNumber) return;
    const world = clientToWorldMm(e.clientX, e.clientY);
    onDropPartAt(
      partNumber,
      snapCoord(world.x, gridSnapMm),
      snapCoord(world.z, gridSnapMm)
    );
  };

  const zoomBy = (factor: number) => {
    const el = wrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const cx = rect.width * 0.5;
    const cy = rect.height * 0.5;
    setView((prev) => {
      const nextScale = clamp(prev.scale * factor, 0.25, 4.5);
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: cx - (cx - prev.tx) * ratio,
        ty: cy - (cy - prev.ty) * ratio,
      };
    });
  };

  const halfW = bbSpec.widthMm * 0.5;
  const halfD = bbSpec.depthMm * 0.5;
  const holePitch = bbSpec.holeSpacingMm;

  // Perimeter ruler ticks every 50 mm
  const xTicks = useMemo(() => {
    const arr: number[] = [];
    const maxTick = Math.floor(halfW / 50) * 50;
    for (let x = -maxTick; x <= maxTick; x += 50) {
      arr.push(x);
    }
    return arr;
  }, [halfW]);

  const zTicks = useMemo(() => {
    const arr: number[] = [];
    const maxTick = Math.floor(halfD / 50) * 50;
    for (let z = -maxTick; z <= maxTick; z += 50) {
      arr.push(z);
    }
    return arr;
  }, [halfD]);

  const compiledNodeMap = useMemo(() => {
    const m = new Map<string, CompiledCircuitNode>();
    for (const cn of compiled.nodes) {
      m.set(cn.node.id, cn);
    }
    return m;
  }, [compiled.nodes]);

  const nodeMap = useMemo(() => {
    const m = new Map<string, CircuitNode>();
    for (const n of circuit.nodes) {
      m.set(n.id, n);
    }
    return m;
  }, [circuit.nodes]);

  return (
    <div
      ref={wrapRef}
      className="designer-canvas-wrap"
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
      {/* Active Wiring Status Pill */}
      {wiringFrom && (
        <div className="designer-wiring-banner" role="status">
          <span
            className="designer-card-dot"
            style={{ background: getPortColor(wiringFrom.spec.type) }}
          />
          <span>
            Wiring from{' '}
            <strong className="designer-mono">
              {nodeMap.get(wiringFrom.nodeId)?.partNumber}.{wiringFrom.portId}
            </strong>{' '}
            — click a highlighted target port
          </span>
          <button
            type="button"
            className="designer-hud-btn"
            style={{ height: 22, padding: '0 6px' }}
            onClick={() => setWiringFrom(null)}
          >
            <X size={11} />
            Esc
          </button>
        </div>
      )}

      <svg
        ref={svgRef}
        className={`designer-canvas-svg${isPanning ? ' is-panning' : ''}${wiringFrom ? ' is-wiring' : ''}`}
        onWheel={handleWheel}
        onPointerDown={handleSvgPointerDown}
        onPointerMove={handleSvgPointerMove}
        onPointerUp={handleSvgPointerUp}
        onPointerCancel={handleSvgPointerUp}
      >
        <defs>
          {/* 1" (25.4 mm) 1/4"-20 Optical Breadboard Hole Grid Pattern */}
          <pattern
            id="bb-hole-grid"
            width={holePitch}
            height={holePitch}
            patternUnits="userSpaceOnUse"
            x={-holePitch * 0.5}
            y={-holePitch * 0.5}
          >
            <circle
              cx={holePitch * 0.5}
              cy={holePitch * 0.5}
              r={3.2}
              fill="#050810"
              stroke="#243147"
              strokeWidth={0.75}
            />
            <circle
              cx={holePitch * 0.5}
              cy={holePitch * 0.5}
              r={1.6}
              fill="#020408"
            />
          </pattern>

          {/* Subtle half-grid reference dots when 12.7 mm snap is active */}
          <pattern
            id="bb-half-grid"
            width={holePitch * 0.5}
            height={holePitch * 0.5}
            patternUnits="userSpaceOnUse"
          >
            <circle
              cx={holePitch * 0.25}
              cy={holePitch * 0.25}
              r={0.85}
              fill="rgba(56, 189, 248, 0.2)"
            />
          </pattern>

          {/* Soft glow filter for live optical beams */}
          <filter id="beam-glow-2d" x="-25%" y="-25%" width="150%" height="150%">
            <feGaussianBlur stdDeviation="2.6" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          {/* Radial gradient for PIC-OPA Far-Field Steering Fan */}
          <linearGradient id="opa-fan-grad" x1="0%" y1="50%" x2="100%" y2="50%">
            <stop offset="0%" stopColor="#ff6b4a" stopOpacity="0.46" />
            <stop offset="45%" stopColor="#ff3b7f" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#ff3b7f" stopOpacity="0.03" />
          </linearGradient>
        </defs>

        {/* Full-screen click catcher for panning / clearing selection */}
        <rect
          x={0}
          y={0}
          width="100%"
          height="100%"
          fill="transparent"
          data-canvas-bg="true"
        />

        {/* World Coordinate Group (millimeters: +X right, +Z down) */}
        <g transform={`translate(${view.tx}, ${view.ty}) scale(${view.scale})`}>
          {/* ── 1. Thorlabs Optical Breadboard Plate ── */}
          <g data-canvas-bg="true">
            {/* Soft drop shadow */}
            <rect
              x={-halfW + 4}
              y={-halfD + 6}
              width={bbSpec.widthMm}
              height={bbSpec.depthMm}
              rx={8}
              fill="rgba(0, 0, 0, 0.55)"
              data-canvas-bg="true"
            />
            {/* Anodized Aluminum Plate */}
            <rect
              x={-halfW}
              y={-halfD}
              width={bbSpec.widthMm}
              height={bbSpec.depthMm}
              rx={6}
              fill="#0d1320"
              stroke="#334155"
              strokeWidth={1.6}
              data-canvas-bg="true"
            />
            {/* Inner bevel border */}
            <rect
              x={-halfW + 6}
              y={-halfD + 6}
              width={bbSpec.widthMm - 12}
              height={bbSpec.depthMm - 12}
              rx={3}
              fill="none"
              stroke="rgba(148, 163, 184, 0.14)"
              strokeWidth={0.8}
              pointerEvents="none"
            />
            {/* 1/4"-20 Tapped Hole Grid */}
            <rect
              x={-halfW + 12}
              y={-halfD + 12}
              width={bbSpec.widthMm - 24}
              height={bbSpec.depthMm - 24}
              fill="url(#bb-hole-grid)"
              pointerEvents="none"
            />
            {gridSnapMm === 12.7 && (
              <rect
                x={-halfW + 12}
                y={-halfD + 12}
                width={bbSpec.widthMm - 24}
                height={bbSpec.depthMm - 24}
                fill="url(#bb-half-grid)"
                pointerEvents="none"
              />
            )}

            {/* Primary optical axis dashed centerlines (X=0, Z=0) */}
            <line
              x1={-halfW + 8}
              y1={0}
              x2={halfW - 8}
              y2={0}
              stroke="rgba(255, 59, 127, 0.18)"
              strokeWidth={0.85}
              strokeDasharray="6 5"
              pointerEvents="none"
            />
            <line
              x1={0}
              y1={-halfD + 8}
              x2={0}
              y2={halfD - 8}
              stroke="rgba(56, 189, 248, 0.14)"
              strokeWidth={0.85}
              strokeDasharray="6 5"
              pointerEvents="none"
            />

            {/* 4 Corner Counterbore Mounting Slots */}
            {[
              [-halfW + 14, -halfD + 14],
              [halfW - 14, -halfD + 14],
              [-halfW + 14, halfD - 14],
              [halfW - 14, halfD - 14],
            ].map(([cx, cy], idx) => (
              <circle
                key={`cb-${idx}`}
                cx={cx}
                cy={cy}
                r={5.2}
                fill="#050810"
                stroke="#475569"
                strokeWidth={1.2}
                pointerEvents="none"
              />
            ))}

            {/* Perimeter Ruler Ticks (X along top, Z along left) */}
            {xTicks.map((x) => (
              <g key={`xt-${x}`} pointerEvents="none">
                <line
                  x1={x}
                  y1={-halfD}
                  x2={x}
                  y2={-halfD - 5}
                  stroke="#475569"
                  strokeWidth={0.8}
                />
                <text
                  x={x}
                  y={-halfD - 8}
                  textAnchor="middle"
                  fill="#64748b"
                  fontSize={7.5}
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {x}
                </text>
              </g>
            ))}
            {zTicks.map((z) => (
              <g key={`zt-${z}`} pointerEvents="none">
                <line
                  x1={-halfW}
                  y1={z}
                  x2={-halfW - 5}
                  y2={z}
                  stroke="#475569"
                  strokeWidth={0.8}
                />
                <text
                  x={-halfW - 8}
                  y={z + 2.5}
                  textAnchor="end"
                  fill="#64748b"
                  fontSize={7.5}
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {z}
                </text>
              </g>
            ))}

            {/* Silkscreen Breadboard Designation */}
            <text
              x={-halfW + 24}
              y={halfD - 11}
              fill="rgba(148, 163, 184, 0.35)"
              fontSize={9}
              fontWeight={700}
              letterSpacing="0.1em"
              fontFamily="JetBrains Mono, ui-monospace, monospace"
              pointerEvents="none"
            >
              THORLABS {bbSpec.partNumber} · {bbSpec.widthMm}×{bbSpec.depthMm} mm · 1&quot; (25.4 mm) GRID
            </text>
          </g>

          {/* ── 2. PIC-OPA Live Steering Fan Cones ── */}
          {opaCones.map((cone) => {
            const halfRad = (cone.halfFovDeg * Math.PI) / 180;
            const steerRad = (cone.steerDeg * Math.PI) / 180;
            const len = cone.coneLenMm;
            const edgeY = Math.tan(halfRad) * len;
            const mainY = Math.tan(steerRad) * len;
            const opacityScale = cone.intensity > 0.01 ? 0.35 + 0.65 * cone.intensity : 0.14;

            return (
              <g
                key={`opa-cone-${cone.nodeId}`}
                transform={`translate(${cone.originMm.x}, ${cone.originMm.z}) rotate(${cone.facetNormalDeg})`}
                pointerEvents="none"
                opacity={opacityScale}
              >
                {/* Translucent ±FOV steering envelope cone */}
                <path
                  d={`M 0 -10 L ${len} ${-edgeY} A ${len} ${len} 0 0 1 ${len} ${edgeY} L 0 10 Z`}
                  fill="url(#opa-fan-grad)"
                  stroke="rgba(255, 107, 74, 0.35)"
                  strokeWidth={0.8}
                  strokeDasharray="4 3"
                />
                {/* Curved far-field phase-front arcs */}
                {[0.35, 0.65, 0.92].map((f) => {
                  const rx = len * f;
                  const ry = Math.tan(halfRad) * rx * 0.92;
                  return (
                    <path
                      key={f}
                      d={`M ${rx * 0.96} ${-ry} Q ${rx * 1.04} 0 ${rx * 0.96} ${ry}`}
                      fill="none"
                      stroke="rgba(255, 107, 74, 0.25)"
                      strokeWidth={0.75}
                    />
                  );
                })}
                {/* Active Steered Main-Lobe Ray */}
                <line
                  x1={0}
                  y1={0}
                  x2={len}
                  y2={mainY}
                  stroke="#ff3b7f"
                  strokeWidth={4.5}
                  strokeOpacity={0.28}
                  strokeLinecap="round"
                />
                <line
                  x1={0}
                  y1={0}
                  x2={len}
                  y2={mainY}
                  stroke="#ff8fab"
                  strokeWidth={1.6}
                  strokeLinecap="round"
                />
                {/* Steer Angle & Power Tag */}
                <g transform={`translate(${len * 0.52}, ${mainY * 0.52 - 11})`}>
                  <rect
                    x={-30}
                    y={-7.5}
                    width={60}
                    height={14}
                    rx={4}
                    fill="rgba(10, 15, 28, 0.9)"
                    stroke="rgba(255, 107, 74, 0.5)"
                    strokeWidth={0.7}
                  />
                  <text
                    x={0}
                    y={2.5}
                    textAnchor="middle"
                    fill="#fda4af"
                    fontSize={7.2}
                    fontWeight={700}
                    fontFamily="JetBrains Mono, ui-monospace, monospace"
                  >
                    θ={cone.steerDeg.toFixed(0)}° · {formatBranchPower(cone.powerMw)}
                  </text>
                </g>
              </g>
            );
          })}

          {/* ── 3. Internal Optical Bridge Segments (inside lenses, mirrors, cubes, chips) ── */}
          {internalSegments.map((seg) => {
            const pts = seg.points.map((p) => ({
              x: p[0] * SCENE_TO_MM,
              z: p[2] * SCENE_TO_MM,
            }));
            const dPath = pointsToSmoothSvgPath(pts, false);
            const color = getMediumColor(seg.medium);
            const active = seg.intensity > 0.005;
            return (
              <path
                key={seg.id}
                d={dPath}
                fill="none"
                stroke={color}
                strokeWidth={active ? 2 : 1}
                strokeOpacity={active ? 0.45 + 0.5 * seg.intensity : 0.18}
                strokeLinecap="round"
                pointerEvents="none"
              />
            );
          })}

          {/* ── 4. User Connections & Live Compiled Beams ── */}
          {circuit.connections.map((conn) => {
            const compiledSeg = externalSegmentsByConn.get(conn.id);
            const isSelected = conn.id === selectedConnectionId;
            const mediumColor = getMediumColor(conn.medium);

            let ptsMm: Array<{ x: number; z: number }>;
            let curved = conn.medium !== 'free-space';
            let powerMw = 0;
            let intensity = 0;
            let isPowered = false;

            if (compiledSeg) {
              ptsMm = compiledSeg.points.map((p) => ({
                x: p[0] * SCENE_TO_MM,
                z: p[2] * SCENE_TO_MM,
              }));
              curved = compiledSeg.isCurved;
              powerMw = compiledSeg.powerMw;
              intensity = compiledSeg.intensity;
              isPowered = intensity > 0.004;
            } else {
              // Unpowered or OPA-facet connection fallback geometry from world ports
              const fromCNode = compiledNodeMap.get(conn.fromNodeId);
              const toCNode = compiledNodeMap.get(conn.toNodeId);
              const fromPort = fromCNode?.portsWorld[conn.fromPortId];
              const toPort = toCNode?.portsWorld[conn.toPortId];
              if (!fromPort || !toPort) return null;

              const pA = {
                x: fromPort.position3D[0] * SCENE_TO_MM,
                z: fromPort.position3D[2] * SCENE_TO_MM,
              };
              const pB = {
                x: toPort.position3D[0] * SCENE_TO_MM,
                z: toPort.position3D[2] * SCENE_TO_MM,
              };
              if (conn.waypointsMm && conn.waypointsMm.length > 0) {
                ptsMm = [pA, ...conn.waypointsMm, pB];
              } else {
                ptsMm = [pA, pB];
              }
            }

            const dPath = pointsToSmoothSvgPath(ptsMm, curved);
            const mid = samplePolylineMidpoint(ptsMm);
            const isOpaScreenWire =
              compiledNodeMap.get(conn.fromNodeId)?.item.opticalBehavior === 'opa-emitter' &&
              conn.fromPortId === 'opa-out';

            return (
              <g key={conn.id}>
                {/* Wide transparent hit area for easy wire selection */}
                <path
                  d={dPath}
                  fill="none"
                  stroke="transparent"
                  strokeWidth={11}
                  className="designer-canvas-wire-hit"
                  onClick={(e) => {
                    e.stopPropagation();
                    setWiringFrom(null);
                    onSelectNode(null);
                    onSelectConnection(conn.id);
                  }}
                />

                {/* Selection highlight aura */}
                {isSelected && (
                  <path
                    d={dPath}
                    fill="none"
                    stroke="#ffffff"
                    strokeWidth={6.5}
                    strokeOpacity={0.35}
                    strokeLinecap="round"
                    pointerEvents="none"
                  />
                )}

                {/* Main beam / fiber rendering */}
                {isPowered ? (
                  <>
                    {/* Outer bloom / translucent fiber jacket */}
                    <path
                      d={dPath}
                      fill="none"
                      stroke={mediumColor}
                      strokeWidth={conn.medium === 'free-space' ? 5.2 : 4.2}
                      strokeOpacity={0.22 + 0.25 * intensity}
                      strokeLinecap="round"
                      filter="url(#beam-glow-2d)"
                      pointerEvents="none"
                    />
                    {/* Mid intensity sheath */}
                    <path
                      d={dPath}
                      fill="none"
                      stroke={mediumColor}
                      strokeWidth={conn.medium === 'free-space' ? 2.4 : 2.1}
                      strokeOpacity={0.6 + 0.4 * intensity}
                      strokeLinecap="round"
                      pointerEvents="none"
                    />
                    {/* Bright inner optical core */}
                    <path
                      d={dPath}
                      fill="none"
                      stroke="#ffffff"
                      strokeWidth={0.85}
                      strokeOpacity={0.45 + 0.45 * intensity}
                      strokeLinecap="round"
                      pointerEvents="none"
                    />
                  </>
                ) : (
                  /* Unpowered or OPA-link subtle dashed guide wire */
                  <path
                    d={dPath}
                    fill="none"
                    stroke={isSelected ? '#38bdf8' : mediumColor}
                    strokeWidth={isSelected ? 2 : 1.35}
                    strokeOpacity={isOpaScreenWire ? 0.28 : 0.45}
                    strokeDasharray={isOpaScreenWire ? '3 5' : '4 3'}
                    strokeLinecap="round"
                    pointerEvents="none"
                  />
                )}

                {/* Directional Midpoint Arrowhead */}
                {mid.totalLen > 18 && !isOpaScreenWire && (
                  <polygon
                    points="3.5,0 -3,-2.8 -1.6,0 -3,2.8"
                    fill={isPowered ? '#ffffff' : mediumColor}
                    fillOpacity={isPowered ? 0.95 : 0.65}
                    transform={`translate(${mid.x}, ${mid.z}) rotate(${mid.angleDeg})`}
                    pointerEvents="none"
                  />
                )}

                {/* Per-branch Power Label Pill (mW) */}
                {isPowered && mid.totalLen > 30 && (
                  <g
                    transform={`translate(${mid.x}, ${mid.z - 10})`}
                    pointerEvents="none"
                  >
                    <rect
                      x={-21}
                      y={-6.5}
                      width={42}
                      height={12.5}
                      rx={3.5}
                      fill="rgba(7, 11, 20, 0.9)"
                      stroke={mediumColor}
                      strokeOpacity={0.55}
                      strokeWidth={0.65}
                    />
                    <text
                      x={0}
                      y={2}
                      textAnchor="middle"
                      fill="#f1f5f9"
                      fontSize={6.8}
                      fontWeight={700}
                      fontFamily="JetBrains Mono, ui-monospace, monospace"
                    >
                      {formatBranchPower(powerMw)}
                    </text>
                  </g>
                )}

                {/* Clickable Sim-Linked / Coupling Loss Wire Pill */}
                {(() => {
                  void regVer;
                  const boundEnd = resolveTransitionCompactModel(conn.id, 'end');
                  const boundStart = resolveTransitionCompactModel(conn.id, 'start');
                  const boundTrans = boundEnd ?? boundStart;
                  const hasNonAnalyticFallback =
                    conn.transitionEnd?.mode === 'manual' ||
                    conn.transitionEnd?.mode === 'numerical-table' ||
                    conn.transitionStart?.mode === 'manual' ||
                    conn.transitionStart?.mode === 'numerical-table';
                  const isFiberToChip = conn.medium === 'fiber-uhna3';

                  if (!boundTrans && !hasNonAnalyticFallback && !isFiberToChip) {
                    return null;
                  }
                  if (mid.totalLen <= 22) return null;

                  const liveLossDb =
                    compiled.solverResult?.linkSnapshots?.[conn.id]?.lossDb ??
                    compiled.solverResult?.connectionLossDb?.[conn.id] ??
                    boundTrans?.diagnostics.lossAt1550Db;

                  const isSim = Boolean(boundTrans);
                  const prefix = boundTrans
                    ? getModelSourcePillTag(boundTrans.source)
                    : 'Coupling';
                  const pillLabel =
                    typeof liveLossDb === 'number' && Number.isFinite(liveLossDb)
                      ? `${prefix} ${liveLossDb.toFixed(1)} dB`
                      : prefix;
                  const pillW = Math.max(44, pillLabel.length * 4.5 + 10);
                  const pillStroke = isSim
                    ? boundTrans!.source.startsWith('simuview-')
                      ? '#34d399'
                      : '#38bdf8'
                    : '#f59e0b';
                  const pillTextColor = isSim
                    ? boundTrans!.source.startsWith('simuview-')
                      ? '#6ee7b7'
                      : '#7dd3fc'
                    : '#fde68a';

                  return (
                    <g
                      transform={`translate(${mid.x}, ${mid.z + 11})`}
                      className={`dsg-wire-pill${isSim ? ' is-sim' : ' is-analytic'}`}
                      style={{ cursor: 'pointer' }}
                      onClick={(e) => {
                        e.stopPropagation();
                        setWiringFrom(null);
                        onSelectNode(null);
                        onSelectConnection(conn.id);
                      }}
                    >
                      <title>
                        {boundTrans
                          ? `Linked: ${boundTrans.name} (${boundTrans.source}) — Click to inspect link`
                          : `Coupling transition (${conn.transitionEnd?.mode ?? 'analytic'}) — Click to inspect link`}
                      </title>
                      <rect
                        x={-pillW * 0.5}
                        y={-6.5}
                        width={pillW}
                        height={13}
                        rx={4}
                        fill="rgba(7, 11, 20, 0.94)"
                        stroke={isSelected ? '#ffffff' : pillStroke}
                        strokeWidth={isSelected ? 1.1 : 0.8}
                      />
                      <text
                        x={0}
                        y={2.2}
                        textAnchor="middle"
                        fill={pillTextColor}
                        fontSize={6.6}
                        fontWeight={700}
                        fontFamily="JetBrains Mono, ui-monospace, monospace"
                      >
                        {pillLabel}
                      </text>
                    </g>
                  );
                })()}
              </g>
            );
          })}

          {/* ── 5. Live Rubber-Band Wire Preview while Wiring ── */}
          {wiringFrom && cursorMm && (
            <g pointerEvents="none">
              <line
                x1={wiringFrom.worldMm.x}
                y1={wiringFrom.worldMm.z}
                x2={cursorMm.x}
                y2={cursorMm.z}
                stroke={getPortColor(wiringFrom.spec.type)}
                strokeWidth={2.2}
                strokeDasharray="5 3"
                strokeLinecap="round"
              />
              <circle
                cx={cursorMm.x}
                cy={cursorMm.z}
                r={3.5}
                fill={getPortColor(wiringFrom.spec.type)}
                fillOpacity={0.75}
              />
            </g>
          )}

          {/* ── 6. Placed Optical Components & Interactive Ports ── */}
          {circuit.nodes.map((node) => {
            const item = getCatalogItem(node.partNumber);
            if (!item) return null;
            const isSelected = node.id === selectedNodeId;
            const displayLabel = node.label?.trim() || item.shortName;
            const halfDepth = Math.max(item.footprintMm.depth * 0.5, 10);

            return (
              <g
                key={node.id}
                transform={`translate(${node.positionMm.x}, ${node.positionMm.z})`}
              >
                {/* Rotated CAD symbol + ports */}
                <g
                  transform={`rotate(${node.rotationDeg})`}
                  className="designer-canvas-node"
                  onPointerDown={(e) => handleNodePointerDown(e, node)}
                >
                  {renderSymbol2D(item, isSelected)}

                  {/* Interactive Color-Coded Optical Ports */}
                  {item.ports.map((port) => {
                    const portKey = `${node.id}:${port.id}`;
                    const portColor = getPortColor(port.type);
                    const isSource =
                      wiringFrom?.nodeId === node.id &&
                      wiringFrom?.portId === port.id;
                    const isCompat = wiringFrom
                      ? arePortsCompatible(
                          wiringFrom.nodeId,
                          wiringFrom.spec,
                          node.id,
                          port,
                          circuit.connections
                        )
                      : false;
                    const isHovered = hoveredPortKey === portKey;
                    const dimmed = Boolean(wiringFrom && !isSource && !isCompat);

                    return (
                      <g
                        key={port.id}
                        transform={`translate(${port.offsetMm.x}, ${port.offsetMm.z})`}
                        className="designer-canvas-port"
                        opacity={dimmed ? 0.28 : 1}
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={(e) => handlePortClick(e, node, port)}
                        onMouseEnter={() => setHoveredPortKey(portKey)}
                        onMouseLeave={() => setHoveredPortKey(null)}
                      >
                        <title>{`${item.partNumber}.${port.id} (${port.label}) — Click to wire`}</title>
                        {/* Generous invisible hit target */}
                        <circle cx={0} cy={0} r={8} fill="transparent" />
                        {/* Outer target pulse / hover ring */}
                        {(isCompat || isSource || isHovered) && (
                          <circle
                            cx={0}
                            cy={0}
                            r={isCompat || isSource ? 6.2 : 5.4}
                            fill={portColor}
                            fillOpacity={0.22}
                            stroke={isSource ? '#ffffff' : portColor}
                            strokeWidth={1.1}
                          />
                        )}
                        {/* Core glowing port dot */}
                        <circle
                          cx={0}
                          cy={0}
                          r={isHovered || isCompat || isSource ? 3.5 : 2.8}
                          fill={portColor}
                          stroke="#050811"
                          strokeWidth={1}
                        />
                      </g>
                    );
                  })}
                </g>

                {/* Sim-Linked Compact Model Pill on Node */}
                {(() => {
                  void regVer;
                  const boundId = getNodeBoundModelId(node.id);
                  const boundModel = boundId ? getCompactModelById(boundId) : undefined;
                  if (!boundModel) return null;
                  const tag = getModelSourcePillTag(boundModel.source);
                  const isLab = boundModel.source.startsWith('simuview-');
                  const halfWNode = Math.max(item.footprintMm.width * 0.5, 10);
                  const pillW = Math.max(24, tag.length * 4.8 + 8);
                  const strokeCol = isLab ? '#34d399' : '#38bdf8';
                  const textCol = isLab ? '#6ee7b7' : '#7dd3fc';
                  return (
                    <g
                      transform={`translate(${halfWNode - pillW * 0.25}, ${-halfDepth - 6})`}
                      className="dsg-wire-pill is-sim"
                      pointerEvents="none"
                    >
                      <title>{`Sim-Linked: ${boundModel.name} (${boundModel.source})`}</title>
                      <rect
                        x={-pillW * 0.5}
                        y={-6}
                        width={pillW}
                        height={11.5}
                        rx={3.5}
                        fill="rgba(7, 11, 20, 0.94)"
                        stroke={strokeCol}
                        strokeWidth={0.85}
                      />
                      <text
                        x={0}
                        y={2}
                        textAnchor="middle"
                        fill={textCol}
                        fontSize={6.4}
                        fontWeight={700}
                        fontFamily="JetBrains Mono, ui-monospace, monospace"
                      >
                        {tag}
                      </text>
                    </g>
                  );
                })()}

                {/* Unrotated crisp schematic label below component (hoverable for live Input/Output Loss) */}
                <g
                  transform={`translate(0, ${halfDepth + 12})`}
                  pointerEvents="auto"
                  style={{ cursor: 'default' }}
                  onMouseEnter={() => setHoveredLabelNodeId(node.id)}
                  onMouseLeave={() =>
                    setHoveredLabelNodeId((prev) => (prev === node.id ? null : prev))
                  }
                >
                  <rect
                    x={-Math.max(36, displayLabel.length * 2.6 + 8)}
                    y={-9}
                    width={Math.max(72, displayLabel.length * 5.2 + 16)}
                    height={21}
                    rx={3}
                    fill={hoveredLabelNodeId === node.id ? 'rgba(15, 23, 42, 0.72)' : 'transparent'}
                    stroke={hoveredLabelNodeId === node.id ? 'rgba(56, 189, 248, 0.45)' : 'none'}
                    strokeWidth={0.75}
                  />
                  <text
                    x={0}
                    y={0}
                    textAnchor="middle"
                    fill={
                      hoveredLabelNodeId === node.id
                        ? '#38bdf8'
                        : isSelected
                          ? '#ffffff'
                          : '#cbd5e1'
                    }
                    fontSize={8.2}
                    fontWeight={isSelected || hoveredLabelNodeId === node.id ? 700 : 600}
                    fontFamily="IBM Plex Sans, -apple-system, sans-serif"
                  >
                    {displayLabel}
                  </text>
                  <text
                    x={0}
                    y={8.5}
                    textAnchor="middle"
                    fill="#64748b"
                    fontSize={6.8}
                    fontFamily="JetBrains Mono, ui-monospace, monospace"
                  >
                    {item.partNumber}
                  </text>
                </g>
              </g>
            );
          })}
        </g>
      </svg>

      {/* Floating Input/Output Loss popover when hovering any 2D component label */}
      {(() => {
        if (!hoveredLabelNodeId) return null;
        const hoveredNode = circuit.nodes.find((n) => n.id === hoveredLabelNodeId);
        if (!hoveredNode) return null;
        const hoveredItem = getCatalogItem(hoveredNode.partNumber);
        const halfD = (hoveredItem?.footprintMm.depth ?? 32) * 0.5;
        const metrics = compiled.solverResult?.nodeLossMetrics?.[hoveredNode.id];
        const screenX = hoveredNode.positionMm.x * view.scale + view.tx;
        const screenY = (hoveredNode.positionMm.z + halfD + 12) * view.scale + view.ty;
        const flipBelow = screenY < 130;

        const fmtDbm = (dbm: number) =>
          !Number.isFinite(dbm) || dbm <= -115
            ? '—'
            : `${dbm >= 0 ? '+' : ''}${dbm.toFixed(2)} dBm`;

        const severityCls = (lossDb: number, unpowered: boolean) => {
          if (unpowered) return 'optical-label__loss-val is-muted';
          if (lossDb < 0.05) return 'optical-label__loss-val is-good';
          if (lossDb < 1.5) return 'optical-label__loss-val is-mid';
          if (lossDb < 6.0) return 'optical-label__loss-val is-warn';
          return 'optical-label__loss-val is-high';
        };

        return (
          <div
            className={
              flipBelow
                ? 'optical-label__loss-card is-flip-below'
                : 'optical-label__loss-card'
            }
            role="tooltip"
            style={{
              left: `${screenX}px`,
              top: flipBelow ? `${screenY + 18}px` : `${screenY - 14}px`,
              bottom: 'auto',
              opacity: 1,
              visibility: 'visible',
              transform: flipBelow ? 'translate(-50%, 0)' : 'translate(-50%, -100%)',
              zIndex: 50,
            }}
          >
            <div className="optical-label__loss-head">
              <span className="optical-label__loss-title">
                {hoveredNode.label?.trim() || hoveredItem?.shortName || hoveredNode.partNumber}
              </span>
              <span className="optical-label__loss-cum">
                {!metrics || metrics.unpowered
                  ? 'No Signal'
                  : `Σ ${metrics.cumulativeLossDb.toFixed(2)} dB`}
              </span>
            </div>
            <div className="optical-label__loss-row">
              <span className="optical-label__loss-key">Input Loss</span>
              <span className={severityCls(metrics?.inputLossDb ?? 0, !metrics || metrics.unpowered)}>
                {!metrics || metrics.unpowered ? '—' : `${metrics.inputLossDb.toFixed(2)} dB`}
              </span>
              <span className="optical-label__loss-pwr">
                {!metrics
                  ? '—'
                  : metrics.role === 'source'
                    ? 'Source'
                    : metrics.unpowered
                      ? 'Unpowered'
                      : fmtDbm(metrics.inputPowerDbm)}
              </span>
            </div>
            <div className="optical-label__loss-row">
              <span className="optical-label__loss-key">Output Loss</span>
              <span className={severityCls(metrics?.outputLossDb ?? 0, !metrics || metrics.unpowered)}>
                {!metrics || metrics.unpowered ? '—' : `${metrics.outputLossDb.toFixed(2)} dB`}
              </span>
              <span className="optical-label__loss-pwr">
                {!metrics
                  ? '—'
                  : metrics.role === 'sink'
                    ? 'Terminated'
                    : metrics.unpowered
                      ? 'Unpowered'
                      : fmtDbm(metrics.outputPowerDbm)}
              </span>
            </div>
            <div className="optical-label__loss-foot">
              {metrics
                ? `${metrics.inputMechanism} → ${metrics.outputMechanism}`
                : 'Not in active optical path'}
            </div>
          </div>
        );
      })()}

      {/* Bottom-Left Canvas Zoom / Fit View / Cursor Coordinate HUD */}
      <div className="designer-canvas-hud">
        <button
          type="button"
          className="designer-hud-btn"
          onClick={() => zoomBy(1 / 1.2)}
          title="Zoom Out"
          aria-label="Zoom out"
        >
          <Minus size={12} />
        </button>
        <span
          className="designer-mono"
          style={{ fontSize: 11, minWidth: 40, textAlign: 'center', color: '#e2e8f0' }}
        >
          {Math.round(view.scale * 100)}%
        </span>
        <button
          type="button"
          className="designer-hud-btn"
          onClick={() => zoomBy(1.2)}
          title="Zoom In"
          aria-label="Zoom in"
        >
          <Plus size={12} />
        </button>
        <button
          type="button"
          className="designer-hud-btn"
          onClick={fitView}
          title="Fit breadboard in viewport"
        >
          <Maximize2 size={11} />
          Fit View
        </button>

        {cursorMm && (
          <span className="designer-coord-readout designer-mono">
            X {cursorMm.x.toFixed(0)} · Z {cursorMm.z.toFixed(0)} mm
          </span>
        )}
      </div>

      {/* Bottom-Right Port Color Legend */}
      <div className="designer-legend-bar" aria-hidden>
        <span className="designer-legend-item">
          <span className="designer-legend-swatch" style={{ background: '#ff4d8d' }} />
          Free-Space
        </span>
        <span className="designer-legend-item">
          <span className="designer-legend-swatch" style={{ background: '#38bdf8' }} />
          UHNA3 Edge
        </span>
        <span className="designer-legend-item">
          <span className="designer-legend-swatch" style={{ background: '#f59e0b' }} />
          FC/PC Fiber
        </span>
        <span className="designer-legend-item">
          <span className="designer-legend-swatch" style={{ background: '#ff6b4a' }} />
          OPA Facet
        </span>
        <span className="designer-legend-item">
          <span className="designer-legend-swatch" style={{ background: '#34d399' }} />
          Sensor
        </span>
      </div>
    </div>
  );
};
