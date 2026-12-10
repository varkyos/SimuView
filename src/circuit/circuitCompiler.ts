import {
  getCatalogItem,
  STANDARD_OPTICAL_AXIS_MM,
  type OpticalPortSpec,
  type ThorlabsCatalogItem,
} from '../catalog';
import { DEFAULT_OPTICAL_PARAMS, mwToDbm } from '../physics/opticalEngine';
import { solveOpticalCircuit } from '../physics/solver/circuitSolver';
import type { ComponentLabelInfo, OpticalParams } from '../types/optics';
import {
  MM_TO_SCENE,
  rotateLocalXZ,
  rotationDegToThreeY,
  type CircuitConnection,
  type CompiledBeamSegment,
  type CompiledCircuitNode,
  type CompiledCircuitScene,
  type CompiledPortWorld,
  type ConnectionMedium,
  type SimuViewCircuit,
} from './circuitSchema';

const POLARIZER_TRANSMISSION_FLOOR = 1e-5;
const MAX_BFS_ITERATIONS = 512;

interface DirectedEdge {
  connection: CircuitConnection;
  fromNodeId: string;
  fromPortId: string;
  toNodeId: string;
  toPortId: string;
  reversed: boolean;
}

interface PropagationPacket {
  nodeId: string;
  entryPortId: string | null;
  powerMw: number;
  extinguished: boolean;
  afterPolarizer: boolean;
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function isFiberMedium(medium: ConnectionMedium): boolean {
  return medium !== 'free-space';
}

function radiusForMedium(medium: ConnectionMedium): number {
  switch (medium) {
    case 'free-space':
      return 0.18;
    case 'fiber-uhna3':
      return 0.09;
    case 'fiber-smf28':
    case 'fiber-pm':
      return 0.095;
  }
}

function dist3D(a: [number, number, number], b: [number, number, number]): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const dz = b[2] - a[2];
  return Math.hypot(dx, dy, dz);
}

function deduplicateClosePoints(
  points: [number, number, number][],
  minGap = 0.12
): [number, number, number][] {
  if (points.length <= 2) return points;
  const result: [number, number, number][] = [points[0]];
  for (let i = 1; i < points.length - 1; i += 1) {
    const prev = result[result.length - 1];
    const curr = points[i];
    const end = points[points.length - 1];
    if (dist3D(prev, curr) >= minGap && dist3D(curr, end) >= minGap) {
      result.push(curr);
    }
  }
  result.push(points[points.length - 1]);
  return result;
}

/**
 * Build world-space 3D curve control points for a fiber connection.
 * Respects user `waypointsMm` when provided, or smoothly arches along connector port normals
 * (and gently bows straight horizontal fiber spans so cables look natural rather than rigid).
 */
function buildFiberCurvePoints(
  fromPort: CompiledPortWorld,
  toPort: CompiledPortWorld,
  waypointsMm: Array<{ x: number; z: number }> | undefined,
  reversed: boolean
): [number, number, number][] {
  const pStart = fromPort.position3D;
  const pEnd = toPort.position3D;
  const totalDist = dist3D(pStart, pEnd);

  if (totalDist < 0.05) {
    return [pStart, pEnd];
  }

  const nStart = fromPort.normal3D;
  const nEnd = toPort.normal3D;
  const lead = clamp(totalDist * 0.24, 0.45, 2.2);

  const pLeadOut: [number, number, number] = [
    pStart[0] + nStart[0] * lead,
    pStart[1],
    pStart[2] + nStart[2] * lead,
  ];
  const pLeadIn: [number, number, number] = [
    pEnd[0] + nEnd[0] * lead,
    pEnd[1],
    pEnd[2] + nEnd[2] * lead,
  ];

  // 1. Honor explicit user waypoints
  if (waypointsMm && waypointsMm.length > 0) {
    const orderedWaypoints = reversed ? [...waypointsMm].reverse() : waypointsMm;
    const raw: [number, number, number][] = [pStart, pLeadOut];
    const count = orderedWaypoints.length;

    for (let i = 0; i < count; i += 1) {
      const t = (i + 1) / (count + 1);
      const wp = orderedWaypoints[i];
      const yInterp = pStart[1] + (pEnd[1] - pStart[1]) * t;
      raw.push([wp.x * MM_TO_SCENE, yInterp, wp.z * MM_TO_SCENE]);
    }

    raw.push(pLeadIn, pEnd);
    return deduplicateClosePoints(raw);
  }

  // 2. Automatic smooth tangent-guided S-curve / natural arch
  const dx = pEnd[0] - pStart[0];
  const dy = pEnd[1] - pStart[1];
  const dz = pEnd[2] - pStart[2];
  const horizDist = Math.hypot(dx, dz);

  // Measure lateral deviation of lead points from the straight chord
  const chordDirX = horizDist > 1e-4 ? dx / horizDist : 1;
  const chordDirZ = horizDist > 1e-4 ? dz / horizDist : 0;
  const crossStart = Math.abs(nStart[0] * chordDirZ - nStart[2] * chordDirX);
  const crossEnd = Math.abs(nEnd[0] * chordDirZ - nEnd[2] * chordDirX);
  const isNearlyCollinearFlat =
    Math.abs(dy) < 0.15 && crossStart < 0.15 && crossEnd < 0.15 && horizDist > 1.5;

  let midX = (pLeadOut[0] + pLeadIn[0]) * 0.5;
  const midY = (pStart[1] + pEnd[1]) * 0.5;
  let midZ = (pLeadOut[2] + pLeadIn[2]) * 0.5;

  if (isNearlyCollinearFlat) {
    // Gentle outward slack curve toward +Z (front of bench) so straight fibers visibly bow
    const arch = clamp(horizDist * 0.12, 0.35, 1.15);
    const perpX = -chordDirZ;
    const perpZ = chordDirX;
    const sign = perpZ >= 0 ? 1 : -1;
    midX += perpX * arch * sign;
    midZ += perpZ * arch * sign;
  }

  return deduplicateClosePoints([
    pStart,
    pLeadOut,
    [midX, midY, midZ],
    pLeadIn,
    pEnd,
  ]);
}

function getNumericParam(
  nodeParams: Record<string, number | string | boolean> | undefined,
  defaultParams: Record<string, number | string | boolean> | undefined,
  key: string,
  fallback: number
): number {
  const fromNode = nodeParams?.[key];
  if (typeof fromNode === 'number' && Number.isFinite(fromNode)) {
    return fromNode;
  }
  const fromDefault = defaultParams?.[key];
  if (typeof fromDefault === 'number' && Number.isFinite(fromDefault)) {
    return fromDefault;
  }
  return fallback;
}

function resolveBreadboard(
  partNumber: string,
  warnings: string[]
): {
  partNumber: string;
  width: number;
  depth: number;
  thickness: number;
  holeSpacing: number;
  widthMm: number;
  depthMm: number;
} {
  let bbItem = getCatalogItem(partNumber);
  if (!bbItem || bbItem.category !== 'breadboards') {
    warnings.push(
      `Unknown breadboard part "${partNumber}"; falling back to MB1224 (600×300 mm).`
    );
    bbItem = getCatalogItem('MB1224');
  }

  const widthMm = bbItem?.footprintMm.width ?? 600;
  const depthMm = bbItem?.footprintMm.depth ?? 300;
  const thicknessMm = bbItem?.footprintMm.height ?? 12.7;
  const holeSpacingMm =
    typeof bbItem?.defaultParams?.holeSpacingMm === 'number'
      ? bbItem.defaultParams.holeSpacingMm
      : 25.4;

  return {
    partNumber: bbItem?.partNumber ?? 'MB1224',
    width: widthMm * MM_TO_SCENE,
    depth: depthMm * MM_TO_SCENE,
    thickness: thicknessMm * MM_TO_SCENE,
    holeSpacing: holeSpacingMm * MM_TO_SCENE,
    widthMm,
    depthMm,
  };
}

function computeLabelPosition(
  compiled: CompiledCircuitNode,
  opticalAxisY: number
): [number, number, number] {
  const { item, position3D } = compiled;
  const heightScene = item.footprintMm.height * MM_TO_SCENE;

  let labelY: number;
  if (item.symbol2D === 'screen') {
    labelY = opticalAxisY + heightScene * 0.5 + 0.8;
  } else if (item.symbol2D === 'power-meter') {
    labelY = Math.max(heightScene + 0.6, 7.2);
  } else if (item.opticalBehavior === 'passive-mount' && !item.opticalAxisHeightMm) {
    labelY = Math.max(heightScene + 1.0, 4.3);
  } else if (item.category === 'chips') {
    labelY = opticalAxisY + 2.8;
  } else if (item.opticalBehavior === 'fiber-clamp') {
    labelY = opticalAxisY + 2.4;
  } else {
    labelY = opticalAxisY + Math.max(3.2, Math.min(4.2, heightScene * 0.45 + 1.4));
  }

  const labelZ =
    item.opticalBehavior === 'fiber-clamp' ? position3D[2] + 0.9 : position3D[2];

  return [position3D[0], labelY, labelZ];
}

function shouldEmitInternalBridge(item: ThorlabsCatalogItem): boolean {
  // Emit continuous internal path through transparent optics, mirrors, clamps, and PIC chips.
  // Opaque metal FiberPort/collimator barrels naturally terminate free-space on one side and fiber on the other.
  if (item.symbol2D === 'fiberport' || item.symbol2D === 'fiber-collimator') {
    return false;
  }
  return (
    item.opticalBehavior === 'pass-through' ||
    item.opticalBehavior === 'polarizer' ||
    item.opticalBehavior === 'mirror-45' ||
    item.opticalBehavior === 'beamsplitter-50-50' ||
    item.opticalBehavior === 'fiber-clamp' ||
    item.opticalBehavior === 'fiber-coupler' ||
    item.opticalBehavior === 'waveguide' ||
    item.opticalBehavior === 'opa-emitter'
  );
}

function internalBridgeMedium(item: ThorlabsCatalogItem): {
  medium: ConnectionMedium;
  radius: number;
} {
  if (item.opticalBehavior === 'waveguide' || item.opticalBehavior === 'opa-emitter') {
    return { medium: 'free-space', radius: 0.075 };
  }
  if (
    item.opticalBehavior === 'fiber-clamp' ||
    item.opticalBehavior === 'fiber-coupler' ||
    item.category === 'fiber'
  ) {
    return { medium: 'fiber-uhna3', radius: 0.09 };
  }
  return { medium: 'free-space', radius: 0.18 };
}

function findPortSpec(
  item: ThorlabsCatalogItem,
  portId: string
): OpticalPortSpec | undefined {
  return item.ports.find((p) => p.id === portId);
}

/**
 * Compile a declarative `SimuViewCircuit` into a 3D scene specification (`CompiledCircuitScene`).
 *
 * - Converts mm -> 3D scene units (`1 unit = 10 mm`).
 * - Transforms local port offsets and normals by `node.rotationDeg` using the shared XZ convention.
 * - Traverses the connection graph via BFS from all `'source'` nodes with cycle guards,
 *   propagating 100% ideal lossless optical power:
 *     * `'polarizer'` -> Malus's law `cos²(polarizerAngleDeg)`
 *     * `'beamsplitter-50-50'` -> 50% / 50% power split across output ports
 *     * `'fiber-coupler'` -> 50% / 50% power split across output ports
 *     * `'mirror-45'` -> 100% lossless 90° reflection
 * - Generates smooth curved Catmull-Rom waypoints for fiber connections and straight segments
 *   for free-space / waveguide paths.
 */
export function compileCircuitToScene(
  circuit: SimuViewCircuit,
  globalParams?: Partial<OpticalParams>
): CompiledCircuitScene {
  const warnings: string[] = [];

  const bb = resolveBreadboard(circuit.breadboardPart, warnings);
  const axisMm =
    Number.isFinite(circuit.opticalAxisHeightMm) && circuit.opticalAxisHeightMm > 0
      ? circuit.opticalAxisHeightMm
      : STANDARD_OPTICAL_AXIS_MM;
  const opticalAxisY = axisMm * MM_TO_SCENE;

  // -------------------------------------------------------------------------
  // 1. Compile all placed nodes & world-space ports
  // -------------------------------------------------------------------------
  const compiledNodes: CompiledCircuitNode[] = [];
  const nodeById = new Map<string, CompiledCircuitNode>();

  const halfBbX = bb.widthMm * 0.5;
  const halfBbZ = bb.depthMm * 0.5;

  for (const node of circuit.nodes) {
    if (nodeById.has(node.id)) {
      warnings.push(`Duplicate node id "${node.id}" skipped during compilation.`);
      continue;
    }

    const item = getCatalogItem(node.partNumber);
    if (!item) {
      warnings.push(
        `Unknown catalog part "${node.partNumber}" on node "${node.id}"; node skipped.`
      );
      continue;
    }

    if (
      Math.abs(node.positionMm.x) > halfBbX + 20 ||
      Math.abs(node.positionMm.z) > halfBbZ + 20
    ) {
      warnings.push(
        `Node "${node.label ?? node.id}" (${item.partNumber}) sits outside the ${bb.partNumber} breadboard boundary.`
      );
    }

    const posX = node.positionMm.x * MM_TO_SCENE;
    const posZ = node.positionMm.z * MM_TO_SCENE;
    const rotRad = rotationDegToThreeY(node.rotationDeg);

    const portsWorld: Record<string, CompiledPortWorld> = {};
    for (const port of item.ports) {
      const rotOffset = rotateLocalXZ(port.offsetMm, node.rotationDeg);
      const rotNormal = rotateLocalXZ(port.normalXZ, node.rotationDeg);
      const normLen = Math.hypot(rotNormal.x, rotNormal.z) || 1;
      const yOffsetScene = (port.offsetMm.yOffsetMm ?? 0) * MM_TO_SCENE;

      portsWorld[port.id] = {
        nodeId: node.id,
        portId: port.id,
        position3D: [
          posX + rotOffset.x * MM_TO_SCENE,
          opticalAxisY + yOffsetScene,
          posZ + rotOffset.z * MM_TO_SCENE,
        ],
        normal3D: [rotNormal.x / normLen, 0, rotNormal.z / normLen],
        type: port.type,
      };
    }

    const compiled: CompiledCircuitNode = {
      node,
      item,
      position3D: [posX, 0, posZ],
      rotationRad: rotRad,
      portsWorld,
      receivedPowerMw: 0,
    };

    compiledNodes.push(compiled);
    nodeById.set(node.id, compiled);
  }

  // -------------------------------------------------------------------------
  // 2. Identify primary hero nodes before propagation (for globalParams override)
  // -------------------------------------------------------------------------
  const sourceNodes = compiledNodes.filter((n) => n.item.opticalBehavior === 'source');
  const primaryLaserNode = sourceNodes[0] ?? null;
  const primaryPolarizerNode =
    compiledNodes.find((n) => n.item.opticalBehavior === 'polarizer') ?? null;
  const opaNode =
    compiledNodes.find((n) => n.item.opticalBehavior === 'opa-emitter') ?? null;
  const hasOpaChip = opaNode !== null;

  // -------------------------------------------------------------------------
  // 3. Validate connections & build adjacency lists
  // -------------------------------------------------------------------------
  const outgoingByNode = new Map<string, DirectedEdge[]>();
  const validConnections: CircuitConnection[] = [];

  for (const conn of circuit.connections) {
    const fromNode = nodeById.get(conn.fromNodeId);
    const toNode = nodeById.get(conn.toNodeId);
    if (!fromNode || !toNode) {
      warnings.push(
        `Connection "${conn.id}" references missing node (${conn.fromNodeId} -> ${conn.toNodeId}).`
      );
      continue;
    }

    const fromPortSpec = findPortSpec(fromNode.item, conn.fromPortId);
    const toPortSpec = findPortSpec(toNode.item, conn.toPortId);
    if (!fromPortSpec || !toPortSpec) {
      warnings.push(
        `Connection "${conn.id}" references invalid port (${conn.fromNodeId}.${conn.fromPortId} -> ${conn.toNodeId}.${conn.toPortId}).`
      );
      continue;
    }

    validConnections.push(conn);

    // Forward directed edge (from -> to)
    const forwardList = outgoingByNode.get(conn.fromNodeId) ?? [];
    forwardList.push({
      connection: conn,
      fromNodeId: conn.fromNodeId,
      fromPortId: conn.fromPortId,
      toNodeId: conn.toNodeId,
      toPortId: conn.toPortId,
      reversed: false,
    });
    outgoingByNode.set(conn.fromNodeId, forwardList);

    // Reverse fallback edge if user drew a bidirectional connection backwards
    const canTraverseReverse =
      (toPortSpec.direction === 'out' || toPortSpec.direction === 'bidirectional') &&
      (fromPortSpec.direction === 'in' || fromPortSpec.direction === 'bidirectional');
    if (canTraverseReverse) {
      const reverseList = outgoingByNode.get(conn.toNodeId) ?? [];
      reverseList.push({
        connection: conn,
        fromNodeId: conn.toNodeId,
        fromPortId: conn.toPortId,
        toNodeId: conn.fromNodeId,
        toPortId: conn.fromPortId,
        reversed: true,
      });
      outgoingByNode.set(conn.toNodeId, reverseList);
    }
  }

  // Prefer a screen directly connected to the OPA chip if present
  const screenNodes = compiledNodes.filter((n) => n.item.opticalBehavior === 'screen');
  let opaScreenNode: CompiledCircuitNode | null = null;
  if (opaNode && screenNodes.length > 0) {
    const connectedScreenConn = validConnections.find(
      (c) =>
        (c.fromNodeId === opaNode.node.id &&
          nodeById.get(c.toNodeId)?.item.opticalBehavior === 'screen') ||
        (c.toNodeId === opaNode.node.id &&
          nodeById.get(c.fromNodeId)?.item.opticalBehavior === 'screen')
    );
    if (connectedScreenConn) {
      const screenId =
        connectedScreenConn.fromNodeId === opaNode.node.id
          ? connectedScreenConn.toNodeId
          : connectedScreenConn.fromNodeId;
      opaScreenNode = nodeById.get(screenId) ?? screenNodes[0];
    } else {
      opaScreenNode = screenNodes[0];
    }
  } else {
    opaScreenNode = screenNodes[0] ?? null;
  }

  // -------------------------------------------------------------------------
  // 4. Lossless BFS optical power propagation & beam segment generation
  // -------------------------------------------------------------------------
  const segments: CompiledBeamSegment[] = [];
  const traversedConnections = new Set<string>();
  const emittedInternalBridges = new Set<string>();
  const visitedNodeEntryStates = new Set<string>();

  // Reference power for normalizing visual shader intensity in [0, 1]
  const resolveSourcePowerMw = (sourceNode: CompiledCircuitNode): number => {
    if (
      primaryLaserNode &&
      sourceNode.node.id === primaryLaserNode.node.id &&
      typeof globalParams?.laserPowerMw === 'number' &&
      Number.isFinite(globalParams.laserPowerMw)
    ) {
      return Math.max(0, globalParams.laserPowerMw);
    }
    return Math.max(
      0,
      getNumericParam(
        sourceNode.node.params,
        sourceNode.item.defaultParams,
        'laserPowerMw',
        DEFAULT_OPTICAL_PARAMS.laserPowerMw
      )
    );
  };

  let maxSourcePowerMw = 0;
  for (const src of sourceNodes) {
    maxSourcePowerMw = Math.max(maxSourcePowerMw, resolveSourcePowerMw(src));
  }
  const referencePowerMw = maxSourcePowerMw > 0 ? maxSourcePowerMw : 10.0;

  if (compiledNodes.length > 0 && sourceNodes.length === 0) {
    warnings.push('No light source found in circuit. Place a laser or LED to illuminate the bench.');
  }

  const queue: PropagationPacket[] = [];
  for (const src of sourceNodes) {
    const pSrc = resolveSourcePowerMw(src);
    src.receivedPowerMw = pSrc;
    queue.push({
      nodeId: src.node.id,
      entryPortId: null,
      powerMw: pSrc,
      extinguished: pSrc <= 0,
      afterPolarizer: false,
    });
  }

  let iterations = 0;
  while (queue.length > 0 && iterations < MAX_BFS_ITERATIONS) {
    iterations += 1;
    const packet = queue.shift()!;
    const currentNode = nodeById.get(packet.nodeId);
    if (!currentNode) continue;

    const visitKey = `${packet.nodeId}::${packet.entryPortId ?? '__source__'}`;
    if (visitedNodeEntryStates.has(visitKey)) {
      continue;
    }
    visitedNodeEntryStates.add(visitKey);

    const behavior = currentNode.item.opticalBehavior;

    // Terminal receivers accumulate incoming power and stop propagating
    if (behavior === 'detector' || behavior === 'screen') {
      currentNode.receivedPowerMw =
        (currentNode.receivedPowerMw ?? 0) + (packet.extinguished ? 0 : packet.powerMw);
      continue;
    }

    if (behavior === 'passive-mount') {
      continue;
    }

    // Track optical power arriving at non-source nodes
    if (behavior !== 'source') {
      currentNode.receivedPowerMw =
        (currentNode.receivedPowerMw ?? 0) + (packet.extinguished ? 0 : packet.powerMw);
    }

    // Apply optical element transfer function (100% ideal lossless)
    let outPowerBaseMw = packet.powerMw;
    let outExtinguished = packet.extinguished;
    let outAfterPolarizer = packet.afterPolarizer;

    if (behavior === 'polarizer') {
      const polAngleDeg =
        primaryPolarizerNode &&
        currentNode.node.id === primaryPolarizerNode.node.id &&
        typeof globalParams?.polarizerAngleDeg === 'number' &&
        Number.isFinite(globalParams.polarizerAngleDeg)
          ? globalParams.polarizerAngleDeg
          : getNumericParam(
              currentNode.node.params,
              currentNode.item.defaultParams,
              'polarizerAngleDeg',
              0
            );

      const cosPol = Math.cos((polAngleDeg * Math.PI) / 180);
      const rawMalus = cosPol * cosPol;
      const isExtinguished = rawMalus <= POLARIZER_TRANSMISSION_FLOOR;
      const transmission = Math.max(POLARIZER_TRANSMISSION_FLOOR, rawMalus);

      outPowerBaseMw = packet.powerMw * transmission;
      outExtinguished = packet.extinguished || isExtinguished;
      outAfterPolarizer = true;
    }

    // Special case: emit short input coupler launch glow into the root MMI splitter of the OPA chip
    if (behavior === 'opa-emitter' && packet.entryPortId) {
      const entryWorld = currentNode.portsWorld[packet.entryPortId];
      const opaFacetWorld = currentNode.portsWorld['opa-out'];
      const bridgeKey = `${currentNode.node.id}:${packet.entryPortId}->opa-out`;
      if (entryWorld && opaFacetWorld && !emittedInternalBridges.has(bridgeKey)) {
        emittedInternalBridges.add(bridgeKey);
        const segIntensity = outExtinguished
          ? 0
          : clamp(outPowerBaseMw / referencePowerMw, 0, 1);
        const [ex, ey, ez] = entryWorld.position3D;
        const [fx, , fz] = opaFacetWorld.position3D;
        const mmiRootPt: [number, number, number] = [
          ex + (fx - ex) * 0.14,
          ey,
          ez + (fz - ez) * 0.14,
        ];
        segments.push({
          id: `internal-${currentNode.node.id}-waveguide`,
          connectionId: `internal-${currentNode.node.id}`,
          medium: 'free-space',
          isCurved: false,
          radius: 0.036,
          points: [entryWorld.position3D, mmiRootPt],
          intensity: segIntensity,
          powerMw: outPowerBaseMw,
          powerDbm: mwToDbm(outPowerBaseMw),
          isFreeSpaceAfterPolarizer: false,
        });
      }
    }

    // Find all eligible outgoing edges (never exiting back through the entry port)
    const candidateEdges = (outgoingByNode.get(currentNode.node.id) ?? []).filter(
      (edge) =>
        !traversedConnections.has(edge.connection.id) &&
        edge.fromPortId !== packet.entryPortId
    );

    if (candidateEdges.length === 0) {
      continue;
    }

    const splitRatio = clamp(
      getNumericParam(
        currentNode.node.params,
        currentNode.item.defaultParams,
        'splitRatio',
        0.5
      ),
      0.01,
      0.99
    );

    for (const edge of candidateEdges) {
      traversedConnections.add(edge.connection.id);

      let edgePowerMw = outPowerBaseMw;
      if (behavior === 'beamsplitter-50-50') {
        // 50:50 split across transmitted (+X) and reflected (+Z) outputs
        if (edge.fromPortId === 'out-t') {
          edgePowerMw = outPowerBaseMw * splitRatio;
        } else if (edge.fromPortId === 'out-r') {
          edgePowerMw = outPowerBaseMw * (1 - splitRatio);
        } else {
          edgePowerMw = outPowerBaseMw * 0.5;
        }
      } else if (behavior === 'fiber-coupler') {
        // 50:50 split across out-1 and out-2
        edgePowerMw = outPowerBaseMw * 0.5;
      } else if (behavior === 'waveguide' && candidateEdges.length > 1) {
        // Conserve energy for multi-output PIC chips (e.g. MZI / MRR)
        edgePowerMw = outPowerBaseMw / candidateEdges.length;
      }
      // 'mirror-45', 'pass-through', 'fiber-clamp', 'source', 'polarizer', 'opa-emitter': 100% lossless pass

      const fromWorld = currentNode.portsWorld[edge.fromPortId];
      const toNode = nodeById.get(edge.toNodeId);
      const toWorld = toNode?.portsWorld[edge.toPortId];

      if (!fromWorld || !toNode || !toWorld) {
        continue;
      }

      const edgeIntensity = outExtinguished
        ? 0
        : clamp(edgePowerMw / referencePowerMw, 0, 1);

      // Emit internal bridge segment inside the current component (entryPort -> center -> exitPort)
      if (
        packet.entryPortId &&
        behavior !== 'opa-emitter' &&
        shouldEmitInternalBridge(currentNode.item)
      ) {
        const entryWorld = currentNode.portsWorld[packet.entryPortId];
        const bridgeKey = `${currentNode.node.id}:${packet.entryPortId}->${edge.fromPortId}`;
        if (entryWorld && !emittedInternalBridges.has(bridgeKey)) {
          emittedInternalBridges.add(bridgeKey);
          const { medium: bridgeMedium, radius: bridgeRadius } =
            internalBridgeMedium(currentNode.item);

          const centerPoint: [number, number, number] = [
            currentNode.position3D[0],
            (entryWorld.position3D[1] + fromWorld.position3D[1]) * 0.5,
            currentNode.position3D[2],
          ];

          segments.push({
            id: `internal-${currentNode.node.id}-${edge.fromPortId}`,
            connectionId: edge.connection.id,
            medium: bridgeMedium,
            isCurved: false,
            radius: bridgeRadius,
            points: [entryWorld.position3D, centerPoint, fromWorld.position3D],
            intensity: edgeIntensity,
            powerMw: edgePowerMw,
            powerDbm: mwToDbm(edgePowerMw),
            isFreeSpaceAfterPolarizer:
              bridgeMedium === 'free-space' && outAfterPolarizer,
          });
        }
      }

      // Connections emerging from an OPA emitting facet are rendered volumetrically by OpaBeamSystem,
      // so we propagate power to the far-field screen without emitting a rigid unsteered tube.
      const isOpaFacetEmission =
        behavior === 'opa-emitter' && fromWorld.type === 'opa-facet';

      if (!isOpaFacetEmission) {
        const curved = isFiberMedium(edge.connection.medium);
        const points: [number, number, number][] = curved
          ? buildFiberCurvePoints(
              fromWorld,
              toWorld,
              edge.connection.waypointsMm,
              edge.reversed
            )
          : [fromWorld.position3D, toWorld.position3D];

        segments.push({
          id: `seg-${edge.connection.id}`,
          connectionId: edge.connection.id,
          medium: edge.connection.medium,
          isCurved: curved,
          radius: radiusForMedium(edge.connection.medium),
          points,
          intensity: edgeIntensity,
          powerMw: edgePowerMw,
          powerDbm: mwToDbm(edgePowerMw),
          isFreeSpaceAfterPolarizer:
            edge.connection.medium === 'free-space' && outAfterPolarizer,
        });
      }

      // Enqueue downstream node
      queue.push({
        nodeId: toNode.node.id,
        entryPortId: edge.toPortId,
        powerMw: edgePowerMw,
        extinguished: outExtinguished,
        afterPolarizer: outAfterPolarizer,
      });
    }
  }

  if (iterations >= MAX_BFS_ITERATIONS) {
    warnings.push(
      'Optical circuit traversal reached maximum hop limit; check for feedback loops.'
    );
  }

  // -------------------------------------------------------------------------
  // 5. Run Unified Algebraic S-Matrix + Jones + ABCD Solver & apply to segments
  // -------------------------------------------------------------------------
  const solverResult = solveOpticalCircuit(circuit, globalParams);
  for (const cn of compiledNodes) {
    if (solverResult.nodePowerMw[cn.node.id] !== undefined) {
      cn.receivedPowerMw = solverResult.nodePowerMw[cn.node.id];
    }
  }
  for (const seg of segments) {
    const solvedMw = solverResult.connectionPowerMw[seg.connectionId];
    if (solvedMw !== undefined) {
      seg.powerMw = solvedMw;
      seg.powerDbm = mwToDbm(solvedMw);
      seg.intensity = clamp(solvedMw / referencePowerMw, 0, 1);
      seg.phaseRad = solverResult.connectionPhaseRad[seg.connectionId];
      seg.lossDb = solverResult.connectionLossDb[seg.connectionId];
    }
    const rProfMm = solverResult.connectionRadiusProfileMm[seg.connectionId];
    if (rProfMm && rProfMm.length >= 2 && seg.medium === 'free-space') {
      seg.radiusProfile = rProfMm.map((wMm) => clamp(wMm * 0.35, 0.06, 0.42));
    }
  }

  const detectorNodes = compiledNodes.filter(
    (n) => n.item.opticalBehavior === 'detector'
  );
  const powerMeters = detectorNodes.filter(
    (n) => n.item.symbol2D === 'power-meter'
  );
  const primaryDetectorNode =
    powerMeters.find((n) => (n.receivedPowerMw ?? 0) > 0) ??
    powerMeters[0] ??
    detectorNodes.find((n) => (n.receivedPowerMw ?? 0) > 0) ??
    detectorNodes[0] ??
    null;

  const detectedPowerMw = solverResult.primaryDetectorPowerMw;
  const detectedPowerDbm = solverResult.primaryDetectorPowerDbm;

  // -------------------------------------------------------------------------
  // 6. Generate 3D floating component labels
  // -------------------------------------------------------------------------
  const labels: ComponentLabelInfo[] = compiledNodes.map((compiled) => ({
    id: `label-${compiled.node.id}`,
    nodeId: compiled.node.id,
    text: compiled.node.label?.trim() || compiled.item.shortName,
    partNumber: compiled.item.partNumber,
    position: computeLabelPosition(compiled, opticalAxisY),
  }));

  return {
    circuit,
    breadboard: {
      partNumber: bb.partNumber,
      width: bb.width,
      depth: bb.depth,
      thickness: bb.thickness,
      holeSpacing: bb.holeSpacing,
    },
    opticalAxisY,
    nodes: compiledNodes,
    segments,
    labels,
    hasOpaChip,
    opaNode,
    opaScreenNode,
    primaryLaserNode,
    primaryDetectorNode,
    primaryPolarizerNode,
    detectedPowerMw,
    detectedPowerDbm,
    solverResult,
    warnings,
  };
}
