import * as THREE from 'three';
import type { CompiledBeamSegment, CompiledCircuitScene } from '../../circuit/circuitSchema';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';
import { batchStaticSubtree } from '../gpu/staticBatcher';
import { getHardwareMaterials } from '../materials';
import type { OpticalBenchRig } from './benchAssembly';
import { createBreadboard } from './breadboard';
import { createCatalogPart3D, type BuiltPart3D } from './partFactory';

/**
 * Generates a smooth translucent curved fiber jacket (TubeGeometry) + endpoint
 * strain-relief boots/ferrules for any non-free-space CompiledBeamSegment.
 */
function createDynamicFiberJacket(segment: CompiledBeamSegment): THREE.Group | null {
  if (segment.medium === 'free-space' || segment.points.length < 2) {
    return null;
  }

  const mats = getHardwareMaterials();
  const group = new THREE.Group();
  group.name = `circuit-fiber-${segment.id}`;

  const vectors = segment.points.map(([x, y, z]) => new THREE.Vector3(x, y, z));
  const curve = new THREE.CatmullRomCurve3(vectors, false, 'catmullrom', 0.5);

  const jacketMat =
    segment.medium === 'fiber-smf28'
      ? mats.detectorPatchJacket
      : segment.medium === 'fiber-pm'
        ? mats.fiberJacketBlue
        : mats.fiberTranslucentBuffer;

  const jacketGeo = new THREE.TubeGeometry(curve, 52, 0.165, 12, false);
  const jacketMesh = new THREE.Mesh(jacketGeo, jacketMat);
  jacketMesh.castShadow = false;
  jacketMesh.renderOrder = 2;
  group.add(jacketMesh);

  // Endpoint FC strain-relief boots oriented along curve tangents
  const bootMat =
    segment.medium === 'fiber-smf28' ? mats.fiberJacketBlue : mats.fiberFerruleCeramic;
  const yAxis = new THREE.Vector3(0, 1, 0);

  for (const t of [0.015, 0.985]) {
    const pos = curve.getPoint(t);
    const tangent = curve.getTangent(t).normalize();
    const boot = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.24, 0.42, 12), bootMat);
    boot.position.copy(pos);
    boot.quaternion.setFromUnitVectors(yAxis, tangent);
    boot.castShadow = false;
    group.add(boot);
  }

  return group;
}

/**
 * Dynamically constructs a complete 3D WebGPU/WebGL2 Thorlabs optical benchtop
 * from ANY `CompiledCircuitScene` authored in the 2D Optical Circuit Designer.
 *
 * Batches all static hardware meshes via `batchStaticSubtree(bench)` for minimal draw calls
 * and wires all dynamic part rigs (lasers, polarizers, OPA chips, OPA screens, PM400 meters).
 */
export function createCircuitBenchRig(compiled: CompiledCircuitScene): OpticalBenchRig {
  const bench = new THREE.Group();
  bench.name = `circuit-bench-${compiled.circuit.id}`;

  // 1. Catalog-sized optical breadboard
  bench.add(
    createBreadboard({
      partNumber: compiled.breadboard.partNumber,
      width: compiled.breadboard.width,
      depth: compiled.breadboard.depth,
      thickness: compiled.breadboard.thickness,
      holeSpacing: compiled.breadboard.holeSpacing,
    })
  );

  // 2. Instantiate every catalog part at its compiled world position & rotation
  const builtParts: BuiltPart3D[] = [];
  for (const compiledNode of compiled.nodes) {
    const built = createCatalogPart3D(compiledNode, compiled.opticalAxisY);
    const baseX = compiledNode.position3D[0];
    const baseZ = compiledNode.position3D[2];
    built.group.position.set(baseX, 0, baseZ);
    built.group.rotation.y = compiledNode.rotationRad;

    const isAlignableClamp =
      compiledNode.item.opticalBehavior === 'fiber-clamp' ||
      compiledNode.item.symbol2D === 'stage';
    if (isAlignableClamp) {
      built.group.userData.dynamic = true;
      const origUpdate = built.update;
      const dirSign = baseX < 0 ? -1 : 1;
      built.update = (params, telemetry, dt) => {
        const innerMoved = origUpdate?.(params, telemetry, dt) ?? false;
        const targetX = baseX + dirSign * params.alignmentGapZUm * 0.025;
        const targetY = params.alignmentDyUm * 0.06;
        const targetZ = baseZ + params.alignmentDxUm * 0.08;
        const moved =
          Math.abs(built.group.position.x - targetX) > 1e-4 ||
          Math.abs(built.group.position.y - targetY) > 1e-4 ||
          Math.abs(built.group.position.z - targetZ) > 1e-4;
        if (moved) {
          built.group.position.set(targetX, targetY, targetZ);
        }
        return Boolean(innerMoved || moved);
      };
    }

    bench.add(built.group);
    builtParts.push(built);
  }

  // 3. Translucent curved fiber jackets for all non-free-space routed connections
  for (const segment of compiled.segments) {
    const fiberJacket = createDynamicFiberJacket(segment);
    if (fiberJacket) {
      bench.add(fiberJacket);
    }
  }

  // 4. Collapse all static hardware meshes into material-grouped batched GPU draw calls
  batchStaticSubtree(bench);

  return {
    group: bench,
    update: (params: OpticalParams, telemetry: OpticalTelemetry, dt: number): boolean => {
      let didMechanicsMove = false;
      for (let i = 0; i < builtParts.length; i++) {
        const res = builtParts[i].update?.(params, telemetry, dt);
        if (res === true) {
          didMechanicsMove = true;
        }
      }
      return didMechanicsMove;
    },
    dispose: () => {
      for (let i = 0; i < builtParts.length; i++) {
        builtParts[i].dispose?.();
      }
    },
  };
}
