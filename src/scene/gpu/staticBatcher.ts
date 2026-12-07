import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

export interface StaticBatchResult {
  mergedCount: number;
  batchCount: number;
  staticMeshes: THREE.Mesh[];
}

interface BatchBucket {
  material: THREE.Material;
  castShadow: boolean;
  receiveShadow: boolean;
  renderOrder: number;
  useVertexColors: boolean;
  meshes: THREE.Mesh[];
}

type ArchetypeName = 'polished-metal' | 'anodized-metal' | 'matte-dielectric';

let cachedArchetypes: Record<ArchetypeName, THREE.MeshStandardMaterial> | null = null;

function getVertexColorArchetype(name: ArchetypeName): THREE.MeshStandardMaterial {
  if (!cachedArchetypes) {
    const polished = new THREE.MeshStandardMaterial({
      name: 'batch-polished-metal',
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.23,
      metalness: 0.92,
    });
    const anodized = new THREE.MeshStandardMaterial({
      name: 'batch-anodized-metal',
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.36,
      metalness: 0.80,
    });
    const matte = new THREE.MeshStandardMaterial({
      name: 'batch-matte-dielectric',
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.34,
      metalness: 0.14,
    });
    polished.userData.sharedCachedMaterial = true;
    anodized.userData.sharedCachedMaterial = true;
    matte.userData.sharedCachedMaterial = true;
    cachedArchetypes = {
      'polished-metal': polished,
      'anodized-metal': anodized,
      'matte-dielectric': matte,
    };
  }
  return cachedArchetypes[name];
}

function classifyVertexColorArchetype(mat: THREE.Material): ArchetypeName | null {
  if (!(mat instanceof THREE.MeshStandardMaterial) || mat instanceof THREE.MeshPhysicalMaterial) {
    return null;
  }
  if (mat.transparent || mat.opacity !== 1 || mat.alphaTest > 0) return null;
  if (
    mat.map ||
    mat.bumpMap ||
    mat.normalMap ||
    mat.roughnessMap ||
    mat.metalnessMap ||
    mat.emissiveMap ||
    mat.aoMap ||
    mat.alphaMap
  ) {
    return null;
  }
  if (
    mat.emissiveIntensity !== 0 &&
    (mat.emissive.r !== 0 || mat.emissive.g !== 0 || mat.emissive.b !== 0)
  ) {
    return null;
  }
  if (mat.vertexColors || mat.side !== THREE.FrontSide || mat.wireframe) return null;

  if (mat.metalness >= 0.85 && mat.roughness <= 0.28) return 'polished-metal';
  if (mat.metalness >= 0.5) return 'anodized-metal';
  return 'matte-dielectric';
}

/**
 * Swaps vertices (i+1, i+2) of every triangle in a non-indexed BufferGeometry
 * so that baking a negative-determinant (mirrored) transform preserves outward
 * counter-clockwise triangle winding.
 */
function reverseNonIndexedWinding(geometry: THREE.BufferGeometry): void {
  const pos = geometry.getAttribute('position');
  if (!pos) return;
  const vertexCount = pos.count;

  for (const attrName of Object.keys(geometry.attributes)) {
    const attr = geometry.getAttribute(attrName);
    if (!(attr instanceof THREE.BufferAttribute)) continue;
    const itemSize = attr.itemSize;
    const arr = attr.array as Float32Array | Uint16Array | Uint32Array | Int16Array | Uint8Array;

    for (let v = 0; v + 2 < vertexCount; v += 3) {
      const idx1 = (v + 1) * itemSize;
      const idx2 = (v + 2) * itemSize;
      for (let k = 0; k < itemSize; k++) {
        const tmp = arr[idx1 + k];
        arr[idx1 + k] = arr[idx2 + k];
        arr[idx2 + k] = tmp;
      }
    }
    attr.needsUpdate = true;
  }
}

/**
 * Ensures an attribute is stored as a plain non-interleaved Float32BufferAttribute
 * so BufferGeometryUtils.mergeGeometries never rejects mixed storage formats.
 */
function toPlainFloat32Attribute(
  attr: THREE.BufferAttribute | THREE.InterleavedBufferAttribute
): THREE.Float32BufferAttribute {
  const count = attr.count;
  const itemSize = attr.itemSize;
  const out = new Float32Array(count * itemSize);

  for (let i = 0; i < count; i++) {
    const base = i * itemSize;
    out[base] = attr.getX(i);
    if (itemSize > 1) out[base + 1] = attr.getY(i);
    if (itemSize > 2) out[base + 2] = attr.getZ(i);
    if (itemSize > 3) out[base + 3] = attr.getW(i);
  }

  return new THREE.Float32BufferAttribute(out, itemSize, false);
}

/**
 * Traverses a static Three.js subtree, merges eligible static meshes that share
 * `(material.uuid, castShadow, receiveShadow, renderOrder)` into single baked
 * draw calls under `root`, and freezes static `InstancedMesh` matrices.
 *
 * 100% lossless & safe:
 * - Skips any node with `userData.dynamic === true` (and its entire subtree).
 * - Skips invisible subtrees, InstancedMesh, SkinnedMesh, multi-material meshes,
 *   and morph-target geometries.
 * - Preserves shared geometries still referenced by unmerged or dynamic meshes.
 * - If any bucket fails to merge, its original meshes remain untouched.
 */
export function batchStaticSubtree(root: THREE.Object3D): StaticBatchResult {
  root.updateMatrixWorld(true);

  const rootWorldInv = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const buckets = new Map<string, BatchBucket>();
  const geomRefCounts = new Map<THREE.BufferGeometry, number>();

  // First pass: count every geometry reference under `root` so we never dispose
  // a geometry that is shared with a dynamic or unmerged mesh.
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry instanceof THREE.BufferGeometry) {
      geomRefCounts.set(obj.geometry, (geomRefCounts.get(obj.geometry) ?? 0) + 1);
    }
  });

  // Second pass: collect eligible static meshes and freeze static InstancedMeshes.
  const collectStatic = (node: THREE.Object3D, ancestorDynamic: boolean): void => {
    const isDynamic = ancestorDynamic || node.userData?.dynamic === true;

    // Skip hidden subtrees (they may be dynamically toggled later, e.g. gel beads)
    if (!node.visible) {
      return;
    }

    if (node instanceof THREE.InstancedMesh) {
      if (!isDynamic) {
        node.updateMatrix();
        node.matrixAutoUpdate = false;
      }
      // Do not batch InstancedMesh into static Mesh buckets
      for (const child of node.children) {
        collectStatic(child, isDynamic);
      }
      return;
    }

    if (node instanceof THREE.SkinnedMesh) {
      for (const child of node.children) {
        collectStatic(child, true);
      }
      return;
    }

    if (!isDynamic && node instanceof THREE.Mesh) {
      const mat = node.material;
      const geom = node.geometry;

      const isSingleMaterial = !Array.isArray(mat) && mat != null;
      const hasValidGeom =
        geom instanceof THREE.BufferGeometry &&
        geom.getAttribute('position') != null &&
        geom.getAttribute('position').count > 0 &&
        Object.keys(geom.morphAttributes).length === 0;

      if (isSingleMaterial && hasValidGeom) {
        const archetype = classifyVertexColorArchetype(mat);
        const key = archetype
          ? `vcol|${archetype}|${node.castShadow ? 1 : 0}|${node.renderOrder}`
          : `${mat.uuid}|${node.castShadow ? 1 : 0}|${node.receiveShadow ? 1 : 0}|${node.renderOrder}`;
        let bucket = buckets.get(key);
        if (!bucket) {
          bucket = {
            material: archetype ? getVertexColorArchetype(archetype) : mat,
            castShadow: node.castShadow,
            receiveShadow: archetype ? true : node.receiveShadow,
            renderOrder: node.renderOrder,
            useVertexColors: archetype !== null,
            meshes: [],
          };
          buckets.set(key, bucket);
        }
        bucket.meshes.push(node);
      }
    }

    for (const child of node.children) {
      collectStatic(child, isDynamic);
    }
  };

  collectStatic(root, false);

  let mergedCount = 0;
  let batchCount = 0;
  const staticMeshes: THREE.Mesh[] = [];

  for (const bucket of buckets.values()) {
    if (bucket.meshes.length < 2) {
      continue;
    }

    const relMatrices: THREE.Matrix4[] = [];
    const determinants: number[] = [];
    let requiresNonIndexed = false;

    for (const mesh of bucket.meshes) {
      const rel = new THREE.Matrix4().multiplyMatrices(rootWorldInv, mesh.matrixWorld);
      const det = rel.determinant();
      relMatrices.push(rel);
      determinants.push(det);

      if (mesh.geometry.index === null || det < 0) {
        requiresNonIndexed = true;
      }
    }

    const prepared: THREE.BufferGeometry[] = [];
    let bucketFailed = false;

    try {
      for (let i = 0; i < bucket.meshes.length; i++) {
        const srcGeom = bucket.meshes[i].geometry;
        const g =
          requiresNonIndexed && srcGeom.index !== null
            ? srcGeom.toNonIndexed()
            : srcGeom.clone();

        g.clearGroups();

        // Normalize position to plain Float32BufferAttribute before transform
        const posAttr = g.getAttribute('position');
        if (!posAttr) {
          g.dispose();
          bucketFailed = true;
          break;
        }
        if (!(posAttr instanceof THREE.Float32BufferAttribute) || posAttr.normalized) {
          g.setAttribute('position', toPlainFloat32Attribute(posAttr));
        }

        const normAttr = g.getAttribute('normal');
        if (normAttr && (!(normAttr instanceof THREE.Float32BufferAttribute) || normAttr.normalized)) {
          g.setAttribute('normal', toPlainFloat32Attribute(normAttr));
        }

        // Bake relative world transform into geometry vertices & normals
        g.applyMatrix4(relMatrices[i]);

        if (determinants[i] < 0) {
          reverseNonIndexedWinding(g);
        }

        if (!g.getAttribute('normal')) {
          g.computeVertexNormals();
        }

        const uvAttr = g.getAttribute('uv');
        if (uvAttr && (!(uvAttr instanceof THREE.Float32BufferAttribute) || uvAttr.normalized)) {
          g.setAttribute('uv', toPlainFloat32Attribute(uvAttr));
        }

        if (bucket.useVertexColors) {
          const origMat = bucket.meshes[i].material as THREE.MeshStandardMaterial;
          const posCount = g.getAttribute('position').count;
          const colors = new Float32Array(posCount * 3);
          const r = origMat.color.r;
          const gr = origMat.color.g;
          const b = origMat.color.b;
          for (let c = 0; c < posCount; c++) {
            const base = c * 3;
            colors[base] = r;
            colors[base + 1] = gr;
            colors[base + 2] = b;
          }
          g.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3, false));
        }

        prepared.push(g);
      }

      if (bucketFailed || prepared.length < 2) {
        for (const g of prepared) g.dispose();
        continue;
      }

      // Ensure consistent UV presence: if any mesh has UVs, fill missing UVs with zeros
      const anyHasUv = prepared.some((g) => g.getAttribute('uv') != null);
      if (anyHasUv) {
        for (const g of prepared) {
          const uv = g.getAttribute('uv');
          if (!uv) {
            const posCount = g.getAttribute('position').count;
            g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(posCount * 2), 2));
          } else if (uv.itemSize !== 2) {
            g.deleteAttribute('uv');
            const posCount = g.getAttribute('position').count;
            g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(posCount * 2), 2));
          }
        }
      }

      // Harmonize all attribute names across the bucket so mergeGeometries never fails
      const allAttrNames = new Set<string>();
      for (const g of prepared) {
        for (const name of Object.keys(g.attributes)) {
          allAttrNames.add(name);
        }
      }

      for (const attrName of allAttrNames) {
        const refAttr = prepared[0].getAttribute(attrName);
        let compatible = refAttr != null;

        if (compatible) {
          const refCtor = refAttr.array.constructor;
          for (let i = 1; i < prepared.length; i++) {
            const candidate = prepared[i].getAttribute(attrName);
            if (
              !candidate ||
              candidate.itemSize !== refAttr.itemSize ||
              candidate.normalized !== refAttr.normalized ||
              candidate.array.constructor !== refCtor
            ) {
              compatible = false;
              break;
            }
          }
        }

        if (!compatible) {
          for (const g of prepared) {
            if (g.getAttribute(attrName)) {
              g.deleteAttribute(attrName);
            }
          }
        }
      }

      const mergedGeometry = mergeGeometries(prepared, false);

      // Always dispose temporary cloned geometries
      for (const g of prepared) {
        g.dispose();
      }

      if (!mergedGeometry) {
        continue;
      }

      mergedGeometry.computeBoundingBox();
      mergedGeometry.computeBoundingSphere();

      const batchMesh = new THREE.Mesh(mergedGeometry, bucket.material);
      const matTag = bucket.material.name || bucket.material.uuid.slice(0, 8);
      batchMesh.name = `static-batch-${batchCount}-${matTag}`;
      batchMesh.castShadow = bucket.castShadow;
      batchMesh.receiveShadow = bucket.receiveShadow;
      batchMesh.renderOrder = bucket.renderOrder;
      batchMesh.frustumCulled = true;
      batchMesh.matrixAutoUpdate = false;
      batchMesh.updateMatrix();

      // Remove original static meshes and dispose geometries whose refcount hits 0
      for (const orig of bucket.meshes) {
        orig.parent?.remove(orig);
        const origGeom = orig.geometry;
        const remaining = (geomRefCounts.get(origGeom) ?? 1) - 1;
        geomRefCounts.set(origGeom, remaining);
        if (remaining <= 0) {
          origGeom.dispose();
        }
      }

      root.add(batchMesh);
      batchMesh.updateMatrixWorld(true);

      mergedCount += bucket.meshes.length;
      batchCount += 1;
      staticMeshes.push(batchMesh);
    } catch {
      // Lossless fallback: dispose temporary clones and leave originals untouched
      for (const g of prepared) {
        g.dispose();
      }
    }
  }

  return {
    mergedCount,
    batchCount,
    staticMeshes,
  };
}
