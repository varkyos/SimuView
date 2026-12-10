import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { getHardwareMaterials } from './materials';

export interface ThorlabsModelOptions {
  scale?: number;
  rotation?: [number, number, number];
  position?: [number, number, number];
}

const gltfLoader = new GLTFLoader();
const modelCache = new Map<string, Promise<THREE.Group | null>>();
let manifestPartsPromise: Promise<Set<string>> | null = null;

function getAvailableGlbParts(): Promise<Set<string>> {
  if (manifestPartsPromise) return manifestPartsPromise;
  manifestPartsPromise = (async (): Promise<Set<string>> => {
    const found = new Set<string>();
    if (typeof fetch === 'undefined') return found;
    try {
      const manifestUrl = `${import.meta.env.BASE_URL}models/thorlabs/manifest.json`;
      const res = await fetch(manifestUrl);
      if (!res.ok) return found;
      const data = (await res.json()) as {
        availableParts?: unknown;
        models?: Record<string, unknown>;
      };
      if (Array.isArray(data?.availableParts)) {
        for (const p of data.availableParts) {
          if (typeof p === 'string' && p.trim()) {
            found.add(p.trim().toUpperCase());
          }
        }
      }
      if (data?.models && typeof data.models === 'object') {
        for (const k of Object.keys(data.models)) {
          if (k.trim()) found.add(k.trim().toUpperCase());
        }
      }
    } catch {
      // Manifest unavailable; fall back silently to procedural geometry
    }
    return found;
  })();
  return manifestPartsPromise;
}

function isGlbBuffer(buffer: ArrayBuffer): boolean {
  if (buffer.byteLength < 12) return false;
  const view = new Uint8Array(buffer, 0, 4);
  // 'glTF' ASCII magic bytes: 0x67 0x6C 0x54 0x46
  return view[0] === 0x67 && view[1] === 0x6c && view[2] === 0x54 && view[3] === 0x46;
}

function fetchAndParseGlb(partNumber: string): Promise<THREE.Group | null> {
  const existing = modelCache.get(partNumber);
  if (existing) {
    return existing;
  }

  const url = `${import.meta.env.BASE_URL}models/thorlabs/${encodeURIComponent(partNumber)}.glb`;

  const promise = (async (): Promise<THREE.Group | null> => {
    if (typeof fetch === 'undefined') return null;
    try {
      const available = await getAvailableGlbParts();
      if (!available.has(partNumber.trim().toUpperCase())) {
        return null;
      }

      const response = await fetch(url);
      if (!response.ok) return null;

      const contentType = response.headers.get('content-type') ?? '';
      if (contentType.includes('text/html')) return null;

      const buffer = await response.arrayBuffer();
      if (!isGlbBuffer(buffer)) return null;

      return await new Promise<THREE.Group | null>((resolve) => {
        gltfLoader.parse(
          buffer,
          '',
          (gltf) => {
            resolve(gltf.scene);
          },
          () => {
            resolve(null);
          }
        );
      });
    } catch {
      return null;
    }
  })();

  modelCache.set(partNumber, promise);
  return promise;
}

function isUntexturedDefaultGray(mat: THREE.Material): boolean {
  if (!(mat instanceof THREE.MeshStandardMaterial)) return false;
  if (mat.map) return false;
  const c = mat.color;
  const spread = Math.max(c.r, c.g, c.b) - Math.min(c.r, c.g, c.b);
  // STEP/STL exports typically have flat neutral gray/white with low metalness
  return spread < 0.08 && mat.metalness < 0.25;
}

function chooseCadFallbackMaterial(partNumber: string): THREE.MeshStandardMaterial {
  const mats = getHardwareMaterials();
  const upper = partNumber.toUpperCase();
  if (upper.startsWith('TR')) {
    return mats.stainlessSteel;
  }
  if (upper === 'S1FC1550' || upper === 'PM400') {
    return mats.silverAnodized;
  }
  return mats.blackAnodized;
}

function normalizeModelToReference(
  partNumber: string,
  model: THREE.Object3D,
  reference: THREE.Object3D,
  options?: ThorlabsModelOptions
): THREE.Group {
  const wrapper = new THREE.Group();
  wrapper.name = `thorlabs-glb-${partNumber}`;

  const cloned = model.clone(true);
  if (options?.rotation) {
    cloned.rotation.set(options.rotation[0], options.rotation[1], options.rotation[2]);
  }
  cloned.updateMatrixWorld(true);

  const modelBox = new THREE.Box3().setFromObject(cloned);
  const refBox = new THREE.Box3().setFromObject(reference);

  const modelSize = new THREE.Vector3();
  const refSize = new THREE.Vector3();
  modelBox.getSize(modelSize);
  refBox.getSize(refSize);

  const modelMaxDim = Math.max(modelSize.x, modelSize.y, modelSize.z, 1e-4);
  const refMaxDim = Math.max(refSize.x, refSize.y, refSize.z, 1e-4);

  const uniformScale = options?.scale ?? refMaxDim / modelMaxDim;
  cloned.scale.multiplyScalar(uniformScale);
  cloned.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(cloned);
  const scaledCenter = new THREE.Vector3();
  const refCenter = new THREE.Vector3();
  scaledBox.getCenter(scaledCenter);
  refBox.getCenter(refCenter);

  cloned.position.add(refCenter.sub(scaledCenter));
  if (options?.position) {
    cloned.position.x += options.position[0];
    cloned.position.y += options.position[1];
    cloned.position.z += options.position[2];
  }

  const cadMaterial = chooseCadFallbackMaterial(partNumber);

  cloned.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.castShadow = true;
      child.receiveShadow = true;
      if (!Array.isArray(child.material) && isUntexturedDefaultGray(child.material)) {
        child.material = cadMaterial;
      }
    }
  });

  wrapper.add(cloned);
  return wrapper;
}

/**
 * Returns the procedural CAD-replica fallback immediately (zero blank frames) and
 * asynchronously checks `/models/thorlabs/${partNumber}.glb`. If a valid GLB
 * exists, seamlessly swaps it in, normalized to fit the fallback footprint and
 * upgraded with crisp Thorlabs PBR shading when STEP-converted materials are flat gray.
 */
export function loadThorlabsModelOrFallback(
  partNumber: string,
  createFallback: () => THREE.Object3D,
  options?: ThorlabsModelOptions
): THREE.Group {
  const container = new THREE.Group();
  container.name = `thorlabs-${partNumber}`;

  const fallback = createFallback();
  fallback.name = `procedural-${partNumber}`;
  container.add(fallback);

  void fetchAndParseGlb(partNumber).then((loadedScene) => {
    if (!loadedScene) return;
    if (!container.children.includes(fallback)) return;

    const normalized = normalizeModelToReference(partNumber, loadedScene, fallback, options);
    container.remove(fallback);
    container.add(normalized);
  });

  return container;
}
