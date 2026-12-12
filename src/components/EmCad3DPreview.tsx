import React, { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import {
  getFieldOverlay,
  subscribeFieldOverlays,
  type FieldOverlay2D,
} from '../physics/cosim/fieldOverlayStore';
import { getMaterialById } from '../physics/materials/materialLibrary';
import type {
  EmBoundaryCondition,
  EmSceneObject,
  EmSolverRegionObject,
  EmStructureObject,
} from '../physics/solvers/emSceneModel';
import type { FdtdSliceAxis } from '../physics/solvers/fdtd3dGeometry';
import type { Fdtd3dSliceFrame } from '../physics/solvers/webgpuFdtdSolver';

export interface EmCad3DPreviewProps {
  objects: EmSceneObject[];
  selectedObjectId: string | null;
  onSelectObject: (id: string | null) => void;
  onUpdateObject: (id: string, patch: Partial<EmSceneObject>) => void;
  liveSliceFrame?: Fdtd3dSliceFrame | null;
  sliceAxis?: FdtdSliceAxis;
  sliceNormalizedPos?: number; // 0..1 along sliceAxis inside solver region
  showLiveWaveSlice?: boolean;
  wavelengthNm?: number;
}

type GizmoMode = 'translate' | 'scale' | 'off';
type CameraSnap = 'iso' | 'xy' | 'xz' | 'yz' | 'fit';

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function evalInfernoRgb(t: number): [number, number, number] {
  const x = THREE.MathUtils.clamp(t, 0, 1);
  if (x < 0.25) {
    const u = x / 0.25;
    return [Math.round(87 * u), Math.round(16 * u), Math.round(4 + 106 * u)];
  }
  if (x < 0.5) {
    const u = (x - 0.25) / 0.25;
    return [
      Math.round(87 + 101 * u),
      Math.round(16 + 39 * u),
      Math.round(110 - 26 * u),
    ];
  }
  if (x < 0.75) {
    const u = (x - 0.5) / 0.25;
    return [
      Math.round(188 + 61 * u),
      Math.round(55 + 87 * u),
      Math.round(84 - 75 * u),
    ];
  }
  const u = (x - 0.75) / 0.25;
  return [
    Math.round(249 + 3 * u),
    Math.round(142 + 113 * u),
    Math.round(9 + 155 * u),
  ];
}

function updateWaveSliceDataTexture(
  existing: THREE.DataTexture | null,
  width: number,
  height: number,
  values: Float32Array,
  isBipolar: boolean,
): THREE.DataTexture {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const n = w * h;

  let tex = existing;
  if (!tex || tex.image.width !== w || tex.image.height !== h) {
    if (tex) tex.dispose();
    const buf = new Uint8Array(n * 4);
    tex = new THREE.DataTexture(buf, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
  }

  let peak = 1e-9;
  for (let i = 0; i < Math.min(n, values.length); i++) {
    const a = Math.abs(values[i]);
    if (a > peak) peak = a;
  }
  const invPeak = 1 / peak;
  const data = tex.image.data as Uint8Array;

  if (isBipolar) {
    for (let i = 0; i < n; i++) {
      const v = i < values.length ? THREE.MathUtils.clamp(values[i] * invPeak, -1, 1) : 0;
      const mag = Math.abs(v);
      const boost = Math.pow(mag, 0.72);
      const off = i * 4;
      if (v >= 0) {
        data[off] = Math.round(255 * Math.min(1, 0.35 + 0.65 * boost));
        data[off + 1] = Math.round(78 * boost + 40 * boost * boost);
        data[off + 2] = Math.round(42 * boost);
      } else {
        data[off] = Math.round(28 * boost);
        data[off + 1] = Math.round(135 * boost + 85 * boost * boost);
        data[off + 2] = Math.round(255 * Math.min(1, 0.38 + 0.62 * boost));
      }
      data[off + 3] = Math.round(THREE.MathUtils.clamp(boost * 1.12, 0, 0.9) * 255);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const v = i < values.length ? THREE.MathUtils.clamp(values[i] * invPeak, 0, 1) : 0;
      const [r, g, b] = evalInfernoRgb(v);
      const off = i * 4;
      data[off] = r;
      data[off + 1] = g;
      data[off + 2] = b;
      data[off + 3] = Math.round(THREE.MathUtils.clamp(Math.pow(v, 0.62) * 0.92, 0, 0.92) * 255);
    }
  }

  tex.needsUpdate = true;
  return tex;
}

function bcIndicatorStyle(bc: EmBoundaryCondition): { color: number; opacity: number } | null {
  switch (bc) {
    case 'PEC':
      return { color: 0xe2e8f0, opacity: 0.26 };
    case 'PMC':
      return { color: 0x38bdf8, opacity: 0.22 };
    case 'Periodic':
      return { color: 0xe879f9, opacity: 0.24 };
    case 'Symmetric':
      return { color: 0x34d399, opacity: 0.22 };
    case 'Anti-Symmetric':
      return { color: 0xfb923c, opacity: 0.22 };
    case 'PML':
    default:
      return null;
  }
}

function isTranslucentStructure(obj: EmStructureObject): boolean {
  const matId = obj.materialId.toLowerCase();
  const name = obj.name.toLowerCase();
  if (obj.shape === 'etch' || matId === 'air') return true;
  if (matId === 'sio2-thermal' || matId.includes('sio2') || matId.includes('quartz')) {
    return true;
  }
  if (name.includes('clad') || name.includes('box') || name.includes('etch')) {
    return true;
  }
  const spec = getMaterialById(obj.materialId);
  return Boolean(spec && spec.visual.opacity < 0.55);
}

function disposeObjectSubtree(root: THREE.Object3D): void {
  const geos = new Set<THREE.BufferGeometry>();
  const mats = new Set<THREE.Material>();
  root.traverse((child) => {
    if (child instanceof THREE.Mesh || child instanceof THREE.LineSegments || child instanceof THREE.Line) {
      if (child.geometry) geos.add(child.geometry);
      if (Array.isArray(child.material)) {
        for (const m of child.material) {
          if (m) mats.add(m);
        }
      } else if (child.material) {
        mats.add(child.material);
      }
    }
  });
  for (const g of geos) g.dispose();
  for (const m of mats) m.dispose();
}

function buildEmObjectGroup(
  obj: EmSceneObject,
  isSelected: boolean,
  selectableMeshes: THREE.Object3D[],
): THREE.Group {
  const group = new THREE.Group();
  group.name = `em-obj-${obj.id}`;
  const sx = Math.max(0.05, obj.spanXUm);
  const sy = Math.max(0.05, obj.spanYUm);
  const sz = Math.max(0.05, obj.spanZUm);
  group.position.set(obj.xUm, obj.yUm, obj.zUm);
  group.userData = {
    emObjectId: obj.id,
    emObjectKind: obj.kind,
    baseSpan: [sx, sy, sz] as [number, number, number],
  };

  const registerHitMesh = (mesh: THREE.Object3D) => {
    mesh.userData.emObjectId = obj.id;
    mesh.userData.emObjectKind = obj.kind;
    selectableMeshes.push(mesh);
  };

  if (obj.kind === 'structure') {
    const spec = getMaterialById(obj.materialId);
    const colorHex = spec?.visual.colorHex ?? obj.colorHex ?? '#38bdf8';
    const translucent = isTranslucentStructure(obj);
    const baseOpacity = translucent
      ? THREE.MathUtils.clamp((spec?.visual.opacity ?? 0.32) * 0.72, 0.14, 0.36)
      : 0.94;

    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(colorHex),
      roughness: spec?.visual.roughness ?? 0.28,
      metalness: spec?.visual.metalness ?? (obj.shape === 'electrode' ? 0.85 : 0.16),
      transparent: translucent,
      opacity: baseOpacity,
      depthWrite: !translucent,
      emissive: isSelected ? new THREE.Color(0x38bdf8) : new THREE.Color(0x000000),
      emissiveIntensity: isSelected ? 0.28 : 0,
    });

    if (obj.shape === 'fiber') {
      const radius = Math.max(0.04, Math.min(sy, sz) * 0.5);
      const geo = new THREE.CylinderGeometry(radius, radius, sx, 24);
      geo.rotateZ(Math.PI / 2);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = translucent ? 2 : 1;
      registerHitMesh(mesh);
      group.add(mesh);
    } else if (obj.shape === 'ring') {
      const majorR = Math.max(0.2, Math.min(sx, sz) * 0.42);
      const tubeR = Math.max(0.04, Math.min(sy * 0.5, majorR * 0.28));
      const geo = new THREE.TorusGeometry(majorR, tubeR, 14, 40);
      geo.rotateX(Math.PI / 2);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = translucent ? 2 : 1;
      registerHitMesh(mesh);
      group.add(mesh);
    } else if (obj.shape === 'taper') {
      const halfX = sx * 0.5;
      const halfZIn = sz * 0.5;
      const halfZOut = Math.max(0.04, sz * 0.19);
      const shape = new THREE.Shape();
      shape.moveTo(-halfX, -halfZIn);
      shape.lineTo(halfX, -halfZOut);
      shape.lineTo(halfX, halfZOut);
      shape.lineTo(-halfX, halfZIn);
      shape.closePath();
      const geo = new THREE.ExtrudeGeometry(shape, { depth: sy, bevelEnabled: false });
      geo.rotateX(-Math.PI / 2);
      geo.translate(0, -sy * 0.5, 0);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = translucent ? 2 : 1;
      registerHitMesh(mesh);
      group.add(mesh);
    } else if (obj.shape === 'grating') {
      const baseH = sy * 0.55;
      const toothH = sy * 0.45;
      const baseGeo = new THREE.BoxGeometry(sx, baseH, sz);
      const baseMesh = new THREE.Mesh(baseGeo, mat);
      baseMesh.position.y = -toothH * 0.5;
      baseMesh.renderOrder = translucent ? 2 : 1;
      registerHitMesh(baseMesh);
      group.add(baseMesh);

      const teethCount = Math.max(4, Math.min(12, Math.round(sx / 0.9)));
      const pitch = sx / teethCount;
      const toothW = pitch * 0.5;
      for (let i = 0; i < teethCount; i++) {
        const tGeo = new THREE.BoxGeometry(toothW, toothH, sz);
        const tMesh = new THREE.Mesh(tGeo, mat);
        tMesh.position.set(-sx * 0.5 + (i + 0.5) * pitch, baseH * 0.5, 0);
        registerHitMesh(tMesh);
        group.add(tMesh);
      }
    } else {
      const geo = new THREE.BoxGeometry(sx, sy, sz);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = translucent ? 2 : 1;
      registerHitMesh(mesh);
      group.add(mesh);
    }

    if (isSelected) {
      const selBox = new THREE.BoxGeometry(sx + 0.04, sy + 0.04, sz + 0.04);
      const edges = new THREE.EdgesGeometry(selBox);
      selBox.dispose();
      const lineMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.95,
      });
      const wire = new THREE.LineSegments(edges, lineMat);
      wire.renderOrder = 8;
      group.add(wire);
    }
  } else if (obj.kind === 'solver-region') {
    const boxGeo = new THREE.BoxGeometry(sx, sy, sz);
    const volMat = new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.12,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const volMesh = new THREE.Mesh(boxGeo, volMat);
    volMesh.renderOrder = 4;
    registerHitMesh(volMesh);
    group.add(volMesh);

    const edgesGeo = new THREE.EdgesGeometry(boxGeo);
    const outerMat = new THREE.LineBasicMaterial({
      color: isSelected ? 0x7dd3fc : 0x22d3ee,
      transparent: true,
      opacity: 0.95,
    });
    const outerWire = new THREE.LineSegments(edgesGeo, outerMat);
    outerWire.renderOrder = 6;
    group.add(outerWire);

    // Inset amber CPML wireframe
    const pmlMat = new THREE.LineBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.62,
    });
    const pmlWire = new THREE.LineSegments(edgesGeo, pmlMat);
    pmlWire.scale.set(0.85, 0.85, 0.85);
    pmlWire.renderOrder = 6;
    group.add(pmlWire);

    // Non-PML face boundary indicators (PEC silver, Periodic magenta, etc.)
    const faces: Array<{
      bc: EmBoundaryCondition;
      size: [number, number];
      pos: [number, number, number];
      rot: [number, number, number];
    }> = [
      { bc: obj.bcXMin, size: [sz, sy], pos: [-sx * 0.5, 0, 0], rot: [0, Math.PI / 2, 0] },
      { bc: obj.bcXMax, size: [sz, sy], pos: [sx * 0.5, 0, 0], rot: [0, Math.PI / 2, 0] },
      { bc: obj.bcYMin, size: [sx, sz], pos: [0, -sy * 0.5, 0], rot: [-Math.PI / 2, 0, 0] },
      { bc: obj.bcYMax, size: [sx, sz], pos: [0, sy * 0.5, 0], rot: [-Math.PI / 2, 0, 0] },
      { bc: obj.bcZMin, size: [sx, sy], pos: [0, 0, -sz * 0.5], rot: [0, 0, 0] },
      { bc: obj.bcZMax, size: [sx, sy], pos: [0, 0, sz * 0.5], rot: [0, 0, 0] },
    ];
    for (const f of faces) {
      const style = bcIndicatorStyle(f.bc);
      if (!style) continue;
      const fGeo = new THREE.PlaneGeometry(f.size[0], f.size[1]);
      const fMat = new THREE.MeshBasicMaterial({
        color: style.color,
        transparent: true,
        opacity: style.opacity,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const fMesh = new THREE.Mesh(fGeo, fMat);
      fMesh.position.set(...f.pos);
      fMesh.rotation.set(...f.rot);
      fMesh.renderOrder = 5;
      group.add(fMesh);
    }
  } else if (obj.kind === 'source') {
    const color = obj.polarization === 'TM' ? 0xf472b6 : 0xf59e0b;
    const axis = obj.injectionAxis;
    let planeW = sz;
    let planeH = sy;
    const rot: [number, number, number] = [0, Math.PI / 2, 0];
    const dir = new THREE.Vector3(1, 0, 0);

    if (axis === '-x') {
      dir.set(-1, 0, 0);
    } else if (axis === '+y' || axis === '-y') {
      planeW = sx;
      planeH = sz;
      rot[0] = -Math.PI / 2;
      rot[1] = 0;
      dir.set(0, axis === '+y' ? 1 : -1, 0);
    } else if (axis === '+z' || axis === '-z') {
      planeW = sx;
      planeH = sy;
      rot[0] = 0;
      rot[1] = 0;
      dir.set(0, 0, axis === '+z' ? 1 : -1);
    }

    const pGeo = new THREE.PlaneGeometry(Math.max(0.25, planeW), Math.max(0.25, planeH));
    const pMat = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: isSelected ? 0.48 : 0.34,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const plane = new THREE.Mesh(pGeo, pMat);
    plane.rotation.set(...rot);
    plane.renderOrder = 6;
    registerHitMesh(plane);
    group.add(plane);

    const borderGeo = new THREE.EdgesGeometry(pGeo);
    const borderMat = new THREE.LineBasicMaterial({ color: 0xfef08a });
    const border = new THREE.LineSegments(borderGeo, borderMat);
    border.rotation.set(...rot);
    border.renderOrder = 7;
    group.add(border);

    // Directional injection arrow
    const arrowLen = Math.max(0.6, Math.min(2.2, Math.max(planeW, planeH) * 0.45));
    const arrowGroup = new THREE.Group();
    const arrowMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
    const shaft = new THREE.Mesh(
      new THREE.CylinderGeometry(0.05, 0.05, arrowLen, 10),
      arrowMat,
    );
    shaft.position.y = arrowLen * 0.5;
    arrowGroup.add(shaft);
    const cone = new THREE.Mesh(
      new THREE.ConeGeometry(0.14, 0.34, 12),
      arrowMat,
    );
    cone.position.y = arrowLen + 0.17;
    arrowGroup.add(cone);
    arrowGroup.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    arrowGroup.renderOrder = 7;
    group.add(arrowGroup);
  } else if (obj.kind === 'monitor') {
    const color =
      obj.monitorKind === 'far-field' || obj.monitorKind === 'mode-expansion'
        ? 0x34d399
        : 0xfacc15;
    let planeW = sz;
    let planeH = sy;
    const rot: [number, number, number] = [0, Math.PI / 2, 0];
    if (obj.normalAxis === 'y') {
      planeW = sx;
      planeH = sz;
      rot[0] = -Math.PI / 2;
      rot[1] = 0;
    } else if (obj.normalAxis === 'z') {
      planeW = sx;
      planeH = sy;
      rot[0] = 0;
      rot[1] = 0;
    }

    const pGeo = new THREE.PlaneGeometry(Math.max(0.25, planeW), Math.max(0.25, planeH));
    const pMat = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: isSelected ? 0.4 : 0.25,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const plane = new THREE.Mesh(pGeo, pMat);
    plane.rotation.set(...rot);
    plane.renderOrder = 6;
    registerHitMesh(plane);
    group.add(plane);

    const borderGeo = new THREE.EdgesGeometry(pGeo);
    const borderMat = new THREE.LineBasicMaterial({ color });
    const border = new THREE.LineSegments(borderGeo, borderMat);
    border.rotation.set(...rot);
    border.renderOrder = 7;
    group.add(border);
  } else if (obj.kind === 'mesh-override') {
    const boxGeo = new THREE.BoxGeometry(sx, sy, sz);
    const volMat = new THREE.MeshBasicMaterial({
      color: 0xa855f7,
      transparent: true,
      opacity: 0.12,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const vol = new THREE.Mesh(boxGeo, volMat);
    vol.renderOrder = 4;
    registerHitMesh(vol);
    group.add(vol);

    const edgesGeo = new THREE.EdgesGeometry(boxGeo);
    const lineMat = new THREE.LineBasicMaterial({
      color: isSelected ? 0xe9d5ff : 0xc084fc,
      transparent: true,
      opacity: 0.9,
    });
    const wire = new THREE.LineSegments(edgesGeo, lineMat);
    wire.renderOrder = 6;
    group.add(wire);
  }

  return group;
}

export const EmCad3DPreview: React.FC<EmCad3DPreviewProps> = ({
  objects,
  selectedObjectId,
  onSelectObject,
  onUpdateObject,
  liveSliceFrame = null,
  sliceAxis = 'xz',
  sliceNormalizedPos = 0.5,
  showLiveWaveSlice = true,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [gizmoMode, setGizmoMode] = useState<GizmoMode>('translate');
  const [webglError, setWebglError] = useState<string | null>(null);
  const [overlayTick, setOverlayTick] = useState(0);

  // Refs for stable access inside Three.js event listeners without re-mounting WebGLRenderer
  const objectsRef = useRef(objects);
  objectsRef.current = objects;
  const selectedIdRef = useRef(selectedObjectId);
  selectedIdRef.current = selectedObjectId;
  const onSelectRef = useRef(onSelectObject);
  onSelectRef.current = onSelectObject;
  const onUpdateRef = useRef(onUpdateObject);
  onUpdateRef.current = onUpdateObject;
  const gizmoModeRef = useRef(gizmoMode);
  gizmoModeRef.current = gizmoMode;

  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const orbitRef = useRef<OrbitControls | null>(null);
  const transformRef = useRef<TransformControls | null>(null);
  const objectsRootRef = useRef<THREE.Group | null>(null);
  const objectGroupMapRef = useRef<Map<string, THREE.Group>>(new Map());
  const selectableMeshesRef = useRef<THREE.Object3D[]>([]);
  const isDraggingGizmoRef = useRef(false);
  const requestRenderRef = useRef<() => void>(() => {});
  const [dragEndTick, setDragEndTick] = useState(0);
  const [rendererReadyTick, setRendererReadyTick] = useState(0);

  // Live wavefield slice refs
  const sliceMeshRef = useRef<THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial> | null>(null);
  const sliceTexRef = useRef<THREE.DataTexture | null>(null);

  // Subscribe to fieldOverlayStore fallback so live Physics Lab overlays appear in 3D CAD
  useEffect(() => {
    return subscribeFieldOverlays(() => {
      setOverlayTick((v) => v + 1);
    });
  }, []);

  const getSceneBounds = useCallback((): { center: THREE.Vector3; radius: number } => {
    const list = objectsRef.current.filter((o) => o.enabled);
    const solver = list.find((o): o is EmSolverRegionObject => o.kind === 'solver-region');
    if (solver) {
      const center = new THREE.Vector3(solver.xUm, solver.yUm, solver.zUm);
      const radius = Math.max(3, Math.hypot(solver.spanXUm, solver.spanYUm, solver.spanZUm) * 0.55);
      return { center, radius };
    }
    if (list.length === 0) {
      return { center: new THREE.Vector3(0, 0, 0), radius: 14 };
    }
    const box = new THREE.Box3();
    for (const o of list) {
      box.expandByPoint(
        new THREE.Vector3(o.xUm - o.spanXUm * 0.5, o.yUm - o.spanYUm * 0.5, o.zUm - o.spanZUm * 0.5),
      );
      box.expandByPoint(
        new THREE.Vector3(o.xUm + o.spanXUm * 0.5, o.yUm + o.spanYUm * 0.5, o.zUm + o.spanZUm * 0.5),
      );
    }
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    return { center, radius: Math.max(3, size.length() * 0.55) };
  }, []);

  const snapCamera = useCallback(
    (snap: CameraSnap) => {
      const cam = cameraRef.current;
      const orbit = orbitRef.current;
      if (!cam || !orbit) return;
      const { center, radius } = getSceneBounds();
      const dist = Math.max(5, radius * 1.9);

      if (snap === 'xy') {
        cam.position.set(center.x, center.y, center.z + dist);
      } else if (snap === 'xz') {
        cam.position.set(center.x, center.y + dist, center.z + 0.01);
      } else if (snap === 'yz') {
        cam.position.set(center.x + dist, center.y, center.z);
      } else {
        // 'iso' or 'fit'
        cam.position.set(
          center.x + dist * 0.68,
          center.y + dist * 0.52,
          center.z + dist * 0.72,
        );
      }
      orbit.target.copy(center);
      orbit.update();
      requestRenderRef.current();
    },
    [getSceneBounds],
  );

  // Mount self-contained WebGPURenderer (with automatic WebGL2 fallback), OrbitControls, TransformControls, ResizeObserver
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let disposed = false;
    let rafId = 0;
    let renderer: WebGPURenderer | null = null;
    let rendererReady = false;
    let isUpdatingOrbit = false;
    let orbit: OrbitControls | null = null;
    let transform: TransformControls | null = null;
    let resizeObserver: ResizeObserver | null = null;
    let canvasEl: HTMLCanvasElement | null = null;
    const prevCamPos = new THREE.Vector3();
    const prevOrbitTarget = new THREE.Vector3();

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#070b14');
    sceneRef.current = scene;

    const initWidth = Math.max(container.clientWidth, 1);
    const initHeight = Math.max(container.clientHeight, 1);
    const camera = new THREE.PerspectiveCamera(42, initWidth / initHeight, 0.05, 600);
    camera.position.set(16, 12, 18);
    cameraRef.current = camera;

    // Studio CAD lighting
    const hemi = new THREE.HemisphereLight(0xdbe8ff, 0x1e293b, 1.2);
    hemi.position.set(0, 40, 0);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(22, 30, 18);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.45);
    rimLight.position.set(-20, 10, -16);
    scene.add(rimLight);

    // Subtle reference grid & origin axes
    const gridHelper = new THREE.GridHelper(48, 48, 0x1e293b, 0x111827);
    gridHelper.position.y = -4.0;
    scene.add(gridHelper);

    const axesHelper = new THREE.AxesHelper(2.4);
    scene.add(axesHelper);

    const objectsRoot = new THREE.Group();
    objectsRoot.name = 'em-cad-objects-root';
    scene.add(objectsRoot);
    objectsRootRef.current = objectsRoot;

    // Live wavefield slice plane (hidden until data is available)
    const sliceGeo = new THREE.PlaneGeometry(1, 1);
    const sliceMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    const sliceMesh = new THREE.Mesh(sliceGeo, sliceMat);
    sliceMesh.name = 'em-cad-live-wave-slice';
    sliceMesh.renderOrder = 9;
    sliceMesh.visible = false;
    scene.add(sliceMesh);
    sliceMeshRef.current = sliceMesh;

    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };

    const onPointerUp = (e: PointerEvent) => {
      if (isDraggingGizmoRef.current || !canvasEl) return;
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
      const rect = canvasEl.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(selectableMeshesRef.current, false);
      if (hits.length === 0) {
        onSelectRef.current(null);
        return;
      }
      // Prefer interior structures/sources/monitors over the enclosing solver-region
      const preferred =
        hits.find((h) => h.object.userData?.emObjectKind !== 'solver-region') ?? hits[0];
      const hitId = preferred.object.userData?.emObjectId as string | undefined;
      onSelectRef.current(hitId ?? null);
    };

    const renderFrame = () => {
      rafId = 0;
      if (disposed || !renderer || !rendererReady) return;

      let needsFollowUp = false;
      if (orbit) {
        prevCamPos.copy(camera.position);
        prevOrbitTarget.copy(orbit.target);
        isUpdatingOrbit = true;
        orbit.update();
        isUpdatingOrbit = false;
        if (
          camera.position.distanceToSquared(prevCamPos) > 1e-10 ||
          orbit.target.distanceToSquared(prevOrbitTarget) > 1e-10
        ) {
          needsFollowUp = true;
        }
      }

      try {
        renderer.render(scene, camera);
      } catch {
        // Guard transient render errors during teardown
      }

      if (needsFollowUp && !disposed) {
        requestRender();
      }
    };

    const requestRender = () => {
      if (disposed || !renderer || !rendererReady || rafId !== 0) return;
      rafId = window.requestAnimationFrame(renderFrame);
    };
    requestRenderRef.current = requestRender;

    const onOrbitChange = () => {
      if (!isUpdatingOrbit) {
        requestRender();
      }
    };

    const onTransformChange = () => {
      requestRender();
    };

    const onDraggingChanged = (ev: { value: unknown }) => {
      const dragging = Boolean(ev.value);
      if (orbit) orbit.enabled = !dragging;
      isDraggingGizmoRef.current = dragging;
      if (!dragging) {
        setDragEndTick((t) => t + 1);
      }
      requestRender();
    };

    const onObjectChange = () => {
      if (!isDraggingGizmoRef.current || !transform) return;
      const attached = transform.object;
      if (!attached) return;
      const id = attached.userData?.emObjectId as string | undefined;
      if (!id) return;
      const baseSpan = attached.userData?.baseSpan as [number, number, number] | undefined;
      const mode = gizmoModeRef.current;

      const patch: Partial<EmSceneObject> = {
        xUm: round3(attached.position.x),
        yUm: round3(attached.position.y),
        zUm: round3(attached.position.z),
      };
      if (mode === 'scale' && baseSpan) {
        patch.spanXUm = round3(Math.max(0.05, baseSpan[0] * Math.abs(attached.scale.x)));
        patch.spanYUm = round3(Math.max(0.05, baseSpan[1] * Math.abs(attached.scale.y)));
        patch.spanZUm = round3(Math.max(0.05, baseSpan[2] * Math.abs(attached.scale.z)));
      }
      onUpdateRef.current(id, patch);
    };

    const initRenderer = async () => {
      let candidate = new WebGPURenderer({
        antialias: true,
        powerPreference: 'high-performance',
      });
      try {
        await candidate.init();
      } catch {
        try {
          candidate.dispose();
        } catch {
          // Ignore teardown errors on failed WebGPU candidate
        }
        candidate = new WebGPURenderer({
          antialias: true,
          forceWebGL: true,
          powerPreference: 'high-performance',
        });
        await candidate.init();
      }

      if (disposed) {
        try {
          candidate.dispose();
        } catch {
          // Ignore teardown errors after unmount
        }
        return;
      }

      renderer = candidate;
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(w, h, false);
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.1;
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.domElement.style.display = 'block';
      renderer.domElement.style.width = '100%';
      renderer.domElement.style.height = '100%';
      container.appendChild(renderer.domElement);
      canvasEl = renderer.domElement;

      camera.aspect = w / h;
      camera.updateProjectionMatrix();

      orbit = new OrbitControls(camera, renderer.domElement);
      orbit.enableDamping = true;
      orbit.dampingFactor = 0.08;
      orbit.minDistance = 0.8;
      orbit.maxDistance = 320;
      orbit.target.set(0, 0.25, 0);
      orbit.update();
      orbitRef.current = orbit;

      transform = new TransformControls(camera, renderer.domElement);
      transform.setSize(0.75);
      transform.setMode(gizmoModeRef.current === 'scale' ? 'scale' : 'translate');
      scene.add(transform.getHelper());
      transformRef.current = transform;

      orbit.addEventListener('change', onOrbitChange);
      transform.addEventListener('change', onTransformChange);
      transform.addEventListener('dragging-changed', onDraggingChanged);
      transform.addEventListener('objectChange', onObjectChange);
      renderer.domElement.addEventListener('pointerdown', onPointerDown);
      renderer.domElement.addEventListener('pointerup', onPointerUp);

      resizeObserver = new ResizeObserver(() => {
        if (!renderer || !rendererReady || disposed) return;
        const rw = Math.max(container.clientWidth, 1);
        const rh = Math.max(container.clientHeight, 1);
        camera.aspect = rw / rh;
        camera.updateProjectionMatrix();
        renderer.setSize(rw, rh, false);
        requestRender();
      });
      resizeObserver.observe(container);

      setWebglError(null);
      rendererReady = true;
      snapCamera('iso');
      setRendererReadyTick((t) => t + 1);
      requestRender();
    };

    void initRenderer().catch((err) => {
      if (!disposed) {
        setWebglError(
          err instanceof Error ? err.message : 'WebGPU/WebGL2 context unavailable for 3D Solid CAD Preview.',
        );
      }
    });

    return () => {
      disposed = true;
      rendererReady = false;
      requestRenderRef.current = () => {};
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }
      resizeObserver?.disconnect();
      if (canvasEl) {
        canvasEl.removeEventListener('pointerdown', onPointerDown);
        canvasEl.removeEventListener('pointerup', onPointerUp);
      }
      if (transform) {
        transform.removeEventListener('change', onTransformChange);
        transform.removeEventListener('dragging-changed', onDraggingChanged);
        transform.removeEventListener('objectChange', onObjectChange);
        transform.detach();
        transform.dispose();
      }
      if (orbit) {
        orbit.removeEventListener('change', onOrbitChange);
        orbit.dispose();
      }

      disposeObjectSubtree(objectsRoot);
      objectsRoot.clear();
      objectGroupMapRef.current.clear();
      selectableMeshesRef.current = [];

      sliceGeo.dispose();
      sliceMat.dispose();
      sliceTexRef.current?.dispose();
      sliceTexRef.current = null;
      sliceMeshRef.current = null;

      gridHelper.geometry.dispose();
      if (Array.isArray(gridHelper.material)) {
        for (const m of gridHelper.material) m.dispose();
      } else {
        gridHelper.material.dispose();
      }
      axesHelper.geometry.dispose();
      if (Array.isArray(axesHelper.material)) {
        for (const m of axesHelper.material) m.dispose();
      } else {
        axesHelper.material.dispose();
      }

      if (renderer) {
        if (renderer.domElement.parentNode === container) {
          container.removeChild(renderer.domElement);
        }
        try {
          renderer.dispose();
        } catch {
          // Ignore teardown errors
        }
      }

      sceneRef.current = null;
      cameraRef.current = null;
      orbitRef.current = null;
      transformRef.current = null;
      objectsRootRef.current = null;
    };
  }, [snapCamera]);

  // Rebuild 3D solid meshes whenever objects or selection changes (deferred while actively dragging gizmo)
  useEffect(() => {
    if (isDraggingGizmoRef.current) return;
    const objectsRoot = objectsRootRef.current;
    const transform = transformRef.current;
    if (!objectsRoot || !transform) return;

    transform.detach();
    disposeObjectSubtree(objectsRoot);
    objectsRoot.clear();
    objectGroupMapRef.current.clear();
    const selectables: THREE.Object3D[] = [];

    for (const obj of objects) {
      if (!obj.enabled) continue;
      const grp = buildEmObjectGroup(obj, obj.id === selectedObjectId, selectables);
      objectsRoot.add(grp);
      objectGroupMapRef.current.set(obj.id, grp);
    }
    selectableMeshesRef.current = selectables;

    if (gizmoMode !== 'off' && selectedObjectId) {
      const targetGroup = objectGroupMapRef.current.get(selectedObjectId);
      if (targetGroup) {
        transform.setMode(gizmoMode);
        transform.attach(targetGroup);
      }
    }
    requestRenderRef.current();
  }, [objects, selectedObjectId, gizmoMode, dragEndTick, rendererReadyTick]);

  // Update live scrubbable 3D wavefield slice plane inside the solver region
  useEffect(() => {
    const sliceMesh = sliceMeshRef.current;
    if (!sliceMesh) return;

    if (!showLiveWaveSlice) {
      sliceMesh.visible = false;
      requestRenderRef.current();
      return;
    }

    let w = 0;
    let h = 0;
    let values: Float32Array | null = null;
    let isBipolar = false;

    if (liveSliceFrame && liveSliceFrame.width > 0 && liveSliceFrame.height > 0 && liveSliceFrame.fieldData.length > 0) {
      w = liveSliceFrame.width;
      h = liveSliceFrame.height;
      values = liveSliceFrame.fieldData;
      // Detect signed vs non-negative field
      for (let i = 0; i < Math.min(256, values.length); i++) {
        if (values[i] < -1e-6) {
          isBipolar = true;
          break;
        }
      }
    } else {
      const fallback: FieldOverlay2D | null =
        getFieldOverlay('emitter-facet') ?? getFieldOverlay('mmi-tree');
      if (fallback && fallback.width > 0 && fallback.height > 0) {
        w = fallback.width;
        h = fallback.height;
        if (fallback.source === 'fdtd-slice' && fallback.signedFieldOrPhase) {
          values = fallback.signedFieldOrPhase;
          isBipolar = true;
        } else {
          values = fallback.intensity;
          isBipolar = false;
        }
      }
    }

    if (!values || w <= 0 || h <= 0) {
      sliceMesh.visible = false;
      requestRenderRef.current();
      return;
    }

    const tex = updateWaveSliceDataTexture(sliceTexRef.current, w, h, values, isBipolar);
    sliceTexRef.current = tex;
    if (sliceMesh.material.map !== tex) {
      sliceMesh.material.map = tex;
      sliceMesh.material.needsUpdate = true;
    }

    const solver = objects.find(
      (o): o is EmSolverRegionObject => o.enabled && o.kind === 'solver-region',
    );
    const rx = solver?.xUm ?? 0;
    const ry = solver?.yUm ?? 0.25;
    const rz = solver?.zUm ?? 0;
    const spanX = Math.max(0.5, solver?.spanXUm ?? 24);
    const spanY = Math.max(0.5, solver?.spanYUm ?? 5);
    const spanZ = Math.max(0.5, solver?.spanZUm ?? 8);
    const t = THREE.MathUtils.clamp(sliceNormalizedPos, 0, 1) - 0.5;

    if (sliceAxis === 'xy') {
      sliceMesh.rotation.set(0, 0, 0);
      sliceMesh.scale.set(spanX, spanY, 1);
      sliceMesh.position.set(rx, ry, rz + t * spanZ);
    } else if (sliceAxis === 'yz') {
      sliceMesh.rotation.set(0, Math.PI / 2, 0);
      sliceMesh.scale.set(spanZ, spanY, 1);
      sliceMesh.position.set(rx + t * spanX, ry, rz);
    } else {
      // 'xz'
      sliceMesh.rotation.set(-Math.PI / 2, 0, 0);
      sliceMesh.scale.set(spanX, spanZ, 1);
      sliceMesh.position.set(rx, ry + t * spanY, rz);
    }

    sliceMesh.visible = true;
    requestRenderRef.current();
  }, [liveSliceFrame, sliceAxis, sliceNormalizedPos, showLiveWaveSlice, objects, overlayTick, rendererReadyTick]);

  const btnStyle = (active: boolean): React.CSSProperties => ({
    padding: '2px 7px',
    fontSize: 11,
    fontWeight: 600,
    borderRadius: 4,
    border: active ? '1px solid #38bdf8' : '1px solid rgba(148, 163, 184, 0.25)',
    background: active ? 'rgba(56, 189, 248, 0.22)' : 'rgba(15, 23, 42, 0.78)',
    color: active ? '#e0f2fe' : '#cbd5e1',
    cursor: 'pointer',
    lineHeight: 1.4,
  });

  return (
    <div
      ref={containerRef}
      data-testid="em-cad-3d-canvas"
      style={{
        position: 'relative',
        width: '100%',
        height: '100%',
        minHeight: 220,
        background: '#070b14',
        overflow: 'hidden',
        borderRadius: 6,
      }}
    >
      {/* Overlay Gizmo & Camera Snap Toolbar */}
      <div
        data-testid="em-3d-gizmo-toolbar"
        style={{
          position: 'absolute',
          top: 8,
          left: 8,
          zIndex: 4,
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          gap: 4,
          padding: '4px 6px',
          borderRadius: 6,
          background: 'rgba(7, 11, 20, 0.82)',
          border: '1px solid rgba(148, 163, 184, 0.2)',
          backdropFilter: 'blur(6px)',
        }}
      >
        <button
          type="button"
          style={btnStyle(gizmoMode === 'translate')}
          onClick={() => setGizmoMode('translate')}
          title="Move selected 3D object"
        >
          Move
        </button>
        <button
          type="button"
          style={btnStyle(gizmoMode === 'scale')}
          onClick={() => setGizmoMode('scale')}
          title="Resize selected 3D object"
        >
          Resize
        </button>
        <button
          type="button"
          style={btnStyle(gizmoMode === 'off')}
          onClick={() => setGizmoMode('off')}
          title="Hide 3D transform gizmo"
        >
          Off
        </button>

        <span
          style={{
            width: 1,
            height: 14,
            background: 'rgba(148, 163, 184, 0.25)',
            margin: '0 2px',
          }}
        />

        <button type="button" style={btnStyle(false)} onClick={() => snapCamera('iso')}>
          Iso
        </button>
        <button type="button" style={btnStyle(false)} onClick={() => snapCamera('xy')}>
          XY
        </button>
        <button type="button" style={btnStyle(false)} onClick={() => snapCamera('xz')}>
          XZ
        </button>
        <button type="button" style={btnStyle(false)} onClick={() => snapCamera('yz')}>
          YZ
        </button>
        <button type="button" style={btnStyle(false)} onClick={() => snapCamera('fit')}>
          Fit
        </button>
      </div>

      {/* Graceful WebGL fallback */}
      {webglError && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 16,
            color: '#94a3b8',
            fontSize: 12,
            textAlign: 'center',
            background: '#070b14',
          }}
        >
          3D Solid CAD Preview unavailable: {webglError}
        </div>
      )}
    </div>
  );
};

export default EmCad3DPreview;
