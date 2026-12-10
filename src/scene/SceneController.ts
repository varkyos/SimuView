import * as THREE from 'three';
import { WebGPURenderer, PMREMGenerator } from 'three/webgpu';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { CompiledCircuitScene } from '../circuit/circuitSchema';
import type {
  CircuitSolverResult,
  NodeLossMetrics,
} from '../physics/solver/circuitSolver';
import type {
  CameraPresetId,
  ComponentLabelInfo,
  GpuAdapterOption,
  GpuPerfStats,
  GpuQualityMode,
  GpuSelectionId,
  LightSegmentId,
  MaxFrameRate,
  OpticalParams,
  OpticalTelemetry,
  OutputMode,
  SimuViewState,
} from '../types/optics';
import {
  CAMERA_PRESETS,
  COMPONENT_LABELS,
  DETECTOR_CLOSEUP_CAMERA,
  OVERHEAD_SCREEN_CLOSEUP_CAMERA,
  POSITIONS,
} from './layout';
import { createOpticalBenchRig, type OpticalBenchRig } from './hardware/benchAssembly';
import { createCircuitBenchRig } from './hardware/circuitBenchBuilder';
import { BeamSystem } from './beam/BeamSystem';
import { subscribeFieldOverlays } from '../physics/cosim/fieldOverlayStore';
import { GpuPerformanceManager, type RendererLike } from './gpu/gpuProfiler';
import {
  discoverAvailableGpus,
  resolveGpuSelection,
  type GpuDiscoveryResult,
} from './gpu/gpuAdapterDiscovery';

interface CameraTransition {
  targetPosition: THREE.Vector3;
  targetLookAt: THREE.Vector3;
}

interface LabelEntry {
  obj: CSS2DObject;
  modes?: OutputMode[];
  nodeId: string;
  cumEl: HTMLSpanElement;
  inValEl: HTMLSpanElement;
  inPwrEl: HTMLSpanElement;
  outValEl: HTMLSpanElement;
  outPwrEl: HTMLSpanElement;
  footEl: HTMLDivElement;
  lastSig: string;
}

interface InitializedRendererBundle {
  renderer: WebGPURenderer;
  resolvedOptionId: GpuSelectionId;
  activeOption: GpuAdapterOption | null;
  backendLabel: string;
}

export class SceneController {
  private readonly container: HTMLElement;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly labelRenderer: CSS2DRenderer;
  private readonly beamSystem: BeamSystem;
  private readonly perfManager: GpuPerformanceManager;
  private readonly labelsGroup: THREE.Group;
  private readonly labelEntries: LabelEntry[] = [];
  private readonly resizeObserver: ResizeObserver;

  private benchRig: OpticalBenchRig;
  private renderer: WebGPURenderer | null = null;
  private controls: OrbitControls | null = null;
  private envRenderTarget: THREE.RenderTarget | null = null;
  private keyLight: THREE.DirectionalLight | null = null;

  private rendererReady = false;
  private isSwitchingGpu = false;
  private paused = false;
  private gpuDiscovery: GpuDiscoveryResult | null = null;
  private currentSelectionId: GpuSelectionId = 'auto';
  private currentQualityMode: GpuQualityMode = 'high';
  private shadowsEnabled = true;
  private activeRendererSamples = 0;
  private activeRendererIsWebGpu = true;
  private pendingMsaaRemount = false;
  private hasUserSelectedQuality = false;
  private qualitySyncCallback: ((mode: GpuQualityMode) => void) | null = null;
  private maxFps: MaxFrameRate = 60;
  private lastRenderedTimestamp = 0;
  private lastRenderErrorTime = 0;

  // On-demand & idle-throttled rendering state
  private isPlaying = true;
  private flowSpeed = 1.0;
  private chipWaveElapsedSec = 0;
  private chipAnimationHooks: Array<(timeSec: number) => void> = [];
  private unsubscribeFieldOverlays: (() => void) | null = null;
  private isAutoScanning = false;
  private needsRender = true;
  private lastInteractionMs = performance.now();
  private isTabHidden = typeof document !== 'undefined' ? document.hidden : false;

  // Camera-dirty-checked CSS2DRenderer state (zero DOM thrashing when stationary)
  private readonly lastCameraViewProj = new Float32Array(16);
  private readonly scratchViewProj = new THREE.Matrix4();
  private labelsDirty = true;
  private labelsVisible = true;
  private currentOutputMode: OutputMode = 'opa';

  private readonly savedTarget = new THREE.Vector3();
  private opticalParams: OpticalParams | null = null;
  private opticalTelemetry: OpticalTelemetry | null = null;
  private lastSolverResult: CircuitSolverResult | null = null;
  private opaNodeId: string | null = 'opa-chip';
  private perfStatsCallback: ((stats: GpuPerfStats) => void) | null = null;
  private animationFrameId: number | null = null;
  private lastTimestamp = 0;
  private cameraTransition: CameraTransition | null = null;
  private disposed = false;

  private readonly onControlsStart = (): void => {
    // Gracefully yield to manual user orbiting/panning/zooming
    this.cameraTransition = null;
    this.markDirty(true);
  };

  private readonly onControlsChange = (): void => {
    this.needsRender = true;
  };

  private readonly onUserInteraction = (): void => {
    this.markDirty(true);
  };

  private readonly onVisibilityChange = (): void => {
    this.isTabHidden = document.hidden;
    if (this.disposed) return;
    if (this.isTabHidden) {
      if (this.animationFrameId !== null) {
        window.cancelAnimationFrame(this.animationFrameId);
        this.animationFrameId = null;
      }
    } else if (!this.paused) {
      this.markDirty(true);
      this.lastTimestamp = performance.now();
      this.lastRenderedTimestamp = 0;
      if (this.animationFrameId === null) {
        this.animationFrameId = window.requestAnimationFrame(this.animate);
      }
    }
  };

  private readonly onWindowResize = (): void => {
    this.handleResize();
  };

  private markDirty(isUserInteraction = false): void {
    this.needsRender = true;
    if (isUserInteraction) {
      this.lastInteractionMs = performance.now();
    }
  }

  constructor(container: HTMLElement, initialState?: Partial<SimuViewState>) {
    this.container = container;
    this.currentOutputMode = initialState?.params?.outputMode ?? 'opa';

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    // 1. Scene & dark lab studio atmosphere
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#090d14');
    this.scene.fog = new THREE.FogExp2('#090d14', 0.0045);

    // 2. Dual-backend GPU performance manager (defaults to 'high' quality & 60 FPS cap)
    this.perfManager = new GpuPerformanceManager(undefined, this.currentQualityMode);

    // 3. CSS2DRenderer for 3D component labels
    this.labelRenderer = new CSS2DRenderer();
    this.labelRenderer.setSize(width, height);
    this.labelRenderer.domElement.style.position = 'absolute';
    this.labelRenderer.domElement.style.top = '0';
    this.labelRenderer.domElement.style.left = '0';
    this.labelRenderer.domElement.style.pointerEvents = 'none';
    this.labelRenderer.domElement.style.overflow = 'hidden';
    container.appendChild(this.labelRenderer.domElement);

    // 4. Camera initialized to active preset
    const initialPresetId: CameraPresetId = initialState?.activePreset ?? 'overview';
    const initialPreset = this.resolveCameraPreset(initialPresetId);

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 300);
    this.camera.position.set(...initialPreset.position);
    this.savedTarget.set(...initialPreset.target);

    // 5. Studio 3-point + hemisphere + subtle rim lighting
    this.setupLighting();

    // 6. Batched & animated optical bench hardware rig
    this.benchRig = createOpticalBenchRig();
    this.scene.add(this.benchRig.group);
    this.refreshChipAnimationHooks();

    // Wake on-demand rendering whenever Physics Lab publishes a live BPM/FDE/FDTD field overlay
    this.unsubscribeFieldOverlays = subscribeFieldOverlays(() => {
      if (!this.disposed) {
        this.markDirty(false);
      }
    });

    // 7. Merged 2-draw-call TSL Uber-Beam + pure GPU PIC-OPA radiation system
    this.beamSystem = new BeamSystem();
    this.scene.add(this.beamSystem.group);

    // 8. Mode-aware 3D Component Labels (CSS2DObject)
    this.labelsGroup = new THREE.Group();
    this.labelsGroup.name = 'component-labels';
    this.rebuildLabels(COMPONENT_LABELS);
    this.scene.add(this.labelsGroup);

    // Apply initial playback & visibility state
    this.setPlaying(initialState?.isPlaying ?? true);
    this.setFlowSpeed(initialState?.flowSpeed ?? 1.0);
    this.setLabelsVisible(initialState?.showLabels ?? true);

    // 9. Responsive resize & interaction/visibility listeners
    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    window.addEventListener('resize', this.onWindowResize);
    container.addEventListener('pointerdown', this.onUserInteraction, { passive: true });
    container.addEventListener('wheel', this.onUserInteraction, { passive: true });
    document.addEventListener('visibilitychange', this.onVisibilityChange);

    // 10. Start render loop (safely idles until async WebGPU/WebGL2 init finishes)
    this.lastTimestamp = performance.now();
    this.animate(this.lastTimestamp);

    // 11. Async GPU discovery & highest-performance WebGPU/WebGL2 renderer bootstrap
    void this.bootstrapRenderer('auto');
  }

  private async bootstrapRenderer(selectionId: GpuSelectionId): Promise<void> {
    try {
      this.gpuDiscovery = await discoverAvailableGpus();
      if (this.disposed) return;
      if (!this.hasUserSelectedQuality && !this.gpuDiscovery.hasDiscreteGpu) {
        this.currentQualityMode = 'medium';
        this.applyQualityToRenderer('medium', null);
        this.qualitySyncCallback?.('medium');
      }
      await this.mountRendererForSelection(selectionId);
    } catch (err) {
      console.error('[SimuView] Renderer bootstrap failed:', err);
    }
  }

  private getTargetSamples(mode: GpuQualityMode, isWebGpu: boolean): number {
    switch (mode) {
      case 'low':
        return 0;
      case 'medium':
        return isWebGpu ? 0 : 2;
      case 'high':
        return isWebGpu ? 4 : 2;
      case 'ultra':
      default:
        return 4;
    }
  }

  private async createAndInitRenderer(
    resolvedOption: GpuAdapterOption | null,
    width: number,
    height: number
  ): Promise<InitializedRendererBundle> {
    const targetId: GpuSelectionId = resolvedOption?.id ?? 'webgl2';

    const buildCandidate = (id: GpuSelectionId, samples: number): WebGPURenderer => {
      const r =
        id === 'webgpu-high'
          ? new WebGPURenderer({ antialias: false, powerPreference: 'high-performance' })
          : id === 'webgpu-low'
            ? new WebGPURenderer({ antialias: false, powerPreference: 'low-power' })
            : new WebGPURenderer({
                antialias: false,
                forceWebGL: true,
                powerPreference: 'high-performance',
              });
      // Assign samples directly before init() to avoid Three.js r170 constructor bug
      (r as unknown as { samples: number }).samples = samples;
      return r;
    };

    const intendedWebGpu = targetId !== 'webgl2';
    let renderer = buildCandidate(targetId, this.getTargetSamples(this.currentQualityMode, intendedWebGpu));
    let actualOptionId: GpuSelectionId = targetId;
    let activeOption: GpuAdapterOption | null = resolvedOption;

    try {
      await renderer.init();
    } catch (initErr) {
      console.warn(
        `[SimuView] Failed to initialize ${targetId}; falling back to WebGL2 backend.`,
        initErr
      );
      try {
        renderer.dispose();
      } catch {
        // Ignore cleanup errors on failed candidate
      }

      renderer = buildCandidate('webgl2', this.getTargetSamples(this.currentQualityMode, false));
      await renderer.init();
      actualOptionId = 'webgl2';
      activeOption =
        this.gpuDiscovery?.options.find((opt) => opt.id === 'webgl2') ?? resolvedOption;
    }

    const backendObj = (renderer as unknown as { backend?: { isWebGPUBackend?: boolean } }).backend;
    const isWebGpu = Boolean(backendObj?.isWebGPUBackend);
    const backendLabel = isWebGpu ? 'WebGPU · WGSL' : 'WebGL2';

    renderer.setPixelRatio(this.perfManager.getPixelRatio());
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    this.configureDemandShadows(renderer);

    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';

    return { renderer, resolvedOptionId: actualOptionId, activeOption, backendLabel };
  }

  private configureDemandShadows(renderer: WebGPURenderer): void {
    const sm = renderer.shadowMap as {
      enabled: boolean;
      type: THREE.ShadowMapType | null;
      autoUpdate?: boolean;
      needsUpdate?: boolean;
    };
    sm.autoUpdate = false;
    sm.needsUpdate = true;
    if (this.keyLight) {
      this.keyLight.shadow.autoUpdate = false;
      this.keyLight.shadow.needsUpdate = true;
    }
  }

  private requestShadowRefresh(renderer: WebGPURenderer): void {
    if (!this.shadowsEnabled) return;
    const sm = renderer.shadowMap as {
      autoUpdate?: boolean;
      needsUpdate?: boolean;
    };
    sm.needsUpdate = true;
    if (this.keyLight) {
      this.keyLight.shadow.needsUpdate = true;
    }
  }

  private createControlsForCanvas(canvas: HTMLCanvasElement, target: THREE.Vector3): OrbitControls {
    const controls = new OrbitControls(this.camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.rotateSpeed = 0.75;
    controls.panSpeed = 0.85;
    controls.zoomSpeed = 0.9;
    controls.minDistance = 2.2;
    controls.maxDistance = 115;
    controls.maxPolarAngle = Math.PI * 0.52;
    controls.target.copy(target);
    controls.update();
    controls.addEventListener('start', this.onControlsStart);
    controls.addEventListener('change', this.onControlsChange);
    return controls;
  }

  private generateStudioEnvironment(renderer: WebGPURenderer): THREE.RenderTarget {
    const pmremGenerator = new PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envRT = pmremGenerator.fromScene(roomEnv, 0.04);
    this.scene.environment = envRT.texture;
    if ('environmentIntensity' in this.scene) {
      (this.scene as THREE.Scene & { environmentIntensity: number }).environmentIntensity = 0.42;
    }
    roomEnv.dispose();
    pmremGenerator.dispose();
    return envRT;
  }

  private detachSceneMaterialsFromOldRenderer(): void {
    const mats = new Set<THREE.Material>();
    this.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        if (Array.isArray(obj.material)) {
          for (const m of obj.material) {
            if (m) mats.add(m);
          }
        } else if (obj.material) {
          mats.add(obj.material);
        }
      }
    });
    for (const mat of mats) {
      try {
        mat.dispose();
      } catch {
        // Ignore teardown errors on prior renderer
      }
    }
  }

  private recreateKeyLight(): void {
    const prev = this.keyLight;
    if (!prev) return;
    const fresh = new THREE.DirectionalLight(prev.color.getHex(), prev.intensity);
    fresh.position.copy(prev.position);
    fresh.castShadow = true;
    fresh.shadow.mapSize.copy(prev.shadow.mapSize);
    fresh.shadow.camera.near = prev.shadow.camera.near;
    fresh.shadow.camera.far = prev.shadow.camera.far;
    fresh.shadow.camera.left = prev.shadow.camera.left;
    fresh.shadow.camera.right = prev.shadow.camera.right;
    fresh.shadow.camera.top = prev.shadow.camera.top;
    fresh.shadow.camera.bottom = prev.shadow.camera.bottom;
    fresh.shadow.camera.updateProjectionMatrix();
    fresh.shadow.bias = prev.shadow.bias;
    fresh.shadow.normalBias = prev.shadow.normalBias;
    fresh.shadow.intensity = prev.shadow.intensity;
    fresh.shadow.autoUpdate = false;
    fresh.shadow.needsUpdate = true;
    this.scene.remove(prev);
    this.keyLight = fresh;
    this.scene.add(fresh);
  }

  private async mountRendererForSelection(selectionId: GpuSelectionId): Promise<void> {
    if (this.disposed) return;

    const discovery = this.gpuDiscovery ?? (await discoverAvailableGpus());
    this.gpuDiscovery = discovery;
    if (this.disposed) return;

    const resolvedOption = resolveGpuSelection(selectionId, discovery);
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);

    // Initialize new renderer completely offscreen first for zero-flicker live GPU swap
    const {
      renderer: newRenderer,
      resolvedOptionId,
      activeOption,
      backendLabel,
    } = await this.createAndInitRenderer(resolvedOption, width, height);

    if (this.disposed) {
      newRenderer.dispose();
      return;
    }

    // Preserve exact camera target before swapping controls
    if (this.controls) {
      this.savedTarget.copy(this.controls.target);
    }

    const oldRenderer = this.renderer;
    const oldControls = this.controls;
    const oldEnvRT = this.envRenderTarget;

    // Pause rendering during the atomic DOM & resource swap
    this.rendererReady = false;

    if (oldRenderer) {
      this.detachSceneMaterialsFromOldRenderer();
      this.recreateKeyLight();
    }

    // Insert new canvas underneath CSS2D label overlay
    if (this.labelRenderer.domElement.parentNode === this.container) {
      this.container.insertBefore(newRenderer.domElement, this.labelRenderer.domElement);
    } else {
      this.container.appendChild(newRenderer.domElement);
    }

    if (oldRenderer && oldRenderer.domElement.parentNode === this.container) {
      this.container.removeChild(oldRenderer.domElement);
    }

    // Re-bind OrbitControls to the new canvas preserving camera position & target
    if (oldControls) {
      oldControls.removeEventListener('start', this.onControlsStart);
      oldControls.removeEventListener('change', this.onControlsChange);
      oldControls.dispose();
    }
    this.controls = this.createControlsForCanvas(newRenderer.domElement, this.savedTarget);

    // Regenerate procedural RoomEnvironment PMREM for the new renderer context
    this.envRenderTarget = this.generateStudioEnvironment(newRenderer);
    if (oldEnvRT) {
      oldEnvRT.dispose();
    }

    // Attach new renderer to performance manager & push real hardware GPU metadata
    this.renderer = newRenderer;
    this.activeRendererIsWebGpu = backendLabel.startsWith('WebGPU');
    this.activeRendererSamples = this.getTargetSamples(
      this.currentQualityMode,
      this.activeRendererIsWebGpu
    );
    this.currentSelectionId = selectionId;
    this.perfManager.attachRenderer(newRenderer as unknown as RendererLike);
    this.perfManager.setMaxFps(this.maxFps);
    this.perfManager.setAdapterMetadata({
      activeGpuName: activeOption?.label ?? discovery.bestGpuName,
      activeSelectionId: selectionId,
      resolvedOptionId,
      isDiscreteGpu: activeOption?.isDiscrete ?? discovery.hasDiscreteGpu,
      availableGpus: discovery.options,
      bestGpuName: discovery.bestGpuName,
      rendererBackend: backendLabel,
    });

    this.applyQualityToRenderer(this.currentQualityMode, newRenderer);
    this.labelsDirty = true;
    this.markDirty(false);
    this.rendererReady = true;

    // Dispose old renderer after a short delay so any in-flight GPU command buffers finish cleanly
    if (oldRenderer) {
      window.setTimeout(() => {
        try {
          oldRenderer.dispose();
        } catch {
          // Ignore teardown errors on prior backend
        }
      }, 250);
    }
  }

  private compiledNodeBoxes: Array<{ nodeId: string; box: THREE.Box3 }> = [];
  private nodeClickCallback: ((nodeId: string | null) => void) | null = null;
  private pointerDownPos = { x: 0, y: 0 };

  public setNodeClickCallback(cb: ((nodeId: string | null) => void) | null): void {
    this.nodeClickCallback = cb;
  }

  public capturePublicationPng(caption?: { title: string; subtitle: string; readout: string }): string | null {
    if (!this.renderer || !this.rendererReady) return null;
    try {
      this.renderer.render(this.scene, this.camera);
      const src = this.renderer.domElement;
      const out = document.createElement('canvas');
      out.width = src.width;
      out.height = src.height;
      const ctx = out.getContext('2d');
      if (!ctx) return null;
      ctx.drawImage(src, 0, 0);
      if (caption) {
        ctx.fillStyle = 'rgba(6, 9, 15, 0.72)';
        ctx.fillRect(16, out.height - 64, Math.min(460, out.width - 32), 48);
        ctx.fillStyle = '#f8fafc';
        ctx.font = '600 14px system-ui, sans-serif';
        ctx.fillText(caption.title, 28, out.height - 42);
        ctx.fillStyle = '#38bdf8';
        ctx.font = '12px ui-monospace, monospace';
        ctx.fillText(`${caption.subtitle} · ${caption.readout}`, 28, out.height - 24);
      }
      return out.toDataURL('image/png');
    } catch {
      return null;
    }
  }

  public async setGpuSelection(selectionId: GpuSelectionId): Promise<void> {
    if (this.disposed || this.isSwitchingGpu) return;
    this.isSwitchingGpu = true;
    try {
      await this.mountRendererForSelection(selectionId);
    } finally {
      this.isSwitchingGpu = false;
      if (this.pendingMsaaRemount) {
        this.pendingMsaaRemount = false;
        const desired = this.getTargetSamples(this.currentQualityMode, this.activeRendererIsWebGpu);
        if (desired !== this.activeRendererSamples) {
          void this.remountForMsaaChange();
        }
      }
    }
  }

  private async remountForMsaaChange(): Promise<void> {
    if (this.disposed) return;
    if (this.isSwitchingGpu) {
      this.pendingMsaaRemount = true;
      return;
    }
    this.isSwitchingGpu = true;
    try {
      await this.mountRendererForSelection(this.currentSelectionId);
    } finally {
      this.isSwitchingGpu = false;
      if (this.pendingMsaaRemount) {
        this.pendingMsaaRemount = false;
        const desired = this.getTargetSamples(this.currentQualityMode, this.activeRendererIsWebGpu);
        if (desired !== this.activeRendererSamples) {
          void this.remountForMsaaChange();
        }
      }
    }
  }

  /**
   * Dynamically replaces the entire 3D optical benchtop, merged 2-draw-call beam paths,
   * PIC-OPA anchor, and 3D component labels from any compiled 2D Designer circuit.
   */
  public loadCircuit(compiled: CompiledCircuitScene): void {
    if (this.disposed) return;

    // 1. Cleanly remove and dispose previous bench hardware rig
    const prevBench = this.benchRig;
    this.scene.remove(prevBench.group);
    try {
      prevBench.dispose();
    } catch {
      // Ignore teardown errors on prior renderer
    }
    prevBench.group.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        try {
          obj.geometry?.dispose();
        } catch {
          // Ignore geometry teardown errors
        }
      }
    });

    // 2. Build & mount the new dynamic catalog-driven optical benchtop
    this.benchRig = createCircuitBenchRig(compiled);
    this.scene.add(this.benchRig.group);
    this.refreshChipAnimationHooks();

    this.compiledNodeBoxes = compiled.nodes.map((cn) => {
      const halfW = Math.max(1.2, (cn.item.footprintMm.width * 0.1) * 0.55);
      const halfD = Math.max(1.2, (cn.item.footprintMm.depth * 0.1) * 0.55);
      const h = Math.max(3.5, compiled.opticalAxisY + 2.2);
      const box = new THREE.Box3(
        new THREE.Vector3(cn.position3D[0] - halfW, 0, cn.position3D[2] - halfD),
        new THREE.Vector3(cn.position3D[0] + halfW, h, cn.position3D[2] + halfD)
      );
      return { nodeId: cn.node.id, box };
    });

    // 3. Rebuild merged 2-draw-call TSL Uber-Beam, polarizer ring & OPA anchor
    this.beamSystem.rebuildFromCircuit(compiled);

    // 4. Rebuild 3D component labels cleanly (removing old DOM elements to prevent leaks)
    this.opaNodeId = compiled.opaNode?.node.id ?? null;
    if (compiled.solverResult) {
      this.lastSolverResult = compiled.solverResult;
    }
    this.rebuildLabels(compiled.labels);

    // 5. Fit shadow camera frustum to the new breadboard dimensions
    if (this.keyLight) {
      const halfW = Math.max(compiled.breadboard.width * 0.56, 18);
      const halfD = Math.max(compiled.breadboard.depth * 0.56, 14);
      this.keyLight.shadow.camera.left = -halfW;
      this.keyLight.shadow.camera.right = halfW;
      this.keyLight.shadow.camera.top = halfD;
      this.keyLight.shadow.camera.bottom = -halfD;
      this.keyLight.shadow.camera.updateProjectionMatrix();
    }

    // 6. Re-apply current optical state so newly imported circuit lights up immediately
    if (this.opticalParams && this.opticalTelemetry) {
      this.beamSystem.applyOpticalState(this.opticalParams, this.opticalTelemetry);
      this.benchRig.update(this.opticalParams, this.opticalTelemetry, 0);
      this.updateLabelLossMetrics(this.opticalParams, this.opticalTelemetry);
    } else {
      this.updateLabelLossMetrics(this.opticalParams, this.opticalTelemetry);
    }

    if (this.renderer && this.rendererReady) {
      this.requestShadowRefresh(this.renderer);
    }
    this.labelsDirty = true;
    this.markDirty(true);
  }

  /**
   * Pauses/resumes the 3D render loop cleanly (0% 3D GPU usage while editing in 2D Designer).
   */
  public setPaused(paused: boolean): void {
    if (this.disposed || this.paused === paused) return;
    this.paused = paused;

    if (paused) {
      if (this.animationFrameId !== null) {
        window.cancelAnimationFrame(this.animationFrameId);
        this.animationFrameId = null;
      }
    } else {
      this.lastTimestamp = performance.now();
      this.lastRenderedTimestamp = 0;
      this.labelsDirty = true;
      this.markDirty(true);
      if (this.animationFrameId === null) {
        this.animationFrameId = window.requestAnimationFrame(this.animate);
      }
    }
  }

  private resolveCameraPreset(preset: CameraPresetId) {
    if (preset === 'chip-xy' || preset === 'chip-xz' || preset === 'chip-yz') {
      const cx = POSITIONS.chipCenter;
      const cy = 7.45;
      const cz = 0;
      if (preset === 'chip-xy') {
        return {
          id: 'chip-xy' as const,
          label: 'Chip XY (Side)',
          position: [cx, cy, cz + 5.8] as [number, number, number],
          target: [cx, cy, cz] as [number, number, number],
        };
      }
      if (preset === 'chip-xz') {
        return {
          id: 'chip-xz' as const,
          label: 'Chip XZ (Top)',
          position: [cx, cy + 5.8, cz + 0.01] as [number, number, number],
          target: [cx, cy, cz] as [number, number, number],
        };
      }
      return {
        id: 'chip-yz' as const,
        label: 'Chip YZ (Facet)',
        position: [cx + 5.6, cy, cz] as [number, number, number],
        target: [cx, cy, cz] as [number, number, number],
      };
    }
    if (preset === 'target-closeup' && this.currentOutputMode === 'photodetector') {
      return DETECTOR_CLOSEUP_CAMERA;
    }
    if (
      preset === 'target-closeup' &&
      this.currentOutputMode === 'opa' &&
      this.opticalParams?.opaEmissionMode === 'surface-grating'
    ) {
      return OVERHEAD_SCREEN_CLOSEUP_CAMERA;
    }
    return CAMERA_PRESETS[preset] ?? CAMERA_PRESETS.overview;
  }

  private setupLighting(): void {
    // Lean 2-light + PMREM IBL studio rig (saves 3 per-pixel light loops across every mesh)
    const hemiLight = new THREE.HemisphereLight(0xdbe8ff, 0x1e293b, 1.15);
    hemiLight.position.set(0, 35, 0);
    this.scene.add(hemiLight);

    // Key light (warm-neutral studio overhead front-right) with tightly cropped 1024x1024 PCF shadow map
    const keyLight = new THREE.DirectionalLight(0xfff6ed, 2.65);
    keyLight.position.set(18, 28, 22);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.camera.near = 6;
    keyLight.shadow.camera.far = 72;
    keyLight.shadow.camera.left = -32;
    keyLight.shadow.camera.right = 32;
    keyLight.shadow.camera.top = 14;
    keyLight.shadow.camera.bottom = -14;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    keyLight.shadow.autoUpdate = false;
    keyLight.shadow.needsUpdate = true;
    this.keyLight = keyLight;
    this.scene.add(keyLight);
  }

  private clearLabels(): void {
    for (const entry of this.labelEntries) {
      this.labelsGroup.remove(entry.obj);
      if (entry.obj.element.parentNode) {
        entry.obj.element.parentNode.removeChild(entry.obj.element);
      }
    }
    this.labelEntries.length = 0;
  }

  private rebuildLabels(labels: ComponentLabelInfo[]): void {
    this.clearLabels();

    for (const info of labels) {
      const nodeId = info.nodeId ?? info.id.replace(/^label-/, '');
      const el = document.createElement('div');
      el.className = 'optical-label';
      el.dataset.labelId = info.id;
      el.dataset.nodeId = nodeId;

      const titleSpan = document.createElement('span');
      titleSpan.className = 'optical-label__title';
      titleSpan.textContent = info.text;
      el.appendChild(titleSpan);

      if (info.partNumber) {
        const partSpan = document.createElement('span');
        partSpan.className = 'optical-label__part';
        partSpan.textContent = info.partNumber;
        el.appendChild(partSpan);
      }

      // Hover popover showing live Input Loss and Output Loss
      const card = document.createElement('div');
      card.className = 'optical-label__loss-card';
      card.setAttribute('role', 'tooltip');

      const head = document.createElement('div');
      head.className = 'optical-label__loss-head';
      const headTitle = document.createElement('span');
      headTitle.className = 'optical-label__loss-title';
      headTitle.textContent = 'OPTICAL LOSS';
      const cumEl = document.createElement('span');
      cumEl.className = 'optical-label__loss-cum';
      cumEl.textContent = 'Σ 0.00 dB';
      head.appendChild(headTitle);
      head.appendChild(cumEl);
      card.appendChild(head);

      const inRow = document.createElement('div');
      inRow.className = 'optical-label__loss-row';
      const inKey = document.createElement('span');
      inKey.className = 'optical-label__loss-key';
      inKey.textContent = 'Input Loss';
      const inValEl = document.createElement('span');
      inValEl.className = 'optical-label__loss-val is-good';
      inValEl.textContent = '0.00 dB';
      const inPwrEl = document.createElement('span');
      inPwrEl.className = 'optical-label__loss-pwr';
      inPwrEl.textContent = '—';
      inRow.appendChild(inKey);
      inRow.appendChild(inValEl);
      inRow.appendChild(inPwrEl);
      card.appendChild(inRow);

      const outRow = document.createElement('div');
      outRow.className = 'optical-label__loss-row';
      const outKey = document.createElement('span');
      outKey.className = 'optical-label__loss-key';
      outKey.textContent = 'Output Loss';
      const outValEl = document.createElement('span');
      outValEl.className = 'optical-label__loss-val is-good';
      outValEl.textContent = '0.00 dB';
      const outPwrEl = document.createElement('span');
      outPwrEl.className = 'optical-label__loss-pwr';
      outPwrEl.textContent = '—';
      outRow.appendChild(outKey);
      outRow.appendChild(outValEl);
      outRow.appendChild(outPwrEl);
      card.appendChild(outRow);

      const footEl = document.createElement('div');
      footEl.className = 'optical-label__loss-foot';
      footEl.textContent = '—';
      card.appendChild(footEl);

      el.appendChild(card);

      // Keep hover card inside viewport bounds near top edge
      el.addEventListener('mouseenter', () => {
        const rect = el.getBoundingClientRect();
        el.classList.toggle('is-flip-below', rect.top < 135);
      });

      const labelObj = new CSS2DObject(el);
      labelObj.position.set(...info.position);
      labelObj.name = `label-${info.id}`;
      this.labelsGroup.add(labelObj);
      this.labelEntries.push({
        obj: labelObj,
        modes: info.modes,
        nodeId,
        cumEl,
        inValEl,
        inPwrEl,
        outValEl,
        outPwrEl,
        footEl,
        lastSig: '',
      });
    }
    this.syncLabelVisibility();
    this.updateLabelLossMetrics(this.opticalParams, this.opticalTelemetry);
  }

  private formatSignedDbm(dbm: number): string {
    if (!Number.isFinite(dbm) || dbm <= -115) return '—';
    return `${dbm >= 0 ? '+' : ''}${dbm.toFixed(2)} dBm`;
  }

  private lossSeverityClass(lossDb: number, unpowered: boolean): string {
    if (unpowered) return 'optical-label__loss-val is-muted';
    if (lossDb < 0.05) return 'optical-label__loss-val is-good';
    if (lossDb < 1.5) return 'optical-label__loss-val is-mid';
    if (lossDb < 6.0) return 'optical-label__loss-val is-warn';
    return 'optical-label__loss-val is-high';
  }

  private resolveMetricsForLabel(
    nodeId: string,
    solver: CircuitSolverResult | null,
    params: OpticalParams | null,
    telemetry: OpticalTelemetry | null
  ): NodeLossMetrics | null {
    const base = solver?.nodeLossMetrics?.[nodeId];
    if (!base) return null;

    // Align PIC-OPA chip node with exact TFLN 4x4 on-chip loss when TFLN architecture is active
    if (
      params &&
      params.opaArchitecture === 'tfln-4x4' &&
      nodeId === this.opaNodeId &&
      telemetry?.opa?.tfln &&
      !base.unpowered
    ) {
      const chipLoss =
        params.physicsMode === 'ideal-lossless' ? 0 : telemetry.opa.tfln.totalChipInsertionLossDb;
      const outLoss = chipLoss + base.exitCouplingLossDb;
      const outDbm = base.inputPowerDbm - outLoss;
      const sourceDbm =
        10 * Math.log10(Math.max(params.laserPowerMw, 1e-12));
      return {
        ...base,
        insertionLossDb: chipLoss,
        outputLossDb: outLoss,
        outputPowerDbm: outDbm,
        outputPowerMw: Math.pow(10, outDbm / 10),
        cumulativeLossDb: Math.max(0, sourceDbm - outDbm),
        outputMechanism:
          params.physicsMode === 'ideal-lossless' ? 'Ideal TFLN' : 'TFLN 4×4 Chip',
      };
    }

    return base;
  }

  private updateLabelLossMetrics(
    params: OpticalParams | null,
    telemetry: OpticalTelemetry | null
  ): void {
    const solver = telemetry?.solverResult ?? this.lastSolverResult;
    if (!solver || this.labelEntries.length === 0) return;

    for (const entry of this.labelEntries) {
      const m = this.resolveMetricsForLabel(entry.nodeId, solver, params, telemetry);
      if (!m) {
        const sig = 'none';
        if (entry.lastSig !== sig) {
          entry.lastSig = sig;
          entry.cumEl.textContent = 'No Signal';
          entry.inValEl.textContent = '—';
          entry.inValEl.className = 'optical-label__loss-val is-muted';
          entry.inPwrEl.textContent = '—';
          entry.outValEl.textContent = '—';
          entry.outValEl.className = 'optical-label__loss-val is-muted';
          entry.outPwrEl.textContent = '—';
          entry.footEl.textContent = 'Not in active optical path';
        }
        continue;
      }

      const inLossTxt = m.unpowered ? '—' : `${m.inputLossDb.toFixed(2)} dB`;
      const outLossTxt = m.unpowered ? '—' : `${m.outputLossDb.toFixed(2)} dB`;
      const inPwrTxt =
        m.role === 'source'
          ? 'Source'
          : m.unpowered
            ? 'Unpowered'
            : this.formatSignedDbm(m.inputPowerDbm);
      const outPwrTxt =
        m.role === 'sink'
          ? 'Terminated'
          : m.unpowered
            ? 'Unpowered'
            : this.formatSignedDbm(m.outputPowerDbm);
      const cumTxt = m.unpowered
        ? 'No Signal'
        : `Σ ${m.cumulativeLossDb.toFixed(2)} dB`;
      const footTxt = `${m.inputMechanism} → ${m.outputMechanism}`;

      const sig = `${inLossTxt}|${outLossTxt}|${inPwrTxt}|${outPwrTxt}|${cumTxt}|${footTxt}`;
      if (entry.lastSig === sig) continue;
      entry.lastSig = sig;

      entry.cumEl.textContent = cumTxt;
      entry.inValEl.textContent = inLossTxt;
      entry.inValEl.className = this.lossSeverityClass(m.inputLossDb, m.unpowered);
      entry.inPwrEl.textContent = inPwrTxt;
      entry.outValEl.textContent = outLossTxt;
      entry.outValEl.className = this.lossSeverityClass(m.outputLossDb, m.unpowered);
      entry.outPwrEl.textContent = outPwrTxt;
      entry.footEl.textContent = footTxt;
    }
  }

  private syncLabelVisibility(): void {
    this.labelsGroup.visible = this.labelsVisible;
    for (const entry of this.labelEntries) {
      const modeAllowed = !entry.modes || entry.modes.includes(this.currentOutputMode);
      entry.obj.visible = this.labelsVisible && modeAllowed;
    }
    this.labelRenderer.domElement.style.display = this.labelsVisible ? 'block' : 'none';
    if (this.labelsVisible) {
      this.labelsDirty = true;
    }
  }

  private handleResize(): void {
    if (this.disposed) return;
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();

    if (this.renderer && this.rendererReady) {
      this.renderer.setSize(width, height, false);
    }
    this.labelRenderer.setSize(width, height);
    this.labelsDirty = true;
  }

  private renderLabelsIfDirty(): void {
    if (!this.labelsVisible) {
      return;
    }

    this.camera.updateMatrixWorld();
    this.scratchViewProj.multiplyMatrices(
      this.camera.projectionMatrix,
      this.camera.matrixWorldInverse
    );

    const elements = this.scratchViewProj.elements;
    let cameraMoved = this.labelsDirty;

    if (!cameraMoved) {
      for (let i = 0; i < 16; i += 1) {
        if (Math.abs(elements[i] - this.lastCameraViewProj[i]) > 1e-5) {
          cameraMoved = true;
          break;
        }
      }
    }

    if (cameraMoved) {
      this.lastCameraViewProj.set(elements);
      this.labelsDirty = false;
      this.labelRenderer.render(this.scene, this.camera);
    }
  }

  private readonly animate = (now: number): void => {
    if (this.disposed || this.paused || this.isTabHidden) {
      this.animationFrameId = null;
      return;
    }

    this.animationFrameId = window.requestAnimationFrame(this.animate);

    if (!this.rendererReady || !this.renderer || !this.controls) {
      this.lastTimestamp = now;
      return;
    }

    const isIdle =
      !this.isAutoScanning &&
      this.cameraTransition === null &&
      now - this.lastInteractionMs > 2000;

    // Max frame rate cap (with automatic 24 FPS idle throttling when stationary)
    const effectiveFps = isIdle ? Math.min(this.maxFps, 24) : this.maxFps;
    const minIntervalMs = 1000 / effectiveFps;
    if (
      this.lastRenderedTimestamp > 0 &&
      now - this.lastRenderedTimestamp < minIntervalMs - 0.8
    ) {
      return;
    }

    const deltaSeconds = Math.min(
      (now - (this.lastRenderedTimestamp || now)) / 1000,
      0.25
    );

    // Smooth damped camera preset transition
    if (this.cameraTransition) {
      this.needsRender = true;
      const alpha = 1 - Math.exp(-6.5 * deltaSeconds);
      this.camera.position.lerp(this.cameraTransition.targetPosition, alpha);
      this.controls.target.lerp(this.cameraTransition.targetLookAt, alpha);

      const posDist = this.camera.position.distanceTo(this.cameraTransition.targetPosition);
      const targetDist = this.controls.target.distanceTo(this.cameraTransition.targetLookAt);

      if (posDist < 0.025 && targetDist < 0.025) {
        this.camera.position.copy(this.cameraTransition.targetPosition);
        this.controls.target.copy(this.cameraTransition.targetLookAt);
        this.cameraTransition = null;
      }
    }

    const controlsMoved = this.controls.update();

    // On-demand rendering when paused: 0% GPU usage when stationary
    if (!this.isPlaying && !controlsMoved && !this.needsRender && !this.isAutoScanning) {
      this.lastTimestamp = now;
      return;
    }

    this.lastRenderedTimestamp = now;
    this.lastTimestamp = now;
    this.needsRender = false;

    this.perfManager.beginFrame(now);

    // Demand-driven shadow map refresh: only re-render shadows when mechanical geometry moves
    if (this.opticalParams && this.opticalTelemetry) {
      const didMechanicsMove = this.benchRig.update(
        this.opticalParams,
        this.opticalTelemetry,
        deltaSeconds
      );
      if (didMechanicsMove) {
        this.requestShadowRefresh(this.renderer);
      }
    }

    this.beamSystem.update(deltaSeconds);

    if (this.isPlaying) {
      this.chipWaveElapsedSec += deltaSeconds * this.flowSpeed;
    }
    for (let i = 0; i < this.chipAnimationHooks.length; i += 1) {
      this.chipAnimationHooks[i](this.chipWaveElapsedSec);
    }

    const rendererLike = this.renderer as unknown as RendererLike;
    this.perfManager.beginGpuTimer(rendererLike);
    try {
      this.renderer.render(this.scene, this.camera);
    } catch (err) {
      if (now - this.lastRenderErrorTime > 2000) {
        this.lastRenderErrorTime = now;
        console.error('[SimuView] Render pass error:', err);
      }
    } finally {
      this.perfManager.endGpuTimer(rendererLike);
    }

    // Zero-thrash camera-dirty-checked CSS2D label pass
    this.renderLabelsIfDirty();

    const stats = this.perfManager.endFrame(performance.now(), rendererLike);
    if (stats && this.perfStatsCallback) {
      this.perfStatsCallback(stats);
    }
  };

  public setPlaying(playing: boolean): void {
    this.isPlaying = playing;
    this.beamSystem.setPlaying(playing);
    this.markDirty(true);
  }

  public setAutoScanning(active: boolean): void {
    this.isAutoScanning = active;
    if (active) {
      this.markDirty(false);
    }
  }

  private refreshChipAnimationHooks(): void {
    this.chipAnimationHooks = [];
    this.benchRig.group.traverse((obj) => {
      const fn = obj.userData?.updateChipAnimation;
      if (typeof fn === 'function') {
        this.chipAnimationHooks.push(fn as (timeSec: number) => void);
      }
    });
  }

  public setFlowSpeed(speed: number): void {
    this.flowSpeed = speed;
    this.beamSystem.setFlowSpeed(speed);
    this.markDirty(true);
  }

  public setLabelsVisible(show: boolean): void {
    this.labelsVisible = show;
    this.syncLabelVisibility();
    this.markDirty(true);
  }

  public setCameraPreset(preset: CameraPresetId): void {
    const targetPreset = this.resolveCameraPreset(preset);
    if (!targetPreset) return;

    this.cameraTransition = {
      targetPosition: new THREE.Vector3(...targetPreset.position),
      targetLookAt: new THREE.Vector3(...targetPreset.target),
    };
    this.markDirty(true);
  }

  public setSegmentIntensity(id: LightSegmentId, intensity: number): void {
    this.beamSystem.setSegmentIntensity(id, intensity);
  }

  public setOpticalState(params: OpticalParams, telemetry: OpticalTelemetry): void {
    const modeChanged = params.outputMode !== this.currentOutputMode;
    const emissionChanged =
      this.opticalParams !== null &&
      params.opaEmissionMode !== this.opticalParams.opaEmissionMode;
    this.opticalParams = params;
    this.opticalTelemetry = telemetry;
    if (telemetry.solverResult) {
      this.lastSolverResult = telemetry.solverResult;
    }
    this.beamSystem.applyOpticalState(params, telemetry);
    this.updateLabelLossMetrics(params, telemetry);
    this.markDirty(false);

    if (modeChanged || emissionChanged) {
      this.currentOutputMode = params.outputMode;
      this.syncLabelVisibility();
      if (this.renderer && this.rendererReady) {
        this.requestShadowRefresh(this.renderer);
      }
    }
  }

  private applyQualityToRenderer(mode: GpuQualityMode, renderer: WebGPURenderer | null): void {
    this.perfManager.setQualityMode(
      mode,
      renderer ? (renderer as unknown as RendererLike) : undefined
    );

    const tier =
      mode === 'low'
        ? { shadows: false, shadowIntensity: 0, envIntensity: 0.3 }
        : mode === 'medium'
          ? { shadows: true, shadowIntensity: 0.72, envIntensity: 0.45 }
          : mode === 'ultra'
            ? { shadows: true, shadowIntensity: 1.0, envIntensity: 0.7 }
            : { shadows: true, shadowIntensity: 0.9, envIntensity: 0.58 };

    this.beamSystem.setQualityMode(mode);

    if ('environmentIntensity' in this.scene) {
      (this.scene as THREE.Scene & { environmentIntensity: number }).environmentIntensity =
        tier.envIntensity;
    }

    const wasShadowsEnabled = this.shadowsEnabled;
    this.shadowsEnabled = tier.shadows;

    if (this.keyLight) {
      this.keyLight.shadow.intensity = tier.shadowIntensity;
      if (tier.shadows) {
        if (!wasShadowsEnabled && renderer) {
          this.requestShadowRefresh(renderer);
        }
      } else {
        this.keyLight.shadow.autoUpdate = false;
        if (this.keyLight.shadow.map !== null) {
          this.keyLight.shadow.needsUpdate = false;
        }
      }
    }
  }

  public setQualitySyncCallback(cb: ((mode: GpuQualityMode) => void) | null): void {
    this.qualitySyncCallback = cb;
  }

  public setQualityMode(mode: GpuQualityMode, fromUser = true): void {
    if (fromUser) {
      this.hasUserSelectedQuality = true;
    }
    this.currentQualityMode = mode;
    this.applyQualityToRenderer(mode, this.renderer);
    this.markDirty(fromUser);

    if (this.rendererReady) {
      const desiredSamples = this.getTargetSamples(mode, this.activeRendererIsWebGpu);
      if (desiredSamples !== this.activeRendererSamples) {
        void this.remountForMsaaChange();
      }
    }
  }

  public setMaxFps(fps: MaxFrameRate): void {
    this.maxFps = fps;
    this.perfManager.setMaxFps(fps);
  }

  public setPerfStatsCallback(cb: ((stats: GpuPerfStats) => void) | null): void {
    this.perfStatsCallback = cb;
  }

  public getGpuSelection(): GpuSelectionId {
    return this.currentSelectionId;
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.rendererReady = false;

    if (this.animationFrameId !== null) {
      window.cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }

    this.perfStatsCallback = null;
    this.unsubscribeFieldOverlays?.();
    this.unsubscribeFieldOverlays = null;
    this.chipAnimationHooks = [];
    this.perfManager.dispose();

    this.resizeObserver.disconnect();
    window.removeEventListener('resize', this.onWindowResize);
    this.container.removeEventListener('pointerdown', this.onUserInteraction);
    this.container.removeEventListener('wheel', this.onUserInteraction);
    document.removeEventListener('visibilitychange', this.onVisibilityChange);

    if (this.controls) {
      this.controls.removeEventListener('start', this.onControlsStart);
      this.controls.removeEventListener('change', this.onControlsChange);
      this.controls.dispose();
      this.controls = null;
    }

    this.clearLabels();
    this.benchRig.dispose();
    this.beamSystem.dispose();

    // Dispose scene geometries and non-shared materials
    this.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry?.dispose();
        if (Array.isArray(obj.material)) {
          for (const mat of obj.material) {
            if (!mat.userData?.sharedCachedMaterial) {
              mat.dispose();
            }
          }
        } else if (obj.material && !obj.material.userData?.sharedCachedMaterial) {
          obj.material.dispose();
        }
      }
    });

    if (this.envRenderTarget) {
      this.envRenderTarget.dispose();
      this.envRenderTarget = null;
    }

    if (this.renderer) {
      if (this.renderer.domElement.parentNode === this.container) {
        this.container.removeChild(this.renderer.domElement);
      }
      this.renderer.dispose();
      this.renderer = null;
    }

    if (this.labelRenderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.labelRenderer.domElement);
    }
  }
}
