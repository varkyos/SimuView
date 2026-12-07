import type {
  GpuAdapterOption,
  GpuPerfStats,
  GpuQualityMode,
  GpuSelectionId,
  MaxFrameRate,
} from '../../types/optics';

interface ExtDisjointTimerQueryWebGL2 {
  readonly TIME_ELAPSED_EXT: number;
  readonly GPU_DISJOINT_EXT: number;
}

export interface RendererBackendLike {
  isWebGPUBackend?: boolean;
  isWebGLBackend?: boolean;
  gl?: WebGL2RenderingContext | WebGLRenderingContext | null;
}

/**
 * Lightweight duck-typed renderer contract compatible with both Three.js
 * `WebGPURenderer` (WebGPU or `forceWebGL: true`) and classic `WebGLRenderer`.
 */
export interface RendererLike {
  setPixelRatio(value: number): void;
  info: {
    render: {
      calls: number;
      drawCalls?: number;
      triangles: number;
    };
  };
  backend?: RendererBackendLike;
  getContext?: () => WebGLRenderingContext | WebGL2RenderingContext | null;
}

export interface GpuAdapterMetadata {
  activeGpuName?: string;
  activeSelectionId?: GpuSelectionId;
  resolvedOptionId?: GpuSelectionId;
  isDiscreteGpu?: boolean;
  availableGpus?: GpuAdapterOption[];
  bestGpuName?: string;
  rendererBackend?: string;
}

const QUALITY_LOW_PIXEL_RATIO = 0.75;
const QUALITY_MEDIUM_MAX_DPR = 1.0;
const QUALITY_HIGH_MAX_DPR = 1.5;
const QUALITY_ULTRA_MAX_DPR = 2.0;

const STATS_EMIT_INTERVAL_MS = 330; // ~3 Hz HUD updates
const MAX_INFLIGHT_GPU_QUERIES = 6;

/**
 * Dual-backend GPU performance manager supporting Three.js `WebGPURenderer`
 * (native WebGPU + WebGL2 fallback) and classic `WebGLRenderer`:
 * - Explicit Render Quality Tiers (`low` | `medium` | `high` | `ultra`)
 * - Max Frame Rate cap telemetry (`15` | `30` | `60` FPS)
 * - Non-blocking WebGL2 hardware GPU timer queries (`EXT_disjoint_timer_query_webgl2`)
 * - Real hardware adapter metadata & throttled ~3 Hz telemetry snapshots
 */
export class GpuPerformanceManager {
  private qualityMode: GpuQualityMode;
  private maxFps: MaxFrameRate = 60;
  private currentPixelRatio: number;
  private appliedPixelRatio = -1;

  private renderer: RendererLike | null = null;
  private gl: WebGL2RenderingContext | null = null;
  private timerExt: ExtDisjointTimerQueryWebGL2 | null = null;
  private rendererBackend = 'WebGPU · WGSL';
  private webgpuComputeAvailable: boolean;

  // Adapter metadata reported in GpuPerfStats
  private activeGpuName = 'Detecting GPU...';
  private activeSelectionId: GpuSelectionId = 'auto';
  private resolvedOptionId: GpuSelectionId = 'webgpu-high';
  private isDiscreteGpu = false;
  private availableGpus: GpuAdapterOption[] = [];
  private bestGpuName = 'Detecting GPU...';

  // Non-blocking ring queue for WebGL2 hardware GPU frame timing
  private activeQuery: WebGLQuery | null = null;
  private readonly queryQueue: WebGLQuery[] = [];
  private ewmaGpuMs: number | null = null;

  // CPU & frame interval EWMA tracking
  private frameStartMs = 0;
  private lastFrameBeginMs = 0;
  private ewmaFrameMs = 16.67;
  private ewmaCpuMs = 2.0;

  // Throttled emission state
  private lastEmitMs = 0;
  private forceEmitNext = true;
  private disposed = false;

  constructor(renderer?: RendererLike, initialMode: GpuQualityMode = 'high') {
    this.qualityMode = initialMode;
    this.currentPixelRatio = this.getTargetPixelRatioForMode(initialMode);
    this.webgpuComputeAvailable =
      typeof navigator !== 'undefined' &&
      'gpu' in navigator &&
      Boolean((navigator as { gpu?: unknown }).gpu);

    if (renderer) {
      this.attachRenderer(renderer);
    }
  }

  private getDevicePixelRatio(): number {
    if (typeof window === 'undefined') return 1;
    return Math.max(window.devicePixelRatio || 1, 1);
  }

  private getTargetPixelRatioForMode(mode: GpuQualityMode): number {
    const nativeDpr = this.getDevicePixelRatio();
    switch (mode) {
      case 'low':
        return QUALITY_LOW_PIXEL_RATIO;
      case 'medium':
        return Math.min(nativeDpr, QUALITY_MEDIUM_MAX_DPR);
      case 'ultra':
        return Math.min(Math.max(nativeDpr, 1.5), QUALITY_ULTRA_MAX_DPR);
      case 'high':
      default:
        return Math.min(nativeDpr, QUALITY_HIGH_MAX_DPR);
    }
  }

  private cleanupGpuQueries(): void {
    if (this.gl) {
      try {
        if (this.activeQuery) {
          if (this.timerExt) {
            this.gl.endQuery(this.timerExt.TIME_ELAPSED_EXT);
          }
          this.gl.deleteQuery(this.activeQuery);
        }
        for (const q of this.queryQueue) {
          this.gl.deleteQuery(q);
        }
      } catch {
        // Ignore teardown errors on lost WebGL contexts
      }
    }
    this.activeQuery = null;
    this.queryQueue.length = 0;
    this.ewmaGpuMs = null;
  }

  public attachRenderer(renderer: RendererLike): void {
    if (this.disposed || this.renderer === renderer) return;

    // Cleanly release queries from any prior renderer (e.g. live GPU switching)
    this.cleanupGpuQueries();
    this.renderer = renderer;
    this.appliedPixelRatio = -1;

    const backend = renderer.backend;
    if (backend?.isWebGPUBackend) {
      this.gl = null;
      this.timerExt = null;
      this.rendererBackend = 'WebGPU · WGSL';
    } else {
      const rawCtx = backend?.gl ?? renderer.getContext?.() ?? null;
      if (
        typeof WebGL2RenderingContext !== 'undefined' &&
        rawCtx instanceof WebGL2RenderingContext
      ) {
        this.gl = rawCtx;
        this.rendererBackend = 'WebGL2';
        try {
          this.timerExt = rawCtx.getExtension(
            'EXT_disjoint_timer_query_webgl2'
          ) as ExtDisjointTimerQueryWebGL2 | null;
        } catch {
          this.timerExt = null;
        }
      } else {
        this.gl = null;
        this.timerExt = null;
        this.rendererBackend = backend?.isWebGLBackend ? 'WebGL2' : 'WebGL';
      }
    }

    this.applyPixelRatio(renderer, this.currentPixelRatio);
    this.forceEmitNext = true;
  }

  public setAdapterMetadata(meta: GpuAdapterMetadata): void {
    if (meta.activeGpuName !== undefined) this.activeGpuName = meta.activeGpuName;
    if (meta.activeSelectionId !== undefined) this.activeSelectionId = meta.activeSelectionId;
    if (meta.resolvedOptionId !== undefined) this.resolvedOptionId = meta.resolvedOptionId;
    if (meta.isDiscreteGpu !== undefined) this.isDiscreteGpu = meta.isDiscreteGpu;
    if (meta.availableGpus !== undefined) this.availableGpus = meta.availableGpus;
    if (meta.bestGpuName !== undefined) this.bestGpuName = meta.bestGpuName;
    if (meta.rendererBackend !== undefined) this.rendererBackend = meta.rendererBackend;
    this.forceEmitNext = true;
  }

  public setQualityMode(mode: GpuQualityMode, renderer?: RendererLike): void {
    if (renderer && this.renderer !== renderer) {
      this.attachRenderer(renderer);
    }

    this.qualityMode = mode;
    this.currentPixelRatio = this.getTargetPixelRatioForMode(mode);
    this.forceEmitNext = true;

    const activeRenderer = renderer ?? this.renderer;
    if (activeRenderer) {
      this.applyPixelRatio(activeRenderer, this.currentPixelRatio);
    }
  }

  public getQualityMode(): GpuQualityMode {
    return this.qualityMode;
  }

  public setMaxFps(fps: MaxFrameRate): void {
    if (this.maxFps !== fps) {
      this.maxFps = fps;
      this.ewmaFrameMs = 1000 / fps;
    }
    this.forceEmitNext = true;
  }

  public getMaxFps(): MaxFrameRate {
    return this.maxFps;
  }

  public getPixelRatio(): number {
    return this.currentPixelRatio;
  }

  public setWebGpuComputeAvailable(available: boolean): void {
    if (this.webgpuComputeAvailable !== available) {
      this.webgpuComputeAvailable = available;
      this.forceEmitNext = true;
    }
  }

  public beginFrame(now: number): void {
    if (this.disposed) return;

    if (this.lastFrameBeginMs > 0) {
      const interval = now - this.lastFrameBeginMs;
      // Ignore tab-sleep / pause gaps (> 250 ms) while cleanly tracking 15/30/60 FPS caps
      if (interval > 0.5 && interval < 250) {
        this.ewmaFrameMs = this.ewmaFrameMs * 0.85 + interval * 0.15;
      }
    }

    this.lastFrameBeginMs = now;
    this.frameStartMs = now;
  }

  /**
   * Starts a non-blocking WebGL2 hardware GPU timer query right before `renderer.render()`.
   * Safely no-ops on native WebGPU backends.
   */
  public beginGpuTimer(renderer?: RendererLike): void {
    if (this.disposed) return;
    if (renderer && this.renderer !== renderer) {
      this.attachRenderer(renderer);
    }

    this.pollGpuQueries();

    if (
      !this.gl ||
      !this.timerExt ||
      this.activeQuery !== null ||
      this.queryQueue.length >= MAX_INFLIGHT_GPU_QUERIES
    ) {
      return;
    }

    try {
      const query = this.gl.createQuery();
      if (query) {
        this.gl.beginQuery(this.timerExt.TIME_ELAPSED_EXT, query);
        this.activeQuery = query;
      }
    } catch {
      this.activeQuery = null;
    }
  }

  /**
   * Ends the active WebGL2 hardware GPU timer query immediately after `renderer.render()`.
   * Safely no-ops on native WebGPU backends.
   */
  public endGpuTimer(renderer?: RendererLike): void {
    if (this.disposed) return;
    if (renderer && this.renderer !== renderer) {
      this.attachRenderer(renderer);
    }

    if (!this.gl || !this.timerExt || !this.activeQuery) {
      return;
    }

    try {
      this.gl.endQuery(this.timerExt.TIME_ELAPSED_EXT);
      this.queryQueue.push(this.activeQuery);
    } catch {
      try {
        this.gl.deleteQuery(this.activeQuery);
      } catch {
        // Ignore context loss errors
      }
    } finally {
      this.activeQuery = null;
    }
  }

  /**
   * Completes frame timing, enforces the selected quality tier pixel ratio,
   * polls completed GPU timer queries, and returns a throttled (~3 Hz)
   * `GpuPerfStats` snapshot or `null`.
   */
  public endFrame(now: number, renderer: RendererLike): GpuPerfStats | null {
    if (this.disposed) return null;

    if (this.renderer !== renderer) {
      this.attachRenderer(renderer);
    }

    const cpuMs = this.frameStartMs > 0 ? Math.max(0, now - this.frameStartMs) : 0;
    if (cpuMs < 250) {
      this.ewmaCpuMs = this.ewmaCpuMs * 0.85 + cpuMs * 0.15;
    }

    // Drain any ready WebGL2 hardware GPU queries without stalling the pipeline
    this.pollGpuQueries();

    // Enforce exact target pixel ratio for the selected quality tier
    const targetRatio = this.getTargetPixelRatioForMode(this.qualityMode);
    this.currentPixelRatio = targetRatio;
    this.applyPixelRatio(renderer, targetRatio);

    const shouldEmit =
      this.forceEmitNext ||
      this.lastEmitMs === 0 ||
      now - this.lastEmitMs >= STATS_EMIT_INTERVAL_MS;

    if (!shouldEmit) {
      return null;
    }

    this.lastEmitMs = now;
    this.forceEmitNext = false;

    const fps = this.ewmaFrameMs > 0.1 ? Math.min(240, 1000 / this.ewmaFrameMs) : this.maxFps;
    const renderInfo = renderer.info.render;
    const drawCalls =
      typeof renderInfo.drawCalls === 'number' ? renderInfo.drawCalls : renderInfo.calls;

    return {
      fps: Math.round(fps),
      cpuFrameMs: Number(this.ewmaCpuMs.toFixed(2)),
      gpuFrameMs: this.ewmaGpuMs !== null ? Number(this.ewmaGpuMs.toFixed(2)) : null,
      drawCalls,
      triangles: Math.round(renderInfo.triangles),
      pixelRatio: Number(this.currentPixelRatio.toFixed(2)),
      qualityMode: this.qualityMode,
      maxFps: this.maxFps,
      rendererBackend: this.rendererBackend,
      webgpuComputeAvailable: this.webgpuComputeAvailable,
      activeGpuName: this.activeGpuName,
      activeSelectionId: this.activeSelectionId,
      resolvedOptionId: this.resolvedOptionId,
      isDiscreteGpu: this.isDiscreteGpu,
      availableGpus: this.availableGpus,
      bestGpuName: this.bestGpuName,
    };
  }

  private applyPixelRatio(renderer: RendererLike, ratio: number): void {
    if (Math.abs(ratio - this.appliedPixelRatio) <= 0.005) {
      return;
    }
    this.appliedPixelRatio = ratio;
    renderer.setPixelRatio(ratio);
  }

  private pollGpuQueries(): void {
    if (!this.gl || !this.timerExt || this.queryQueue.length === 0) {
      return;
    }

    const gl = this.gl;
    const ext = this.timerExt;

    try {
      while (this.queryQueue.length > 0) {
        const oldest = this.queryQueue[0];
        const available = Boolean(gl.getQueryParameter(oldest, gl.QUERY_RESULT_AVAILABLE));
        const disjoint = Boolean(gl.getParameter(ext.GPU_DISJOINT_EXT));

        if (disjoint) {
          for (const q of this.queryQueue) {
            gl.deleteQuery(q);
          }
          this.queryQueue.length = 0;
          break;
        }

        if (!available) {
          break;
        }

        this.queryQueue.shift();
        const elapsedNs = Number(gl.getQueryParameter(oldest, gl.QUERY_RESULT));
        gl.deleteQuery(oldest);

        const elapsedMs = elapsedNs / 1_000_000;
        if (Number.isFinite(elapsedMs) && elapsedMs >= 0 && elapsedMs < 500) {
          this.ewmaGpuMs =
            this.ewmaGpuMs === null ? elapsedMs : this.ewmaGpuMs * 0.8 + elapsedMs * 0.2;
        }
      }
    } catch {
      this.queryQueue.length = 0;
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.cleanupGpuQueries();
    this.gl = null;
    this.timerExt = null;
    this.renderer = null;
  }
}
