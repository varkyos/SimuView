import { evaluateTflnFarFieldGrid } from '../../physics/tflnOpa4x4';
import type { OpticalParams, OpticalTelemetry } from '../../types/optics';

const GRID_SIZE = 64;
const PIXEL_COUNT = GRID_SIZE * GRID_SIZE;
const BYTE_LENGTH = PIXEL_COUNT * 4;

const AZIMUTH_SPAN_DEG = 100.0; // [-50°, +50°]
const ELEVATION_SPAN_DEG = 80.0; // [-40°, +40°]
const DEG_TO_RAD = Math.PI / 180.0;

// Lightweight local WebGPU interfaces (zero @webgpu/types dependency)
interface GpuBufferLike {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface GpuComputePassEncoderLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassEncoderLike;
  copyBufferToBuffer(
    source: GpuBufferLike,
    sourceOffset: number,
    destination: GpuBufferLike,
    destinationOffset: number,
    size: number
  ): void;
  finish(): unknown;
}

interface GpuQueueLike {
  writeBuffer(buffer: GpuBufferLike, bufferOffset: number, data: ArrayBufferView): void;
  submit(commandBuffers: unknown[]): void;
}

interface GpuDeviceLike {
  queue: GpuQueueLike;
  lost: Promise<unknown>;
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): { getBindGroupLayout(index: number): unknown };
  createBuffer(desc: { size: number; usage: number }): GpuBufferLike;
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: GpuBufferLike } }>;
  }): unknown;
  createCommandEncoder(): GpuCommandEncoderLike;
  destroy(): void;
}

interface GpuAdapterLike {
  requestDevice(): Promise<GpuDeviceLike | null>;
}

interface GpuNavigatorLike {
  gpu?: {
    requestAdapter(options?: {
      powerPreference?: 'high-performance' | 'low-power';
    }): Promise<GpuAdapterLike | null>;
  };
}

// Standard WebGPU GPUBufferUsage & GPUMapMode bitflags
const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;
const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
const GPU_BUFFER_USAGE_UNIFORM = 0x0040;
const GPU_BUFFER_USAGE_STORAGE = 0x0080;
const GPU_MAP_MODE_READ = 0x0001;

const FAR_FIELD_WGSL = /* wgsl */ `
struct FarFieldParams {
  nZ: f32,
  nY: f32,
  pitchUm: f32,
  wavelengthUm: f32,
  phaseStepZ: f32,
  phaseStepY: f32,
  is2D: f32,
  powerNorm: f32,
}

@group(0) @binding(0) var<uniform> params: FarFieldParams;
@group(0) @binding(1) var<storage, read_write> outPixels: array<u32>;

fn af1d(n: f32, psi: f32) -> f32 {
  let halfPsi = psi * 0.5;
  let denom = sin(halfPsi);
  if (abs(denom) < 0.0001) {
    return 1.0;
  }
  return abs(sin(n * halfPsi) / (n * denom));
}

fn evalFarFieldIntensity(thetaZDeg: f32, thetaYDeg: f32, twoPiDoverLambda: f32) -> f32 {
  let deg2rad = 0.01745329252;
  let thetaZ = thetaZDeg * deg2rad;
  let thetaY = thetaYDeg * deg2rad;

  let psiZ = twoPiDoverLambda * sin(thetaZ) - params.phaseStepZ;
  let afZ = af1d(max(params.nZ, 1.0), psiZ);

  if (params.is2D > 0.5) {
    let psiY = twoPiDoverLambda * sin(thetaY) - params.phaseStepY;
    let afY = af1d(max(params.nY, 1.0), psiY);
    let elemEnv = max(cos(thetaZ), 0.0) * max(cos(thetaY), 0.0);
    let af = afZ * afY;
    return af * af * elemEnv;
  }

  // 1D Linear mode: gentle vertical single-slit diffraction envelope
  let vertEnv = exp(-thetaY * thetaY * 1.8);
  let elemEnv = max(cos(thetaZ), 0.0) * vertEnv;
  return afZ * afZ * elemEnv;
}

fn farFieldColormap(tIn: f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);

  let c0 = vec3<f32>(0.020, 0.031, 0.067); // Deep obsidian (#050811)
  let c1 = vec3<f32>(0.298, 0.114, 0.584); // Electric violet
  let c2 = vec3<f32>(1.000, 0.169, 0.478); // Rich IR magenta (#ff2b7a)
  let c3 = vec3<f32>(1.000, 0.478, 0.239); // Coral-orange
  let c4 = vec3<f32>(1.000, 0.965, 0.863); // Incandescent white-gold peak

  if (t < 0.26) {
    return mix(c0, c1, t / 0.26);
  }
  if (t < 0.56) {
    return mix(c1, c2, (t - 0.26) / 0.30);
  }
  if (t < 0.82) {
    return mix(c2, c3, (t - 0.56) / 0.26);
  }
  return mix(c3, c4, (t - 0.82) / 0.18);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= 64u || gid.y >= 64u) {
    return;
  }

  let u = (f32(gid.x) + 0.5) / 64.0;
  let v = (f32(gid.y) + 0.5) / 64.0;

  let thetaZDeg = (u - 0.5) * 100.0; // [-50°, +50°]
  let thetaYDeg = (0.5 - v) * 80.0;  // [+40° top, -40° bottom]

  let twoPiDoverLambda = 6.28318530718 * (params.pitchUm / max(params.wavelengthUm, 0.5));
  let stepZ = 100.0 / 64.0;
  let stepY = 80.0 / 64.0;

  // 4-sample sub-pixel evaluation prevents aliasing/vanishing of narrow N=64 lobes
  var s0: f32 = 0.0;
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  var s3: f32 = 0.0;

  if (params.is2D > 0.5) {
    s0 = evalFarFieldIntensity(thetaZDeg - stepZ * 0.25, thetaYDeg - stepY * 0.25, twoPiDoverLambda);
    s1 = evalFarFieldIntensity(thetaZDeg + stepZ * 0.25, thetaYDeg - stepY * 0.25, twoPiDoverLambda);
    s2 = evalFarFieldIntensity(thetaZDeg - stepZ * 0.25, thetaYDeg + stepY * 0.25, twoPiDoverLambda);
    s3 = evalFarFieldIntensity(thetaZDeg + stepZ * 0.25, thetaYDeg + stepY * 0.25, twoPiDoverLambda);
  } else {
    s0 = evalFarFieldIntensity(thetaZDeg - stepZ * 0.375, thetaYDeg, twoPiDoverLambda);
    s1 = evalFarFieldIntensity(thetaZDeg - stepZ * 0.125, thetaYDeg, twoPiDoverLambda);
    s2 = evalFarFieldIntensity(thetaZDeg + stepZ * 0.125, thetaYDeg, twoPiDoverLambda);
    s3 = evalFarFieldIntensity(thetaZDeg + stepZ * 0.375, thetaYDeg, twoPiDoverLambda);
  }

  let peakSample = max(max(s0, s1), max(s2, s3));
  let avgSample = (s0 + s1 + s2 + s3) * 0.25;
  let afIntensity = peakSample * 0.65 + avgSample * 0.35;

  let scaled = clamp(afIntensity * params.powerNorm, 0.0, 1.35);
  let perceptual = select(0.0, pow(max(scaled, 0.000001), 0.42), scaled > 0.000001);

  var rgb = farFieldColormap(perceptual);

  // Subtle 0° central crosshair lines
  if (abs(thetaZDeg) < 0.72 || abs(thetaYDeg) < 0.62) {
    rgb = mix(rgb, vec3<f32>(0.45, 0.62, 0.82), 0.20);
  }

  // Crisp polar angular reticle rings at 15°, 30°, and 45°
  let rDeg = sqrt(thetaZDeg * thetaZDeg + thetaYDeg * thetaYDeg);
  let ringDist = min(abs(rDeg - 15.0), min(abs(rDeg - 30.0), abs(rDeg - 45.0)));
  if (ringDist < 0.82) {
    let ringAlpha = (1.0 - ringDist / 0.82) * 0.28;
    rgb = mix(rgb, vec3<f32>(0.38, 0.74, 0.94), ringAlpha);
  }

  let r8 = u32(clamp(rgb.r * 255.0 + 0.5, 0.0, 255.0));
  let g8 = u32(clamp(rgb.g * 255.0 + 0.5, 0.0, 255.0));
  let b8 = u32(clamp(rgb.b * 255.0 + 0.5, 0.0, 255.0));
  let a8 = 255u;

  outPixels[gid.y * 64u + gid.x] = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
}
`;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function af1dCpu(n: number, psi: number): number {
  const halfPsi = psi * 0.5;
  const denom = Math.sin(halfPsi);
  if (Math.abs(denom) < 0.0001) {
    return 1.0;
  }
  return Math.abs(Math.sin(n * halfPsi) / (n * denom));
}

function evalFarFieldCpu(
  thetaZDeg: number,
  thetaYDeg: number,
  nZ: number,
  nY: number,
  twoPiDoverLambda: number,
  phaseStepZ: number,
  phaseStepY: number,
  is2D: boolean
): number {
  const thetaZ = thetaZDeg * DEG_TO_RAD;
  const thetaY = thetaYDeg * DEG_TO_RAD;

  const psiZ = twoPiDoverLambda * Math.sin(thetaZ) - phaseStepZ;
  const afZ = af1dCpu(nZ, psiZ);

  if (is2D) {
    const psiY = twoPiDoverLambda * Math.sin(thetaY) - phaseStepY;
    const afY = af1dCpu(nY, psiY);
    const elemEnv = Math.max(Math.cos(thetaZ), 0) * Math.max(Math.cos(thetaY), 0);
    const af = afZ * afY;
    return af * af * elemEnv;
  }

  const vertEnv = Math.exp(-thetaY * thetaY * 1.8);
  const elemEnv = Math.max(Math.cos(thetaZ), 0) * vertEnv;
  return afZ * afZ * elemEnv;
}

function writeFarFieldColormap(tIn: number, outRgb: [number, number, number]): void {
  const t = clamp(tIn, 0, 1);

  let r: number;
  let g: number;
  let b: number;

  if (t < 0.26) {
    const f = t / 0.26;
    r = 0.020 + (0.298 - 0.020) * f;
    g = 0.031 + (0.114 - 0.031) * f;
    b = 0.067 + (0.584 - 0.067) * f;
  } else if (t < 0.56) {
    const f = (t - 0.26) / 0.30;
    r = 0.298 + (1.000 - 0.298) * f;
    g = 0.114 + (0.169 - 0.114) * f;
    b = 0.584 + (0.478 - 0.584) * f;
  } else if (t < 0.82) {
    const f = (t - 0.56) / 0.26;
    r = 1.000;
    g = 0.169 + (0.478 - 0.169) * f;
    b = 0.478 + (0.239 - 0.478) * f;
  } else {
    const f = (t - 0.82) / 0.18;
    r = 1.000;
    g = 0.478 + (0.965 - 0.478) * f;
    b = 0.239 + (0.863 - 0.239) * f;
  }

  outRgb[0] = r;
  outRgb[1] = g;
  outRgb[2] = b;
}

/**
 * Pure Theoretical 2D Optical Phased Array Far-Field Intensity Compute Engine.
 * Runs a native WebGPU WGSL `@compute @workgroup_size(8, 8)` shader when available
 * with a zero-allocation `Uint8ClampedArray` CPU fallback evaluating the exact
 * analytical `|AF(θ_z, θ_y)|²` radiation map across azimuth `[-50°, +50°]` and
 * elevation `[-40°, +40°]`.
 */
export class FarFieldComputeEngine {
  private readonly uniformScratch = new Float32Array(8);
  private readonly pendingUniforms = new Float32Array(8);
  private readonly cpuPixels = new Uint8ClampedArray(BYTE_LENGTH);
  private readonly rgbScratch: [number, number, number] = [0, 0, 0];

  private imageData: ImageData | null = null;
  private webgpuReady = false;
  private disposed = false;
  private powerPreference: 'high-performance' | 'low-power';
  private initEpoch = 0;

  // WebGPU resources
  private device: GpuDeviceLike | null = null;
  private pipeline: { getBindGroupLayout(index: number): unknown } | null = null;
  private bindGroup: unknown = null;
  private uniformBuffer: GpuBufferLike | null = null;
  private outputBuffer: GpuBufferLike | null = null;
  private readbackBuffer: GpuBufferLike | null = null;

  // Async dispatch coalescing state
  private dispatchInFlight = false;
  private hasPendingDispatch = false;
  private lastCtx: CanvasRenderingContext2D | null = null;
  private hasLastParams = false;

  constructor(powerPreference: 'high-performance' | 'low-power' = 'high-performance') {
    this.powerPreference = powerPreference;
    void this.initWebGpu(++this.initEpoch);
  }

  public setPowerPreference(pref: 'high-performance' | 'low-power'): void {
    if (this.disposed || this.powerPreference === pref) return;
    this.powerPreference = pref;
    const epoch = ++this.initEpoch;
    this.releaseWebGpuResources();
    void this.initWebGpu(epoch);
  }

  private releaseWebGpuResources(): void {
    this.webgpuReady = false;
    this.dispatchInFlight = false;

    try {
      this.uniformBuffer?.destroy();
    } catch {
      // Ignore destroy errors
    }
    try {
      this.outputBuffer?.destroy();
    } catch {
      // Ignore destroy errors
    }
    try {
      this.readbackBuffer?.destroy();
    } catch {
      // Ignore destroy errors
    }
    try {
      this.device?.destroy();
    } catch {
      // Ignore destroy errors
    }

    this.uniformBuffer = null;
    this.outputBuffer = null;
    this.readbackBuffer = null;
    this.bindGroup = null;
    this.pipeline = null;
    this.device = null;
  }

  private async initWebGpu(epoch: number): Promise<void> {
    if (typeof navigator === 'undefined') return;
    const gpuApi = (navigator as unknown as GpuNavigatorLike).gpu;
    if (!gpuApi) return;

    try {
      const adapter = await gpuApi.requestAdapter({ powerPreference: this.powerPreference });
      if (!adapter || this.disposed || epoch !== this.initEpoch) return;

      const device = await adapter.requestDevice();
      if (!device || this.disposed || epoch !== this.initEpoch) {
        device?.destroy();
        return;
      }

      const shaderModule = device.createShaderModule({ code: FAR_FIELD_WGSL });
      const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: {
          module: shaderModule,
          entryPoint: 'main',
        },
      });

      const uniformBuffer = device.createBuffer({
        size: 32, // 8 × f32
        usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
      });

      const outputBuffer = device.createBuffer({
        size: BYTE_LENGTH,
        usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC,
      });

      const readbackBuffer = device.createBuffer({
        size: BYTE_LENGTH,
        usage: GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_MAP_READ,
      });

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: { buffer: outputBuffer } },
        ],
      });

      if (this.disposed || epoch !== this.initEpoch) {
        uniformBuffer.destroy();
        outputBuffer.destroy();
        readbackBuffer.destroy();
        device.destroy();
        return;
      }

      this.device = device;
      this.pipeline = pipeline;
      this.uniformBuffer = uniformBuffer;
      this.outputBuffer = outputBuffer;
      this.readbackBuffer = readbackBuffer;
      this.bindGroup = bindGroup;
      this.webgpuReady = true;

      void device.lost.then(() => {
        if (!this.disposed && epoch === this.initEpoch) {
          this.webgpuReady = false;
        }
      });

      if (this.lastCtx && this.hasLastParams && !this.dispatchInFlight) {
        this.pendingUniforms.set(this.uniformScratch);
        void this.dispatchWebGpu(this.lastCtx, this.pendingUniforms);
      }
    } catch {
      if (epoch === this.initEpoch) {
        this.webgpuReady = false;
      }
    }
  }

  public isWebGpuActive(): boolean {
    return this.webgpuReady && !this.disposed;
  }

  public renderToCanvas(
    ctx: CanvasRenderingContext2D,
    params: OpticalParams,
    telemetry: OpticalTelemetry
  ): void {
    if (this.disposed) return;

    this.packUniforms(params, telemetry, this.uniformScratch);
    this.lastCtx = ctx;
    this.hasLastParams = true;

    if (telemetry.opa.tfln) {
      this.renderTflnCpu(telemetry.opa.tfln, params.wavelengthNm, this.uniformScratch[7], this.cpuPixels);
      this.blitToCanvas(ctx, this.cpuPixels);
      return;
    }

    if (
      this.webgpuReady &&
      this.device &&
      this.pipeline &&
      this.uniformBuffer &&
      this.readbackBuffer
    ) {
      if (this.dispatchInFlight) {
        this.pendingUniforms.set(this.uniformScratch);
        this.hasPendingDispatch = true;
        return;
      }

      this.pendingUniforms.set(this.uniformScratch);
      void this.dispatchWebGpu(ctx, this.pendingUniforms);
      return;
    }

    // Immediate zero-allocation CPU fallback
    this.computeCpuFallback(this.uniformScratch, this.cpuPixels);
    this.blitToCanvas(ctx, this.cpuPixels);
  }

  private renderTflnCpu(
    tfln: NonNullable<OpticalTelemetry['opa']['tfln']>,
    wavelengthNm: number,
    powerNorm: number,
    out: Uint8ClampedArray
  ): void {
    const grid = evaluateTflnFarFieldGrid(
      tfln,
      wavelengthNm,
      AZIMUTH_SPAN_DEG,
      ELEVATION_SPAN_DEG,
      GRID_SIZE,
      GRID_SIZE
    );
    const rgb = this.rgbScratch;
    let offset = 0;

    for (let py = 0; py < GRID_SIZE; py++) {
      const thetaYDeg = (0.5 - (py + 0.5) / GRID_SIZE) * ELEVATION_SPAN_DEG;
      const thetaY2 = thetaYDeg * thetaYDeg;
      const onHorizAxis = Math.abs(thetaYDeg) < 0.62;

      for (let px = 0; px < GRID_SIZE; px++) {
        const thetaZDeg = ((px + 0.5) / GRID_SIZE - 0.5) * AZIMUTH_SPAN_DEG;
        const scaled = clamp(grid[py * GRID_SIZE + px] * powerNorm, 0.0, 1.35);
        const perceptual = scaled > 0.000001 ? Math.pow(scaled, 0.42) : 0.0;
        writeFarFieldColormap(perceptual, rgb);

        if (onHorizAxis || Math.abs(thetaZDeg) < 0.72) {
          rgb[0] = rgb[0] * 0.80 + 0.45 * 0.20;
          rgb[1] = rgb[1] * 0.80 + 0.62 * 0.20;
          rgb[2] = rgb[2] * 0.80 + 0.82 * 0.20;
        }

        const rDeg = Math.sqrt(thetaZDeg * thetaZDeg + thetaY2);
        const ringDist = Math.min(
          Math.abs(rDeg - 15.0),
          Math.min(Math.abs(rDeg - 30.0), Math.abs(rDeg - 45.0))
        );
        if (ringDist < 0.82) {
          const a = (1.0 - ringDist / 0.82) * 0.28;
          const invA = 1.0 - a;
          rgb[0] = rgb[0] * invA + 0.38 * a;
          rgb[1] = rgb[1] * invA + 0.74 * a;
          rgb[2] = rgb[2] * invA + 0.94 * a;
        }

        out[offset++] = clamp(Math.round(rgb[0] * 255), 0, 255);
        out[offset++] = clamp(Math.round(rgb[1] * 255), 0, 255);
        out[offset++] = clamp(Math.round(rgb[2] * 255), 0, 255);
        out[offset++] = 255;
      }
    }
  }

  private packUniforms(
    params: OpticalParams,
    telemetry: OpticalTelemetry,
    target: Float32Array
  ): void {
    const opa = telemetry.opa;
    const is2D = params.opaTopology === '2d' ? 1.0 : 0.0;
    const rawPower =
      (Math.max(params.laserPowerMw, 0) / 10.0) * Math.max(telemetry.polarizerTransmission, 0);
    const powerNorm = rawPower > 0 ? clamp(Math.pow(rawPower, 0.45), 0.0, 1.25) : 0.0;

    target[0] = Math.max(opa.effectiveCountZ, 1);
    target[1] = Math.max(opa.effectiveCountY, 1);
    target[2] = Math.max(params.emitterPitchUm, 0.2);
    target[3] = Math.max(params.wavelengthNm * 0.001, 0.5);
    target[4] = opa.phaseStepZRad;
    target[5] = opa.phaseStepYRad;
    target[6] = is2D;
    target[7] = powerNorm;
  }

  private async dispatchWebGpu(
    ctx: CanvasRenderingContext2D,
    uniforms: Float32Array
  ): Promise<void> {
    if (
      this.disposed ||
      !this.webgpuReady ||
      !this.device ||
      !this.pipeline ||
      !this.bindGroup ||
      !this.uniformBuffer ||
      !this.outputBuffer ||
      !this.readbackBuffer
    ) {
      return;
    }

    this.dispatchInFlight = true;
    const device = this.device;
    const readback = this.readbackBuffer;

    try {
      device.queue.writeBuffer(this.uniformBuffer, 0, uniforms);

      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(8, 8, 1);
      pass.end();

      encoder.copyBufferToBuffer(this.outputBuffer, 0, readback, 0, BYTE_LENGTH);
      device.queue.submit([encoder.finish()]);

      await readback.mapAsync(GPU_MAP_MODE_READ);

      if (!this.disposed) {
        const mapped = new Uint8ClampedArray(readback.getMappedRange());
        this.blitToCanvas(ctx, mapped);
      }

      readback.unmap();
    } catch {
      this.webgpuReady = false;
      if (!this.disposed) {
        this.computeCpuFallback(uniforms, this.cpuPixels);
        this.blitToCanvas(ctx, this.cpuPixels);
      }
    } finally {
      this.dispatchInFlight = false;

      if (!this.disposed && this.hasPendingDispatch && this.lastCtx) {
        this.hasPendingDispatch = false;
        if (this.webgpuReady) {
          void this.dispatchWebGpu(this.lastCtx, this.pendingUniforms);
        } else {
          this.computeCpuFallback(this.pendingUniforms, this.cpuPixels);
          this.blitToCanvas(this.lastCtx, this.cpuPixels);
        }
      }
    }
  }

  private computeCpuFallback(u: Float32Array, out: Uint8ClampedArray): void {
    const nZ = Math.max(u[0], 1.0);
    const nY = Math.max(u[1], 1.0);
    const pitchUm = u[2];
    const wavelengthUm = Math.max(u[3], 0.5);
    const phaseStepZ = u[4];
    const phaseStepY = u[5];
    const is2D = u[6] > 0.5;
    const powerNorm = u[7];

    const twoPiDoverLambda = 2.0 * Math.PI * (pitchUm / wavelengthUm);
    const stepZ = AZIMUTH_SPAN_DEG / GRID_SIZE;
    const stepY = ELEVATION_SPAN_DEG / GRID_SIZE;
    const rgb = this.rgbScratch;

    let offset = 0;

    for (let py = 0; py < GRID_SIZE; py++) {
      const thetaYDeg = (0.5 - (py + 0.5) / GRID_SIZE) * ELEVATION_SPAN_DEG;
      const thetaY2 = thetaYDeg * thetaYDeg;
      const onHorizAxis = Math.abs(thetaYDeg) < 0.62;

      for (let px = 0; px < GRID_SIZE; px++) {
        const thetaZDeg = ((px + 0.5) / GRID_SIZE - 0.5) * AZIMUTH_SPAN_DEG;

        let s0: number;
        let s1: number;
        let s2: number;
        let s3: number;

        if (is2D) {
          s0 = evalFarFieldCpu(
            thetaZDeg - stepZ * 0.25,
            thetaYDeg - stepY * 0.25,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            true
          );
          s1 = evalFarFieldCpu(
            thetaZDeg + stepZ * 0.25,
            thetaYDeg - stepY * 0.25,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            true
          );
          s2 = evalFarFieldCpu(
            thetaZDeg - stepZ * 0.25,
            thetaYDeg + stepY * 0.25,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            true
          );
          s3 = evalFarFieldCpu(
            thetaZDeg + stepZ * 0.25,
            thetaYDeg + stepY * 0.25,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            true
          );
        } else {
          s0 = evalFarFieldCpu(
            thetaZDeg - stepZ * 0.375,
            thetaYDeg,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            false
          );
          s1 = evalFarFieldCpu(
            thetaZDeg - stepZ * 0.125,
            thetaYDeg,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            false
          );
          s2 = evalFarFieldCpu(
            thetaZDeg + stepZ * 0.125,
            thetaYDeg,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            false
          );
          s3 = evalFarFieldCpu(
            thetaZDeg + stepZ * 0.375,
            thetaYDeg,
            nZ,
            nY,
            twoPiDoverLambda,
            phaseStepZ,
            phaseStepY,
            false
          );
        }

        const peakSample = Math.max(Math.max(s0, s1), Math.max(s2, s3));
        const avgSample = (s0 + s1 + s2 + s3) * 0.25;
        const afIntensity = peakSample * 0.65 + avgSample * 0.35;

        const scaled = clamp(afIntensity * powerNorm, 0.0, 1.35);
        const perceptual = scaled > 0.000001 ? Math.pow(scaled, 0.42) : 0.0;

        writeFarFieldColormap(perceptual, rgb);

        if (onHorizAxis || Math.abs(thetaZDeg) < 0.72) {
          rgb[0] = rgb[0] * 0.80 + 0.45 * 0.20;
          rgb[1] = rgb[1] * 0.80 + 0.62 * 0.20;
          rgb[2] = rgb[2] * 0.80 + 0.82 * 0.20;
        }

        const rDeg = Math.sqrt(thetaZDeg * thetaZDeg + thetaY2);
        const ringDist = Math.min(
          Math.abs(rDeg - 15.0),
          Math.min(Math.abs(rDeg - 30.0), Math.abs(rDeg - 45.0))
        );
        if (ringDist < 0.82) {
          const a = (1.0 - ringDist / 0.82) * 0.28;
          const invA = 1.0 - a;
          rgb[0] = rgb[0] * invA + 0.38 * a;
          rgb[1] = rgb[1] * invA + 0.74 * a;
          rgb[2] = rgb[2] * invA + 0.94 * a;
        }

        out[offset++] = clamp(Math.round(rgb[0] * 255), 0, 255);
        out[offset++] = clamp(Math.round(rgb[1] * 255), 0, 255);
        out[offset++] = clamp(Math.round(rgb[2] * 255), 0, 255);
        out[offset++] = 255;
      }
    }
  }

  private blitToCanvas(ctx: CanvasRenderingContext2D, pixels: Uint8ClampedArray): void {
    if (!this.imageData) {
      this.imageData = ctx.createImageData(GRID_SIZE, GRID_SIZE);
    }
    this.imageData.data.set(pixels);
    ctx.putImageData(this.imageData, 0, 0);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.initEpoch += 1;
    this.hasPendingDispatch = false;
    this.lastCtx = null;
    this.releaseWebGpuResources();
    this.imageData = null;
  }
}
