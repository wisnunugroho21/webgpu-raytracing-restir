import type { GpuProfiler } from './GpuProfiler';

/**
 * Collection of all viewport-dependent GPU textures and ReSTIR reservoir buffers.
 * Ping-pong pairs (`[0, 1]`) are indexed by `frameIndex % 2` so passes can read
 * previous-frame history while writing current-frame results without read/write hazards.
 */
export interface ViewportResources {
  readonly width: number;
  readonly height: number;
  readonly depthTexture: GPUTexture;
  readonly depthView: GPUTextureView;

  // Ping-pong G-Buffer (index = frameIndex % 2) for unbiased temporal inverse shifts
  readonly gbufferNormalRoughDepth: readonly [GPUTexture, GPUTexture];
  readonly gbufferNormalRoughDepthView: readonly [GPUTextureView, GPUTextureView];
  readonly gbufferAlbedoMetallic: readonly [GPUTexture, GPUTexture];
  readonly gbufferAlbedoMetallicView: readonly [GPUTextureView, GPUTextureView];
  readonly gbufferMotionMeta: GPUTexture;
  readonly gbufferMotionMetaView: GPUTextureView;
  readonly gbufferEmissive: GPUTexture;
  readonly gbufferEmissiveView: GPUTextureView;

  // Direct illumination & Demodulated ReSTIR PT indirect radiance targets
  readonly directLightTex: GPUTexture;
  readonly directLightView: GPUTextureView;
  readonly rawIndirectTex: GPUTexture;
  readonly rawIndirectView: GPUTextureView;

  // Ping-pong denoiser irradiance & moments
  readonly denoiseColor: readonly [GPUTexture, GPUTexture];
  readonly denoiseColorView: readonly [GPUTextureView, GPUTextureView];
  readonly denoiseMoments: readonly [GPUTexture, GPUTexture];
  readonly denoiseMomentsView: readonly [GPUTextureView, GPUTextureView];
  readonly atrousPingPong: readonly [GPUTexture, GPUTexture];
  readonly atrousPingPongView: readonly [GPUTextureView, GPUTextureView];

  // Progressive Reference Path Tracer ping-pong accumulation targets
  readonly referenceAccumTex: readonly [GPUTexture, GPUTexture];
  readonly referenceAccumView: readonly [GPUTextureView, GPUTextureView];

  // ReSTIR PT 64-byte PathReservoir ping-pong buffers (in-place temporal merge drops init buffer)
  readonly pathReservoirTemporalBuffers: readonly [GPUBuffer, GPUBuffer];
  readonly pathReservoirSpatialBuffers: readonly [GPUBuffer, GPUBuffer];
}

/**
 * Immutable per-frame context passed to each `RenderPassNode.execute()` invocation.
 */
export interface FramePassContext {
  readonly device: GPUDevice;
  readonly encoder: GPUCommandEncoder;
  readonly profiler: GpuProfiler;
  readonly resources: ViewportResources;
  readonly swapchainView: GPUTextureView;
  readonly frameIndex: number;
  readonly currPingPong: 0 | 1;
  readonly prevPingPong: 0 | 1;
}

/**
 * Contract implemented by every modular render or compute pass in the FrameGraph.
 */
export interface RenderPassNode {
  readonly name: string;
  execute(ctx: FramePassContext): void;
}

/** Packed byte size of `PathReservoir` in WGSL (4 x 16 bytes). */
const PATH_RESERVOIR_STRIDE_BYTES = 64;

/**
 * Lightweight declarative FrameGraph owning all viewport-sized ping-pong
 * textures and ReSTIR reservoir buffers, ensuring clean disposal on resize.
 */
export class FrameGraph {
  private readonly device: GPUDevice;
  private readonly profiler: GpuProfiler;
  private resources: ViewportResources | null = null;
  private passes: RenderPassNode[] = [];

  constructor(device: GPUDevice, profiler: GpuProfiler) {
    this.device = device;
    this.profiler = profiler;
  }

  /**
   * Registers the ordered sequence of passes executed on every frame.
   */
  public setPasses(passes: readonly RenderPassNode[]): void {
    this.passes = [...passes];
  }

  public get viewportResources(): ViewportResources | null {
    return this.resources;
  }

  /**
   * Ensures all viewport-sized textures and reservoir buffers match `(width, height)`.
   * Reallocates and destroys stale GPU resources only when dimensions actually change.
   *
   * @returns `true` if resources were recreated (signaling passes to refresh bind groups).
   */
  public ensureSize(width: number, height: number): boolean {
    const safeWidth = Math.max(1, Math.floor(width));
    const safeHeight = Math.max(1, Math.floor(height));

    if (
      this.resources &&
      this.resources.width === safeWidth &&
      this.resources.height === safeHeight
    ) {
      return false;
    }

    this.destroyResources();
    this.resources = this.allocateResources(safeWidth, safeHeight);
    return true;
  }

  /**
   * Encodes all registered passes into a single command buffer, resolves GPU
   * timestamps, submits to the device queue, and polls non-blocking profiler readbacks.
   */
  public executeFrame(swapchainView: GPUTextureView, frameIndex: number): void {
    if (!this.resources) {
      return;
    }

    const currPingPong = (frameIndex % 2) as 0 | 1;
    const prevPingPong = ((frameIndex + 1) % 2) as 0 | 1;

    this.profiler.beginFrame();
    const encoder = this.device.createCommandEncoder({
      label: `FrameGraph-Frame-${frameIndex}`,
    });

    const ctx: FramePassContext = {
      device: this.device,
      encoder,
      profiler: this.profiler,
      resources: this.resources,
      swapchainView,
      frameIndex,
      currPingPong,
      prevPingPong,
    };

    for (const pass of this.passes) {
      pass.execute(ctx);
    }

    this.profiler.resolveFrame(encoder);
    this.device.queue.submit([encoder.finish()]);
    this.profiler.pollReadbacks();
  }

  /**
   * Releases all viewport-scoped GPU textures and reservoir buffers.
   */
  public destroy(): void {
    this.destroyResources();
    this.passes = [];
  }

  private allocateResources(width: number, height: number): ViewportResources {
    const pixelCount = width * height;
    const reservoirByteSize = pixelCount * PATH_RESERVOIR_STRIDE_BYTES;

    const createColorTex = (
      label: string,
      format: GPUTextureFormat,
      extraUsage: GPUTextureUsageFlags = 0
    ): GPUTexture =>
      this.device.createTexture({
        label,
        size: { width, height },
        format,
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST |
          extraUsage,
      });

    const createRasterTex = (label: string, format: GPUTextureFormat): GPUTexture =>
      this.device.createTexture({
        label,
        size: { width, height },
        format,
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_SRC,
      });

    const depthTexture = this.device.createTexture({
      label: 'GBuffer-Depth32F',
      size: { width, height },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });

    const gbufferNorm0 = createRasterTex('GBuffer-NormalRoughDepth-0', 'rgba16float');
    const gbufferNorm1 = createRasterTex('GBuffer-NormalRoughDepth-1', 'rgba16float');
    const gbufferAlbedo0 = createRasterTex('GBuffer-AlbedoMetallic-0', 'rgba8unorm');
    const gbufferAlbedo1 = createRasterTex('GBuffer-AlbedoMetallic-1', 'rgba8unorm');
    const gbufferMotionMeta = createRasterTex('GBuffer-MotionMeta', 'rgba16float');
    const gbufferEmissive = createRasterTex('GBuffer-Emissive', 'rgba16float');

    const directLightTex = createColorTex('DirectLight-RGBA16F', 'rgba16float');
    const rawIndirectTex = createColorTex('RawIndirectPT-RGBA16F', 'rgba16float');

    const denoiseColor0 = createColorTex('DenoiseColor-0', 'rgba16float');
    const denoiseColor1 = createColorTex('DenoiseColor-1', 'rgba16float');
    const denoiseMoments0 = createColorTex('DenoiseMoments-0', 'rgba16float');
    const denoiseMoments1 = createColorTex('DenoiseMoments-1', 'rgba16float');
    const atrous0 = createColorTex('AtrousPingPong-0', 'rgba16float');
    const atrous1 = createColorTex('AtrousPingPong-1', 'rgba16float');
    const referenceAccum0 = createColorTex('ReferencePT-Accum-0', 'rgba32float');
    const referenceAccum1 = createColorTex('ReferencePT-Accum-1', 'rgba32float');

    const createReservoirBuf = (label: string): GPUBuffer =>
      this.device.createBuffer({
        label,
        size: reservoirByteSize,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC,
      });

    return {
      width,
      height,
      depthTexture,
      depthView: depthTexture.createView(),
      gbufferNormalRoughDepth: [gbufferNorm0, gbufferNorm1],
      gbufferNormalRoughDepthView: [gbufferNorm0.createView(), gbufferNorm1.createView()],
      gbufferAlbedoMetallic: [gbufferAlbedo0, gbufferAlbedo1],
      gbufferAlbedoMetallicView: [gbufferAlbedo0.createView(), gbufferAlbedo1.createView()],
      gbufferMotionMeta,
      gbufferMotionMetaView: gbufferMotionMeta.createView(),
      gbufferEmissive,
      gbufferEmissiveView: gbufferEmissive.createView(),
      directLightTex,
      directLightView: directLightTex.createView(),
      rawIndirectTex,
      rawIndirectView: rawIndirectTex.createView(),
      denoiseColor: [denoiseColor0, denoiseColor1],
      denoiseColorView: [denoiseColor0.createView(), denoiseColor1.createView()],
      denoiseMoments: [denoiseMoments0, denoiseMoments1],
      denoiseMomentsView: [denoiseMoments0.createView(), denoiseMoments1.createView()],
      atrousPingPong: [atrous0, atrous1],
      atrousPingPongView: [atrous0.createView(), atrous1.createView()],
      referenceAccumTex: [referenceAccum0, referenceAccum1],
      referenceAccumView: [referenceAccum0.createView(), referenceAccum1.createView()],
      pathReservoirTemporalBuffers: [
        createReservoirBuf('ReSTIR-PT-TemporalReservoirs-0'),
        createReservoirBuf('ReSTIR-PT-TemporalReservoirs-1'),
      ],
      pathReservoirSpatialBuffers: [
        createReservoirBuf('ReSTIR-PT-SpatialReservoirs-0'),
        createReservoirBuf('ReSTIR-PT-SpatialReservoirs-1'),
      ],
    };
  }

  private destroyResources(): void {
    const r = this.resources;
    if (!r) {
      return;
    }
    r.depthTexture.destroy();
    r.gbufferNormalRoughDepth[0].destroy();
    r.gbufferNormalRoughDepth[1].destroy();
    r.gbufferAlbedoMetallic[0].destroy();
    r.gbufferAlbedoMetallic[1].destroy();
    r.gbufferMotionMeta.destroy();
    r.gbufferEmissive.destroy();
    r.directLightTex.destroy();
    r.rawIndirectTex.destroy();
    r.denoiseColor[0].destroy();
    r.denoiseColor[1].destroy();
    r.denoiseMoments[0].destroy();
    r.denoiseMoments[1].destroy();
    r.atrousPingPong[0].destroy();
    r.atrousPingPong[1].destroy();
    r.referenceAccumTex[0].destroy();
    r.referenceAccumTex[1].destroy();
    r.pathReservoirTemporalBuffers[0].destroy();
    r.pathReservoirTemporalBuffers[1].destroy();
    r.pathReservoirSpatialBuffers[0].destroy();
    r.pathReservoirSpatialBuffers[1].destroy();
    this.resources = null;
  }
}
