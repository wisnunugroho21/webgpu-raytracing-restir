import type { GpuProfiler } from './GpuProfiler';

export const BLOOM_MIP_COUNT = 5;

export interface BloomMipLevel {
  readonly width: number;
  readonly height: number;
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
}

/**
 * Collection of all viewport-dependent GPU textures and ReSTIR PT reservoir buffers.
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

  // Split Demodulated Direct & Indirect (Diffuse + Specular/HitDist) targets
  readonly directDiffuseTex: GPUTexture;
  readonly directDiffuseView: GPUTextureView;
  readonly directSpecularTex: GPUTexture;
  readonly directSpecularView: GPUTextureView;
  readonly indirectDiffuseTex: GPUTexture;
  readonly indirectDiffuseView: GPUTextureView;
  readonly indirectSpecularTex: GPUTexture;
  readonly indirectSpecularView: GPUTextureView;

  // Dual-channel SVGF denoiser ping-pong buffers (Diffuse + Specular)
  readonly denoiseDiffColor: readonly [GPUTexture, GPUTexture];
  readonly denoiseDiffColorView: readonly [GPUTextureView, GPUTextureView];
  readonly denoiseDiffMoments: readonly [GPUTexture, GPUTexture];
  readonly denoiseDiffMomentsView: readonly [GPUTextureView, GPUTextureView];
  readonly denoiseSpecColor: readonly [GPUTexture, GPUTexture];
  readonly denoiseSpecColorView: readonly [GPUTextureView, GPUTextureView];
  readonly denoiseSpecMoments: readonly [GPUTexture, GPUTexture];
  readonly denoiseSpecMomentsView: readonly [GPUTextureView, GPUTextureView];
  readonly atrousDiffPingPong: readonly [GPUTexture, GPUTexture];
  readonly atrousDiffPingPongView: readonly [GPUTextureView, GPUTextureView];
  readonly atrousSpecPingPong: readonly [GPUTexture, GPUTexture];
  readonly atrousSpecPingPongView: readonly [GPUTextureView, GPUTextureView];

  // Remodulated linear HDR output -> TAA ping-pong -> 5-mip Bloom pyramid
  readonly hdrResolvedTex: GPUTexture;
  readonly hdrResolvedView: GPUTextureView;
  readonly taaHistoryTex: readonly [GPUTexture, GPUTexture];
  readonly taaHistoryView: readonly [GPUTextureView, GPUTextureView];
  readonly bloomMips: readonly BloomMipLevel[];
  readonly bloomUpMips: readonly BloomMipLevel[];

  // Progressive Reference Path Tracer ping-pong accumulation targets
  readonly referenceAccumTex: readonly [GPUTexture, GPUTexture];
  readonly referenceAccumView: readonly [GPUTextureView, GPUTextureView];

  // ReSTIR PT 64-byte PathReservoir ping-pong buffers & 2-Queue Wavefront Spatial buffers
  readonly pathReservoirTemporalBuffers: readonly [GPUBuffer, GPUBuffer];
  readonly pathReservoirSpatialBuffers: readonly [GPUBuffer, GPUBuffer];
  readonly spatialFastQueueTex: GPUTexture;
  readonly spatialFastQueueView: GPUTextureView;
  readonly spatialHeavyQueueTex: GPUTexture;
  readonly spatialHeavyQueueView: GPUTextureView;
  readonly spatialIndirectArgsBuffer: GPUBuffer;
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
 * textures, Bloom mip pyramid, and ReSTIR PT reservoir buffers.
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

  public setPasses(passes: readonly RenderPassNode[]): void {
    this.passes = [...passes];
  }

  public get viewportResources(): ViewportResources | null {
    return this.resources;
  }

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
      w = width,
      h = height
    ): GPUTexture =>
      this.device.createTexture({
        label,
        size: { width: w, height: h },
        format,
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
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

    const directDiffuseTex = createColorTex('DirectDiffuse-RGBA16F', 'rgba16float');
    const directSpecularTex = createColorTex('DirectSpecular-RGBA16F', 'rgba16float');
    const indirectDiffuseTex = createColorTex('IndirectDiffuse-RGBA16F', 'rgba16float');
    const indirectSpecularTex = createColorTex('IndirectSpecular-RGBA16F', 'rgba16float');

    const denoiseDiffColor0 = createColorTex('DenoiseDiffColor-0', 'rgba16float');
    const denoiseDiffColor1 = createColorTex('DenoiseDiffColor-1', 'rgba16float');
    const denoiseDiffMoments0 = createColorTex('DenoiseDiffMoments-0', 'rgba16float');
    const denoiseDiffMoments1 = createColorTex('DenoiseDiffMoments-1', 'rgba16float');

    const denoiseSpecColor0 = createColorTex('DenoiseSpecColor-0', 'rgba16float');
    const denoiseSpecColor1 = createColorTex('DenoiseSpecColor-1', 'rgba16float');
    const denoiseSpecMoments0 = createColorTex('DenoiseSpecMoments-0', 'rgba16float');
    const denoiseSpecMoments1 = createColorTex('DenoiseSpecMoments-1', 'rgba16float');

    const atrousDiff0 = createColorTex('AtrousDiff-0', 'rgba16float');
    const atrousDiff1 = createColorTex('AtrousDiff-1', 'rgba16float');
    const atrousSpec0 = createColorTex('AtrousSpec-0', 'rgba16float');
    const atrousSpec1 = createColorTex('AtrousSpec-1', 'rgba16float');

    const hdrResolvedTex = createColorTex('HdrResolved-RGBA16F', 'rgba16float');
    const taaHistory0 = createColorTex('TaaHistory-0', 'rgba16float');
    const taaHistory1 = createColorTex('TaaHistory-1', 'rgba16float');

    const bloomMips: BloomMipLevel[] = [];
    const bloomUpMips: BloomMipLevel[] = [];
    let bw = Math.max(2, Math.floor(width / 2));
    let bh = Math.max(2, Math.floor(height / 2));
    for (let i = 0; i < BLOOM_MIP_COUNT; i++) {
      const tex = createColorTex(`BloomDownMip-${i}-${bw}x${bh}`, 'rgba16float', bw, bh);
      bloomMips.push({
        width: bw,
        height: bh,
        texture: tex,
        view: tex.createView(),
      });
      if (i < BLOOM_MIP_COUNT - 1) {
        const upTex = createColorTex(`BloomUpMip-${i}-${bw}x${bh}`, 'rgba16float', bw, bh);
        bloomUpMips.push({
          width: bw,
          height: bh,
          texture: upTex,
          view: upTex.createView(),
        });
      }
      bw = Math.max(2, Math.floor(bw / 2));
      bh = Math.max(2, Math.floor(bh / 2));
    }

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

    const spatialFastQueueTex = this.device.createTexture({
      label: 'ReSTIR-PT-SpatialFastQueue-R32U',
      size: { width, height },
      format: 'r32uint',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const spatialHeavyQueueTex = this.device.createTexture({
      label: 'ReSTIR-PT-SpatialHeavyQueue-R32U',
      size: { width, height },
      format: 'r32uint',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const spatialIndirectArgsBuffer = this.device.createBuffer({
      label: 'ReSTIR-PT-SpatialIndirectArgs',
      size: 32, // 2 x (wgX, wgY, wgZ, count)
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST,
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
      directDiffuseTex,
      directDiffuseView: directDiffuseTex.createView(),
      directSpecularTex,
      directSpecularView: directSpecularTex.createView(),
      indirectDiffuseTex,
      indirectDiffuseView: indirectDiffuseTex.createView(),
      indirectSpecularTex,
      indirectSpecularView: indirectSpecularTex.createView(),
      denoiseDiffColor: [denoiseDiffColor0, denoiseDiffColor1],
      denoiseDiffColorView: [denoiseDiffColor0.createView(), denoiseDiffColor1.createView()],
      denoiseDiffMoments: [denoiseDiffMoments0, denoiseDiffMoments1],
      denoiseDiffMomentsView: [denoiseDiffMoments0.createView(), denoiseDiffMoments1.createView()],
      denoiseSpecColor: [denoiseSpecColor0, denoiseSpecColor1],
      denoiseSpecColorView: [denoiseSpecColor0.createView(), denoiseSpecColor1.createView()],
      denoiseSpecMoments: [denoiseSpecMoments0, denoiseSpecMoments1],
      denoiseSpecMomentsView: [denoiseSpecMoments0.createView(), denoiseSpecMoments1.createView()],
      atrousDiffPingPong: [atrousDiff0, atrousDiff1],
      atrousDiffPingPongView: [atrousDiff0.createView(), atrousDiff1.createView()],
      atrousSpecPingPong: [atrousSpec0, atrousSpec1],
      atrousSpecPingPongView: [atrousSpec0.createView(), atrousSpec1.createView()],
      hdrResolvedTex,
      hdrResolvedView: hdrResolvedTex.createView(),
      taaHistoryTex: [taaHistory0, taaHistory1],
      taaHistoryView: [taaHistory0.createView(), taaHistory1.createView()],
      bloomMips,
      bloomUpMips,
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
      spatialFastQueueTex,
      spatialFastQueueView: spatialFastQueueTex.createView(),
      spatialHeavyQueueTex,
      spatialHeavyQueueView: spatialHeavyQueueTex.createView(),
      spatialIndirectArgsBuffer,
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
    r.directDiffuseTex.destroy();
    r.directSpecularTex.destroy();
    r.indirectDiffuseTex.destroy();
    r.indirectSpecularTex.destroy();
    r.denoiseDiffColor[0].destroy();
    r.denoiseDiffColor[1].destroy();
    r.denoiseDiffMoments[0].destroy();
    r.denoiseDiffMoments[1].destroy();
    r.denoiseSpecColor[0].destroy();
    r.denoiseSpecColor[1].destroy();
    r.denoiseSpecMoments[0].destroy();
    r.denoiseSpecMoments[1].destroy();
    r.atrousDiffPingPong[0].destroy();
    r.atrousDiffPingPong[1].destroy();
    r.atrousSpecPingPong[0].destroy();
    r.atrousSpecPingPong[1].destroy();
    r.hdrResolvedTex.destroy();
    r.taaHistoryTex[0].destroy();
    r.taaHistoryTex[1].destroy();
    for (const mip of r.bloomMips) {
      mip.texture.destroy();
    }
    for (const mip of r.bloomUpMips) {
      mip.texture.destroy();
    }
    r.referenceAccumTex[0].destroy();
    r.referenceAccumTex[1].destroy();
    r.pathReservoirTemporalBuffers[0].destroy();
    r.pathReservoirTemporalBuffers[1].destroy();
    r.pathReservoirSpatialBuffers[0].destroy();
    r.pathReservoirSpatialBuffers[1].destroy();
    r.spatialFastQueueTex.destroy();
    r.spatialHeavyQueueTex.destroy();
    r.spatialIndirectArgsBuffer.destroy();
    this.resources = null;
  }
}
