import type { FramePassContext, RenderPassNode } from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import type { SceneManager } from '../../scene/SceneManager';
import gbufferWgsl from '../../shaders/raster/gbuffer.wgsl';
import { PACKED_VERTEX_STRIDE_BYTES } from '../GpuStructs';
import type { SharedLayouts } from '../SharedBindGroups';

/**
 * Late-bound provider allowing every render pass to fetch current frame, scene,
 * and ping-pong G-Buffer bind groups without tight coupling to `PathTracerRenderer`.
 */
export interface BindGroupProvider {
  getFrameBindGroup(): GPUBindGroup;
  getSceneBindGroup(): GPUBindGroup;
  getGBufferBindGroup(pingPong: 0 | 1): GPUBindGroup;
}

/**
 * Pass 1 (Hardware Rasterization): resolves primary camera visibility into 4 MRTs
 * (Octahedral Normal + Roughness + ViewDepth, Albedo + Metallic, Motion Vectors +
 * Depth Gradient, and Direct Emissive), avoiding expensive primary ray BVH traversal.
 */
export class GBufferPass implements RenderPassNode {
  public readonly name = '1. G-Buffer Raster';
  private readonly pipeline: GPURenderPipeline;
  private readonly scene: SceneManager;
  private readonly bindings: BindGroupProvider;

  private constructor(
    pipeline: GPURenderPipeline,
    scene: SceneManager,
    bindings: BindGroupProvider
  ) {
    this.pipeline = pipeline;
    this.scene = scene;
    this.bindings = bindings;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    scene: SceneManager,
    bindings: BindGroupProvider
  ): Promise<GBufferPass> {
    const module = cache.getOrCreateShaderModule('GBufferPass', gbufferWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-GBufferPass',
      bindGroupLayouts: [layouts.frameLayout, layouts.sceneLayout],
    });

    const pipeline = await cache.getOrCreateRenderPipeline('GBufferPass', {
      label: 'Pipeline-GBufferPass',
      layout: pipelineLayout,
      vertex: {
        module,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: PACKED_VERTEX_STRIDE_BYTES,
            stepMode: 'vertex',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x4' },
              { shaderLocation: 1, offset: 16, format: 'float32x4' },
              { shaderLocation: 2, offset: 32, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [
          { format: 'rgba16float' },
          { format: 'rgba8unorm' },
          { format: 'rgba16float' },
          { format: 'rgba16float' },
        ],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none',
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });

    return new GBufferPass(pipeline, scene, bindings);
  }

  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    const pass = ctx.encoder.beginRenderPass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPURenderPassTimestampWrites
        | undefined,
      colorAttachments: [
        {
          view: r.gbufferNormalRoughDepthView[ctx.currPingPong],
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: r.gbufferAlbedoMetallicView[ctx.currPingPong],
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: r.gbufferMotionMetaView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: r.gbufferEmissiveView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: r.depthViews[ctx.currPingPong],
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindings.getFrameBindGroup());
    pass.setBindGroup(1, this.bindings.getSceneBindGroup());
    pass.setVertexBuffer(0, this.scene.vertexArena.gpuBuffer);
    pass.setIndexBuffer(this.scene.indexArena.gpuBuffer, 'uint32');

    for (const batch of this.scene.activeDrawBatches) {
      pass.drawIndexed(
        batch.indexCount,
        1,
        batch.indexOffset,
        batch.vertexOffset,
        batch.instanceSlot
      );
    }

    pass.end();
  }
}
