import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import compositeWgsl from '../../shaders/raster/composite.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/**
 * Pass 7 (Final Composite & Tone Mapping): draws a single fullscreen triangle that
 * remodulates denoised irradiance by G-Buffer albedo/metallic, adds emissive radiance,
 * applies AgX or ACES Filmic tone mapping + gamma, or outputs any of the 9 debug views.
 */
export class TonemapPass implements RenderPassNode {
  public readonly name = '7. Composite & Tonemap';
  private readonly pipeline: GPURenderPipeline;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private cachedResourcesRef: ViewportResources | null = null;
  private cachedGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;

  private constructor(
    pipeline: GPURenderPipeline,
    passLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider
  ) {
    this.pipeline = pipeline;
    this.passLayout = passLayout;
    this.bindings = bindings;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    presentationFormat: GPUTextureFormat,
    bindings: BindGroupProvider
  ): Promise<TonemapPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-TonemapPass-Group2',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });

    const module = cache.getOrCreateShaderModule('TonemapPass', compositeWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-TonemapPass',
      bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, passLayout],
    });

    const pipeline = await cache.getOrCreateRenderPipeline('TonemapPass', {
      label: 'Pipeline-TonemapPass',
      layout: pipelineLayout,
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format: presentationFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });

    return new TonemapPass(pipeline, passLayout, bindings);
  }

  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    if (this.cachedResourcesRef !== r || !this.cachedGroups) {
      this.cachedResourcesRef = r;
      this.cachedGroups = [
        this.buildGroup(ctx.device, r, 0),
        this.buildGroup(ctx.device, r, 1),
      ];
    }

    const pass = ctx.encoder.beginRenderPass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPURenderPassTimestampWrites
        | undefined,
      colorAttachments: [
        {
          view: ctx.swapchainView,
          clearValue: { r: 0.02, g: 0.02, b: 0.03, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindings.getFrameBindGroup());
    pass.setBindGroup(1, this.bindings.getGBufferBindGroup(ctx.currPingPong));
    pass.setBindGroup(2, this.cachedGroups[ctx.currPingPong]);
    pass.draw(3, 1, 0, 0);
    pass.end();
  }

  private buildGroup(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): GPUBindGroup {
    return device.createBindGroup({
      label: `BindGroup-Tonemap-${currIdx}`,
      layout: this.passLayout,
      entries: [
        { binding: 0, resource: r.directLightView },
        // Final 4-iteration À-Trous output lands in atrousPingPong[1]
        { binding: 1, resource: r.atrousPingPongView[1] },
        { binding: 2, resource: r.rawIndirectView },
        { binding: 3, resource: r.referenceAccumView[currIdx] },
      ],
    });
  }
}
