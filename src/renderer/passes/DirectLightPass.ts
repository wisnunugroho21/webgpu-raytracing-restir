import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import directLightWgsl from '../../shaders/restir/direct_light.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/**
 * Pass 2 (Compute Ray Tracing): evaluates 1-spp direct illumination (Vose Alias Table
 * emissive NEE + soft directional sun) at primary G-Buffer hits, and optionally drives
 * the progressive multi-bounce Ground-Truth Reference Path Tracer (ping-pong `rgba32float`)
 * or BVH traversal heatmap diagnostic view.
 */
export class DirectLightPass implements RenderPassNode {
  public readonly name = '2. Direct Light & RefPT';
  private readonly pipeline: GPUComputePipeline;
  private readonly refPipeline: GPUComputePipeline;
  private readonly wantReference: () => boolean;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private cachedBindGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private cachedResourcesRef: ViewportResources | null = null;

  private constructor(
    pipeline: GPUComputePipeline,
    refPipeline: GPUComputePipeline,
    wantReference: () => boolean,
    passLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider
  ) {
    this.pipeline = pipeline;
    this.refPipeline = refPipeline;
    this.wantReference = wantReference;
    this.passLayout = passLayout;
    this.bindings = bindings;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider,
    wantReference: () => boolean
  ): Promise<DirectLightPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-DirectLightPass-Group3',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
      ],
    });

    const module = cache.getOrCreateShaderModule('DirectLightPass', directLightWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-DirectLightPass',
      bindGroupLayouts: [
        layouts.frameLayout,
        layouts.sceneLayout,
        layouts.gbufferLayout,
        passLayout,
      ],
    });

    const pipeline = await cache.getOrCreateComputePipeline('DirectLightPass', {
      label: 'Pipeline-DirectLightPass',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    const refPipeline = await cache.getOrCreateComputePipeline('DirectLightReference', {
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main', constants: { TRACE_REFERENCE: 1 } },
    });
    return new DirectLightPass(pipeline, refPipeline, wantReference, passLayout, bindings);
  }

  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    if (this.cachedResourcesRef !== r || !this.cachedBindGroups) {
      this.cachedResourcesRef = r;
      this.cachedBindGroups = [
        this.buildBindGroup(ctx.device, r, 0),
        this.buildBindGroup(ctx.device, r, 1),
      ];
    }

    const pass = ctx.encoder.beginComputePass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPUComputePassTimestampWrites
        | undefined,
    });
    pass.setPipeline(this.wantReference() ? this.refPipeline : this.pipeline);
    pass.setBindGroup(0, this.bindings.getFrameBindGroup());
    pass.setBindGroup(1, this.bindings.getSceneBindGroup());
    pass.setBindGroup(2, this.bindings.getGBufferBindGroup(ctx.currPingPong));
    pass.setBindGroup(3, this.cachedBindGroups[ctx.currPingPong]);
    pass.dispatchWorkgroups(Math.ceil(r.width / 8), Math.ceil(r.height / 8), 1);
    pass.end();
  }

  private buildBindGroup(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): GPUBindGroup {
    const prevIdx = ((currIdx + 1) % 2) as 0 | 1;
    return device.createBindGroup({
      label: `BindGroup-DirectLight-${currIdx}`,
      layout: this.passLayout,
      entries: [
        { binding: 0, resource: r.directLightView },
        { binding: 1, resource: r.referenceAccumView[prevIdx] },
        { binding: 2, resource: r.referenceAccumView[currIdx] },
      ],
    });
  }
}
