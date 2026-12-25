import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import taaResolveWgsl from '../../shaders/post/taa_resolve.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './PassContracts';

/**
 * Pass 7 (HDR Temporal Anti-Aliasing):
 * Resolves 16-phase Halton jitter on `hdrResolvedTex` using 5-tap Catmull-Rom
 * history sampling and 3x3 YCoCg variance clamping into `taaHistoryTex[curr]`.
 */
export class TaaPass implements RenderPassNode {
  public readonly name = '7. HDR Catmull-Rom TAA';
  private readonly pipeline: GPUComputePipeline;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private cachedResourcesRef: ViewportResources | null = null;
  private cachedGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;

  private constructor(
    pipeline: GPUComputePipeline,
    passLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider
  ) {
    this.pipeline = pipeline;
    this.passLayout = passLayout;
    this.bindings = bindings;
  }

  /** Compiles the `shader-f16`-specialized Catmull-Rom TAA compute pipeline. */
  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider
  ): Promise<TaaPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-TaaPass-Group2',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
      ],
    });

    const module = cache.getOrCreateHalfSpecializedShaderModule('TaaPass', taaResolveWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-TaaPass',
      bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, passLayout],
    });

    const pipeline = await cache.getOrCreateComputePipeline('TaaPass', {
      label: 'Pipeline-TaaPass',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    return new TaaPass(pipeline, passLayout, bindings);
  }

  /** Resolves `hdrResolvedTex` against `taaHistoryTex[prev]` into `taaHistoryTex[curr]`. */
  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    if (this.cachedResourcesRef !== r || !this.cachedGroups) {
      this.cachedResourcesRef = r;
      this.cachedGroups = [
        this.buildGroup(ctx.device, r, 0),
        this.buildGroup(ctx.device, r, 1),
      ];
    }

    const pass = ctx.encoder.beginComputePass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPUComputePassTimestampWrites
        | undefined,
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindings.getFrameBindGroup());
    pass.setBindGroup(1, this.bindings.getGBufferBindGroup(ctx.currPingPong));
    pass.setBindGroup(2, this.cachedGroups[ctx.currPingPong]);
    pass.dispatchWorkgroups(Math.ceil(r.width / 8), Math.ceil(r.height / 8), 1);
    pass.end();
  }

  private buildGroup(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): GPUBindGroup {
    const prevIdx = ((currIdx + 1) % 2) as 0 | 1;
    return device.createBindGroup({
      label: `BindGroup-Taa-${currIdx}`,
      layout: this.passLayout,
      entries: [
        { binding: 0, resource: r.hdrResolvedView },
        { binding: 1, resource: r.taaHistoryView[prevIdx] },
        { binding: 2, resource: r.taaHistoryView[currIdx] },
      ],
    });
  }
}
