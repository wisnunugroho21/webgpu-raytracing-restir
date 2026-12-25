import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import ptTemporalWgsl from '../../shaders/restir/pt_temporal.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/**
 * Pass 4 (ReSTIR PT Temporal Hybrid Shift Reuse — In-Place 2-Buffer Merge):
 * Binds `@group(1)` (6 storage buffers) + `prevTemporal` (read) + `currTemporal`
 * (read_write) = exactly 8 storage buffers, executing forward & inverse Hybrid
 * Shifts with Generalized Balance MIS against previous-frame G-Buffer history.
 * Unchanged primary domains use an identity pipeline and update history in place.
 */
export class RestirPtTemporalPass implements RenderPassNode {
  public readonly name = '4. ReSTIR PT Temporal';
  private readonly pipeline: GPUComputePipeline;
  private readonly identityPipeline: GPUComputePipeline;
  private readonly useIdentity: () => boolean;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private cachedBindGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private cachedResourcesRef: ViewportResources | null = null;

  private constructor(
    pipeline: GPUComputePipeline,
    identityPipeline: GPUComputePipeline,
    useIdentity: () => boolean,
    passLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider
  ) {
    this.pipeline = pipeline;
    this.identityPipeline = identityPipeline;
    this.useIdentity = useIdentity;
    this.passLayout = passLayout;
    this.bindings = bindings;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider,
    useIdentity: () => boolean
  ): Promise<RestirPtTemporalPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-RestirPtTemporal-Group3',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
      ],
    });

    const module = cache.getOrCreateShaderModule('RestirPtTemporalPass', ptTemporalWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-RestirPtTemporalPass',
      bindGroupLayouts: [
        layouts.frameLayout,
        layouts.sceneLayout,
        layouts.gbufferLayout,
        passLayout,
      ],
    });

    const pipeline = await cache.getOrCreateComputePipeline('RestirPtTemporalPass', {
      label: 'Pipeline-RestirPtTemporalPass',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    const identityPipeline = await cache.getOrCreateComputePipeline('RestirPtTemporalIdentity', {
      layout: pipelineLayout,
      compute: { module, entryPoint: 'mainIdentity' },
    });
    return new RestirPtTemporalPass(pipeline, identityPipeline, useIdentity, passLayout, bindings);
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
    pass.setPipeline(this.useIdentity() ? this.identityPipeline : this.pipeline);
    pass.setBindGroup(0, this.bindings.getFrameBindGroup());
    pass.setBindGroup(1, this.bindings.getSceneBindGroup());
    pass.setBindGroup(2, this.bindings.getGBufferBindGroup(ctx.currPingPong));
    pass.setBindGroup(3, this.cachedBindGroups[ctx.finalReservoirIndex]);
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
      label: `BindGroup-RestirPtTemporal-${currIdx}`,
      layout: this.passLayout,
      entries: [
        { binding: 0, resource: { buffer: r.pathReservoirTemporalBuffers[prevIdx] } },
        { binding: 1, resource: { buffer: r.pathReservoirTemporalBuffers[currIdx] } },
      ],
    });
  }
}
