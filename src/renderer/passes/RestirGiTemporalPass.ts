import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import giTemporalWgsl from '../../shaders/restir/gi_temporal.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/**
 * Pass 4 (ReSTIR GI Temporal Resampling): reprojects each pixel via G-Buffer motion
 * vectors into the previous frame's ping-pong temporal reservoir buffer, validates
 * geometric similarity (`PrevGBuffer`), clamps history `M <= maxTemporalM`, and
 * merges with the current frame's initial candidate via WRS.
 */
export class RestirGiTemporalPass implements RenderPassNode {
  public readonly name = '4. ReSTIR GI Temporal';
  private readonly pipeline: GPUComputePipeline;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private cachedBindGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private cachedResourcesRef: ViewportResources | null = null;

  private constructor(
    pipeline: GPUComputePipeline,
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
    bindings: BindGroupProvider
  ): Promise<RestirGiTemporalPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-RestirGiTemporal-Group2',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
      ],
    });

    const module = cache.getOrCreateShaderModule('RestirGiTemporalPass', giTemporalWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-RestirGiTemporalPass',
      bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, passLayout],
    });

    const pipeline = await cache.getOrCreateComputePipeline('RestirGiTemporalPass', {
      label: 'Pipeline-RestirGiTemporalPass',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    return new RestirGiTemporalPass(pipeline, passLayout, bindings);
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
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindings.getFrameBindGroup());
    pass.setBindGroup(1, this.bindings.getGBufferBindGroup(ctx.currPingPong));
    pass.setBindGroup(2, this.cachedBindGroups[ctx.currPingPong]);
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
      label: `BindGroup-RestirGiTemporal-${currIdx}`,
      layout: this.passLayout,
      entries: [
        { binding: 0, resource: { buffer: r.reservoirInitBuffer } },
        { binding: 1, resource: { buffer: r.reservoirTemporalBuffers[prevIdx] } },
        { binding: 2, resource: { buffer: r.reservoirTemporalBuffers[currIdx] } },
      ],
    });
  }
}
