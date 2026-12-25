import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import ptInitialWgsl from '../../shaders/restir/pt_initial.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/**
 * Pass 3 (ReSTIR PT Initial Multi-Bounce Path Candidates):
 * Traces one compensated path walk per independently sampled pixel tile, locks in the first
 * reconnectable edge `(x_{k-1} -> x_k)`, and streams bounce sub-paths via WRS
 * directly into `pathReservoirTemporalBuffers[currPingPong]` (7 storage buffers).
 */
export class RestirPtInitPass implements RenderPassNode {
  public readonly name = '3. ReSTIR PT Initial';
  private readonly pipeline: GPUComputePipeline;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private readonly samplingDivisor: () => number;
  private cachedBindGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private cachedResourcesRef: ViewportResources | null = null;

  private constructor(
    pipeline: GPUComputePipeline,
    passLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider,
    samplingDivisor: () => number
  ) {
    this.pipeline = pipeline;
    this.passLayout = passLayout;
    this.bindings = bindings;
    this.samplingDivisor = samplingDivisor;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider,
    samplingDivisor: () => number
  ): Promise<RestirPtInitPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-RestirPtInit-Group3',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
      ],
    });

    const module = cache.getOrCreateShaderModule('RestirPtInitPass', ptInitialWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-RestirPtInitPass',
      bindGroupLayouts: [
        layouts.frameLayout,
        layouts.sceneLayout,
        layouts.gbufferLayout,
        passLayout,
      ],
    });

    const pipeline = await cache.getOrCreateComputePipeline('RestirPtInitPass', {
      label: 'Pipeline-RestirPtInitPass',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    return new RestirPtInitPass(pipeline, passLayout, bindings, samplingDivisor);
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
    pass.setBindGroup(1, this.bindings.getSceneBindGroup());
    pass.setBindGroup(2, this.bindings.getGBufferBindGroup(ctx.currPingPong));
    pass.setBindGroup(3, this.cachedBindGroups[ctx.initialReservoirIndex]);
    const divisor = this.samplingDivisor();
    const tileWidth = divisor >= 8 ? 4 : divisor >= 2 ? 2 : 1;
    const tileHeight = divisor / tileWidth;
    pass.dispatchWorkgroups(Math.ceil(r.width / (8 * tileWidth)), Math.ceil(r.height / (8 * tileHeight)), 1);
    pass.end();
  }

  private buildBindGroup(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): GPUBindGroup {
    return device.createBindGroup({
      label: `BindGroup-RestirPtInit-${currIdx}`,
      layout: this.passLayout,
      entries: [
        { binding: 0, resource: { buffer: r.pathReservoirTemporalBuffers[currIdx] } },
      ],
    });
  }
}
