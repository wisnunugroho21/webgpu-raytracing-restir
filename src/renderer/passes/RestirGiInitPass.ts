import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import giInitialWgsl from '../../shaders/restir/gi_initial.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/**
 * Pass 3 (ReSTIR GI Candidate Generation): importance-samples a 1st indirect bounce
 * from each primary G-Buffer surface `x_v` via the glTF PBR BSDF, traces to secondary
 * hit `x_s`, evaluates direct NEE (+ optional 2nd bounce) at `x_s`, and writes the
 * initial 48-byte `GiReservoir` into `reservoirInitBuffer`.
 */
export class RestirGiInitPass implements RenderPassNode {
  public readonly name = '3. ReSTIR GI Initial';
  private readonly pipeline: GPUComputePipeline;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private cachedBindGroup: GPUBindGroup | null = null;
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
  ): Promise<RestirGiInitPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-RestirGiInit-Group3',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
      ],
    });

    const module = cache.getOrCreateShaderModule('RestirGiInitPass', giInitialWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-RestirGiInitPass',
      bindGroupLayouts: [
        layouts.frameLayout,
        layouts.sceneLayout,
        layouts.gbufferLayout,
        passLayout,
      ],
    });

    const pipeline = await cache.getOrCreateComputePipeline('RestirGiInitPass', {
      label: 'Pipeline-RestirGiInitPass',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    return new RestirGiInitPass(pipeline, passLayout, bindings);
  }

  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    if (this.cachedResourcesRef !== r || !this.cachedBindGroup) {
      this.cachedResourcesRef = r;
      this.cachedBindGroup = ctx.device.createBindGroup({
        label: 'BindGroup-RestirGiInit',
        layout: this.passLayout,
        entries: [{ binding: 0, resource: { buffer: r.reservoirInitBuffer } }],
      });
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
    pass.setBindGroup(3, this.cachedBindGroup);
    pass.dispatchWorkgroups(Math.ceil(r.width / 8), Math.ceil(r.height / 8), 1);
    pass.end();
  }
}
