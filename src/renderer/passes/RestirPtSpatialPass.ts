import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import ptSpatialWgsl from '../../shaders/restir/pt_spatial.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/**
 * Dynamic spatial-reuse tuning knobs queried from `PathTracerRenderer` each frame.
 */
export interface SpatialReuseConfigProvider {
  getSpatialPassCount(): 1 | 2;
  getSpatialRadiusPx(): number;
  getSpatialTapCount(): number;
}

/**
 * Pass 5 (ReSTIR PT Spatial Hybrid Shift Reuse):
 * Executes 1 or 2 ping-pong spatial reuse iterations with forward/inverse Hybrid
 * Shifts and Generalized Defensive Pairwise MIS. For one tap, unordered pixel
 * pairs share both shift evaluations (staying strictly at 8 storage
 * buffers). On the final iteration, outputs demodulated indirect `F * W` to `rawIndirectTex`.
 */
export class RestirPtSpatialPass implements RenderPassNode {
  public readonly name = '5. ReSTIR PT Spatial';
  private readonly pipeline: GPUComputePipeline;
  private readonly pairPipeline: GPUComputePipeline;
  private readonly passLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private readonly configProvider: SpatialReuseConfigProvider;
  private readonly iterUniformBuffers: readonly [GPUBuffer, GPUBuffer];
  private cachedResourcesRef: ViewportResources | null = null;
  private cachedIter0Groups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private cachedIter1Group: GPUBindGroup | null = null;

  private constructor(
    pipeline: GPUComputePipeline,
    pairPipeline: GPUComputePipeline,
    passLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider,
    configProvider: SpatialReuseConfigProvider,
    iterUniformBuffers: readonly [GPUBuffer, GPUBuffer]
  ) {
    this.pipeline = pipeline;
    this.pairPipeline = pairPipeline;
    this.passLayout = passLayout;
    this.bindings = bindings;
    this.configProvider = configProvider;
    this.iterUniformBuffers = iterUniformBuffers;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider,
    configProvider: SpatialReuseConfigProvider
  ): Promise<RestirPtSpatialPass> {
    const passLayout = device.createBindGroupLayout({
      label: 'Layout-RestirPtSpatial-Group3',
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
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const module = cache.getOrCreateShaderModule('RestirPtSpatialPass', ptSpatialWgsl);
    const pipelineLayout = device.createPipelineLayout({
      label: 'Layout-RestirPtSpatialPass',
      bindGroupLayouts: [
        layouts.frameLayout,
        layouts.sceneLayout,
        layouts.gbufferLayout,
        passLayout,
      ],
    });

    const pipeline = await cache.getOrCreateComputePipeline('RestirPtSpatialPass', {
      label: 'Pipeline-RestirPtSpatialPass',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    const pairPipeline = await cache.getOrCreateComputePipeline('RestirPtSpatialPair', {
      layout: pipelineLayout,
      compute: { module, entryPoint: 'mainPair' },
    });
    const iter0Buf = device.createBuffer({
      label: 'PtSpatialParams-Iter0',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const iter1Buf = device.createBuffer({
      label: 'PtSpatialParams-Iter1',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    return new RestirPtSpatialPass(pipeline, pairPipeline, passLayout, bindings, configProvider, [
      iter0Buf,
      iter1Buf,
    ]);
  }

  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    if (this.cachedResourcesRef !== r || !this.cachedIter0Groups || !this.cachedIter1Group) {
      this.cachedResourcesRef = r;
      this.cachedIter0Groups = [
        this.buildGroup(
          ctx.device,
          r.pathReservoirTemporalBuffers[0],
          r.pathReservoirSpatialBuffers[0],
          r.rawIndirectView,
          this.iterUniformBuffers[0],
          'PtSpatialIter0-P0'
        ),
        this.buildGroup(
          ctx.device,
          r.pathReservoirTemporalBuffers[1],
          r.pathReservoirSpatialBuffers[0],
          r.rawIndirectView,
          this.iterUniformBuffers[0],
          'PtSpatialIter0-P1'
        ),
      ];
      this.cachedIter1Group = this.buildGroup(
        ctx.device,
        r.pathReservoirSpatialBuffers[0],
        r.pathReservoirSpatialBuffers[1],
        r.rawIndirectView,
        this.iterUniformBuffers[1],
        'PtSpatialIter1'
      );
    }

    const passCount = this.configProvider.getSpatialPassCount();
    const radiusPx = this.configProvider.getSpatialRadiusPx();
    const taps = this.configProvider.getSpatialTapCount();

    const iter0Data = new Uint32Array([0, passCount === 1 ? 1 : 0, radiusPx, taps]);
    ctx.device.queue.writeBuffer(this.iterUniformBuffers[0], 0, iter0Data);

    if (passCount === 2) {
      const iter1Data = new Uint32Array([1, 1, Math.max(6, Math.floor(radiusPx * 0.6)), taps]);
      ctx.device.queue.writeBuffer(this.iterUniformBuffers[1], 0, iter1Data);
    }

    const workgroupsX = Math.ceil(r.width / 8);
    const workgroupsY = Math.ceil(r.height / 8);

    const pass = ctx.encoder.beginComputePass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPUComputePassTimestampWrites
        | undefined,
    });
    pass.setPipeline(taps === 1 ? this.pairPipeline : this.pipeline);
    pass.setBindGroup(0, this.bindings.getFrameBindGroup());
    pass.setBindGroup(1, this.bindings.getSceneBindGroup());
    pass.setBindGroup(2, this.bindings.getGBufferBindGroup(ctx.currPingPong));
    pass.setBindGroup(3, this.cachedIter0Groups[ctx.finalReservoirIndex]);
    pass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);

    if (passCount === 2) {
      pass.setBindGroup(3, this.cachedIter1Group);
      pass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);
    }
    pass.end();
  }

  public destroy(): void {
    this.iterUniformBuffers[0].destroy();
    this.iterUniformBuffers[1].destroy();
  }

  private buildGroup(
    device: GPUDevice,
    inBuf: GPUBuffer,
    outBuf: GPUBuffer,
    rawIndirectView: GPUTextureView,
    paramsBuf: GPUBuffer,
    label: string
  ): GPUBindGroup {
    return device.createBindGroup({
      label,
      layout: this.passLayout,
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: rawIndirectView },
        { binding: 3, resource: { buffer: paramsBuf } },
      ],
    });
  }
}
