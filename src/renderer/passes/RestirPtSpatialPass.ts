import type {
  FramePassContext,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import ptSpatialClassifyWgsl from '../../shaders/restir/pt_spatial_classify.wgsl';
import ptSpatialFastWgsl from '../../shaders/restir/pt_spatial_fast.wgsl';
import ptSpatialHeavyWgsl from '../../shaders/restir/pt_spatial_heavy.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type {
  BindGroupProvider,
  DisposableRenderPassNode,
  SpatialReuseConfigProvider,
} from './PassContracts';

export type { SpatialReuseConfigProvider };

interface SpatialIterBindGroups {
  readonly classify: GPUBindGroup;
  readonly fast: GPUBindGroup;
  readonly heavy: GPUBindGroup;
}

/**
 * Pass 5 (ReSTIR PT Wavefront 2-Queue Spatial Hybrid Shift Reuse):
 * Classifies pixels into a zero-replay low-VGPR `k == 2` reconnection queue and
 * a compacted glossy/multi-bounce heavy queue (`r32uint` queue textures — staying
 * strictly at `<= 8` storage buffers per shader stage), then dispatches both via
 * `dispatchWorkgroupsIndirect` to eliminate SIMD warp divergence losslessly.
 */
export class RestirPtSpatialPass implements DisposableRenderPassNode {
  public readonly name = '5. ReSTIR PT Spatial';
  private readonly resetPipeline: GPUComputePipeline;
  private readonly classifyPipeline: GPUComputePipeline;
  private readonly finalizePipeline: GPUComputePipeline;
  private readonly fastPipeline: GPUComputePipeline;
  private readonly heavyPipeline: GPUComputePipeline;
  private readonly classifyLayout: GPUBindGroupLayout;
  private readonly workerLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private readonly configProvider: SpatialReuseConfigProvider;
  private readonly iterUniformBuffers: readonly [GPUBuffer, GPUBuffer];
  private readonly iter0Staging = new Uint32Array(4);
  private readonly iter1Staging = new Uint32Array(4);

  private cachedResourcesRef: ViewportResources | null = null;
  private cachedIter0Groups: readonly [SpatialIterBindGroups, SpatialIterBindGroups] | null =
    null;
  private cachedIter1Groups: SpatialIterBindGroups | null = null;

  private constructor(
    resetPipeline: GPUComputePipeline,
    classifyPipeline: GPUComputePipeline,
    finalizePipeline: GPUComputePipeline,
    fastPipeline: GPUComputePipeline,
    heavyPipeline: GPUComputePipeline,
    classifyLayout: GPUBindGroupLayout,
    workerLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider,
    configProvider: SpatialReuseConfigProvider,
    iterUniformBuffers: readonly [GPUBuffer, GPUBuffer]
  ) {
    this.resetPipeline = resetPipeline;
    this.classifyPipeline = classifyPipeline;
    this.finalizePipeline = finalizePipeline;
    this.fastPipeline = fastPipeline;
    this.heavyPipeline = heavyPipeline;
    this.classifyLayout = classifyLayout;
    this.workerLayout = workerLayout;
    this.bindings = bindings;
    this.configProvider = configProvider;
    this.iterUniformBuffers = iterUniformBuffers;
  }

  /**
   * Compiles the 5 wavefront spatial pipelines (`resetArgs`, `classifyMain`,
   * `finalizeArgs`, low-VGPR `fastK2`, and compacted `heavy` replay) in parallel.
   */
  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider,
    configProvider: SpatialReuseConfigProvider
  ): Promise<RestirPtSpatialPass> {
    const classifyLayout = device.createBindGroupLayout({
      label: 'Layout-RestirPtSpatialClassify-Group2',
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
          buffer: { type: 'storage' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32uint' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32uint' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const workerLayout = device.createBindGroupLayout({
      label: 'Layout-RestirPtSpatialWorker-Group3',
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
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'uint', viewDimension: '2d' },
        },
      ],
    });

    const classifyMod = cache.getOrCreateShaderModule(
      'RestirPtSpatialClassify',
      ptSpatialClassifyWgsl
    );
    const fastMod = cache.getOrCreateShaderModule(
      'RestirPtSpatialFastK2',
      ptSpatialFastWgsl
    );
    const heavyMod = cache.getOrCreateShaderModule(
      'RestirPtSpatialHeavy',
      ptSpatialHeavyWgsl
    );

    const classifyPipelineLayout = device.createPipelineLayout({
      label: 'Layout-RestirPtSpatialClassify',
      bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, classifyLayout],
    });
    const workerPipelineLayout = device.createPipelineLayout({
      label: 'Layout-RestirPtSpatialWorker',
      bindGroupLayouts: [
        layouts.frameLayout,
        layouts.sceneLayout,
        layouts.gbufferLayout,
        workerLayout,
      ],
    });

    const [
      resetPipeline,
      classifyPipeline,
      finalizePipeline,
      fastPipeline,
      heavyPipeline,
    ] = await Promise.all([
      cache.getOrCreateComputePipeline('RestirPtSpatialResetArgs', {
        label: 'Pipeline-RestirPtSpatialResetArgs',
        layout: classifyPipelineLayout,
        compute: { module: classifyMod, entryPoint: 'resetArgs' },
      }),
      cache.getOrCreateComputePipeline('RestirPtSpatialClassify', {
        label: 'Pipeline-RestirPtSpatialClassify',
        layout: classifyPipelineLayout,
        compute: { module: classifyMod, entryPoint: 'classifyMain' },
      }),
      cache.getOrCreateComputePipeline('RestirPtSpatialFinalizeArgs', {
        label: 'Pipeline-RestirPtSpatialFinalizeArgs',
        layout: classifyPipelineLayout,
        compute: { module: classifyMod, entryPoint: 'finalizeArgs' },
      }),
      cache.getOrCreateComputePipeline('RestirPtSpatialFastK2', {
        label: 'Pipeline-RestirPtSpatialFastK2',
        layout: workerPipelineLayout,
        compute: { module: fastMod, entryPoint: 'main' },
      }),
      cache.getOrCreateComputePipeline('RestirPtSpatialHeavy', {
        label: 'Pipeline-RestirPtSpatialHeavy',
        layout: workerPipelineLayout,
        compute: { module: heavyMod, entryPoint: 'main' },
      }),
    ]);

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

    return new RestirPtSpatialPass(
      resetPipeline,
      classifyPipeline,
      finalizePipeline,
      fastPipeline,
      heavyPipeline,
      classifyLayout,
      workerLayout,
      bindings,
      configProvider,
      [iter0Buf, iter1Buf]
    );
  }

  /**
   * Executes 1 or 2 ping-pong spatial reuse iterations inside a single profiled
   * compute pass, using `dispatchWorkgroupsIndirect` on both coherent queues.
   */
  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    if (
      this.cachedResourcesRef !== r ||
      !this.cachedIter0Groups ||
      !this.cachedIter1Groups
    ) {
      this.cachedResourcesRef = r;
      this.cachedIter0Groups = [
        this.buildIterGroups(
          ctx.device,
          r,
          r.pathReservoirTemporalBuffers[0],
          r.pathReservoirSpatialBuffers[0],
          this.iterUniformBuffers[0],
          'PtSpatialIter0-P0'
        ),
        this.buildIterGroups(
          ctx.device,
          r,
          r.pathReservoirTemporalBuffers[1],
          r.pathReservoirSpatialBuffers[0],
          this.iterUniformBuffers[0],
          'PtSpatialIter0-P1'
        ),
      ];
      this.cachedIter1Groups = this.buildIterGroups(
        ctx.device,
        r,
        r.pathReservoirSpatialBuffers[0],
        r.pathReservoirSpatialBuffers[1],
        this.iterUniformBuffers[1],
        'PtSpatialIter1'
      );
    }

    const passCount = this.configProvider.getSpatialPassCount();
    const radiusPx = this.configProvider.getSpatialRadiusPx();
    const taps = this.configProvider.getSpatialTapCount();

    this.iter0Staging[0] = 0;
    this.iter0Staging[1] = passCount === 1 ? 1 : 0;
    this.iter0Staging[2] = radiusPx;
    this.iter0Staging[3] = taps;
    ctx.device.queue.writeBuffer(this.iterUniformBuffers[0], 0, this.iter0Staging);

    if (passCount === 2) {
      this.iter1Staging[0] = 1;
      this.iter1Staging[1] = 1;
      this.iter1Staging[2] = Math.max(6, Math.floor(radiusPx * 0.6));
      this.iter1Staging[3] = taps;
      ctx.device.queue.writeBuffer(this.iterUniformBuffers[1], 0, this.iter1Staging);
    }

    const frameGroup = this.bindings.getFrameBindGroup();
    const sceneGroup = this.bindings.getSceneBindGroup();
    const gbufferGroup = this.bindings.getGBufferBindGroup(ctx.currPingPong);
    const classifyWgX = Math.ceil(r.width / 8);
    const classifyWgY = Math.ceil(r.height / 4);

    const pass = ctx.encoder.beginComputePass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPUComputePassTimestampWrites
        | undefined,
    });

    const dispatchIteration = (groups: SpatialIterBindGroups): void => {
      // 1. Reset indirect dispatch counters
      pass.setPipeline(this.resetPipeline);
      pass.setBindGroup(0, frameGroup);
      pass.setBindGroup(1, gbufferGroup);
      pass.setBindGroup(2, groups.classify);
      pass.dispatchWorkgroups(1, 1, 1);

      // 2. Classify pixels into Fast k=2 queue vs Heavy glossy replay queue
      pass.setPipeline(this.classifyPipeline);
      pass.dispatchWorkgroups(classifyWgX, classifyWgY, 1);

      // 3. Finalize indirect workgroup counts & write tail sentinels
      pass.setPipeline(this.finalizePipeline);
      pass.dispatchWorkgroups(1, 1, 1);

      // 4. Execute low-VGPR k == 2 reconnection kernel on fast queue
      pass.setPipeline(this.fastPipeline);
      pass.setBindGroup(0, frameGroup);
      pass.setBindGroup(1, sceneGroup);
      pass.setBindGroup(2, gbufferGroup);
      pass.setBindGroup(3, groups.fast);
      pass.dispatchWorkgroupsIndirect(r.spatialIndirectArgsBuffer, 0);

      // 5. Execute compacted glossy/replay kernel on heavy queue
      pass.setPipeline(this.heavyPipeline);
      pass.setBindGroup(3, groups.heavy);
      pass.dispatchWorkgroupsIndirect(r.spatialIndirectArgsBuffer, 16);
    };

    dispatchIteration(this.cachedIter0Groups[ctx.currPingPong]);
    if (passCount === 2) {
      dispatchIteration(this.cachedIter1Groups);
    }

    pass.end();
  }

  /** Releases the per-iteration spatial parameter uniform buffers. */
  public destroy(): void {
    this.iterUniformBuffers[0].destroy();
    this.iterUniformBuffers[1].destroy();
  }

  private buildIterGroups(
    device: GPUDevice,
    r: ViewportResources,
    inBuf: GPUBuffer,
    outBuf: GPUBuffer,
    paramsBuf: GPUBuffer,
    label: string
  ): SpatialIterBindGroups {
    const classify = device.createBindGroup({
      label: `${label}-Classify`,
      layout: this.classifyLayout,
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: { buffer: r.spatialIndirectArgsBuffer } },
        { binding: 3, resource: r.spatialFastQueueView },
        { binding: 4, resource: r.spatialHeavyQueueView },
        { binding: 5, resource: r.indirectDiffuseView },
        { binding: 6, resource: r.indirectSpecularView },
        { binding: 7, resource: { buffer: paramsBuf } },
      ],
    });

    const fast = device.createBindGroup({
      label: `${label}-FastK2`,
      layout: this.workerLayout,
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: r.indirectDiffuseView },
        { binding: 3, resource: r.indirectSpecularView },
        { binding: 4, resource: { buffer: paramsBuf } },
        { binding: 5, resource: r.spatialFastQueueView },
      ],
    });

    const heavy = device.createBindGroup({
      label: `${label}-Heavy`,
      layout: this.workerLayout,
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: r.indirectDiffuseView },
        { binding: 3, resource: r.indirectSpecularView },
        { binding: 4, resource: { buffer: paramsBuf } },
        { binding: 5, resource: r.spatialHeavyQueueView },
      ],
    });

    return { classify, fast, heavy };
  }
}
