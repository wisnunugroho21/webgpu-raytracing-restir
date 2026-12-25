import {
  BLOOM_MIP_COUNT,
  type FramePassContext,
  type ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import bloomDownWgsl from '../../shaders/post/bloom_downsample.wgsl';
import bloomUpWgsl from '../../shaders/post/bloom_upsample.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type {
  BindGroupProvider,
  DisposableRenderPassNode,
} from './PassContracts';

/**
 * Pass 8 (5-Level Jimenez Dual-Filter Physical HDR Bloom):
 * Downsamples `taaHistoryTex[curr]` across 5 half-resolution mips with Karis
 * firefly weighting, then progressively tent-upsamples into `bloomUpMips[0]`.
 */
export class BloomPass implements DisposableRenderPassNode {
  public readonly name = '8. Physical HDR Bloom';
  private readonly downPipeline: GPUComputePipeline;
  private readonly upPipeline: GPUComputePipeline;
  private readonly downLayout: GPUBindGroupLayout;
  private readonly upLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private readonly downUniformBuffers: readonly GPUBuffer[];
  private readonly upUniformBuffers: readonly GPUBuffer[];

  private cachedResourcesRef: ViewportResources | null = null;
  private cachedDownGroups: readonly [readonly GPUBindGroup[], readonly GPUBindGroup[]] | null =
    null;
  private cachedUpGroups: readonly GPUBindGroup[] | null = null;

  private constructor(
    downPipeline: GPUComputePipeline,
    upPipeline: GPUComputePipeline,
    downLayout: GPUBindGroupLayout,
    upLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider,
    downUniformBuffers: readonly GPUBuffer[],
    upUniformBuffers: readonly GPUBuffer[]
  ) {
    this.downPipeline = downPipeline;
    this.upPipeline = upPipeline;
    this.downLayout = downLayout;
    this.upLayout = upLayout;
    this.bindings = bindings;
    this.downUniformBuffers = downUniformBuffers;
    this.upUniformBuffers = upUniformBuffers;
  }

  /** Compiles the `shader-f16`-specialized Karis downsample and tent upsample pipelines. */
  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider
  ): Promise<BloomPass> {
    const downLayout = device.createBindGroupLayout({
      label: 'Layout-BloomDown-Group1',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const upLayout = device.createBindGroupLayout({
      label: 'Layout-BloomUp-Group1',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const downMod = cache.getOrCreateHalfSpecializedShaderModule(
      'BloomDownsample',
      bloomDownWgsl
    );
    const upMod = cache.getOrCreateHalfSpecializedShaderModule(
      'BloomUpsample',
      bloomUpWgsl
    );

    const downPipeline = await cache.getOrCreateComputePipeline('BloomDownsample', {
      label: 'Pipeline-BloomDownsample',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [layouts.frameLayout, downLayout],
      }),
      compute: { module: downMod, entryPoint: 'main' },
    });

    const upPipeline = await cache.getOrCreateComputePipeline('BloomUpsample', {
      label: 'Pipeline-BloomUpsample',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [layouts.frameLayout, upLayout],
      }),
      compute: { module: upMod, entryPoint: 'main' },
    });

    const downUniformBuffers: GPUBuffer[] = [];
    for (let i = 0; i < BLOOM_MIP_COUNT; i++) {
      downUniformBuffers.push(
        device.createBuffer({
          label: `BloomDownParams-${i}`,
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
      );
    }

    const upUniformBuffers: GPUBuffer[] = [];
    for (let i = 0; i < BLOOM_MIP_COUNT - 1; i++) {
      upUniformBuffers.push(
        device.createBuffer({
          label: `BloomUpParams-${i}`,
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
      );
    }

    return new BloomPass(
      downPipeline,
      upPipeline,
      downLayout,
      upLayout,
      bindings,
      downUniformBuffers,
      upUniformBuffers
    );
  }

  /** Runs the 5-level progressive downsample followed by 4-level tent upsample. */
  public execute(ctx: FramePassContext): void {
    const r = ctx.resources;
    if (
      this.cachedResourcesRef !== r ||
      !this.cachedDownGroups ||
      !this.cachedUpGroups
    ) {
      this.cachedResourcesRef = r;
      this.uploadDimensionUniforms(ctx.device, r);
      this.cachedDownGroups = [
        this.buildDownGroups(ctx.device, r, 0),
        this.buildDownGroups(ctx.device, r, 1),
      ];
      this.cachedUpGroups = this.buildUpGroups(ctx.device, r);
    }

    const frameGroup = this.bindings.getFrameBindGroup();
    const pass = ctx.encoder.beginComputePass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPUComputePassTimestampWrites
        | undefined,
    });

    // 8A: 5-mip progressive Karis downsample
    pass.setPipeline(this.downPipeline);
    pass.setBindGroup(0, frameGroup);
    const downList = this.cachedDownGroups[ctx.currPingPong];
    for (let i = 0; i < BLOOM_MIP_COUNT; i++) {
      const mip = r.bloomMips[i]!;
      pass.setBindGroup(1, downList[i]!);
      pass.dispatchWorkgroups(Math.ceil(mip.width / 8), Math.ceil(mip.height / 8), 1);
    }

    // 8B: 4-mip progressive tent upsample (from mip 4 -> mip 0)
    pass.setPipeline(this.upPipeline);
    pass.setBindGroup(0, frameGroup);
    for (let step = 0; step < BLOOM_MIP_COUNT - 1; step++) {
      const targetMipIdx = BLOOM_MIP_COUNT - 2 - step;
      const dstMip = r.bloomUpMips[targetMipIdx]!;
      pass.setBindGroup(1, this.cachedUpGroups[step]!);
      pass.dispatchWorkgroups(Math.ceil(dstMip.width / 8), Math.ceil(dstMip.height / 8), 1);
    }

    pass.end();
  }

  /** Releases per-mip dimension uniform buffers. */
  public destroy(): void {
    for (const buf of this.downUniformBuffers) {
      buf.destroy();
    }
    for (const buf of this.upUniformBuffers) {
      buf.destroy();
    }
  }

  private uploadDimensionUniforms(device: GPUDevice, r: ViewportResources): void {
    for (let i = 0; i < BLOOM_MIP_COUNT; i++) {
      const mip = r.bloomMips[i]!;
      device.queue.writeBuffer(
        this.downUniformBuffers[i]!,
        0,
        new Uint32Array([mip.width, mip.height, i, 0])
      );
    }
    for (let step = 0; step < BLOOM_MIP_COUNT - 1; step++) {
      const targetMipIdx = BLOOM_MIP_COUNT - 2 - step;
      const dstMip = r.bloomUpMips[targetMipIdx]!;
      device.queue.writeBuffer(
        this.upUniformBuffers[step]!,
        0,
        new Uint32Array([dstMip.width, dstMip.height, 0, 0])
      );
    }
  }

  private buildDownGroups(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): readonly GPUBindGroup[] {
    return r.bloomMips.map((dstMip, i) => {
      const srcView = i === 0 ? r.taaHistoryView[currIdx] : r.bloomMips[i - 1]!.view;
      return device.createBindGroup({
        label: `BindGroup-BloomDown-P${currIdx}-M${i}`,
        layout: this.downLayout,
        entries: [
          { binding: 0, resource: srcView },
          { binding: 1, resource: dstMip.view },
          { binding: 2, resource: { buffer: this.downUniformBuffers[i]! } },
        ],
      });
    });
  }

  private buildUpGroups(
    device: GPUDevice,
    r: ViewportResources
  ): readonly GPUBindGroup[] {
    const groups: GPUBindGroup[] = [];
    for (let step = 0; step < BLOOM_MIP_COUNT - 1; step++) {
      const targetMipIdx = BLOOM_MIP_COUNT - 2 - step;
      const lowerView =
        step === 0
          ? r.bloomMips[BLOOM_MIP_COUNT - 1]!.view
          : r.bloomUpMips[targetMipIdx + 1]!.view;
      const currDownView = r.bloomMips[targetMipIdx]!.view;
      const dstUpView = r.bloomUpMips[targetMipIdx]!.view;
      groups.push(
        device.createBindGroup({
          label: `BindGroup-BloomUp-M${targetMipIdx}`,
          layout: this.upLayout,
          entries: [
            { binding: 0, resource: lowerView },
            { binding: 1, resource: currDownView },
            { binding: 2, resource: dstUpView },
            { binding: 3, resource: { buffer: this.upUniformBuffers[step]! } },
          ],
        })
      );
    }
    return groups;
  }
}
