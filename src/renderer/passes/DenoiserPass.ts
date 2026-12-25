import type {
  FramePassContext,
  RenderPassNode,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import atrousWgsl from '../../shaders/denoise/atrous.wgsl';
import temporalAccumWgsl from '../../shaders/denoise/temporal_accum.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type { BindGroupProvider } from './GBufferPass';

/** Dyadic À-Trous filter dilation steps covering a ~33x33 effective footprint in 4 passes. */
const ATROUS_STEP_SIZES = [1, 2, 4, 8] as const;

/**
 * Pass 6 (SVGF Spatiotemporal Denoiser):
 * - Sub-pass 6A (`temporal_accum.wgsl`): motion-reprojects demodulated lighting and
 *   accumulates 1st/2nd luminance moments (`mu`, `mu^2`) to estimate per-pixel variance.
 * - Sub-pass 6B (`atrous.wgsl`): runs 2 or 4 edge-stopping wavelet iterations (steps 1, 2, 4, 8),
 *   always writing the final denoised result into `atrousPingPong[1]`.
 */
export class DenoiserPass implements RenderPassNode {
  public readonly name = '6. SVGF Denoiser';
  private readonly temporalPipeline: GPUComputePipeline;
  private readonly atrousPipeline: GPUComputePipeline;
  private readonly temporalLayout: GPUBindGroupLayout;
  private readonly atrousLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private readonly iterations: () => number;
  private readonly stepUniformBuffers: readonly GPUBuffer[];

  private cachedResourcesRef: ViewportResources | null = null;
  private cachedTemporalGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  // For each currPingPong (0|1), 4 À-Trous iteration bind groups landing in atrousPingPong[1]
  private cachedAtrousGroups: readonly [readonly GPUBindGroup[], readonly GPUBindGroup[]] | null =
    null;

  private constructor(
    temporalPipeline: GPUComputePipeline,
    atrousPipeline: GPUComputePipeline,
    temporalLayout: GPUBindGroupLayout,
    atrousLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider,
    iterations: () => number,
    stepUniformBuffers: readonly GPUBuffer[]
  ) {
    this.temporalPipeline = temporalPipeline;
    this.atrousPipeline = atrousPipeline;
    this.temporalLayout = temporalLayout;
    this.atrousLayout = atrousLayout;
    this.bindings = bindings;
    this.iterations = iterations;
    this.stepUniformBuffers = stepUniformBuffers;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider,
    iterations: () => number
  ): Promise<DenoiserPass> {
    const temporalLayout = device.createBindGroupLayout({
      label: 'Layout-DenoiserTemporal-Group2',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });

    const atrousLayout = device.createBindGroupLayout({
      label: 'Layout-DenoiserAtrous-Group2',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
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
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const temporalMod = cache.getOrCreateShaderModule('DenoiserTemporal', temporalAccumWgsl);
    const atrousMod = cache.getOrCreateShaderModule('DenoiserAtrous', atrousWgsl);

    const temporalPipeline = await cache.getOrCreateComputePipeline('DenoiserTemporal', {
      label: 'Pipeline-DenoiserTemporal',
      layout: device.createPipelineLayout({
        label: 'PipelineLayout-DenoiserTemporal',
        bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, temporalLayout],
      }),
      compute: { module: temporalMod, entryPoint: 'main' },
    });

    const atrousPipeline = await cache.getOrCreateComputePipeline('DenoiserAtrous', {
      label: 'Pipeline-DenoiserAtrous',
      layout: device.createPipelineLayout({
        label: 'PipelineLayout-DenoiserAtrous',
        bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, atrousLayout],
      }),
      compute: { module: atrousMod, entryPoint: 'main' },
    });

    const stepUniformBuffers = ATROUS_STEP_SIZES.map((step) => {
      const buf = device.createBuffer({
        label: `AtrousStep-${step}`,
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, new Uint32Array([step, 0, 0, 0]));
      return buf;
    });

    return new DenoiserPass(
      temporalPipeline,
      atrousPipeline,
      temporalLayout,
      atrousLayout,
      bindings,
      iterations,
      stepUniformBuffers
    );
  }

  public execute(ctx: FramePassContext): void {
    const iterations = this.iterations();
    if (iterations === 0) { return; }
    const r = ctx.resources;
    if (
      this.cachedResourcesRef !== r ||
      !this.cachedTemporalGroups ||
      !this.cachedAtrousGroups
    ) {
      this.cachedResourcesRef = r;
      this.cachedTemporalGroups = [
        this.buildTemporalGroup(ctx.device, r, 0),
        this.buildTemporalGroup(ctx.device, r, 1),
      ];
      this.cachedAtrousGroups = [
        this.buildAtrousSequence(ctx.device, r, 0),
        this.buildAtrousSequence(ctx.device, r, 1),
      ];
    }

    const workgroupsX = Math.ceil(r.width / 8);
    const workgroupsY = Math.ceil(r.height / 8);
    const frameGroup = this.bindings.getFrameBindGroup();
    const gbGroup = this.bindings.getGBufferBindGroup(ctx.currPingPong);

    const pass = ctx.encoder.beginComputePass({
      label: this.name,
      timestampWrites: ctx.profiler.getPassTimestampWrites(this.name) as
        | GPUComputePassTimestampWrites
        | undefined,
    });

    // 6A: Temporal moments accumulation
    pass.setPipeline(this.temporalPipeline);
    pass.setBindGroup(0, frameGroup);
    pass.setBindGroup(1, gbGroup);
    pass.setBindGroup(2, this.cachedTemporalGroups[ctx.currPingPong]);
    pass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);

    // 6B: 4-iteration À-Trous edge-stopping wavelet filter
    pass.setPipeline(this.atrousPipeline);
    pass.setBindGroup(0, frameGroup);
    pass.setBindGroup(1, gbGroup);
    for (const group of this.cachedAtrousGroups[ctx.currPingPong].slice(0, iterations)) {
      pass.setBindGroup(2, group);
      pass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);
    }

    pass.end();
  }

  public destroy(): void {
    for (const buf of this.stepUniformBuffers) {
      buf.destroy();
    }
  }

  private buildTemporalGroup(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): GPUBindGroup {
    const prevIdx = ((currIdx + 1) % 2) as 0 | 1;
    return device.createBindGroup({
      label: `BindGroup-DenoiserTemporal-${currIdx}`,
      layout: this.temporalLayout,
      entries: [
        { binding: 0, resource: r.rawIndirectView },
        { binding: 1, resource: r.denoiseColorView[prevIdx] },
        { binding: 2, resource: r.denoiseMomentsView[prevIdx] },
        { binding: 3, resource: r.denoiseColorView[currIdx] },
        { binding: 4, resource: r.denoiseMomentsView[currIdx] },
        { binding: 5, resource: r.directLightView },
      ],
    });
  }

  private buildAtrousSequence(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): readonly GPUBindGroup[] {
    const momentsView = r.denoiseMomentsView[currIdx];
    return ATROUS_STEP_SIZES.map((step, i) => {
      const inView =
        i === 0
          ? r.denoiseColorView[currIdx]
          : r.atrousPingPongView[(i - 1) % 2 as 0 | 1];
      const outView = r.atrousPingPongView[(i % 2) as 0 | 1];
      return device.createBindGroup({
        label: `BindGroup-Atrous-P${currIdx}-Step${step}`,
        layout: this.atrousLayout,
        entries: [
          { binding: 0, resource: inView },
          { binding: 1, resource: momentsView },
          { binding: 2, resource: outView },
          { binding: 3, resource: { buffer: this.stepUniformBuffers[i]! } },
        ],
      });
    });
  }
}
