import type {
  FramePassContext,
  ViewportResources,
} from '../../core/FrameGraph';
import type { PipelineCache } from '../../core/PipelineCache';
import atrousWgsl from '../../shaders/denoise/atrous.wgsl';
import temporalAccumWgsl from '../../shaders/denoise/temporal_accum.wgsl';
import type { SharedLayouts } from '../SharedBindGroups';
import type {
  BindGroupProvider,
  DisposableRenderPassNode,
} from './PassContracts';

/** Dyadic À-Trous filter dilation steps covering a ~33x33 effective footprint in 4 passes. */
const ATROUS_STEP_SIZES = [1, 2, 4, 8] as const;

/**
 * Pass 6 (Dual-Channel Diffuse & Specular SVGF Spatiotemporal Denoiser):
 * - Sub-pass 6A (`temporal_accum.wgsl`): surface-reprojects Diffuse and
 *   virtual-hit-reprojects Specular, accumulating 1st/2nd luminance moments.
 * - Sub-pass 6B (`atrous.wgsl`): runs 4 roughness-adaptive À-Trous wavelet
 *   iterations and remodulates Diffuse + Specular + Emissive into `hdrResolvedTex`.
 */
export class DenoiserPass implements DisposableRenderPassNode {
  public readonly name = '6. Dual SVGF Denoiser';
  private readonly temporalPipeline: GPUComputePipeline;
  private readonly atrousPipeline: GPUComputePipeline;
  private readonly temporalLayout: GPUBindGroupLayout;
  private readonly atrousLayout: GPUBindGroupLayout;
  private readonly bindings: BindGroupProvider;
  private readonly stepUniformBuffers: readonly GPUBuffer[];

  private cachedResourcesRef: ViewportResources | null = null;
  private cachedTemporalGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private cachedAtrousGroups: readonly [readonly GPUBindGroup[], readonly GPUBindGroup[]] | null =
    null;

  private constructor(
    temporalPipeline: GPUComputePipeline,
    atrousPipeline: GPUComputePipeline,
    temporalLayout: GPUBindGroupLayout,
    atrousLayout: GPUBindGroupLayout,
    bindings: BindGroupProvider,
    stepUniformBuffers: readonly GPUBuffer[]
  ) {
    this.temporalPipeline = temporalPipeline;
    this.atrousPipeline = atrousPipeline;
    this.temporalLayout = temporalLayout;
    this.atrousLayout = atrousLayout;
    this.bindings = bindings;
    this.stepUniformBuffers = stepUniformBuffers;
  }

  public static async create(
    device: GPUDevice,
    cache: PipelineCache,
    layouts: SharedLayouts,
    bindings: BindGroupProvider
  ): Promise<DenoiserPass> {
    const texEntry = (binding: number): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
    });
    const outTexEntry = (binding: number): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      storageTexture: { access: 'write-only', format: 'rgba16float' },
    });

    const temporalLayout = device.createBindGroupLayout({
      label: 'Layout-DualDenoiserTemporal-Group2',
      entries: [
        texEntry(0),
        texEntry(1),
        texEntry(2),
        texEntry(3),
        texEntry(4),
        texEntry(5),
        texEntry(6),
        texEntry(7),
        outTexEntry(8),
        outTexEntry(9),
        outTexEntry(10),
        outTexEntry(11),
      ],
    });

    const atrousLayout = device.createBindGroupLayout({
      label: 'Layout-DualDenoiserAtrous-Group2',
      entries: [
        texEntry(0),
        texEntry(1),
        texEntry(2),
        texEntry(3),
        outTexEntry(4),
        outTexEntry(5),
        outTexEntry(6),
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const temporalMod = cache.getOrCreateShaderModule('DualDenoiserTemporal', temporalAccumWgsl);
    const atrousMod = cache.getOrCreateHalfSpecializedShaderModule(
      'DualDenoiserAtrous',
      atrousWgsl
    );

    const temporalPipeline = await cache.getOrCreateComputePipeline('DualDenoiserTemporal', {
      label: 'Pipeline-DualDenoiserTemporal',
      layout: device.createPipelineLayout({
        label: 'PipelineLayout-DualDenoiserTemporal',
        bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, temporalLayout],
      }),
      compute: { module: temporalMod, entryPoint: 'main' },
    });

    const atrousPipeline = await cache.getOrCreateComputePipeline('DualDenoiserAtrous', {
      label: 'Pipeline-DualDenoiserAtrous',
      layout: device.createPipelineLayout({
        label: 'PipelineLayout-DualDenoiserAtrous',
        bindGroupLayouts: [layouts.frameLayout, layouts.gbufferLayout, atrousLayout],
      }),
      compute: { module: atrousMod, entryPoint: 'main' },
    });

    const stepUniformBuffers = ATROUS_STEP_SIZES.map((step, i) => {
      const isFinal = i === ATROUS_STEP_SIZES.length - 1 ? 1 : 0;
      const buf = device.createBuffer({
        label: `DualAtrousStep-${step}`,
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, new Uint32Array([step, isFinal, 0, 0]));
      return buf;
    });

    return new DenoiserPass(
      temporalPipeline,
      atrousPipeline,
      temporalLayout,
      atrousLayout,
      bindings,
      stepUniformBuffers
    );
  }

  public execute(ctx: FramePassContext): void {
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

    // 6A: Dual-channel temporal accumulation
    pass.setPipeline(this.temporalPipeline);
    pass.setBindGroup(0, frameGroup);
    pass.setBindGroup(1, gbGroup);
    pass.setBindGroup(2, this.cachedTemporalGroups[ctx.currPingPong]);
    pass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);

    // 6B: 4-iteration roughness-adaptive À-Trous + final HDR remodulation
    pass.setPipeline(this.atrousPipeline);
    pass.setBindGroup(0, frameGroup);
    pass.setBindGroup(1, gbGroup);
    for (const group of this.cachedAtrousGroups[ctx.currPingPong]) {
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
      label: `BindGroup-DualDenoiserTemporal-${currIdx}`,
      layout: this.temporalLayout,
      entries: [
        { binding: 0, resource: r.directDiffuseView },
        { binding: 1, resource: r.directSpecularView },
        { binding: 2, resource: r.indirectDiffuseView },
        { binding: 3, resource: r.indirectSpecularView },
        { binding: 4, resource: r.denoiseDiffColorView[prevIdx] },
        { binding: 5, resource: r.denoiseDiffMomentsView[prevIdx] },
        { binding: 6, resource: r.denoiseSpecColorView[prevIdx] },
        { binding: 7, resource: r.denoiseSpecMomentsView[prevIdx] },
        { binding: 8, resource: r.denoiseDiffColorView[currIdx] },
        { binding: 9, resource: r.denoiseDiffMomentsView[currIdx] },
        { binding: 10, resource: r.denoiseSpecColorView[currIdx] },
        { binding: 11, resource: r.denoiseSpecMomentsView[currIdx] },
      ],
    });
  }

  private buildAtrousSequence(
    device: GPUDevice,
    r: ViewportResources,
    currIdx: 0 | 1
  ): readonly GPUBindGroup[] {
    const diffMomView = r.denoiseDiffMomentsView[currIdx];
    const specMomView = r.denoiseSpecMomentsView[currIdx];
    return ATROUS_STEP_SIZES.map((step, i) => {
      const inDiffView =
        i === 0
          ? r.denoiseDiffColorView[currIdx]
          : r.atrousDiffPingPongView[((i - 1) % 2) as 0 | 1];
      const inSpecView =
        i === 0
          ? r.denoiseSpecColorView[currIdx]
          : r.atrousSpecPingPongView[((i - 1) % 2) as 0 | 1];
      const outDiffView = r.atrousDiffPingPongView[(i % 2) as 0 | 1];
      const outSpecView = r.atrousSpecPingPongView[(i % 2) as 0 | 1];
      return device.createBindGroup({
        label: `BindGroup-DualAtrous-P${currIdx}-Step${step}`,
        layout: this.atrousLayout,
        entries: [
          { binding: 0, resource: inDiffView },
          { binding: 1, resource: diffMomView },
          { binding: 2, resource: inSpecView },
          { binding: 3, resource: specMomView },
          { binding: 4, resource: outDiffView },
          { binding: 5, resource: outSpecView },
          { binding: 6, resource: r.hdrResolvedView },
          { binding: 7, resource: { buffer: this.stepUniformBuffers[i]! } },
        ],
      });
    });
  }
}
