import type { ViewportResources } from '../core/FrameGraph';
import type { SceneManager } from '../scene/SceneManager';

/**
 * Canonical frequency-tiered `GPUBindGroupLayout`s shared across all 7 passes:
 * - `frameLayout` (`@group(0)`): per-frame uniforms & samplers
 * - `sceneLayout` (`@group(1)`): 6 read-only storage buffers + 3 texture arrays + HDRI
 * - `gbufferLayout` (`@group(2)` or `@group(1)` on non-RT passes): current + prev G-Buffer
 */
export interface SharedLayouts {
  readonly frameLayout: GPUBindGroupLayout;
  readonly sceneLayout: GPUBindGroupLayout;
  readonly gbufferLayout: GPUBindGroupLayout;
}

/**
 * Creates the three shared bind group layouts. Keeping `@group(1)` at exactly
 * 6 storage buffers ensures even passes binding 2 reservoir buffers in `@group(3)`
 * never exceed the baseline WebGPU limit of 8 storage buffers per shader stage.
 */
export function createSharedBindGroupLayouts(device: GPUDevice): SharedLayouts {
  const allStages =
    GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE;

  const frameLayout = device.createBindGroupLayout({
    label: 'Layout-Group0-Frame',
    entries: [
      {
        binding: 0,
        visibility: allStages,
        buffer: { type: 'uniform' },
      },
      {
        binding: 1,
        visibility: allStages,
        sampler: { type: 'filtering' },
      },
      {
        binding: 2,
        visibility: allStages,
        sampler: { type: 'non-filtering' },
      },
    ],
  });

  const sceneLayout = device.createBindGroupLayout({
    label: 'Layout-Group1-SceneDatabase',
    entries: [
      { binding: 0, visibility: allStages, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: allStages, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: allStages, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: allStages, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: allStages, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: allStages, buffer: { type: 'read-only-storage' } },
      {
        binding: 6,
        visibility: allStages,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      },
      {
        binding: 7,
        visibility: allStages,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      },
      {
        binding: 8,
        visibility: allStages,
        texture: { sampleType: 'float', viewDimension: '2d-array' },
      },
      {
        binding: 9,
        visibility: allStages,
        texture: { sampleType: 'float', viewDimension: '2d' },
      },
      {
        binding: 10,
        visibility: allStages,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
      {
        binding: 11,
        visibility: allStages,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
    ],
  });

  const gbufferLayout = device.createBindGroupLayout({
    label: 'Layout-GBuffer',
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
      {
        binding: 3,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
      {
        binding: 4,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'depth', viewDimension: '2d' },
      },
      {
        binding: 5,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
      {
        binding: 6,
        visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
      },
    ],
  });

  return { frameLayout, sceneLayout, gbufferLayout };
}

/**
 * Builds the `@group(0)` bind group containing `FrameUniforms` and shared samplers.
 */
export function createFrameBindGroup(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  uniformBuffer: GPUBuffer,
  linearSampler: GPUSampler,
  nearestSampler: GPUSampler
): GPUBindGroup {
  return device.createBindGroup({
    label: 'BindGroup-Frame',
    layout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: linearSampler },
      { binding: 2, resource: nearestSampler },
    ],
  });
}

/**
 * Builds the `@group(1)` scene database bind group; rebuilt only when an arena
 * grows or a new HDRI texture is uploaded (`SceneManager.gpuResourceVersionKey`).
 */
export function createSceneBindGroup(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  scene: SceneManager
): GPUBindGroup {
  return device.createBindGroup({
    label: 'BindGroup-SceneDatabase',
    layout,
    entries: [
      { binding: 0, resource: { buffer: scene.vertexArena.gpuBuffer } },
      { binding: 1, resource: { buffer: scene.indexArena.gpuBuffer } },
      { binding: 2, resource: { buffer: scene.bvhArena.gpuBuffer } },
      { binding: 3, resource: { buffer: scene.instancesGpuBuffer } },
      { binding: 4, resource: { buffer: scene.materials.buffer } },
      { binding: 5, resource: { buffer: scene.lights.emissiveTrianglesBuffer } },
      { binding: 6, resource: scene.textureTiers.getTierView(0) },
      { binding: 7, resource: scene.textureTiers.getTierView(1) },
      { binding: 8, resource: scene.textureTiers.getTierView(2) },
      { binding: 9, resource: scene.lights.environmentView },
      { binding: 10, resource: scene.lights.environmentAliasView },
      { binding: 11, resource: scene.triAccelAtlas.view },
    ],
  });
}

/**
 * Builds the `[0, 1]` ping-pong G-Buffer bind group pair so each frame reads
 * `gbufferNormalRoughDepth[curr]` alongside `gbufferNormalRoughDepth[prev]` for
 * temporal reprojection without per-frame bind group allocation.
 */
export function createGBufferBindGroupPair(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  r: ViewportResources
): readonly [GPUBindGroup, GPUBindGroup] {
  const build = (currIdx: 0 | 1): GPUBindGroup => {
    const prevIdx = ((currIdx + 1) % 2) as 0 | 1;
    return device.createBindGroup({
      label: `BindGroup-GBuffer-${currIdx}`,
      layout,
      entries: [
        { binding: 0, resource: r.gbufferNormalRoughDepthView[currIdx] },
        { binding: 1, resource: r.gbufferAlbedoMetallicView[currIdx] },
        { binding: 2, resource: r.gbufferMotionMetaView },
        { binding: 3, resource: r.gbufferEmissiveView },
        { binding: 4, resource: r.depthView },
        { binding: 5, resource: r.gbufferNormalRoughDepthView[prevIdx] },
        { binding: 6, resource: r.gbufferAlbedoMetallicView[prevIdx] },
      ],
    });
  };
  return [build(0), build(1)];
}
