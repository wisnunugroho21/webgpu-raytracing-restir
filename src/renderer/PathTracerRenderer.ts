import {
  FrameGraph,
  type RenderPassNode,
  type ViewportResources,
} from '../core/FrameGraph';
import {
  GpuContext,
  type GpuAdapterOption,
  type GpuAdapterPreference,
  type GpuCapabilities,
} from '../core/GpuContext';
import { GpuProfiler } from '../core/GpuProfiler';
import { PipelineCache } from '../core/PipelineCache';
import {
  GltfLoaderService,
  type LoadedModelPackage,
} from '../loaders/GltfLoaderService';
import { Camera } from '../scene/Camera';
import {
  createCeramicSphereModel,
  createCornellRoomModel,
  createEmissiveOrbModel,
  createGoldSphereModel,
  createTallBoxModel,
} from '../scene/ProceduralSceneBuilder';
import { SceneManager } from '../scene/SceneManager';
import {
  computeNormalizedModelScale,
  type TransformTRS,
} from '../scene/SceneTransformUtils';
import { FrameUniformWriter } from './FrameUniformWriter';
import { FRAME_UNIFORMS_STRIDE_BYTES } from './GpuStructs';
import {
  DEFAULT_RENDERER_SETTINGS,
  settingsRequireAccumReset,
  type RendererCallbacks,
  type RendererSettings,
  type RendererTelemetry,
} from './RendererSettings';
import {
  createFrameBindGroup,
  createGBufferBindGroupPair,
  createSceneBindGroup,
  createSharedBindGroupLayouts,
  type SharedLayouts,
} from './SharedBindGroups';
import {
  BloomPass,
  DenoiserPass,
  DirectLightPass,
  GBufferPass,
  RestirPtInitPass,
  RestirPtSpatialPass,
  RestirPtTemporalPass,
  TaaPass,
  TonemapPass,
  isDisposablePass,
  type BindGroupProvider,
  type SpatialReuseConfigProvider,
} from './passes';

export {
  DEFAULT_RENDERER_SETTINGS,
  type RendererCallbacks,
  type RendererSettings,
  type RendererTelemetry,
};

/** Throttled telemetry push cadence (~5.5 Hz) so Vue reactivity never competes with rendering. */
const TELEMETRY_INTERVAL_MS = 180;
/** Cap devicePixelRatio at 2x so 4K/Retina displays stay interactive. */
const MAX_RENDER_DPR = 2;

/**
 * Top-level WebGPU ReSTIR PT Path-Tracing Engine.
 * Designed to live outside Vue's deep reactive proxy (`shallowRef` / `markRaw`),
 * orchestrating the 9-pass FrameGraph and pushing throttled immutable snapshots
 * to the Pinia UI store.
 */
export class PathTracerRenderer
  implements BindGroupProvider, SpatialReuseConfigProvider
{
  public readonly camera = new Camera();
  public readonly capabilities: GpuCapabilities;
  public readonly activeAdapter: GpuAdapterOption;

  private readonly canvas: HTMLCanvasElement;
  private readonly gpu: GpuContext;
  private readonly cache: PipelineCache;
  private readonly profiler: GpuProfiler;
  private readonly frameGraph: FrameGraph;
  private readonly passes: readonly RenderPassNode[];
  private readonly scene: SceneManager;
  private readonly gltfLoader: GltfLoaderService;
  private readonly layouts: SharedLayouts;
  private readonly callbacks: RendererCallbacks;

  private readonly frameUniformBuffer: GPUBuffer;
  private readonly frameUniformWriter = new FrameUniformWriter();
  private readonly frameBindGroup: GPUBindGroup;

  private sceneBindGroup: GPUBindGroup;
  private sceneResourceKey: string;
  private gbufferBindGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private gbufferResourcesRef: ViewportResources | null = null;

  private settings: RendererSettings = DEFAULT_RENDERER_SETTINGS;
  private rafId: number | null = null;
  private running = false;
  private frameIndex = 0;
  private accumFrameCount = 0;
  private animatedOrbInstanceId: string | null = null;

  private lastFrameTimestamp = 0;
  private smoothedFrameMs = 16.6;
  private lastTelemetryPush = 0;
  private readonly pressedKeys = new Set<string>();

  private constructor(
    canvas: HTMLCanvasElement,
    gpu: GpuContext,
    cache: PipelineCache,
    profiler: GpuProfiler,
    frameGraph: FrameGraph,
    passes: readonly RenderPassNode[],
    scene: SceneManager,
    gltfLoader: GltfLoaderService,
    layouts: SharedLayouts,
    frameUniformBuffer: GPUBuffer,
    frameBindGroup: GPUBindGroup,
    sceneBindGroup: GPUBindGroup,
    callbacks: RendererCallbacks
  ) {
    this.canvas = canvas;
    this.gpu = gpu;
    this.capabilities = gpu.capabilities;
    this.activeAdapter = gpu.adapterInfo;
    this.cache = cache;
    this.profiler = profiler;
    this.frameGraph = frameGraph;
    this.passes = passes;
    this.scene = scene;
    this.gltfLoader = gltfLoader;
    this.layouts = layouts;
    this.frameUniformBuffer = frameUniformBuffer;
    this.frameBindGroup = frameBindGroup;
    this.sceneBindGroup = sceneBindGroup;
    this.sceneResourceKey = scene.gpuResourceVersionKey;
    this.callbacks = callbacks;
  }

  /**
   * Asynchronously negotiates the WebGPU adapter/device, compiles all 9 FrameGraph
   * render & compute pipelines in parallel, loads the default Cornell Box scene,
   * and sizes viewport textures to match the mounted `<canvas>`.
   *
   * @param canvas - Target HTML `<canvas>` bound to the WebGPU swapchain.
   * @param callbacks - Optional telemetry, scene-change, and error handlers for Vue/Pinia.
   * @param adapterPreference - Power/fallback profile passed to `requestAdapter()`.
   */
  public static async create(
    canvas: HTMLCanvasElement,
    callbacks: RendererCallbacks = {},
    adapterPreference: GpuAdapterPreference = 'high-performance'
  ): Promise<PathTracerRenderer> {
    const gpu = await GpuContext.create({
      canvas,
      adapterPreference,
      onError: callbacks.onError,
      onDeviceLost: callbacks.onError,
    });
    const device = gpu.device;

    const cache = new PipelineCache(device);
    const profiler = new GpuProfiler(device, gpu.capabilities.hasTimestampQuery);
    const frameGraph = new FrameGraph(device, profiler);
    const scene = new SceneManager(device, gpu.capabilities.maxTextureArrayLayers);
    const gltfLoader = new GltfLoaderService();
    const layouts = createSharedBindGroupLayouts(device);

    const frameUniformBuffer = device.createBuffer({
      label: 'FrameUniformsBuffer',
      size: FRAME_UNIFORMS_STRIDE_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const linearSampler = device.createSampler({
      label: 'LinearAnisoWrapSampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 16,
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });

    const nearestSampler = device.createSampler({
      label: 'NearestClampSampler',
      magFilter: 'nearest',
      minFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    const frameBindGroup = createFrameBindGroup(
      device,
      layouts.frameLayout,
      frameUniformBuffer,
      linearSampler,
      nearestSampler
    );
    const sceneBindGroup = createSceneBindGroup(device, layouts.sceneLayout, scene);

    // Late-bound proxies avoid circular construction order between passes and renderer
    let rendererRef: PathTracerRenderer | null = null;
    const provider: BindGroupProvider = {
      getFrameBindGroup: () => rendererRef!.getFrameBindGroup(),
      getSceneBindGroup: () => rendererRef!.getSceneBindGroup(),
      getGBufferBindGroup: (p) => rendererRef!.getGBufferBindGroup(p),
    };
    const spatialCfgProvider: SpatialReuseConfigProvider = {
      getSpatialPassCount: () => rendererRef!.getSpatialPassCount(),
      getSpatialRadiusPx: () => rendererRef!.getSpatialRadiusPx(),
      getSpatialTapCount: () => rendererRef!.getSpatialTapCount(),
    };

    const passes: readonly RenderPassNode[] = await Promise.all([
      GBufferPass.create(device, cache, layouts, scene, provider),
      DirectLightPass.create(device, cache, layouts, provider),
      RestirPtInitPass.create(device, cache, layouts, provider),
      RestirPtTemporalPass.create(device, cache, layouts, provider),
      RestirPtSpatialPass.create(device, cache, layouts, provider, spatialCfgProvider),
      DenoiserPass.create(device, cache, layouts, provider),
      TaaPass.create(device, cache, layouts, provider),
      BloomPass.create(device, cache, layouts, provider),
      TonemapPass.create(device, cache, layouts, gpu.presentationFormat, provider),
    ]);

    frameGraph.setPasses(passes);

    const renderer = new PathTracerRenderer(
      canvas,
      gpu,
      cache,
      profiler,
      frameGraph,
      passes,
      scene,
      gltfLoader,
      layouts,
      frameUniformBuffer,
      frameBindGroup,
      sceneBindGroup,
      callbacks
    );
    rendererRef = renderer;

    renderer.loadDefaultCornellScene();
    renderer.resize(canvas.clientWidth || 1280, canvas.clientHeight || 720);
    return renderer;
  }

  // BindGroupProvider & SpatialReuseConfigProvider implementations
  public getFrameBindGroup(): GPUBindGroup {
    return this.frameBindGroup;
  }

  public getSceneBindGroup(): GPUBindGroup {
    const currKey = this.scene.gpuResourceVersionKey;
    if (currKey !== this.sceneResourceKey) {
      this.sceneResourceKey = currKey;
      this.sceneBindGroup = createSceneBindGroup(
        this.gpu.device,
        this.layouts.sceneLayout,
        this.scene
      );
    }
    return this.sceneBindGroup;
  }

  public getGBufferBindGroup(pingPong: 0 | 1): GPUBindGroup {
    const resources = this.frameGraph.viewportResources!;
    if (this.gbufferResourcesRef !== resources || !this.gbufferBindGroups) {
      this.gbufferResourcesRef = resources;
      this.gbufferBindGroups = createGBufferBindGroupPair(
        this.gpu.device,
        this.layouts.gbufferLayout,
        resources
      );
    }
    return this.gbufferBindGroups[pingPong];
  }

  public getSpatialPassCount(): 1 | 2 {
    return this.settings.spatialPassCount;
  }

  public getSpatialRadiusPx(): number {
    return this.settings.spatialRadiusPx;
  }

  public getSpatialTapCount(): number {
    return this.settings.spatialTaps;
  }

  /**
   * Applies updated UI settings and resets progressive reference path-tracing
   * accumulation whenever lighting, bounce depth, or material model settings change.
   */
  public updateSettings(next: RendererSettings): void {
    const shouldReset = settingsRequireAccumReset(this.settings, next);
    this.settings = next;
    if (shouldReset) {
      this.accumFrameCount = 0;
    }
  }

  /**
   * Resizes the swapchain canvas (clamped to `dpr <= 2`) and reallocates
   * FrameGraph viewport textures & reservoir buffers on dimension changes.
   */
  public resize(cssWidth: number, cssHeight: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_RENDER_DPR);
    const width = Math.max(64, Math.floor(cssWidth * dpr));
    const height = Math.max(64, Math.floor(cssHeight * dpr));

    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }

    const resized = this.frameGraph.ensureSize(width, height);
    if (resized) {
      this.gbufferBindGroups = null;
      this.gbufferResourcesRef = null;
      this.accumFrameCount = 0;
      this.frameIndex = 0;
    }
  }

  /** Starts the `requestAnimationFrame` render loop if not already running. */
  public start(): void {
    if (this.running) {
      return;
    }
    this.running = true;
    this.lastFrameTimestamp = performance.now();
    const tick = (now: number) => {
      if (!this.running) {
        return;
      }
      this.renderFrame(now);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  /** Pauses the `requestAnimationFrame` render loop without destroying GPU resources. */
  public stop(): void {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  /** Tracks WASD/QE keyboard state for smooth camera fly-through navigation. */
  public setKeyState(code: string, isDown: boolean): void {
    if (isDown) {
      this.pressedKeys.add(code);
    } else {
      this.pressedKeys.delete(code);
    }
  }

  /**
   * Populates the default Cornell Box scene with diffuse red/green walls, ceiling
   * area light, matte plinth, metallic gold sphere, ceramic sphere, and emissive orb.
   */
  public loadDefaultCornellScene(): void {
    this.scene.clearAllInstances();
    const room = this.scene.registerModel(createCornellRoomModel());
    const tallBox = this.scene.registerModel(createTallBoxModel());
    const goldSphere = this.scene.registerModel(createGoldSphereModel());
    const ceramicSphere = this.scene.registerModel(createCeramicSphereModel());
    const orb = this.scene.registerModel(createEmissiveOrbModel());

    this.scene.instantiateModel(
      room.id,
      { position: [0, 0, 0], rotationDeg: [0, 0, 0], scale: [1, 1, 1] },
      'Cornell Room'
    );
    this.scene.instantiateModel(
      tallBox.id,
      { position: [-0.52, 0.65, -0.35], rotationDeg: [0, 22, 0], scale: [1, 1, 1] },
      'Tall Plinth'
    );
    this.scene.instantiateModel(
      goldSphere.id,
      { position: [-0.52, 1.64, -0.35], rotationDeg: [0, 0, 0], scale: [0.85, 0.85, 0.85] },
      'Brushed Gold Sphere'
    );
    this.scene.instantiateModel(
      ceramicSphere.id,
      { position: [0.48, 0.34, 0.22], rotationDeg: [0, 0, 0], scale: [1.05, 1.05, 1.05] },
      'Cobalt Ceramic Sphere'
    );
    const orbInst = this.scene.instantiateModel(
      orb.id,
      { position: [0.55, 1.25, -0.32], rotationDeg: [0, 0, 0], scale: [1, 1, 1] },
      'Dynamic Emissive Orb'
    );
    this.animatedOrbInstanceId = orbInst.id;

    this.camera.resetToCornellView();
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  /**
   * Loads one or more `.glb` / `.gltf` (or `.hdr` environment) files dropped by the user
   * and auto-scales each model neatly into the active scene.
   */
  public async importFiles(files: readonly File[]): Promise<void> {
    const hdrFile = files.find((f) => f.name.toLowerCase().endsWith('.hdr'));
    if (hdrFile) {
      const buf = await hdrFile.arrayBuffer();
      this.scene.lights.loadRadianceHdr(buf);
      this.accumFrameCount = 0;
    }

    const modelFiles = files.filter((f) => !f.name.toLowerCase().endsWith('.hdr'));
    if (modelFiles.length === 0) {
      return;
    }

    const packages = await this.gltfLoader.loadFromFiles(modelFiles);
    this.registerAndPlaceModelPackages(packages);
  }

  /** Fetches and instantiates a remote or bundled `.glb`/`.gltf` asset by URL. */
  public async importModelUrl(url: string, transform?: TransformTRS): Promise<void> {
    const pkg = await this.gltfLoader.loadFromUrl(url);
    this.registerAndPlaceModelPackages([pkg], transform);
  }

  /** Spawns a new scene instance of an already-registered model (zero BLAS rebuild). */
  public instantiateRegisteredModel(modelId: string): void {
    const offsetX = (Math.random() - 0.5) * 1.4;
    const offsetZ = (Math.random() - 0.5) * 1.4;
    const bounds = this.scene.getModelBounds(modelId);
    const autoScale = computeNormalizedModelScale(bounds);
    const minY = bounds ? bounds.minY * autoScale : 0;

    this.scene.instantiateModel(modelId, {
      position: [offsetX, Math.max(0.01, -minY), offsetZ],
      rotationDeg: [0, Math.round(Math.random() * 360), 0],
      scale: [autoScale, autoScale, autoScale],
    });
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  /** Applies an updated TRS transform to an instance and resets progressive accumulation. */
  public updateInstanceTransform(instanceId: string, trs: TransformTRS): void {
    this.scene.updateInstanceTransform(instanceId, trs);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  /** Clones an instance with a horizontal offset, sharing its underlying mesh & BLAS. */
  public duplicateInstance(instanceId: string): void {
    this.scene.duplicateInstance(instanceId);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  /** Toggles an instance's visibility in both G-Buffer rasterization and TLAS ray tracing. */
  public toggleInstanceVisibility(instanceId: string): void {
    this.scene.toggleInstanceVisibility(instanceId);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  /** Removes an instance and automatically reclaims unused dynamic model VRAM. */
  public removeInstance(instanceId: string): void {
    if (instanceId === this.animatedOrbInstanceId) {
      this.animatedOrbInstanceId = null;
    }
    this.scene.removeInstance(instanceId);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  /** Stops the render loop and releases all WebGPU pipelines, buffers, textures, and workers. */
  public destroy(): void {
    this.stop();
    for (const pass of this.passes) {
      if (isDisposablePass(pass)) {
        pass.destroy();
      }
    }
    this.frameGraph.destroy();
    this.profiler.destroy();
    this.scene.destroy();
    this.gltfLoader.destroy();
    this.frameUniformBuffer.destroy();
    this.cache.clear();
    this.gpu.destroy();
  }

  private registerAndPlaceModelPackages(
    packages: readonly LoadedModelPackage[],
    explicitTransform?: TransformTRS
  ): void {
    packages.forEach((pkg, idx) => {
      const summary = this.scene.registerModel(pkg);
      const scale = computeNormalizedModelScale(pkg.modelBounds);
      const yLift = -pkg.modelBounds.minY * scale;
      const spreadX = packages.length > 1 ? (idx - (packages.length - 1) * 0.5) * 0.9 : 0;

      const transform: TransformTRS = explicitTransform ?? {
        position: [spreadX, Math.max(0.01, yLift), 0.15],
        rotationDeg: [0, 0, 0],
        scale: [scale, scale, scale],
      };

      this.scene.instantiateModel(summary.id, transform, pkg.name);
    });
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  /**
   * Executes one complete hybrid raster + ReSTIR PT compute frame:
   * updates animated instances/camera, syncs dirty TLAS/emissives, uploads
   * `FrameUniforms`, dispatches all 9 FrameGraph passes, and commits previous
   * transforms for next frame's motion vectors.
   */
  private renderFrame(now: number): void {
    const dtMs = Math.max(0.1, now - this.lastFrameTimestamp);
    this.lastFrameTimestamp = now;
    this.smoothedFrameMs = this.smoothedFrameMs * 0.9 + dtMs * 0.1;

    this.processKeyboardCameraMotion();
    this.updateDynamicLights(now);

    const resources = this.frameGraph.viewportResources;
    if (!resources) {
      return;
    }

    const sceneChanged = this.scene.syncFrameToGpu();
    const useJitter =
      (this.settings.enableTaa || this.settings.enableDenoiser) &&
      !this.settings.referenceMode;
    const camSnap = this.camera.buildFrameSnapshot(
      resources.width,
      resources.height,
      this.frameIndex,
      useJitter
    );

    if (sceneChanged || camSnap.movedThisFrame) {
      this.accumFrameCount = 1;
    } else {
      this.accumFrameCount += 1;
    }

    this.frameUniformWriter.upload(this.gpu.device, this.frameUniformBuffer, {
      camera: camSnap,
      settings: this.settings,
      width: resources.width,
      height: resources.height,
      frameIndex: this.frameIndex,
      accumFrameCount: this.accumFrameCount,
      emissiveTriangleCount: this.scene.lights.emissiveTriangleCount,
      activePrimitiveInstanceCount: this.scene.activePrimitiveInstanceCount,
      totalEmissivePower: this.scene.lights.totalEmissivePower,
      totalHdriPower: this.scene.lights.totalHdriPower,
      hdriDimensions: this.scene.lights.hdriDimensions,
      isSceneStatic: !sceneChanged && !this.settings.animateOrb,
    });

    const swapchainView = this.gpu.context.getCurrentTexture().createView();
    this.frameGraph.executeFrame(swapchainView, this.frameIndex);

    this.scene.commitPreviousTransforms();
    this.frameIndex += 1;

    if (now - this.lastTelemetryPush >= TELEMETRY_INTERVAL_MS) {
      this.lastTelemetryPush = now;
      this.pushTelemetry(resources.width, resources.height);
    }
  }

  private updateDynamicLights(now: number): void {
    if (!this.settings.animateOrb || !this.animatedOrbInstanceId) {
      return;
    }
    const t = now * 0.0012;
    this.scene.updateInstanceTransform(this.animatedOrbInstanceId, {
      position: [Math.cos(t) * 0.72, 1.15 + Math.sin(t * 1.7) * 0.38, Math.sin(t) * 0.52],
      rotationDeg: [0, (t * 45) % 360, 0],
      scale: [1, 1, 1],
    });
  }

  private pushTelemetry(width: number, height: number): void {
    this.callbacks.onTelemetry?.({
      fps: Math.round(1000 / Math.max(0.1, this.smoothedFrameMs)),
      frameTimeMs: this.smoothedFrameMs,
      gpuTotalMs: this.profiler.totalGpuMs,
      accumSamples: this.accumFrameCount,
      passTimings: this.profiler.passTimings,
      stats: this.scene.getStats(),
      resolution: [width, height],
    });
  }

  private processKeyboardCameraMotion(): void {
    if (this.pressedKeys.size === 0) {
      return;
    }
    const fwd =
      (this.pressedKeys.has('KeyW') ? 1 : 0) - (this.pressedKeys.has('KeyS') ? 1 : 0);
    const right =
      (this.pressedKeys.has('KeyD') ? 1 : 0) - (this.pressedKeys.has('KeyA') ? 1 : 0);
    const up =
      (this.pressedKeys.has('KeyE') ? 1 : 0) - (this.pressedKeys.has('KeyQ') ? 1 : 0);
    if (fwd !== 0 || right !== 0 || up !== 0) {
      this.camera.moveLocal(fwd, right, up);
    }
  }

  private emitSceneChanged(): void {
    this.callbacks.onSceneChanged?.(
      this.scene.getModelSummaries(),
      this.scene.getInstanceSummaries()
    );
  }
}
