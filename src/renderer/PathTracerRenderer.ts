import { FrameGraph, type ViewportResources } from '../core/FrameGraph';
import {
  GpuContext,
  type GpuAdapterOption,
  type GpuAdapterPreference,
  type GpuCapabilities,
} from '../core/GpuContext';
import { GpuProfiler, type PassTimingSample } from '../core/GpuProfiler';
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
import {
  SceneManager,
  type SceneGpuStats,
  type SceneInstanceSummary,
  type SceneModelSummary,
  type TransformTRS,
} from '../scene/SceneManager';
import {
  DEBUG_VIEW_MODE_INDEX,
  FRAME_UNIFORMS_STRIDE_BYTES,
  FRAME_UNIFORMS_WORDS,
  PATH_RESERVOIR_STRIDE_BYTES,
  RESTIR_FLAG_DENOISER,
  RESTIR_FLAG_HDRI,
  RESTIR_FLAG_HISTORY_VALID,
  RESTIR_FLAG_IDENTICAL_PRIMARY_DOMAIN,
  RESTIR_FLAG_DENOISE_HISTORY_VALID,
  RESTIR_FLAG_REFERENCE_MODE,
  RESTIR_FLAG_SPATIAL,
  RESTIR_FLAG_SUN_LIGHT,
  RESTIR_FLAG_TEMPORAL,
  RESTIR_FLAG_VISIBILITY_CHECK,
  type DebugViewMode,
} from './GpuStructs';
import {
  createFrameBindGroup,
  createGBufferBindGroupPair,
  createSceneBindGroup,
  createSharedBindGroupLayouts,
  type SharedLayouts,
} from './SharedBindGroups';
import { DenoiserPass } from './passes/DenoiserPass';
import { DirectLightPass } from './passes/DirectLightPass';
import { GBufferPass, type BindGroupProvider } from './passes/GBufferPass';
import { RestirPtInitPass } from './passes/RestirPtInitPass';
import {
  RestirPtSpatialPass,
  type SpatialReuseConfigProvider,
} from './passes/RestirPtSpatialPass';
import { RestirPtTemporalPass } from './passes/RestirPtTemporalPass';
import { TonemapPass } from './passes/TonemapPass';

/**
 * Immutable user-facing rendering configuration mirrored from the Pinia UI store.
 */
export interface RendererSettings {
  readonly pathSamplingDivisor: 1 | 2 | 4 | 8 | 16;
  readonly reuseSamplingDivisor: 1 | 2 | 4 | 8;
  readonly enableSubpixelJitter: boolean;
  readonly denoiserIterations: 2 | 4;
  readonly enableTemporalReuse: boolean;
  readonly enableSpatialReuse: boolean;
  readonly spatialPassCount: 1 | 2;
  readonly spatialTaps: number;
  readonly spatialRadiusPx: number;
  readonly enableVisibilityCheck: boolean;
  readonly maxTemporalM: number;
  readonly jacobianClamp: number;
  readonly maxBounces: number;
  readonly minReconnectRoughness: number;
  readonly minReconnectDist: number;
  readonly maxReplayBounces: number;
  readonly enableDenoiser: boolean;
  readonly referenceMode: boolean;
  readonly debugMode: DebugViewMode;
  readonly splitScreenX: number;
  readonly enableSunLight: boolean;
  readonly sunAzimuthDeg: number;
  readonly sunElevationDeg: number;
  readonly sunIntensity: number;
  readonly enableHdri: boolean;
  readonly hdriIntensity: number;
  readonly exposureEv: number;
  readonly tonemapMode: 'agx' | 'aces';
  readonly animateOrb: boolean;
}

export const DEFAULT_RENDERER_SETTINGS: RendererSettings = {
  pathSamplingDivisor: 8,
  reuseSamplingDivisor: 4,
  enableSubpixelJitter: false,
  denoiserIterations: 2,
  enableTemporalReuse: true,
  enableSpatialReuse: true,
  spatialPassCount: 1,
  spatialTaps: 1,
  spatialRadiusPx: 26,
  enableVisibilityCheck: true,
  maxTemporalM: 20,
  jacobianClamp: 10.0,
  maxBounces: 3,
  minReconnectRoughness: 0.2,
  minReconnectDist: 0.08,
  maxReplayBounces: 4,
  enableDenoiser: true,
  referenceMode: false,
  debugMode: 'final',
  splitScreenX: 0.5,
  enableSunLight: false,
  sunAzimuthDeg: 38,
  sunElevationDeg: 48,
  sunIntensity: 3.5,
  enableHdri: true,
  hdriIntensity: 0.45,
  exposureEv: 0.0,
  tonemapMode: 'agx',
  animateOrb: false,
};

/**
 * Throttled (~5 Hz) performance & scene summary snapshot pushed to the Vue UI.
 */
export interface RendererTelemetry {
  readonly fps: number;
  readonly frameTimeMs: number;
  readonly gpuTotalMs: number;
  readonly accumSamples: number;
  readonly passTimings: readonly PassTimingSample[];
  readonly stats: SceneGpuStats;
  readonly resolution: readonly [number, number];
}

export interface RendererCallbacks {
  readonly onTelemetry?: (telemetry: RendererTelemetry) => void;
  readonly onSceneChanged?: (
    models: readonly SceneModelSummary[],
    instances: readonly SceneInstanceSummary[]
  ) => void;
  readonly onError?: (message: string) => void;
}

/**
 * Top-level WebGPU ReSTIR PT Path-Tracing Engine.
 * Designed to live outside Vue's deep reactive proxy (`shallowRef` / `markRaw`),
 * pushing throttled immutable snapshots to the Pinia UI store.
 */
export class PathTracerRenderer
  implements BindGroupProvider, SpatialReuseConfigProvider
{
  public readonly camera = new Camera();
  public readonly capabilities: GpuCapabilities;
  public readonly activeAdapter: GpuAdapterOption;

  private readonly gpu: GpuContext;
  private readonly cache: PipelineCache;
  private readonly profiler: GpuProfiler;
  private readonly frameGraph: FrameGraph;
  private readonly scene: SceneManager;
  private readonly gltfLoader: GltfLoaderService;
  private readonly layouts: SharedLayouts;
  private readonly callbacks: RendererCallbacks;

  private readonly frameUniformBuffer: GPUBuffer;
  private readonly frameStaging = new ArrayBuffer(FRAME_UNIFORMS_STRIDE_BYTES);
  private readonly frameBindGroup: GPUBindGroup;

  private sceneBindGroup: GPUBindGroup;
  private sceneResourceKey: string;
  private gbufferBindGroups: readonly [GPUBindGroup, GPUBindGroup] | null = null;
  private gbufferResourcesRef: ViewportResources | null = null;

  private readonly spatialPass: RestirPtSpatialPass;
  private readonly denoiserPass: DenoiserPass;

  private settings: RendererSettings = DEFAULT_RENDERER_SETTINGS;
  private rafId: number | null = null;
  private running = false;
  private inFlightFrames = 0;
  private frameIndex = 0;
  private accumFrameCount = 0;
  private reservoirHistoryValid = false;
  private identicalPrimaryDomain = false;
  private denoiseHistoryValid = false;
  private animatedOrbInstanceId: string | null = null;

  private lastFrameTimestamp = 0;
  private smoothedFrameMs = 16.6;
  private lastTelemetryPush = 0;
  private pressedKeys = new Set<string>();
  private canvas: HTMLCanvasElement;

  private constructor(
    canvas: HTMLCanvasElement,
    gpu: GpuContext,
    cache: PipelineCache,
    profiler: GpuProfiler,
    frameGraph: FrameGraph,
    scene: SceneManager,
    gltfLoader: GltfLoaderService,
    layouts: SharedLayouts,
    frameUniformBuffer: GPUBuffer,
    frameBindGroup: GPUBindGroup,
    sceneBindGroup: GPUBindGroup,
    spatialPass: RestirPtSpatialPass,
    denoiserPass: DenoiserPass,
    callbacks: RendererCallbacks
  ) {
    this.canvas = canvas;
    this.gpu = gpu;
    this.capabilities = gpu.capabilities;
    this.activeAdapter = gpu.adapterInfo;
    this.cache = cache;
    this.profiler = profiler;
    this.frameGraph = frameGraph;
    this.scene = scene;
    this.gltfLoader = gltfLoader;
    this.layouts = layouts;
    this.frameUniformBuffer = frameUniformBuffer;
    this.frameBindGroup = frameBindGroup;
    this.sceneBindGroup = sceneBindGroup;
    this.sceneResourceKey = scene.gpuResourceVersionKey;
    this.spatialPass = spatialPass;
    this.denoiserPass = denoiserPass;
    this.callbacks = callbacks;
  }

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
      label: 'LinearWrapSampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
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

    // Build passes through a late-bound proxy to avoid circular constructor ordering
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

    const [
      gbufferPass,
      directPass,
      ptInitPass,
      ptTemporalPass,
      ptSpatialPass,
      denoiserPass,
      tonemapPass,
    ] = await Promise.all([
      GBufferPass.create(device, cache, layouts, scene, provider),
      DirectLightPass.create(device, cache, layouts, provider, () => rendererRef!.settings.referenceMode || rendererRef!.settings.debugMode === "splitReference"),
      RestirPtInitPass.create(device, cache, layouts, provider, () => rendererRef!.settings.pathSamplingDivisor),
      RestirPtTemporalPass.create(device, cache, layouts, provider, () => rendererRef!.identicalPrimaryDomain),
      RestirPtSpatialPass.create(device, cache, layouts, provider, spatialCfgProvider),
      DenoiserPass.create(device, cache, layouts, provider, () => rendererRef!.settings.enableDenoiser ? rendererRef!.settings.denoiserIterations : 0),
      TonemapPass.create(device, cache, layouts, gpu.presentationFormat, provider),
    ]);

    frameGraph.setPasses([
      gbufferPass,
      directPass,
      ptInitPass,
      ptTemporalPass,
      ptSpatialPass,
      denoiserPass,
      tonemapPass,
    ]);

    const renderer = new PathTracerRenderer(
      canvas,
      gpu,
      cache,
      profiler,
      frameGraph,
      scene,
      gltfLoader,
      layouts,
      frameUniformBuffer,
      frameBindGroup,
      sceneBindGroup,
      ptSpatialPass,
      denoiserPass,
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
    const r = this.frameGraph.viewportResources!;
    if (this.gbufferResourcesRef !== r || !this.gbufferBindGroups) {
      this.gbufferResourcesRef = r;
      this.gbufferBindGroups = createGBufferBindGroupPair(
        this.gpu.device,
        this.layouts.gbufferLayout,
        r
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
   * accumulation whenever lighting, bounce count, or view mode parameters change.
   */
  public updateSettings(next: RendererSettings): void {
    const needsTransportReset =
      next.enableSunLight !== this.settings.enableSunLight ||
      next.sunAzimuthDeg !== this.settings.sunAzimuthDeg ||
      next.sunElevationDeg !== this.settings.sunElevationDeg ||
      next.sunIntensity !== this.settings.sunIntensity ||
      next.enableHdri !== this.settings.enableHdri ||
      next.hdriIntensity !== this.settings.hdriIntensity ||
      next.maxBounces !== this.settings.maxBounces;
    const needsReuseReset = needsTransportReset ||
      next.reuseSamplingDivisor !== this.settings.reuseSamplingDivisor ||
      next.pathSamplingDivisor !== this.settings.pathSamplingDivisor ||
      next.enableSubpixelJitter !== this.settings.enableSubpixelJitter ||
      next.minReconnectRoughness !== this.settings.minReconnectRoughness ||
      next.minReconnectDist !== this.settings.minReconnectDist ||
      next.maxReplayBounces !== this.settings.maxReplayBounces ||
      next.jacobianClamp !== this.settings.jacobianClamp ||
      next.enableVisibilityCheck !== this.settings.enableVisibilityCheck ||
      next.enableTemporalReuse !== this.settings.enableTemporalReuse ||
      next.maxTemporalM !== this.settings.maxTemporalM;
    const needsAccumReset = needsTransportReset ||
      next.enableSubpixelJitter !== this.settings.enableSubpixelJitter ||
      next.enableDenoiser !== this.settings.enableDenoiser ||
      next.referenceMode !== this.settings.referenceMode ||
      next.debugMode !== this.settings.debugMode;

    if (needsReuseReset) this.reservoirHistoryValid = false;
    if (needsReuseReset || next.enableDenoiser !== this.settings.enableDenoiser ||
        next.denoiserIterations !== this.settings.denoiserIterations ||
        next.debugMode !== this.settings.debugMode || next.referenceMode !== this.settings.referenceMode ||
        next.enableSpatialReuse !== this.settings.enableSpatialReuse ||
        next.spatialTaps !== this.settings.spatialTaps ||
        next.spatialPassCount !== this.settings.spatialPassCount ||
        next.spatialRadiusPx !== this.settings.spatialRadiusPx) {
      this.denoiseHistoryValid = false;
    }
    this.settings = next;
    if (needsAccumReset) {
      this.accumFrameCount = 0;
    }
  }

  /**
   * Resizes the swapchain canvas (clamped to `dpr <= 2` for 4K/Retina performance)
   * and reallocates FrameGraph viewport textures & reservoir buffers on size changes.
   */
  public resize(cssWidth: number, cssHeight: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const requestedWidth = Math.max(64, Math.floor(cssWidth * dpr));
    const requestedHeight = Math.max(64, Math.floor(cssHeight * dpr));
    const limits = this.gpu.device.limits;
    const maxPixels = Math.floor(Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) / PATH_RESERVOIR_STRIDE_BYTES);
    const scale = Math.min(1, Math.sqrt(maxPixels / (requestedWidth * requestedHeight)),
      limits.maxTextureDimension2D / requestedWidth, limits.maxTextureDimension2D / requestedHeight);
    const width = Math.max(1, Math.floor(requestedWidth * scale));
    const height = Math.max(1, Math.floor(requestedHeight * scale));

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
      this.reservoirHistoryValid = false;
      this.denoiseHistoryValid = false;
    }
  }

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
      // Prevent slow profiles or transient GPU stalls from building a long submission queue.
      if (this.inFlightFrames < 2) {
        this.renderFrame(now);
        this.inFlightFrames += 1;
        void this.gpu.device.queue.onSubmittedWorkDone().catch(() => {}).finally(() => {
          this.inFlightFrames -= 1;
        });
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public stop(): void {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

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
   * and auto-scales each model nicely into the active scene.
   */
  public async importFiles(files: readonly File[]): Promise<void> {
    const hdrFile = files.find((f) => f.name.toLowerCase().endsWith('.hdr'));
    if (hdrFile) {
      const buf = await hdrFile.arrayBuffer();
      this.scene.lights.loadRadianceHdr(buf);
      this.accumFrameCount = 0;
      this.reservoirHistoryValid = false;
      this.denoiseHistoryValid = false;
    }

    const modelFiles = files.filter((f) => !f.name.toLowerCase().endsWith('.hdr'));
    if (modelFiles.length === 0) {
      return;
    }

    const packages = await this.gltfLoader.loadFromFiles(modelFiles);
    this.registerAndPlaceModelPackages(packages);
  }

  public async importModelUrl(url: string, transform?: TransformTRS): Promise<void> {
    const pkg = await this.gltfLoader.loadFromUrl(url);
    this.registerAndPlaceModelPackages([pkg], transform);
  }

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

  public updateInstanceTransform(instanceId: string, trs: TransformTRS): void {
    this.scene.updateInstanceTransform(instanceId, trs);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  public duplicateInstance(instanceId: string): void {
    this.scene.duplicateInstance(instanceId);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  public toggleInstanceVisibility(instanceId: string): void {
    this.scene.toggleInstanceVisibility(instanceId);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  public removeInstance(instanceId: string): void {
    if (instanceId === this.animatedOrbInstanceId) {
      this.animatedOrbInstanceId = null;
    }
    this.scene.removeInstance(instanceId);
    this.accumFrameCount = 0;
    this.emitSceneChanged();
  }

  public destroy(): void {
    this.stop();
    this.spatialPass.destroy();
    this.denoiserPass.destroy();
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
   * updates animated instances/camera, rebuilds dirty TLAS/emissives, uploads
   * `FrameUniforms`, dispatches all 7 FrameGraph passes, and commits previous
   * transforms for next frame's motion vectors.
   */
  private renderFrame(now: number): void {
    const dtMs = Math.max(0.1, now - this.lastFrameTimestamp);
    this.lastFrameTimestamp = now;
    this.smoothedFrameMs = this.smoothedFrameMs * 0.9 + dtMs * 0.1;

    this.processKeyboardCameraMotion();

    if (this.settings.animateOrb && this.animatedOrbInstanceId) {
      const t = now * 0.0012;
      this.scene.updateInstanceTransform(this.animatedOrbInstanceId, {
        position: [Math.cos(t) * 0.72, 1.15 + Math.sin(t * 1.7) * 0.38, Math.sin(t) * 0.52],
        rotationDeg: [0, (t * 45) % 360, 0],
        scale: [1, 1, 1],
      });
    }

    const resources = this.frameGraph.viewportResources;
    if (!resources) {
      return;
    }

    const sceneChanged = this.scene.syncFrameToGpu();
    if (sceneChanged) {
      this.reservoirHistoryValid = false;
      this.denoiseHistoryValid = false;
    }
    const camSnap = this.camera.buildFrameSnapshot(
      resources.width,
      resources.height,
      this.frameIndex,
      this.settings.enableSubpixelJitter && this.settings.enableDenoiser && !this.settings.referenceMode
    );

    if (!camSnap.hasPreviousProjection) {
      this.reservoirHistoryValid = false;
      this.denoiseHistoryValid = false;
    }
    if (sceneChanged || camSnap.movedThisFrame) {
      this.accumFrameCount = 1;
    } else {
      this.accumFrameCount += 1;
    }

    this.writeFrameUniforms(camSnap, resources.width, resources.height);

    const swapchainView = this.gpu.context.getCurrentTexture().createView();
    this.frameGraph.executeFrame(swapchainView, this.frameIndex, this.identicalPrimaryDomain && this.settings.enableTemporalReuse);

    this.scene.commitPreviousTransforms();
    this.frameIndex += 1;
    this.reservoirHistoryValid = true;
    this.denoiseHistoryValid = this.settings.enableDenoiser;

    // Throttled telemetry push (~5 Hz) so Vue DOM reactivity never competes with 60+ FPS
    if (now - this.lastTelemetryPush >= 180) {
      this.lastTelemetryPush = now;
      this.callbacks.onTelemetry?.({
        fps: Math.round(1000 / Math.max(0.1, this.smoothedFrameMs)),
        frameTimeMs: this.smoothedFrameMs,
        gpuTotalMs: this.profiler.totalGpuMs,
        accumSamples: this.accumFrameCount,
        passTimings: this.profiler.passTimings,
        stats: this.scene.getStats(),
        resolution: [resources.width, resources.height],
      });
    }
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

  private writeFrameUniforms(
    cam: ReturnType<Camera['buildFrameSnapshot']>,
    width: number,
    height: number
  ): void {
    const f32 = new Float32Array(this.frameStaging, 0, FRAME_UNIFORMS_WORDS);
    const u32 = new Uint32Array(this.frameStaging, 0, FRAME_UNIFORMS_WORDS);

    f32.set(cam.viewProj, 0);
    f32.set(cam.invViewProj, 16);
    f32.set(cam.prevViewProj, 32);
    f32.set(cam.unjitteredViewProj, 48);

    f32[64] = cam.position[0] ?? 0;
    f32[65] = cam.position[1] ?? 0;
    f32[66] = cam.position[2] ?? 0;
    f32[67] = cam.near;

    f32[68] = cam.forward[0] ?? 0;
    f32[69] = cam.forward[1] ?? 0;
    f32[70] = cam.forward[2] ?? -1;
    f32[71] = cam.far;

    u32[72] = width >>> 0;
    u32[73] = height >>> 0;
    u32[74] = this.frameIndex >>> 0;
    u32[75] = this.accumFrameCount >>> 0;

    let flags = 0;
    if (this.settings.enableTemporalReuse) flags |= RESTIR_FLAG_TEMPORAL;
    if (this.settings.enableSpatialReuse) flags |= RESTIR_FLAG_SPATIAL;
    if (this.settings.enableVisibilityCheck) flags |= RESTIR_FLAG_VISIBILITY_CHECK;
    if (this.settings.enableDenoiser) flags |= RESTIR_FLAG_DENOISER;
    if (this.settings.referenceMode) flags |= RESTIR_FLAG_REFERENCE_MODE;
    if (this.settings.enableSunLight) flags |= RESTIR_FLAG_SUN_LIGHT;
    if (this.settings.enableHdri) flags |= RESTIR_FLAG_HDRI;

    if (this.frameIndex !== 0 && this.reservoirHistoryValid) flags |= RESTIR_FLAG_HISTORY_VALID;
    if (this.frameIndex !== 0 && this.denoiseHistoryValid) flags |= RESTIR_FLAG_DENOISE_HISTORY_VALID;
    this.identicalPrimaryDomain = (flags & RESTIR_FLAG_HISTORY_VALID) !== 0 &&
      cam.viewProj.every((v, i) => v === cam.prevViewProj[i]) &&
      cam.position.every((v, i) => v === cam.prevPosition[i]);
    if (this.identicalPrimaryDomain) flags |= RESTIR_FLAG_IDENTICAL_PRIMARY_DOMAIN;
    u32[76] = flags >>> 0;
    u32[77] = this.settings.maxTemporalM >>> 0;
    u32[78] = this.settings.spatialTaps >>> 0;
    u32[79] = DEBUG_VIEW_MODE_INDEX[this.settings.debugMode] >>> 0;

    const az = (this.settings.sunAzimuthDeg * Math.PI) / 180;
    const el = (this.settings.sunElevationDeg * Math.PI) / 180;
    f32[80] = Math.cos(el) * Math.sin(az);
    f32[81] = Math.sin(el);
    f32[82] = Math.cos(el) * Math.cos(az);
    f32[83] = this.settings.sunIntensity;

    f32[84] = 1.0;
    f32[85] = 0.94;
    f32[86] = 0.85;
    f32[87] = this.settings.exposureEv;

    u32[88] = this.scene.lights.emissiveTriangleCount >>> 0;
    u32[89] = this.scene.activePrimitiveInstanceCount >>> 0;
    u32[90] = this.settings.maxBounces >>> 0;
    u32[91] = this.settings.spatialRadiusPx >>> 0;

    f32[92] = this.settings.jacobianClamp;
    f32[93] = this.settings.splitScreenX;
    f32[94] = this.settings.hdriIntensity;
    f32[95] = this.settings.tonemapMode === 'aces' ? 1.0 : 0.0;

    // Previous frame inverse ViewProj + camera position for unbiased temporal inverse shifts
    f32.set(cam.invPrevViewProj, 96);
    f32[112] = cam.prevPosition[0] ?? 0;
    f32[113] = cam.prevPosition[1] ?? 0;
    f32[114] = cam.prevPosition[2] ?? 0;
    f32[115] = 0;

    // ReSTIR PT Hybrid Shift parameters
    f32[116] = this.settings.minReconnectRoughness;
    f32[117] = this.settings.minReconnectDist;
    f32[118] = this.settings.maxReplayBounces;
    f32[119] = this.settings.pathSamplingDivisor + 32 * this.settings.reuseSamplingDivisor;

    this.gpu.device.queue.writeBuffer(this.frameUniformBuffer, 0, this.frameStaging);
  }

  private emitSceneChanged(): void {
    this.callbacks.onSceneChanged?.(
      this.scene.getModelSummaries(),
      this.scene.getInstanceSummaries()
    );
  }
}

/**
 * Computes an automatic scale factor so arbitrarily scaled third-party glTF/GLB
 * assets (e.g., millimeter CAD models or 100-unit architectural props) fit neatly
 * into the ~2.4m Cornell room without clipping through walls.
 */
function computeNormalizedModelScale(
  bounds: { minX: number; minY: number; minZ: number; maxX: number; maxY: number; maxZ: number } | null
): number {
  if (!bounds) {
    return 1.0;
  }
  const extent = Math.max(
    bounds.maxX - bounds.minX,
    bounds.maxY - bounds.minY,
    bounds.maxZ - bounds.minZ
  );
  if (extent < 1e-4) {
    return 1.0;
  }
  // Auto-normalize imported glTF/GLB assets to ~1.1 meters if they are huge or tiny
  if (extent > 2.4 || extent < 0.25) {
    return 1.1 / extent;
  }
  return 1.0;
}
