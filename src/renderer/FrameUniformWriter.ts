import type { CameraSnapshot } from '../scene/Camera';
import {
  DEBUG_VIEW_MODE_INDEX,
  FRAME_UNIFORMS_STRIDE_BYTES,
  FRAME_UNIFORMS_WORDS,
  RESTIR_FLAG_BLOOM,
  RESTIR_FLAG_DENOISER,
  RESTIR_FLAG_DIRECT_MIS,
  RESTIR_FLAG_HDRI,
  RESTIR_FLAG_MS_GGX,
  RESTIR_FLAG_REFERENCE_MODE,
  RESTIR_FLAG_SCENE_STATIC,
  RESTIR_FLAG_SPATIAL,
  RESTIR_FLAG_SUN_LIGHT,
  RESTIR_FLAG_TAA,
  RESTIR_FLAG_TEMPORAL,
  RESTIR_FLAG_VIRTUAL_REPROJ,
  RESTIR_FLAG_VISIBILITY_CHECK,
} from './GpuStructs';
import type { RendererSettings } from './RendererSettings';

export interface FrameUniformUploadParams {
  readonly camera: CameraSnapshot;
  readonly settings: RendererSettings;
  readonly width: number;
  readonly height: number;
  readonly frameIndex: number;
  readonly accumFrameCount: number;
  readonly emissiveTriangleCount: number;
  readonly activePrimitiveInstanceCount: number;
  readonly totalEmissivePower: number;
  readonly totalHdriPower: number;
  readonly hdriDimensions: readonly [number, number];
  readonly isSceneStatic: boolean;
}

/**
 * Packs boolean renderer toggles into the 32-bit `FrameUniforms.restirConfig.x` bitmask.
 *
 * @param settings - Current immutable UI renderer configuration.
 * @param isSceneStatic - True when no scene instance transforms or animated lights changed this frame.
 * @returns Unsigned 32-bit feature bitmask matching `RESTIR_FLAG_*` constants in `types.wgsl`.
 */
export function packRestirFeatureFlags(
  settings: RendererSettings,
  isSceneStatic: boolean
): number {
  let flags = 0;
  if (settings.enableTemporalReuse) flags |= RESTIR_FLAG_TEMPORAL;
  if (settings.enableSpatialReuse) flags |= RESTIR_FLAG_SPATIAL;
  if (settings.enableVisibilityCheck) flags |= RESTIR_FLAG_VISIBILITY_CHECK;
  if (settings.enableDenoiser) flags |= RESTIR_FLAG_DENOISER;
  if (settings.referenceMode) flags |= RESTIR_FLAG_REFERENCE_MODE;
  if (settings.enableSunLight) flags |= RESTIR_FLAG_SUN_LIGHT;
  if (settings.enableHdri) flags |= RESTIR_FLAG_HDRI;
  if (settings.enableTaa) flags |= RESTIR_FLAG_TAA;
  if (settings.enableBloom) flags |= RESTIR_FLAG_BLOOM;
  if (settings.enableMultiScatterGgx) flags |= RESTIR_FLAG_MS_GGX;
  if (settings.enableDirectMis) flags |= RESTIR_FLAG_DIRECT_MIS;
  if (settings.enableVirtualReproj) flags |= RESTIR_FLAG_VIRTUAL_REPROJ;
  if (isSceneStatic) flags |= RESTIR_FLAG_SCENE_STATIC;
  return flags >>> 0;
}

/**
 * Zero-GC serializer for the 512-byte `FrameUniforms` GPU uniform buffer.
 * Keeps persistent `Float32Array` and `Uint32Array` views over a single staging
 * `ArrayBuffer` so per-frame uploads never allocate temporary typed arrays.
 */
export class FrameUniformWriter {
  private readonly staging = new ArrayBuffer(FRAME_UNIFORMS_STRIDE_BYTES);
  private readonly f32 = new Float32Array(this.staging, 0, FRAME_UNIFORMS_WORDS);
  private readonly u32 = new Uint32Array(this.staging, 0, FRAME_UNIFORMS_WORDS);

  /**
   * Serializes per-frame camera, lighting, scene counts, and ReSTIR PT parameters
   * into the internal staging buffer and returns a readonly view of it.
   */
  public pack(params: FrameUniformUploadParams): ArrayBuffer {
    const { camera, settings } = params;
    const f32 = this.f32;
    const u32 = this.u32;

    // Camera projection matrices (bytes 0..255)
    f32.set(camera.viewProj, 0);
    f32.set(camera.invViewProj, 16);
    f32.set(camera.prevViewProj, 32);
    f32.set(camera.unjitteredViewProj, 48);

    // Camera world pose, clipping planes, viewport dimensions & frame counters (bytes 256..303)
    f32[64] = camera.position[0] ?? 0;
    f32[65] = camera.position[1] ?? 0;
    f32[66] = camera.position[2] ?? 0;
    f32[67] = camera.near;

    f32[68] = camera.forward[0] ?? 0;
    f32[69] = camera.forward[1] ?? 0;
    f32[70] = camera.forward[2] ?? -1;
    f32[71] = camera.far;

    u32[72] = params.width >>> 0;
    u32[73] = params.height >>> 0;
    u32[74] = params.frameIndex >>> 0;
    u32[75] = params.accumFrameCount >>> 0;

    // Feature flags, ReSTIR M-cap/taps, debug view, sun light & exposure (bytes 304..351)
    u32[76] = packRestirFeatureFlags(settings, params.isSceneStatic);
    u32[77] = settings.maxTemporalM >>> 0;
    u32[78] = settings.spatialTaps >>> 0;
    u32[79] = DEBUG_VIEW_MODE_INDEX[settings.debugMode] >>> 0;

    const az = (settings.sunAzimuthDeg * Math.PI) / 180;
    const el = (settings.sunElevationDeg * Math.PI) / 180;
    f32[80] = Math.cos(el) * Math.sin(az);
    f32[81] = Math.sin(el);
    f32[82] = Math.cos(el) * Math.cos(az);
    f32[83] = settings.sunIntensity;

    f32[84] = 1.0;
    f32[85] = 0.94;
    f32[86] = 0.85;
    f32[87] = settings.exposureEv;

    u32[88] = params.emissiveTriangleCount >>> 0;
    u32[89] = params.activePrimitiveInstanceCount >>> 0;
    u32[90] = settings.maxBounces >>> 0;
    u32[91] = settings.spatialRadiusPx >>> 0;

    f32[92] = settings.jacobianClamp;
    f32[93] = settings.splitScreenX;
    f32[94] = settings.hdriIntensity;
    f32[95] = settings.tonemapMode === 'aces' ? 1.0 : 0.0;

    // Previous frame inverse ViewProj + camera position for unbiased temporal inverse shifts
    f32.set(camera.invPrevViewProj, 96);
    f32[112] = camera.prevPosition[0] ?? 0;
    f32[113] = camera.prevPosition[1] ?? 0;
    f32[114] = camera.prevPosition[2] ?? 0;
    f32[115] = 0;

    // ReSTIR PT Hybrid Shift parameters
    f32[116] = settings.minReconnectRoughness;
    f32[117] = settings.minReconnectDist;
    f32[118] = settings.maxReplayBounces;
    f32[119] = 0;

    // Visual Quality & HDRI Alias Table metadata (bytes 480..511)
    f32[120] = params.totalEmissivePower;
    f32[121] = params.totalHdriPower * settings.hdriIntensity;
    f32[122] = settings.bloomStrength;
    f32[123] = settings.taaBlend;

    const [hdriW, hdriH] = params.hdriDimensions;
    u32[124] = hdriW >>> 0;
    u32[125] = hdriH >>> 0;
    u32[126] = 0;
    u32[127] = 0;

    return this.staging;
  }

  /** Packs and uploads `FrameUniforms` directly into the target GPU uniform buffer. */
  public upload(
    device: GPUDevice,
    uniformBuffer: GPUBuffer,
    params: FrameUniformUploadParams
  ): void {
    device.queue.writeBuffer(uniformBuffer, 0, this.pack(params));
  }
}
