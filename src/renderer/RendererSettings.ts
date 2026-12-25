import type { PassTimingSample } from '../core/GpuProfiler';
import type {
  SceneGpuStats,
  SceneInstanceSummary,
  SceneModelSummary,
} from '../scene/SceneManager';
import type { DebugViewMode } from './GpuStructs';

/**
 * Immutable user-facing rendering configuration mirrored from the Pinia UI store.
 * Grouping matches the 3 sidebar sections (ReSTIR PT Pipeline, Lighting & Tone
 * Mapping, and Visual Quality & Post-FX).
 */
export interface RendererSettings {
  // --- ReSTIR PT Path-Space Resampling ---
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

  // --- Lighting & Tone Mapping ---
  readonly enableSunLight: boolean;
  readonly sunAzimuthDeg: number;
  readonly sunElevationDeg: number;
  readonly sunIntensity: number;
  readonly enableHdri: boolean;
  readonly hdriIntensity: number;
  readonly exposureEv: number;
  readonly tonemapMode: 'agx' | 'aces';
  readonly animateOrb: boolean;

  // --- Visual Quality & Post-FX ---
  readonly enableTaa: boolean;
  readonly taaBlend: number;
  readonly enableBloom: boolean;
  readonly bloomStrength: number;
  readonly enableMultiScatterGgx: boolean;
  readonly enableDirectMis: boolean;
  readonly enableVirtualReproj: boolean;
}

export const DEFAULT_RENDERER_SETTINGS: RendererSettings = {
  enableTemporalReuse: true,
  enableSpatialReuse: true,
  spatialPassCount: 1,
  spatialTaps: 3,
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
  enableTaa: true,
  taaBlend: 0.88,
  enableBloom: true,
  bloomStrength: 0.045,
  enableMultiScatterGgx: true,
  enableDirectMis: true,
  enableVirtualReproj: true,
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
 * Returns true when transitioning from `prev` to `next` invalidates progressive
 * ground-truth Reference Path Tracer accumulation (e.g., lighting, bounce depth,
 * or BSDF model changes, while display-only post-FX like exposure/bloom do not reset).
 *
 * @param prev - Previously active renderer settings.
 * @param next - Incoming renderer settings snapshot.
 * @returns Whether `accumFrameCount` should reset to `0`.
 */
export function settingsRequireAccumReset(
  prev: RendererSettings,
  next: RendererSettings
): boolean {
  return (
    next.enableSunLight !== prev.enableSunLight ||
    next.sunAzimuthDeg !== prev.sunAzimuthDeg ||
    next.sunElevationDeg !== prev.sunElevationDeg ||
    next.sunIntensity !== prev.sunIntensity ||
    next.enableHdri !== prev.enableHdri ||
    next.hdriIntensity !== prev.hdriIntensity ||
    next.maxBounces !== prev.maxBounces ||
    next.enableMultiScatterGgx !== prev.enableMultiScatterGgx ||
    next.enableDirectMis !== prev.enableDirectMis ||
    next.referenceMode !== prev.referenceMode ||
    next.debugMode !== prev.debugMode
  );
}
