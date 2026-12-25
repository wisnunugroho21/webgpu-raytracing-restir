import { defineStore } from 'pinia';
import { computed, readonly, ref } from 'vue';
import type {
  GpuAdapterOption,
  GpuAdapterPreference,
  GpuCapabilities,
} from '../../core/GpuContext';
import {
  DEFAULT_RENDERER_SETTINGS,
  type RendererSettings,
  type RendererTelemetry,
} from '../../renderer/PathTracerRenderer';
import type {
  SceneInstanceSummary,
  SceneModelSummary,
} from '../../scene/SceneManager';

const GPU_PREF_STORAGE_KEY = 'restir-pt:gpu-preference';

function loadStoredGpuPreference(): GpuAdapterPreference {
  try {
    const saved = localStorage.getItem(GPU_PREF_STORAGE_KEY);
    if (
      saved === 'high-performance' ||
      saved === 'low-power' ||
      saved === 'fallback' ||
      saved === 'default'
    ) {
      return saved;
    }
  } catch {
    // Ignore storage access errors in restricted/sandboxed contexts
  }
  return 'high-performance';
}

const INITIAL_TELEMETRY: RendererTelemetry = {
  fps: 0,
  frameTimeMs: 0,
  gpuTotalMs: 0,
  accumSamples: 0,
  passTimings: [],
  stats: {
    modelCount: 0,
    instanceCount: 0,
    totalTriangles: 0,
    emissiveTriangles: 0,
    geometryVramBytes: 0,
    textureVramBytes: 0,
  },
  resolution: [0, 0],
};

/**
 * Pinia Setup Store holding lightweight immutable UI state, scene tree metadata,
 * and throttled GPU profiler telemetry. Never stores raw WebGPU host objects.
 */
export const useRendererStore = defineStore('renderer', () => {
  const settings = ref<RendererSettings>({ ...DEFAULT_RENDERER_SETTINGS });
  const models = ref<readonly SceneModelSummary[]>([]);
  const instances = ref<readonly SceneInstanceSummary[]>([]);
  const selectedInstanceId = ref<string | null>(null);
  const telemetry = ref<RendererTelemetry>(INITIAL_TELEMETRY);
  const isReady = ref(false);
  const isLoadingAssets = ref(false);
  const isSwitchingGpu = ref(false);
  const statusMessage = ref('Initializing WebGPU ReSTIR PT engine...');
  const errorMessage = ref<string | null>(null);

  const selectedGpuPreference = ref<GpuAdapterPreference>(loadStoredGpuPreference());
  const availableGpus = ref<readonly GpuAdapterOption[]>([]);
  const activeGpu = ref<GpuAdapterOption | null>(null);
  const activeCapabilities = ref<GpuCapabilities | null>(null);

  const selectedInstance = computed<SceneInstanceSummary | null>(() => {
    if (!selectedInstanceId.value) {
      return null;
    }
    return instances.value.find((i) => i.id === selectedInstanceId.value) ?? null;
  });

  /**
   * Immutably merges partial renderer setting updates into the reactive config;
   * `useWebGpuRenderer` watches this reference to forward changes to the GPU engine.
   */
  function patchSettings(partial: Partial<RendererSettings>): void {
    settings.value = {
      ...settings.value,
      ...partial,
    };
  }

  function resetSettings(): void {
    settings.value = { ...DEFAULT_RENDERER_SETTINGS };
  }

  /**
   * Replaces scene model & instance metadata snapshots whenever models are loaded,
   * instantiated, transformed, or removed in `SceneManager`.
   */
  function setSceneSnapshot(
    nextModels: readonly SceneModelSummary[],
    nextInstances: readonly SceneInstanceSummary[]
  ): void {
    models.value = [...nextModels];
    instances.value = [...nextInstances];
    if (
      selectedInstanceId.value &&
      !nextInstances.some((i) => i.id === selectedInstanceId.value)
    ) {
      selectedInstanceId.value = null;
    }
  }

  function selectInstance(instanceId: string | null): void {
    selectedInstanceId.value = instanceId;
  }

  function setTelemetry(next: RendererTelemetry): void {
    telemetry.value = next;
  }

  function setReady(ready: boolean, message = ''): void {
    isReady.value = ready;
    statusMessage.value = message;
  }

  function setLoadingAssets(loading: boolean, message = ''): void {
    isLoadingAssets.value = loading;
    if (message) {
      statusMessage.value = message;
    }
  }

  function setError(message: string | null): void {
    errorMessage.value = message;
  }

  /** Persists the chosen WebGPU adapter preference to localStorage and reactive state. */
  function setGpuPreference(preference: GpuAdapterPreference): void {
    selectedGpuPreference.value = preference;
    try {
      localStorage.setItem(GPU_PREF_STORAGE_KEY, preference);
    } catch {
      // Ignore storage quota/privacy errors
    }
  }

  function setAvailableGpus(gpus: readonly GpuAdapterOption[]): void {
    availableGpus.value = [...gpus];
  }

  function setActiveGpu(
    adapter: GpuAdapterOption | null,
    capabilities: GpuCapabilities | null
  ): void {
    activeGpu.value = adapter;
    activeCapabilities.value = capabilities;
  }

  function setSwitchingGpu(switching: boolean, message = ''): void {
    isSwitchingGpu.value = switching;
    if (message) {
      statusMessage.value = message;
    }
  }

  return {
    settings: readonly(settings),
    models: readonly(models),
    instances: readonly(instances),
    selectedInstanceId: readonly(selectedInstanceId),
    selectedInstance,
    telemetry: readonly(telemetry),
    isReady: readonly(isReady),
    isLoadingAssets: readonly(isLoadingAssets),
    isSwitchingGpu: readonly(isSwitchingGpu),
    statusMessage: readonly(statusMessage),
    errorMessage: readonly(errorMessage),
    selectedGpuPreference: readonly(selectedGpuPreference),
    availableGpus: readonly(availableGpus),
    activeGpu: readonly(activeGpu),
    activeCapabilities: readonly(activeCapabilities),
    patchSettings,
    resetSettings,
    setSceneSnapshot,
    selectInstance,
    setTelemetry,
    setReady,
    setLoadingAssets,
    setError,
    setGpuPreference,
    setAvailableGpus,
    setActiveGpu,
    setSwitchingGpu,
  };
});
