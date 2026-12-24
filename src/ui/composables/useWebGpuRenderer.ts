import { markRaw, onBeforeUnmount, shallowRef, watch, type Ref } from 'vue';
import { PathTracerRenderer } from '../../renderer/PathTracerRenderer';
import type { TransformTRS } from '../../scene/SceneManager';
import { useRendererStore } from '../stores/useRendererStore';

/**
 * Vue 3 composable bridging the WebGPU PathTracerRenderer to `<canvas>` lifecycle.
 * Strictly isolates the engine instance via `shallowRef` + `markRaw` so Vue's
 * reactive Proxy never wraps GPUDevice, GPUBuffer, or hot per-frame typed arrays.
 */
export function useWebGpuRenderer(canvasRef: Ref<HTMLCanvasElement | null>) {
  const store = useRendererStore();
  const rendererRef = shallowRef<PathTracerRenderer | null>(null);
  let resizeObserver: ResizeObserver | null = null;

  /**
   * Boots `PathTracerRenderer` against the mounted `<canvas>`, attaches a
   * `ResizeObserver` for responsive swapchain/FrameGraph sizing, and starts
   * the `requestAnimationFrame` loop.
   */
  async function initialize(): Promise<void> {
    const canvas = canvasRef.value;
    if (!canvas) {
      return;
    }

    store.setError(null);
    store.setReady(false, 'Negotiating WebGPU device & compiling WGSL pipelines...');

    try {
      const engine = await PathTracerRenderer.create(canvas, {
        onTelemetry: (telemetry) => store.setTelemetry(telemetry),
        onSceneChanged: (models, instances) => store.setSceneSnapshot(models, instances),
        onError: (msg) => store.setError(msg),
      });

      rendererRef.value = markRaw(engine);
      engine.updateSettings(store.settings);

      resizeObserver = new ResizeObserver((entries) => {
        const entry = entries[0];
        if (!entry || !rendererRef.value) {
          return;
        }
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          rendererRef.value.resize(width, height);
        }
      });
      resizeObserver.observe(canvas);

      engine.start();
      store.setReady(true, 'ReSTIR GI active');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      store.setError(msg);
      store.setReady(false, 'Initialization failed');
    }
  }

  // Shallow watch suffices because Pinia actions always replace settings immutably
  watch(
    () => store.settings,
    (nextSettings) => {
      rendererRef.value?.updateSettings(nextSettings);
    },
    { deep: false }
  );

  /**
   * Forwards dropped or picker-selected `.glb`, `.gltf` (+ companion `.bin`/textures),
   * or `.hdr` files to the engine's Web Worker loader with UI loading feedback.
   */
  async function importFiles(files: readonly File[]): Promise<void> {
    const engine = rendererRef.value;
    if (!engine || files.length === 0) {
      return;
    }
    store.setLoadingAssets(true, `Loading ${files.length} file(s) in Web Worker...`);
    try {
      await engine.importFiles(files);
      store.setLoadingAssets(false, 'Assets loaded');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      store.setError(msg);
      store.setLoadingAssets(false, 'Import failed');
    }
  }

  async function importSampleModel(url: string, label: string): Promise<void> {
    const engine = rendererRef.value;
    if (!engine) {
      return;
    }
    store.setLoadingAssets(true, `Loading ${label}...`);
    try {
      await engine.importModelUrl(url);
      store.setLoadingAssets(false, `Loaded ${label}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      store.setError(msg);
      store.setLoadingAssets(false, 'Sample load failed');
    }
  }

  function resetCornellScene(): void {
    rendererRef.value?.loadDefaultCornellScene();
  }

  function resetCamera(): void {
    rendererRef.value?.camera.resetToCornellView();
  }

  function instantiateModel(modelId: string): void {
    rendererRef.value?.instantiateRegisteredModel(modelId);
  }

  function updateTransform(instanceId: string, trs: TransformTRS): void {
    rendererRef.value?.updateInstanceTransform(instanceId, trs);
  }

  function duplicateInstance(instanceId: string): void {
    rendererRef.value?.duplicateInstance(instanceId);
  }

  function toggleVisibility(instanceId: string): void {
    rendererRef.value?.toggleInstanceVisibility(instanceId);
  }

  function removeInstance(instanceId: string): void {
    rendererRef.value?.removeInstance(instanceId);
  }

  /**
   * Releases ResizeObserver and destroys all WebGPU buffers, textures, and workers.
   */
  function dispose(): void {
    resizeObserver?.disconnect();
    resizeObserver = null;
    rendererRef.value?.destroy();
    rendererRef.value = null;
  }

  onBeforeUnmount(() => {
    dispose();
  });

  return {
    renderer: rendererRef,
    initialize,
    importFiles,
    importSampleModel,
    resetCornellScene,
    resetCamera,
    instantiateModel,
    updateTransform,
    duplicateInstance,
    toggleVisibility,
    removeInstance,
  };
}
