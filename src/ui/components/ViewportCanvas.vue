<script setup lang="ts">
/**
 * Full-bleed WebGPU `<canvas>` host handling pointer Orbit/Pan/Zoom camera input,
 * WASD/QE keyboard navigation, multi-file drag-and-drop (`.glb`/`.gltf`/`.hdr`),
 * and the interactive Reference-vs-ReSTIR split-screen divider.
 */
import { onBeforeUnmount, onMounted, ref } from 'vue';
import type { PathTracerRenderer } from '../../renderer/PathTracerRenderer';
import { useRendererStore } from '../stores/useRendererStore';

const props = defineProps<{
  renderer: PathTracerRenderer | null;
}>();

const emit = defineEmits<{
  (e: 'canvasReady', canvas: HTMLCanvasElement): void;
  (e: 'filesDropped', files: File[]): void;
}>();

const store = useRendererStore();
const canvasEl = ref<HTMLCanvasElement | null>(null);
const isDraggingFiles = ref(false);

let pointerMode: 'none' | 'orbit' | 'pan' = 'none';
let lastPointerX = 0;
let lastPointerY = 0;

function handlePointerDown(event: PointerEvent): void {
  if (!canvasEl.value) return;
  canvasEl.value.setPointerCapture(event.pointerId);
  lastPointerX = event.clientX;
  lastPointerY = event.clientY;
  if (event.button === 0 && !event.shiftKey) {
    pointerMode = 'orbit';
  } else if (event.button === 1 || event.button === 2 || (event.button === 0 && event.shiftKey)) {
    pointerMode = 'pan';
  }
}

function handlePointerMove(event: PointerEvent): void {
  if (pointerMode === 'none' || !props.renderer) return;
  const dx = event.clientX - lastPointerX;
  const dy = event.clientY - lastPointerY;
  lastPointerX = event.clientX;
  lastPointerY = event.clientY;

  if (pointerMode === 'orbit') {
    props.renderer.camera.orbit(dx, dy);
  } else if (pointerMode === 'pan') {
    props.renderer.camera.pan(dx, dy);
  }
}

function handlePointerUp(event: PointerEvent): void {
  pointerMode = 'none';
  if (canvasEl.value?.hasPointerCapture(event.pointerId)) {
    canvasEl.value.releasePointerCapture(event.pointerId);
  }
}

function handleWheel(event: WheelEvent): void {
  event.preventDefault();
  props.renderer?.camera.zoom(event.deltaY);
}

// Ignore WASD/QE camera shortcuts while the user is editing numeric transform inputs
function handleKeyDown(event: KeyboardEvent): void {
  const tag = (event.target as HTMLElement | null)?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  props.renderer?.setKeyState(event.code, true);
}

function handleKeyUp(event: KeyboardEvent): void {
  props.renderer?.setKeyState(event.code, false);
}

function handleDragOver(event: DragEvent): void {
  event.preventDefault();
  isDraggingFiles.value = true;
}

function handleDragLeave(event: DragEvent): void {
  event.preventDefault();
  isDraggingFiles.value = false;
}

function handleDrop(event: DragEvent): void {
  event.preventDefault();
  isDraggingFiles.value = false;
  const fileList = event.dataTransfer?.files;
  if (fileList && fileList.length > 0) {
    emit('filesDropped', Array.from(fileList));
  }
}

function handleSplitInput(event: Event): void {
  const val = Number((event.target as HTMLInputElement).value);
  store.patchSettings({ splitScreenX: val });
}

onMounted(() => {
  if (canvasEl.value) {
    emit('canvasReady', canvasEl.value);
  }
  window.addEventListener('keydown', handleKeyDown);
  window.addEventListener('keyup', handleKeyUp);
});

onBeforeUnmount(() => {
  window.removeEventListener('keydown', handleKeyDown);
  window.removeEventListener('keyup', handleKeyUp);
});
</script>

<template>
  <div
    class="viewport-container"
    @dragover="handleDragOver"
    @dragleave="handleDragLeave"
    @drop="handleDrop"
  >
    <canvas
      ref="canvasEl"
      class="viewport-canvas"
      @pointerdown="handlePointerDown"
      @pointermove="handlePointerMove"
      @pointerup="handlePointerUp"
      @pointercancel="handlePointerUp"
      @wheel="handleWheel"
      @contextmenu.prevent
    />

    <div v-if="isDraggingFiles" class="drop-overlay">
      <div class="drop-card">
        <div class="drop-title">Drop .glb, .gltf (+ .bin / textures), or .hdr</div>
        <div class="drop-subtitle">
          Parsed &amp; SAH BLAS-built off-thread in Web Workers
        </div>
      </div>
    </div>

    <div v-if="store.errorMessage" class="error-banner">
      <strong>WebGPU Error:</strong> {{ store.errorMessage }}
      <button class="banner-close" @click="store.setError(null)">Dismiss</button>
    </div>

    <div v-if="store.isLoadingAssets" class="loading-pill">
      <span class="spinner" />
      <span>{{ store.statusMessage }}</span>
    </div>

    <div
      v-if="store.settings.debugMode === 'splitReference'"
      class="split-bar"
    >
      <span class="split-label">Reference PT ({{ store.telemetry.accumSamples }} spp)</span>
      <input
        type="range"
        min="0.05"
        max="0.95"
        step="0.005"
        :value="store.settings.splitScreenX"
        @input="handleSplitInput"
      />
      <span class="split-label">Live ReSTIR PT</span>
    </div>

    <div class="viewport-hints">
      <span>LMB: Orbit</span>
      <span>RMB / Shift+LMB: Pan</span>
      <span>Scroll: Zoom</span>
      <span>WASD/QE: Move</span>
      <span>Drop .glb/.gltf/.hdr</span>
    </div>
  </div>
</template>
