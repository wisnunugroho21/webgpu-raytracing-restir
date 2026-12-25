<script setup lang="ts">
/**
 * Root layout shell pairing the interactive full-bleed WebGPU `ViewportCanvas`
 * with a collapsible tabbed inspector sidebar (`ReSTIR PT`, `Scene`, `Profiler`).
 */
import { ref } from 'vue';
import DebugModeSelector from './components/DebugModeSelector.vue';
import GpuSelector from './components/GpuSelector.vue';
import ProfilerPanel from './components/ProfilerPanel.vue';
import RestirPtControls from './components/RestirPtControls.vue';
import SceneOutliner from './components/SceneOutliner.vue';
import ViewportCanvas from './components/ViewportCanvas.vue';
import { useWebGpuRenderer } from './composables/useWebGpuRenderer';
import { useRendererStore } from './stores/useRendererStore';

const store = useRendererStore();
const canvasRef = ref<HTMLCanvasElement | null>(null);
const activeTab = ref<'scene' | 'restir' | 'profiler'>('restir');
const sidebarOpen = ref(true);

const {
  renderer,
  initialize,
  refreshGpuList,
  selectGpu,
  importFiles,
  importSampleModel,
  resetCornellScene,
  resetCamera,
  instantiateModel,
  updateTransform,
  duplicateInstance,
  toggleVisibility,
  removeInstance,
} = useWebGpuRenderer(canvasRef);

function handleCanvasReady(canvas: HTMLCanvasElement): void {
  canvasRef.value = canvas;
  void initialize();
}
</script>

<template>
  <div class="app-shell">
    <main class="viewport-area">
      <ViewportCanvas
        :renderer="renderer"
        @canvas-ready="handleCanvasReady"
        @files-dropped="importFiles"
      />

      <div class="top-left-badge">
        <div class="brand-title">WebGPU ReSTIR PT</div>
        <div class="brand-sub">
          {{ store.telemetry.fps }} FPS &middot;
          {{ store.telemetry.stats.totalTriangles.toLocaleString() }} tris &middot;
          {{ store.settings.referenceMode ? 'Reference PT' : '1 spp ReSTIR PT' }}
        </div>
        <div v-if="store.activeGpu" class="brand-gpu">
          GPU: {{ store.activeGpu.label }}
        </div>
      </div>

      <button
        class="sidebar-toggle"
        @click="sidebarOpen = !sidebarOpen"
      >
        {{ sidebarOpen ? 'Hide Inspector' : 'Show Inspector' }}
      </button>
    </main>

    <aside v-if="sidebarOpen" class="inspector-sidebar">
      <nav class="tab-bar">
        <button
          class="tab-btn"
          :class="{ active: activeTab === 'restir' }"
          @click="activeTab = 'restir'"
        >
          ReSTIR PT
        </button>
        <button
          class="tab-btn"
          :class="{ active: activeTab === 'scene' }"
          @click="activeTab = 'scene'"
        >
          Scene ({{ store.instances.length }})
        </button>
        <button
          class="tab-btn"
          :class="{ active: activeTab === 'profiler' }"
          @click="activeTab = 'profiler'"
        >
          Profiler
        </button>
      </nav>

      <div class="sidebar-scroll">
        <GpuSelector
          @select-gpu="selectGpu"
          @refresh-gpus="refreshGpuList"
        />

        <DebugModeSelector />

        <RestirPtControls v-if="activeTab === 'restir'" />

        <SceneOutliner
          v-else-if="activeTab === 'scene'"
          @import-files="importFiles"
          @load-sample-url="importSampleModel"
          @reset-scene="resetCornellScene"
          @reset-camera="resetCamera"
          @instantiate-model="instantiateModel"
          @update-transform="updateTransform"
          @duplicate-instance="duplicateInstance"
          @toggle-visibility="toggleVisibility"
          @remove-instance="removeInstance"
        />

        <ProfilerPanel v-else />
      </div>
    </aside>
  </div>
</template>
