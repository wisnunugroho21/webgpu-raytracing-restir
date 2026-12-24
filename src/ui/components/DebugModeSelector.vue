<script setup lang="ts">
/**
 * Diagnostic view selector switching `composite.wgsl` between Final shaded output,
 * GI-only, Direct-only, G-Buffer channels, BVH traversal heatmap, and Reference A/B split.
 */
import type { DebugViewMode } from '../../renderer/GpuStructs';
import { useRendererStore } from '../stores/useRendererStore';

const store = useRendererStore();

const DEBUG_MODES: readonly { id: DebugViewMode; label: string }[] = [
  { id: 'final', label: 'Final' },
  { id: 'giOnly', label: 'GI Only' },
  { id: 'directOnly', label: 'Direct' },
  { id: 'albedo', label: 'Albedo' },
  { id: 'normal', label: 'Normals' },
  { id: 'roughnessMetallic', label: 'Rough/Met' },
  { id: 'motionVectors', label: 'Motion' },
  { id: 'bvhHeatmap', label: 'BVH Heat' },
  { id: 'splitReference', label: 'Split Ref|GI' },
];

function selectMode(mode: DebugViewMode): void {
  store.patchSettings({ debugMode: mode });
}
</script>

<template>
  <section class="panel-section">
    <h3 class="section-title">Render View Mode</h3>
    <div class="mode-grid">
      <button
        v-for="mode in DEBUG_MODES"
        :key="mode.id"
        class="mode-btn"
        :class="{ active: store.settings.debugMode === mode.id }"
        @click="selectMode(mode.id)"
      >
        {{ mode.label }}
      </button>
    </div>
  </section>
</template>
