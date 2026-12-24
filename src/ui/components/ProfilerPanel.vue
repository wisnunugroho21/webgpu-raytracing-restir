<script setup lang="ts">
/**
 * Displays throttled (~5 Hz) frame rate, GPU total time, triangle/instance counts,
 * arena VRAM utilization, and per-pass `timestamp-query` bar graphs.
 */
import { computed } from 'vue';
import { useRendererStore } from '../stores/useRendererStore';

const store = useRendererStore();

const geometryMb = computed(() =>
  (store.telemetry.stats.geometryVramBytes / (1024 * 1024)).toFixed(2)
);
const textureMb = computed(() =>
  (store.telemetry.stats.textureVramBytes / (1024 * 1024)).toFixed(1)
);
const maxPassMs = computed(() => {
  const maxVal = store.telemetry.passTimings.reduce(
    (m, p) => Math.max(m, p.durationMs),
    0.5
  );
  return Math.max(0.5, maxVal);
});
</script>

<template>
  <section class="panel-section">
    <h3 class="section-title">GPU Telemetry &amp; Profiler</h3>

    <div class="metric-row">
      <div class="metric-box">
        <div class="metric-value">{{ store.telemetry.fps }}</div>
        <div class="metric-label">FPS</div>
      </div>
      <div class="metric-box">
        <div class="metric-value">{{ store.telemetry.frameTimeMs.toFixed(1) }} ms</div>
        <div class="metric-label">Frame</div>
      </div>
      <div class="metric-box">
        <div class="metric-value">{{ store.telemetry.gpuTotalMs.toFixed(2) }} ms</div>
        <div class="metric-label">GPU Total</div>
      </div>
    </div>

    <div class="stat-list">
      <div class="stat-item">
        <span>Resolution</span>
        <span>{{ store.telemetry.resolution[0] }} &times; {{ store.telemetry.resolution[1] }}</span>
      </div>
      <div class="stat-item">
        <span>Models / Instances</span>
        <span>{{ store.telemetry.stats.modelCount }} / {{ store.telemetry.stats.instanceCount }}</span>
      </div>
      <div class="stat-item">
        <span>Active Triangles</span>
        <span>{{ store.telemetry.stats.totalTriangles.toLocaleString() }}</span>
      </div>
      <div class="stat-item">
        <span>Emissive Triangles</span>
        <span>{{ store.telemetry.stats.emissiveTriangles.toLocaleString() }}</span>
      </div>
      <div class="stat-item">
        <span>Geom / Tex VRAM</span>
        <span>{{ geometryMb }} MB / {{ textureMb }} MB</span>
      </div>
      <div v-if="store.settings.referenceMode || store.settings.debugMode === 'splitReference'" class="stat-item">
        <span>Reference Samples</span>
        <span>{{ store.telemetry.accumSamples }} spp</span>
      </div>
    </div>

    <div v-if="store.telemetry.passTimings.length > 0" class="pass-timings">
      <div
        v-for="pass in store.telemetry.passTimings"
        :key="pass.name"
        class="timing-row"
      >
        <div class="timing-header">
          <span class="timing-name">{{ pass.name }}</span>
          <span class="timing-ms">{{ pass.durationMs.toFixed(2) }} ms</span>
        </div>
        <div class="timing-bar-bg">
          <div
            class="timing-bar-fill"
            :style="{ width: `${Math.min(100, (pass.durationMs / maxPassMs) * 100)}%` }"
          />
        </div>
      </div>
    </div>
    <div v-else class="hint-text">
      GPU timestamp-query metrics appear when supported by your adapter.
    </div>
  </section>
</template>
