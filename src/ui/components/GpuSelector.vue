<script setup lang="ts">
/**
 * GPU Adapter selector panel allowing live switching between WebGPU adapter
 * profiles (`high-performance`, `low-power`, `default`, `fallback`) and showing
 * detected `GPUAdapterInfo` hardware metadata & negotiated optional features.
 */
import type { GpuAdapterPreference } from '../../core/GpuContext';
import { useRendererStore } from '../stores/useRendererStore';

const emit = defineEmits<{
  (e: 'selectGpu', preference: GpuAdapterPreference): void;
  (e: 'refreshGpus'): void;
}>();

const store = useRendererStore();

function handleSelectChange(event: Event): void {
  const value = (event.target as HTMLSelectElement).value as GpuAdapterPreference;
  emit('selectGpu', value);
}
</script>

<template>
  <section class="panel-section">
    <div class="section-header-row">
      <h3 class="section-title">GPU Adapter</h3>
      <button
        class="tiny-btn"
        :disabled="store.isSwitchingGpu"
        title="Re-probe available WebGPU adapter profiles"
        @click="emit('refreshGpus')"
      >
        Refresh
      </button>
    </div>

    <select
      class="gpu-select"
      :value="store.selectedGpuPreference"
      :disabled="store.isSwitchingGpu"
      aria-label="Select WebGPU Adapter"
      @change="handleSelectChange"
    >
      <option
        v-for="gpu in store.availableGpus"
        :key="gpu.preference"
        :value="gpu.preference"
        :disabled="!gpu.available"
      >
        {{ gpu.label }}
      </option>
    </select>

    <div v-if="store.isSwitchingGpu" class="hint-text">
      Switching GPU device &amp; recompiling WGSL pipelines...
    </div>

    <div v-else-if="store.activeGpu" class="gpu-meta">
      <div class="stat-list">
        <div v-if="store.activeGpu.vendor" class="stat-item">
          <span>Vendor</span>
          <span>{{ store.activeGpu.vendor }}</span>
        </div>
        <div v-if="store.activeGpu.architecture" class="stat-item">
          <span>Architecture</span>
          <span>{{ store.activeGpu.architecture }}</span>
        </div>
        <div v-if="store.activeGpu.description" class="stat-item">
          <span>Device</span>
          <span class="truncate-value" :title="store.activeGpu.description">
            {{ store.activeGpu.description }}
          </span>
        </div>
      </div>

      <div v-if="store.activeCapabilities" class="cap-chips">
        <span
          class="cap-chip"
          :class="{ on: store.activeCapabilities.hasTimestampQuery }"
        >
          timestamp-query
        </span>
        <span
          class="cap-chip"
          :class="{ on: store.activeCapabilities.hasShaderF16 }"
        >
          shader-f16
        </span>
        <span
          class="cap-chip"
          :class="{ on: store.activeCapabilities.hasTextureCompressionBc }"
        >
          bc7
        </span>
        <span
          v-if="store.activeGpu.isFallbackAdapter"
          class="cap-chip warn"
        >
          software fallback
        </span>
      </div>
    </div>
  </section>
</template>
