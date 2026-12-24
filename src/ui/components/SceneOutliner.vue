<script setup lang="ts">
/**
 * Multi-model scene hierarchy panel allowing users to import `.glb`/`.gltf`/`.hdr`
 * files, load built-in sample `.glb` assets, spawn shared-BLAS model instances,
 * duplicate/hide/delete instances, and edit live Position/Rotation/Scale transforms.
 */
import { ref } from 'vue';
import type { TransformTRS } from '../../scene/SceneManager';
import { useRendererStore } from '../stores/useRendererStore';

const emit = defineEmits<{
  (e: 'importFiles', files: File[]): void;
  (e: 'loadSampleUrl', url: string, label: string): void;
  (e: 'resetScene'): void;
  (e: 'resetCamera'): void;
  (e: 'instantiateModel', modelId: string): void;
  (e: 'updateTransform', instanceId: string, trs: TransformTRS): void;
  (e: 'duplicateInstance', instanceId: string): void;
  (e: 'toggleVisibility', instanceId: string): void;
  (e: 'removeInstance', instanceId: string): void;
}>();

const store = useRendererStore();
const fileInputRef = ref<HTMLInputElement | null>(null);

const BUILTIN_SAMPLE_GLBS: readonly { url: string; label: string }[] = [
  { url: '/models/pbr_torus_knot.glb', label: 'PBR Knot .glb' },
  { url: '/models/emissive_lantern.glb', label: 'Lantern .glb' },
  { url: '/models/checkered_cube.glb', label: 'Textured Cube .glb' },
];

function triggerFilePicker(): void {
  fileInputRef.value?.click();
}

function handleFileSelection(event: Event): void {
  const input = event.target as HTMLInputElement;
  if (input.files && input.files.length > 0) {
    emit('importFiles', Array.from(input.files));
    input.value = '';
  }
}

/**
 * Emits an immutable `TransformTRS` update for a single axis change so `SceneManager`
 * rebuilds only the TLAS (zero BLAS rebuilds) and preserves previous transforms for motion vectors.
 */
function updateAxis(
  field: 'position' | 'rotationDeg' | 'scale',
  axis: 0 | 1 | 2,
  event: Event
): void {
  const inst = store.selectedInstance;
  if (!inst) return;
  const val = Number((event.target as HTMLInputElement).value);
  if (!Number.isFinite(val)) return;

  const updatedTuple: [number, number, number] = [
    inst.transform[field][0],
    inst.transform[field][1],
    inst.transform[field][2],
  ];
  updatedTuple[axis] = val;

  emit('updateTransform', inst.id, {
    ...inst.transform,
    [field]: updatedTuple,
  });
}
</script>

<template>
  <section class="panel-section">
    <div class="section-header-row">
      <h3 class="section-title">Multi-Model glTF / GLB Scene</h3>
      <div class="inline-seg">
        <button class="tiny-btn" @click="emit('resetCamera')">Reset Cam</button>
        <button class="tiny-btn" @click="emit('resetScene')">Reset Scene</button>
      </div>
    </div>

    <input
      ref="fileInputRef"
      type="file"
      multiple
      accept=".glb,.gltf,.bin,.png,.jpg,.jpeg,.webp,.hdr"
      class="hidden-input"
      @change="handleFileSelection"
    />

    <button class="primary-btn" @click="triggerFilePicker">
      + Import .glb / .gltf / .hdr Files
    </button>

    <div class="sample-row">
      <button
        v-for="sample in BUILTIN_SAMPLE_GLBS"
        :key="sample.url"
        class="sample-btn"
        @click="emit('loadSampleUrl', sample.url, sample.label)"
      >
        + {{ sample.label }}
      </button>
    </div>

    <div v-if="store.models.length > 0" class="subsection">
      <div class="subsection-label">Loaded Model Library (click to instance)</div>
      <div class="chip-list">
        <button
          v-for="model in store.models"
          :key="model.id"
          class="model-chip"
          :title="`${model.triangleCount.toLocaleString()} tris — click to spawn instance`"
          @click="emit('instantiateModel', model.id)"
        >
          + {{ model.name }}
        </button>
      </div>
    </div>

    <div class="subsection">
      <div class="subsection-label">
        Active Instances ({{ store.instances.length }})
      </div>
      <div class="instance-list">
        <div
          v-for="inst in store.instances"
          :key="inst.id"
          class="instance-row"
          :class="{ selected: store.selectedInstanceId === inst.id }"
          @click="store.selectInstance(inst.id)"
        >
          <span class="instance-name" :class="{ muted: !inst.visible }">
            {{ inst.name }}
          </span>
          <div class="instance-actions" @click.stop>
            <button
              class="icon-btn"
              :title="inst.visible ? 'Hide' : 'Show'"
              @click="emit('toggleVisibility', inst.id)"
            >
              {{ inst.visible ? 'Vis' : 'Off' }}
            </button>
            <button
              class="icon-btn"
              title="Duplicate Instance (Shared BLAS)"
              @click="emit('duplicateInstance', inst.id)"
            >
              Dup
            </button>
            <button
              class="icon-btn danger"
              title="Remove Instance"
              @click="emit('removeInstance', inst.id)"
            >
              &times;
            </button>
          </div>
        </div>
      </div>
    </div>

    <div v-if="store.selectedInstance" class="transform-editor">
      <div class="subsection-label">
        Transform: {{ store.selectedInstance.name }}
      </div>

      <div class="trs-row">
        <span class="trs-key">Pos</span>
        <input
          type="number"
          step="0.05"
          :value="store.selectedInstance.transform.position[0].toFixed(2)"
          @change="updateAxis('position', 0, $event)"
        />
        <input
          type="number"
          step="0.05"
          :value="store.selectedInstance.transform.position[1].toFixed(2)"
          @change="updateAxis('position', 1, $event)"
        />
        <input
          type="number"
          step="0.05"
          :value="store.selectedInstance.transform.position[2].toFixed(2)"
          @change="updateAxis('position', 2, $event)"
        />
      </div>

      <div class="trs-row">
        <span class="trs-key">Rot</span>
        <input
          type="number"
          step="5"
          :value="store.selectedInstance.transform.rotationDeg[0].toFixed(0)"
          @change="updateAxis('rotationDeg', 0, $event)"
        />
        <input
          type="number"
          step="5"
          :value="store.selectedInstance.transform.rotationDeg[1].toFixed(0)"
          @change="updateAxis('rotationDeg', 1, $event)"
        />
        <input
          type="number"
          step="5"
          :value="store.selectedInstance.transform.rotationDeg[2].toFixed(0)"
          @change="updateAxis('rotationDeg', 2, $event)"
        />
      </div>

      <div class="trs-row">
        <span class="trs-key">Scl</span>
        <input
          type="number"
          step="0.05"
          min="0.05"
          :value="store.selectedInstance.transform.scale[0].toFixed(2)"
          @change="updateAxis('scale', 0, $event)"
        />
        <input
          type="number"
          step="0.05"
          min="0.05"
          :value="store.selectedInstance.transform.scale[1].toFixed(2)"
          @change="updateAxis('scale', 1, $event)"
        />
        <input
          type="number"
          step="0.05"
          min="0.05"
          :value="store.selectedInstance.transform.scale[2].toFixed(2)"
          @change="updateAxis('scale', 2, $event)"
        />
      </div>
    </div>
  </section>
</template>
