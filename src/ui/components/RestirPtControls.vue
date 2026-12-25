<script setup lang="ts">
/**
 * Real-time controls for the ReSTIR PT pipeline, lighting & tone mapping, and
 * visual quality post-processing. Control definitions are declarative arrays so
 * adding new shader parameters requires a single typed descriptor entry.
 */
import type { RendererSettings } from '../../renderer/RendererSettings';
import { useRendererStore } from '../stores/useRendererStore';

type BooleanSettingKey = {
  [K in keyof RendererSettings]: RendererSettings[K] extends boolean ? K : never;
}[keyof RendererSettings];

type NumericSettingKey = {
  [K in keyof RendererSettings]: RendererSettings[K] extends number ? K : never;
}[keyof RendererSettings];

interface ToggleDescriptor {
  readonly key: BooleanSettingKey;
  readonly label: string;
}

interface SliderDescriptor {
  readonly key: NumericSettingKey;
  readonly label: string;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly decimals?: number;
  readonly suffix?: string;
  readonly visibleWhen?: (s: RendererSettings) => boolean;
}

const store = useRendererStore();

const PIPELINE_TOGGLES: readonly ToggleDescriptor[] = [
  { key: 'enableTemporalReuse', label: 'Temporal Hybrid Shift' },
  { key: 'enableSpatialReuse', label: 'Spatial Hybrid Shift' },
  { key: 'enableVisibilityCheck', label: 'Reconnection Visibility Ray' },
  { key: 'enableDenoiser', label: 'SVGF À-Trous Denoiser' },
  { key: 'referenceMode', label: 'Ground-Truth Ref PT' },
  { key: 'animateOrb', label: 'Animate Emissive Orb' },
];

const PIPELINE_SLIDERS: readonly SliderDescriptor[] = [
  { key: 'maxBounces', label: 'Max Path Bounces', min: 1, max: 6, step: 1 },
  {
    key: 'minReconnectRoughness',
    label: 'Reconnect Roughness (α_min)',
    min: 0.05,
    max: 0.5,
    step: 0.01,
    decimals: 2,
  },
  {
    key: 'minReconnectDist',
    label: 'Min Reconnect Dist (m)',
    min: 0.01,
    max: 0.3,
    step: 0.01,
    decimals: 2,
  },
  { key: 'maxTemporalM', label: 'Temporal M-Cap', min: 1, max: 40, step: 1 },
  { key: 'spatialTaps', label: 'Spatial Taps (K)', min: 1, max: 6, step: 1 },
  { key: 'spatialRadiusPx', label: 'Spatial Radius (px)', min: 6, max: 64, step: 2 },
  {
    key: 'jacobianClamp',
    label: 'Jacobian Clamp |J|',
    min: 2,
    max: 25,
    step: 0.5,
    decimals: 1,
  },
];

const LIGHTING_TOGGLES: readonly ToggleDescriptor[] = [
  { key: 'enableSunLight', label: 'Directional Sun' },
  { key: 'enableHdri', label: 'HDRI Environment' },
];

const LIGHTING_SLIDERS: readonly SliderDescriptor[] = [
  { key: 'hdriIntensity', label: 'HDRI Intensity', min: 0, max: 3, step: 0.05, decimals: 2 },
  {
    key: 'sunIntensity',
    label: 'Sun Intensity',
    min: 0,
    max: 12,
    step: 0.2,
    decimals: 1,
    visibleWhen: (s) => s.enableSunLight,
  },
  {
    key: 'sunAzimuthDeg',
    label: 'Sun Azimuth',
    min: -180,
    max: 180,
    step: 1,
    suffix: '°',
    visibleWhen: (s) => s.enableSunLight,
  },
  {
    key: 'sunElevationDeg',
    label: 'Sun Elevation',
    min: 5,
    max: 88,
    step: 1,
    suffix: '°',
    visibleWhen: (s) => s.enableSunLight,
  },
  { key: 'exposureEv', label: 'Exposure (EV)', min: -3, max: 3, step: 0.05, decimals: 2 },
];

const QUALITY_TOGGLES: readonly ToggleDescriptor[] = [
  { key: 'enableTaa', label: 'HDR Catmull-Rom TAA' },
  { key: 'enableBloom', label: 'Physical HDR Bloom' },
  { key: 'enableMultiScatterGgx', label: 'Multi-Scatter GGX' },
  { key: 'enableDirectMis', label: 'Direct BSDF + HDRI MIS' },
  { key: 'enableVirtualReproj', label: 'Specular Virtual Reprojection' },
];

const QUALITY_SLIDERS: readonly SliderDescriptor[] = [
  { key: 'bloomStrength', label: 'Bloom Strength', min: 0, max: 0.2, step: 0.005, decimals: 3 },
  { key: 'taaBlend', label: 'TAA History Blend', min: 0.5, max: 0.94, step: 0.02, decimals: 2 },
];

function toggle(key: BooleanSettingKey): void {
  store.patchSettings({ [key]: !store.settings[key] });
}

function setNumber(key: NumericSettingKey, event: Event): void {
  const val = Number((event.target as HTMLInputElement).value);
  store.patchSettings({ [key]: val });
}

function formatSliderValue(slider: SliderDescriptor): string {
  const raw = store.settings[slider.key];
  const formatted = slider.decimals !== undefined ? raw.toFixed(slider.decimals) : String(raw);
  return slider.suffix ? `${formatted}${slider.suffix}` : formatted;
}
</script>

<template>
  <section class="panel-section">
    <div class="section-header-row">
      <h3 class="section-title">ReSTIR PT Pipeline</h3>
      <button class="tiny-btn" @click="store.resetSettings()">Reset</button>
    </div>

    <div class="toggle-grid">
      <label v-for="item in PIPELINE_TOGGLES" :key="item.key" class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings[item.key]"
          @change="toggle(item.key)"
        />
        <span>{{ item.label }}</span>
      </label>
    </div>

    <div class="slider-group">
      <div class="slider-row">
        <div class="slider-label">
          <span>Spatial Passes</span>
          <div class="inline-seg">
            <button
              class="tiny-btn"
              :class="{ active: store.settings.spatialPassCount === 1 }"
              @click="store.patchSettings({ spatialPassCount: 1 })"
            >
              1x
            </button>
            <button
              class="tiny-btn"
              :class="{ active: store.settings.spatialPassCount === 2 }"
              @click="store.patchSettings({ spatialPassCount: 2 })"
            >
              2x
            </button>
          </div>
        </div>
      </div>

      <div v-for="slider in PIPELINE_SLIDERS" :key="slider.key" class="slider-row">
        <div class="slider-label">
          <span>{{ slider.label }}</span>
          <span>{{ formatSliderValue(slider) }}</span>
        </div>
        <input
          type="range"
          :min="slider.min"
          :max="slider.max"
          :step="slider.step"
          :value="store.settings[slider.key]"
          @input="setNumber(slider.key, $event)"
        />
      </div>
    </div>
  </section>

  <section class="panel-section">
    <h3 class="section-title">Lighting &amp; Tone Mapping</h3>

    <div class="toggle-grid">
      <label v-for="item in LIGHTING_TOGGLES" :key="item.key" class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings[item.key]"
          @change="toggle(item.key)"
        />
        <span>{{ item.label }}</span>
      </label>
    </div>

    <div class="slider-group">
      <template v-for="slider in LIGHTING_SLIDERS" :key="slider.key">
        <div v-if="!slider.visibleWhen || slider.visibleWhen(store.settings)" class="slider-row">
          <div class="slider-label">
            <span>{{ slider.label }}</span>
            <span>{{ formatSliderValue(slider) }}</span>
          </div>
          <input
            type="range"
            :min="slider.min"
            :max="slider.max"
            :step="slider.step"
            :value="store.settings[slider.key]"
            @input="setNumber(slider.key, $event)"
          />
        </div>
      </template>

      <div class="slider-row">
        <div class="slider-label">
          <span>Tone Mapper</span>
          <div class="inline-seg">
            <button
              class="tiny-btn"
              :class="{ active: store.settings.tonemapMode === 'agx' }"
              @click="store.patchSettings({ tonemapMode: 'agx' })"
            >
              AgX
            </button>
            <button
              class="tiny-btn"
              :class="{ active: store.settings.tonemapMode === 'aces' }"
              @click="store.patchSettings({ tonemapMode: 'aces' })"
            >
              ACES
            </button>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="panel-section">
    <h3 class="section-title">Visual Quality &amp; Post-FX</h3>

    <div class="toggle-grid">
      <label v-for="item in QUALITY_TOGGLES" :key="item.key" class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings[item.key]"
          @change="toggle(item.key)"
        />
        <span>{{ item.label }}</span>
      </label>
    </div>

    <div class="slider-group">
      <div v-for="slider in QUALITY_SLIDERS" :key="slider.key" class="slider-row">
        <div class="slider-label">
          <span>{{ slider.label }}</span>
          <span>{{ formatSliderValue(slider) }}</span>
        </div>
        <input
          type="range"
          :min="slider.min"
          :max="slider.max"
          :step="slider.step"
          :value="store.settings[slider.key]"
          @input="setNumber(slider.key, $event)"
        />
      </div>
    </div>
  </section>
</template>
