<script setup lang="ts">
/**
 * Real-time controls for the pure ReSTIR PT pipeline (Temporal/Spatial Hybrid
 * Shift reuse, path bounce depth, reconnection roughness & distance thresholds,
 * spatial taps/passes/radius, Jacobian limit, reconnection reuse), SVGF denoiser,
 * Reference Path Tracer toggle, lighting, and AgX/ACES tone mapping.
 */
import { useRendererStore } from '../stores/useRendererStore';

const store = useRendererStore();

function toggle(
  key:
    | 'enableSubpixelJitter'
    | 'enableTemporalReuse'
    | 'enableSpatialReuse'
    | 'enableVisibilityCheck'
    | 'enableDenoiser'
    | 'referenceMode'
    | 'enableSunLight'
    | 'enableHdri'
    | 'animateOrb'
): void {
  store.patchSettings({ [key]: !store.settings[key] });
}

function setNumber(
  key:
    | 'maxTemporalM'
    | 'spatialTaps'
    | 'spatialRadiusPx'
    | 'jacobianClamp'
    | 'maxBounces'
    | 'minReconnectRoughness'
    | 'minReconnectDist'
    | 'sunAzimuthDeg'
    | 'sunElevationDeg'
    | 'sunIntensity'
    | 'hdriIntensity'
    | 'exposureEv',
  event: Event
): void {
  const val = Number((event.target as HTMLInputElement).value);
  store.patchSettings({ [key]: val });
}
</script>

<template>
  <section class="panel-section">
    <div class="section-header-row">
      <h3 class="section-title">ReSTIR PT Pipeline</h3>
      <button class="tiny-btn" @click="store.resetSettings()">Reset</button>
    </div>

    <div class="slider-row">
      <div class="slider-label">
        <span title="Sparse tiles and continuation roulette compensate their proposal probabilities in the reservoir weight.">Fresh path samples / pixel</span>
        <span>{{ (1 / store.settings.pathSamplingDivisor).toFixed(3) }}</span>
      </div>
      <div class="inline-seg">
        <button v-for="divisor in ([1, 2, 4, 8, 16] as const)" :key="divisor"
          class="tiny-btn" :class="{ active: store.settings.pathSamplingDivisor === divisor }"
          @click="store.patchSettings({ pathSamplingDivisor: divisor })">
          {{ divisor === 1 ? '1' : '1/' + divisor }}
        </button>
      </div>
      <div class="slider-label"><span title="A random fraction of shifted reuse passes runs each frame. Other pixels retain their canonical estimate.">Shifted reuse sampling</span><span>1/{{ store.settings.reuseSamplingDivisor }}</span></div>
      <div class="inline-seg">
        <button v-for="divisor in ([1, 2, 4, 8] as const)" :key="divisor" class="tiny-btn" :class="{ active: store.settings.reuseSamplingDivisor === divisor }" @click="store.patchSettings({ reuseSamplingDivisor: divisor })">{{ divisor === 1 ? '1' : '1/' + divisor }}</button>
      </div>
      <div class="inline-seg">
        <button class="tiny-btn" @click="store.patchSettings({ pathSamplingDivisor: 8, reuseSamplingDivisor: 4, denoiserIterations: 2, spatialTaps: 1, spatialPassCount: 1, enableSubpixelJitter: false })">Real-time</button>
        <button class="tiny-btn" @click="store.patchSettings({ pathSamplingDivisor: 1, reuseSamplingDivisor: 1, denoiserIterations: 4, spatialTaps: 3, spatialPassCount: 1, enableSubpixelJitter: true })">Full quality</button>
      </div>
    </div>

    <div class="toggle-grid">
      <label class="toggle-row">
        <input type="checkbox" :checked="store.settings.enableSubpixelJitter" @change="toggle('enableSubpixelJitter')" />
        <span>Subpixel Jitter</span>
      </label>
      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.enableTemporalReuse"
          @change="toggle('enableTemporalReuse')"
        />
        <span>Temporal Hybrid Shift</span>
      </label>

      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.enableSpatialReuse"
          @change="toggle('enableSpatialReuse')"
        />
        <span>Spatial Hybrid Shift</span>
      </label>

      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.enableVisibilityCheck"
          @change="toggle('enableVisibilityCheck')"
        />
        <span>Reuse via Vertex Reconnection</span>
      </label>

      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.enableDenoiser"
          @change="toggle('enableDenoiser')"
        />
        <span>SVGF À-Trous Denoiser</span>
      </label>

      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.referenceMode"
          @change="toggle('referenceMode')"
        />
        <span>Reference PT</span>
      </label>

      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.animateOrb"
          @change="toggle('animateOrb')"
        />
        <span>Animate Emissive Orb</span>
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

      <div class="slider-row">
        <div class="slider-label">
          <span>Max Path Bounces</span>
          <span>{{ store.settings.maxBounces }}</span>
        </div>
        <input
          type="range"
          min="1"
          max="6"
          step="1"
          :value="store.settings.maxBounces"
          @input="setNumber('maxBounces', $event)"
        />
      </div>

      <div class="slider-row">
        <div class="slider-label">
          <span>Reconnect Roughness (&alpha;<sub>min</sub>)</span>
          <span>{{ store.settings.minReconnectRoughness.toFixed(2) }}</span>
        </div>
        <input
          type="range"
          min="0.05"
          max="0.50"
          step="0.01"
          :value="store.settings.minReconnectRoughness"
          @input="setNumber('minReconnectRoughness', $event)"
        />
      </div>

      <div class="slider-row">
        <div class="slider-label">
          <span>Min Reconnect Dist (m)</span>
          <span>{{ store.settings.minReconnectDist.toFixed(2) }}</span>
        </div>
        <input
          type="range"
          min="0.01"
          max="0.30"
          step="0.01"
          :value="store.settings.minReconnectDist"
          @input="setNumber('minReconnectDist', $event)"
        />
      </div>

      <div class="slider-row">
        <div class="slider-label">
          <span>Temporal M-Cap</span>
          <span>{{ store.settings.maxTemporalM }}</span>
        </div>
        <input
          type="range"
          min="1"
          max="40"
          step="1"
          :value="store.settings.maxTemporalM"
          @input="setNumber('maxTemporalM', $event)"
        />
      </div>

      <div class="slider-row">
        <div class="slider-label">
          <span>Spatial Taps (K)</span>
          <span>{{ store.settings.spatialTaps }}</span>
        </div>
        <input
          type="range"
          min="1"
          max="6"
          step="1"
          :value="store.settings.spatialTaps"
          @input="setNumber('spatialTaps', $event)"
        />
      </div>

      <div class="slider-row">
        <div class="slider-label">
          <span>Spatial Radius (px)</span>
          <span>{{ store.settings.spatialRadiusPx }}</span>
        </div>
        <input
          type="range"
          min="6"
          max="64"
          step="2"
          :value="store.settings.spatialRadiusPx"
          @input="setNumber('spatialRadiusPx', $event)"
        />
      </div>

      <div class="slider-row">
        <div class="slider-label">
          <span>Jacobian Shift Limit |J|</span>
          <span>{{ store.settings.jacobianClamp.toFixed(1) }}</span>
        </div>
        <input
          type="range"
          min="2"
          max="25"
          step="0.5"
          :value="store.settings.jacobianClamp"
          @input="setNumber('jacobianClamp', $event)"
        />
      </div>
    </div>
  </section>

  <section class="panel-section">
    <h3 class="section-title">Lighting &amp; Tone Mapping</h3>

    <div class="toggle-grid">
      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.enableSunLight"
          @change="toggle('enableSunLight')"
        />
        <span>Directional Sun</span>
      </label>

      <label class="toggle-row">
        <input
          type="checkbox"
          :checked="store.settings.enableHdri"
          @change="toggle('enableHdri')"
        />
        <span>HDRI Environment</span>
      </label>
    </div>

    <div class="slider-group">
      <div class="slider-row">
        <div class="slider-label">
          <span>HDRI Intensity</span>
          <span>{{ store.settings.hdriIntensity.toFixed(2) }}</span>
        </div>
        <input
          type="range"
          min="0"
          max="3"
          step="0.05"
          :value="store.settings.hdriIntensity"
          @input="setNumber('hdriIntensity', $event)"
        />
      </div>

      <template v-if="store.settings.enableSunLight">
        <div class="slider-row">
          <div class="slider-label">
            <span>Sun Intensity</span>
            <span>{{ store.settings.sunIntensity.toFixed(1) }}</span>
          </div>
          <input
            type="range"
            min="0"
            max="12"
            step="0.2"
            :value="store.settings.sunIntensity"
            @input="setNumber('sunIntensity', $event)"
          />
        </div>

        <div class="slider-row">
          <div class="slider-label">
            <span>Sun Azimuth</span>
            <span>{{ store.settings.sunAzimuthDeg }}&deg;</span>
          </div>
          <input
            type="range"
            min="-180"
            max="180"
            step="1"
            :value="store.settings.sunAzimuthDeg"
            @input="setNumber('sunAzimuthDeg', $event)"
          />
        </div>

        <div class="slider-row">
          <div class="slider-label">
            <span>Sun Elevation</span>
            <span>{{ store.settings.sunElevationDeg }}&deg;</span>
          </div>
          <input
            type="range"
            min="5"
            max="88"
            step="1"
            :value="store.settings.sunElevationDeg"
            @input="setNumber('sunElevationDeg', $event)"
          />
        </div>
      </template>

      <div class="slider-row">
        <div class="slider-label">
          <span>Exposure (EV)</span>
          <span>{{ store.settings.exposureEv.toFixed(2) }}</span>
        </div>
        <input
          type="range"
          min="-3"
          max="3"
          step="0.05"
          :value="store.settings.exposureEv"
          @input="setNumber('exposureEv', $event)"
        />
      </div>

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
</template>
