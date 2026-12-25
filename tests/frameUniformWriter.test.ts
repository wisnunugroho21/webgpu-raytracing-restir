import { describe, expect, it } from 'vitest';
import {
  FrameUniformWriter,
  packRestirFeatureFlags,
} from '../src/renderer/FrameUniformWriter';
import {
  FRAME_UNIFORMS_STRIDE_BYTES,
  RESTIR_FLAG_BLOOM,
  RESTIR_FLAG_DIRECT_MIS,
  RESTIR_FLAG_MS_GGX,
  RESTIR_FLAG_SCENE_STATIC,
  RESTIR_FLAG_TAA,
  RESTIR_FLAG_VIRTUAL_REPROJ,
} from '../src/renderer/GpuStructs';
import {
  DEFAULT_RENDERER_SETTINGS,
  settingsRequireAccumReset,
} from '../src/renderer/RendererSettings';

describe('FrameUniformWriter & RendererSettings Helpers', () => {
  it('packs feature flags and 512-byte FrameUniforms fields at exact WGSL offsets', () => {
    const writer = new FrameUniformWriter();
    const identity = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);

    const settings = {
      ...DEFAULT_RENDERER_SETTINGS,
      tonemapMode: 'aces' as const,
      bloomStrength: 0.08,
      taaBlend: 0.9,
      hdriIntensity: 2.0,
    };

    const buf = writer.pack({
      camera: {
        viewProj: identity,
        invViewProj: identity,
        unjitteredViewProj: identity,
        prevViewProj: identity,
        invPrevViewProj: identity,
        position: new Float32Array([1, 2, 3]),
        prevPosition: new Float32Array([0.5, 1.5, 2.5]),
        forward: new Float32Array([0, 0, -1]),
        near: 0.05,
        far: 120,
        movedThisFrame: false,
      },
      settings,
      width: 1280,
      height: 720,
      frameIndex: 42,
      accumFrameCount: 7,
      emissiveTriangleCount: 12,
      activePrimitiveInstanceCount: 5,
      totalEmissivePower: 18.5,
      totalHdriPower: 6.25,
      hdriDimensions: [256, 128],
      isSceneStatic: true,
    });

    expect(buf.byteLength).toBe(FRAME_UNIFORMS_STRIDE_BYTES);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);

    expect(u32[72]).toBe(1280);
    expect(u32[73]).toBe(720);
    expect(u32[74]).toBe(42);
    expect(u32[75]).toBe(7);

    const expectedFlags = packRestirFeatureFlags(settings, true);
    expect(u32[76]).toBe(expectedFlags);
    expect(expectedFlags & RESTIR_FLAG_TAA).not.toBe(0);
    expect(expectedFlags & RESTIR_FLAG_BLOOM).not.toBe(0);
    expect(expectedFlags & RESTIR_FLAG_MS_GGX).not.toBe(0);
    expect(expectedFlags & RESTIR_FLAG_DIRECT_MIS).not.toBe(0);
    expect(expectedFlags & RESTIR_FLAG_VIRTUAL_REPROJ).not.toBe(0);
    expect(expectedFlags & RESTIR_FLAG_SCENE_STATIC).not.toBe(0);

    expect(f32[95]).toBe(1.0); // ACES
    expect(f32[120]).toBeCloseTo(18.5);
    expect(f32[121]).toBeCloseTo(12.5); // totalHdriPower * hdriIntensity
    expect(f32[122]).toBeCloseTo(0.08);
    expect(f32[123]).toBeCloseTo(0.9);
    expect(u32[124]).toBe(256);
    expect(u32[125]).toBe(128);
  });

  it('triggers reference accumulation reset only when light transport settings change', () => {
    const base = DEFAULT_RENDERER_SETTINGS;
    expect(settingsRequireAccumReset(base, { ...base, bloomStrength: 0.1 })).toBe(false);
    expect(settingsRequireAccumReset(base, { ...base, exposureEv: 1.5 })).toBe(false);
    expect(settingsRequireAccumReset(base, { ...base, enableSunLight: !base.enableSunLight })).toBe(true);
    expect(settingsRequireAccumReset(base, { ...base, maxBounces: 5 })).toBe(true);
    expect(settingsRequireAccumReset(base, { ...base, enableMultiScatterGgx: false })).toBe(true);
  });
});
