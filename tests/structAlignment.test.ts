import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { resolveWgslIncludes } from '../build/vitePluginWgslInclude';
import {
  BVH_NODE_STRIDE_BYTES,
  EMISSIVE_TRI_STRIDE_BYTES,
  FRAME_UNIFORMS_STRIDE_BYTES,
  INSTANCE_DESC_STRIDE_BYTES,
  MATERIAL_GPU_STRIDE_BYTES,
  PACKED_VERTEX_STRIDE_BYTES,
  PATH_RESERVOIR_STRIDE_BYTES,
  STRUCT_FIELD_OFFSETS,
  packTextureHandle,
  writeInstanceDescriptor,
  writeMaterialGpu,
} from '../src/renderer/GpuStructs';

describe('GPU Struct Byte Alignment & WGSL Bundling', () => {
  it('ensures every shared GPU struct byte size is strictly 16-byte aligned', () => {
    const sizes = [
      PACKED_VERTEX_STRIDE_BYTES,
      BVH_NODE_STRIDE_BYTES,
      INSTANCE_DESC_STRIDE_BYTES,
      MATERIAL_GPU_STRIDE_BYTES,
      EMISSIVE_TRI_STRIDE_BYTES,
      PATH_RESERVOIR_STRIDE_BYTES,
      FRAME_UNIFORMS_STRIDE_BYTES,
    ];

    for (const byteSize of sizes) {
      expect(byteSize % 16).toBe(0);
    }

    expect(STRUCT_FIELD_OFFSETS.PathReservoir.byteSize).toBe(64);
    expect(STRUCT_FIELD_OFFSETS.BvhNode.byteSize).toBe(64);
    expect(STRUCT_FIELD_OFFSETS.FrameUniforms.byteSize).toBe(512);
  });

  it('writes MaterialGPU fields at exact std430 byte offsets', () => {
    const buf = new ArrayBuffer(MATERIAL_GPU_STRIDE_BYTES * 2);
    writeMaterialGpu(buf, 1, {
      baseColorFactor: [0.25, 0.5, 0.75, 1.0],
      emissiveFactor: [2.0, 4.0, 6.0],
      metallicFactor: 0.9,
      roughnessFactor: 0.3,
      ior: 1.5,
      alphaCutoff: 0.45,
      flags: 3,
      baseColorTex: { tier: 1, layer: 12 },
      metallicRoughnessTex: null,
      normalTex: { tier: 2, layer: 5 },
      emissiveTex: null,
    });

    const f32 = new Float32Array(buf, MATERIAL_GPU_STRIDE_BYTES, 16);
    const u32 = new Uint32Array(buf, MATERIAL_GPU_STRIDE_BYTES, 16);

    expect(f32[0]).toBeCloseTo(0.25);
    expect(f32[4]).toBeCloseTo(2.0);
    expect(f32[7]).toBeCloseTo(0.9);
    expect(f32[8]).toBeCloseTo(0.3);
    expect(u32[11]).toBe(3);
    expect(u32[12]).toBe(packTextureHandle({ tier: 1, layer: 12 }));
    expect(u32[13]).toBe(0xffffffff);
    expect(u32[14]).toBe(packTextureHandle({ tier: 2, layer: 5 }));
  });

  it('writes InstanceDescriptor matrices and offsets accurately', () => {
    const buf = new ArrayBuffer(INSTANCE_DESC_STRIDE_BYTES);
    const identity = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      3, 4, 5, 1,
    ]);

    writeInstanceDescriptor(buf, 0, {
      objectToWorld: identity,
      worldToObject: identity,
      prevObjectToWorld: identity,
      vertexOffset: 100,
      indexOffset: 300,
      blasRootOffset: 8192,
      materialId: 7,
      triCount: 42,
      instanceId: 9,
      flags: 1,
      triAccelOffset: 1234,
    });

    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    expect(f32[12]).toBe(3);
    expect(f32[13]).toBe(4);
    expect(f32[14]).toBe(5);
    expect(u32[48]).toBe(100);
    expect(u32[49]).toBe(300);
    expect(u32[50]).toBe(8192);
    expect(u32[51]).toBe(7);
    expect(u32[52]).toBe(42);
    expect(u32[53]).toBe(9);
    expect(u32[55]).toBe(1234);
  });

  it('resolves all #include directives cleanly across every WGSL entry shader', () => {
    const entryShaders = [
      'src/shaders/raster/gbuffer.wgsl',
      'src/shaders/restir/direct_light.wgsl',
      'src/shaders/restir/pt_initial.wgsl',
      'src/shaders/restir/pt_temporal.wgsl',
      'src/shaders/restir/pt_spatial_classify.wgsl',
      'src/shaders/restir/pt_spatial_fast.wgsl',
      'src/shaders/restir/pt_spatial_heavy.wgsl',
      'src/shaders/denoise/temporal_accum.wgsl',
      'src/shaders/denoise/atrous.wgsl',
      'src/shaders/post/taa_resolve.wgsl',
      'src/shaders/post/bloom_downsample.wgsl',
      'src/shaders/post/bloom_upsample.wgsl',
      'src/shaders/raster/composite.wgsl',
    ];

    for (const relPath of entryShaders) {
      const absPath = path.resolve(process.cwd(), relPath);
      const bundled = resolveWgslIncludes(absPath, new Set());
      expect(bundled.length).toBeGreaterThan(200);
      expect(bundled).not.toContain('#include');
      // Verify FrameUniforms struct appears once per shader (proper deduplication)
      const structMatches = bundled.match(/struct\s+FrameUniforms\s*\{/g) ?? [];
      expect(structMatches.length).toBe(1);
    }
  });
});
