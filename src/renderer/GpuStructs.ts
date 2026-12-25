import { TEXTURE_TIER_NONE, type TextureTierHandle } from '../core/TextureTierManager';

// ============================================================================
// Exact WGSL Struct Byte Layouts (All multiples of 16 bytes — zero implicit padding)
// ============================================================================

export const PACKED_VERTEX_STRIDE_BYTES = 48; // 3 x vec4<f32>
export const PACKED_VERTEX_FLOATS = 12;

export const BVH_NODE_STRIDE_BYTES = 64; // Aila-Laine Dual-Child BvhPairNode (4 x vec4)
export const BVH_NODE_WORDS = 16;
export const BVH_CHILD_EMPTY = 0xffffffff;

export const MAX_TLAS_NODES = 8192; // Reserved header [0..8192) in unified BvhNodeBuffer
export const BLAS_NODE_BASE_OFFSET = MAX_TLAS_NODES;

export const INSTANCE_DESC_STRIDE_BYTES = 224; // 3 x mat4x4 (192B) + 8 x u32 (32B)
export const INSTANCE_DESC_WORDS = 56;

export const MATERIAL_GPU_STRIDE_BYTES = 64; // 4 x vec4
export const MATERIAL_GPU_WORDS = 16;

export const EMISSIVE_TRI_STRIDE_BYTES = 64; // 4 x vec4
export const EMISSIVE_TRI_WORDS = 16;

export const PATH_RESERVOIR_STRIDE_BYTES = 64; // 4 x vec4
export const PATH_RESERVOIR_WORDS = 16;

export const FRAME_UNIFORMS_STRIDE_BYTES = 512; // 32 x vec4
export const FRAME_UNIFORMS_WORDS = 128;

export const STRUCT_FIELD_OFFSETS = {
  PackedVertex: {
    pos_uvX: 0,
    norm_uvY: 16,
    tangent: 32,
    byteSize: PACKED_VERTEX_STRIDE_BYTES,
  },
  BvhNode: {
    c0Min_index: 0,
    c0Max_count: 16,
    c1Min_index: 32,
    c1Max_count: 48,
    byteSize: BVH_NODE_STRIDE_BYTES,
  },
  InstanceDescriptor: {
    objectToWorld: 0,
    worldToObject: 64,
    prevObjectToWorld: 128,
    vertexOffset: 192,
    indexOffset: 196,
    blasRootOffset: 200,
    materialId: 204,
    triCount: 208,
    instanceId: 212,
    flags: 216,
    triAccelOffset: 220,
    byteSize: INSTANCE_DESC_STRIDE_BYTES,
  },
  MaterialGPU: {
    baseColorFactor: 0,
    emissiveFactor_metallic: 16,
    roughness_ior_alphaCut_flags: 32,
    texHandles: 48,
    byteSize: MATERIAL_GPU_STRIDE_BYTES,
  },
  EmissiveTriangleGPU: {
    v0_area: 0,
    e1_pmf: 16,
    e2_alias: 32,
    radiance_prob: 48,
    byteSize: EMISSIVE_TRI_STRIDE_BYTES,
  },
  PathReservoir: {
    rcVertexPos: 0,
    packedRcNormal: 12,
    rcPreVertexPos: 16,
    initSeed: 28,
    packedPathF: 32,
    packedRcIrradiance: 36,
    packedRcWi: 40,
    packedRcMat: 44,
    weightSum: 48,
    targetPdf: 52,
    rcRoughness: 56,
    M_and_flags: 60,
    byteSize: PATH_RESERVOIR_STRIDE_BYTES,
  },
  FrameUniforms: {
    viewProj: 0,
    invViewProj: 64,
    prevViewProj: 128,
    unjitteredViewProj: 192,
    cameraPos_near: 256,
    cameraFwd_far: 272,
    resolution_frame_accum: 288,
    restirConfig: 304,
    sunDir_intensity: 320,
    sunColor_exposure: 336,
    sceneCounts: 352,
    tuningParams: 368,
    invPrevViewProj: 384,
    prevCameraPos_pad: 448,
    ptParams: 464,
    lightPower_quality: 480,
    hdriDims_pad: 496,
    byteSize: FRAME_UNIFORMS_STRIDE_BYTES,
  },
} as const;

export const RESTIR_FLAG_TEMPORAL = 1 << 0;
export const RESTIR_FLAG_SPATIAL = 1 << 1;
export const RESTIR_FLAG_VISIBILITY_CHECK = 1 << 2;
export const RESTIR_FLAG_DENOISER = 1 << 3;
export const RESTIR_FLAG_REFERENCE_MODE = 1 << 4;
export const RESTIR_FLAG_SUN_LIGHT = 1 << 5;
export const RESTIR_FLAG_HDRI = 1 << 6;
export const RESTIR_FLAG_TAA = 1 << 7;
export const RESTIR_FLAG_BLOOM = 1 << 8;
export const RESTIR_FLAG_MS_GGX = 1 << 9;
export const RESTIR_FLAG_DIRECT_MIS = 1 << 10;
export const RESTIR_FLAG_VIRTUAL_REPROJ = 1 << 11;
export const RESTIR_FLAG_SCENE_STATIC = 1 << 12;

export const RC_TYPE_INVALID = 0;
export const RC_TYPE_SURFACE = 1;
export const RC_TYPE_NEE_LIGHT = 2;
export const RC_TYPE_PURE_REPLAY = 3;

export const MATERIAL_FLAG_DOUBLE_SIDED = 1 << 0;
export const MATERIAL_FLAG_ALPHA_MASK = 1 << 1;

export type DebugViewMode =
  | 'final'
  | 'indirectOnly'
  | 'directOnly'
  | 'albedo'
  | 'normal'
  | 'roughnessMetallic'
  | 'motionVectors'
  | 'bvhHeatmap'
  | 'splitReference';

export const DEBUG_VIEW_MODE_INDEX: Record<DebugViewMode, number> = {
  final: 0,
  indirectOnly: 1,
  directOnly: 2,
  albedo: 3,
  normal: 4,
  roughnessMetallic: 5,
  motionVectors: 6,
  bvhHeatmap: 7,
  splitReference: 8,
};

/**
 * Packs a `(tier, layer)` texture tier handle into a single `u32` (`tier << 16 | layer`),
 * or returns `TEXTURE_TIER_NONE` (`0xFFFFFFFF`) when no texture is bound.
 */
export function packTextureHandle(handle: TextureTierHandle | null): number {
  if (!handle || handle.tier === TEXTURE_TIER_NONE) {
    return TEXTURE_TIER_NONE;
  }
  return ((handle.tier & 0xffff) << 16) | (handle.layer & 0xffff);
}

// ============================================================================
// CPU Mirrors of WGSL Packing Utilities (Octahedral Normals & RGB9E5 HDR)
// ============================================================================

/**
 * Encodes a unit 3D normal into 32 bits (`2 x snorm16`) using octahedral mapping.
 * Exact CPU mirror of `packOctNormal()` in `src/shaders/common/math.wgsl`.
 */
export function encodeOctahedralNormal(nx: number, ny: number, nz: number): number {
  const invL1 = 1.0 / (Math.abs(nx) + Math.abs(ny) + Math.abs(nz) + 1e-12);
  let ox = nx * invL1;
  let oy = ny * invL1;

  if (nz < 0) {
    const prevX = ox;
    const prevY = oy;
    ox = (1.0 - Math.abs(prevY)) * (prevX >= 0 ? 1.0 : -1.0);
    oy = (1.0 - Math.abs(prevX)) * (prevY >= 0 ? 1.0 : -1.0);
  }

  const sx = Math.max(-32767, Math.min(32767, Math.round(ox * 32767)));
  const sy = Math.max(-32767, Math.min(32767, Math.round(oy * 32767)));
  return ((sy & 0xffff) << 16) | (sx & 0xffff);
}

/**
 * Decodes a 32-bit octahedral normal back to a unit 3D vector (`< 1e-4` angular error).
 */
export function decodeOctahedralNormal(packed: number): readonly [number, number, number] {
  const rawX = (packed << 16) >> 16;
  const rawY = packed >> 16;
  const ox = Math.max(-1, Math.min(1, rawX / 32767));
  const oy = Math.max(-1, Math.min(1, rawY / 32767));
  let nx = ox;
  let ny = oy;
  const nz = 1.0 - Math.abs(ox) - Math.abs(oy);

  if (nz < 0) {
    const prevX = nx;
    const prevY = ny;
    nx = (1.0 - Math.abs(prevY)) * (prevX >= 0 ? 1.0 : -1.0);
    ny = (1.0 - Math.abs(prevX)) * (prevY >= 0 ? 1.0 : -1.0);
  }

  const len = Math.hypot(nx, ny, nz) || 1.0;
  return [nx / len, ny / len, nz / len];
}

/**
 * Compresses non-negative HDR RGB radiance into 32-bit shared-exponent `RGB9E5`
 * (9-bit mantissa per channel + 5-bit shared exponent), cutting reservoir memory
 * bandwidth by 3x compared to `vec3<f32>`.
 */
export function packRgb9e5(r: number, g: number, b: number): number {
  const MAX_VAL = 65408.0;
  const cr = Math.max(0, Math.min(MAX_VAL, Number.isFinite(r) ? r : 0));
  const cg = Math.max(0, Math.min(MAX_VAL, Number.isFinite(g) ? g : 0));
  const cb = Math.max(0, Math.min(MAX_VAL, Number.isFinite(b) ? b : 0));

  const maxChannel = Math.max(cr, cg, cb);
  if (maxChannel < 1e-7) {
    return 0;
  }

  const expShared = Math.max(0, Math.min(31, Math.floor(Math.log2(maxChannel)) + 16));
  const denom = Math.pow(2, expShared - 15 - 9);
  const mr = Math.min(511, Math.floor(cr / denom + 0.5));
  const mg = Math.min(511, Math.floor(cg / denom + 0.5));
  const mb = Math.min(511, Math.floor(cb / denom + 0.5));

  return ((expShared & 0x1f) << 27) | ((mb & 0x1ff) << 18) | ((mg & 0x1ff) << 9) | (mr & 0x1ff);
}

/**
 * Unpacks a 32-bit `RGB9E5` integer back to linear HDR RGB floats.
 */
export function unpackRgb9e5(packed: number): readonly [number, number, number] {
  const expShared = (packed >>> 27) & 0x1f;
  const mr = packed & 0x1ff;
  const mg = (packed >>> 9) & 0x1ff;
  const mb = (packed >>> 18) & 0x1ff;
  const scale = Math.pow(2, expShared - 15 - 9);
  return [mr * scale, mg * scale, mb * scale];
}

export interface PathReservoirFlags {
  readonly M: number;
  readonly rcBounce: number;
  readonly pathLen: number;
  readonly rcType: number;
  readonly age: number;
  readonly isPrimarySpecular?: boolean;
}

/**
 * Packs ReSTIR PT reservoir metadata into a single 32-bit word:
 * `[0..11]: M (0..4095) | [12..15]: rcBounce k (0..15) | [16..19]: pathLen L (0..15) |
 *  [20..21]: rcType (0..3) | [22..30]: frame age (0..511) | [31]: isPrimarySpecular (0..1)`.
 */
export function packPathFlags(flags: PathReservoirFlags): number {
  const m = Math.max(0, Math.min(4095, Math.floor(flags.M))) & 0xfff;
  const k = Math.max(0, Math.min(15, Math.floor(flags.rcBounce))) & 0xf;
  const l = Math.max(0, Math.min(15, Math.floor(flags.pathLen))) & 0xf;
  const t = Math.max(0, Math.min(3, Math.floor(flags.rcType))) & 0x3;
  const a = Math.max(0, Math.min(511, Math.floor(flags.age))) & 0x1ff;
  const s = flags.isPrimarySpecular ? 1 : 0;
  return ((s << 31) | (a << 22) | (t << 20) | (l << 16) | (k << 12) | m) >>> 0;
}

/**
 * Unpacks the 32-bit `PathReservoir.M_and_flags` bitfield.
 */
export function unpackPathFlags(word: number): PathReservoirFlags {
  return {
    M: word & 0xfff,
    rcBounce: (word >>> 12) & 0xf,
    pathLen: (word >>> 16) & 0xf,
    rcType: (word >>> 20) & 0x3,
    age: (word >>> 22) & 0x1ff,
    isPrimarySpecular: ((word >>> 31) & 1) === 1,
  };
}

/**
 * Packs linear albedo RGB + metallic into 32-bit `unorm8x4` (`packedRcMat`) so
 * `shiftPath()` can re-evaluate the PBR BSDF at `x_k` purely in registers.
 */
export function packMaterialSnapshot(
  r: number,
  g: number,
  b: number,
  metallic: number
): number {
  const rb = Math.round(Math.max(0, Math.min(1, r)) * 255) & 0xff;
  const gb = Math.round(Math.max(0, Math.min(1, g)) * 255) & 0xff;
  const bb = Math.round(Math.max(0, Math.min(1, b)) * 255) & 0xff;
  const mb = Math.round(Math.max(0, Math.min(1, metallic)) * 255) & 0xff;
  return ((mb << 24) | (bb << 16) | (gb << 8) | rb) >>> 0;
}

/**
 * Unpacks a 32-bit `packedRcMat` word back to `[r, g, b, metallic]`.
 */
export function unpackMaterialSnapshot(
  packed: number
): readonly [number, number, number, number] {
  return [
    (packed & 0xff) / 255,
    ((packed >>> 8) & 0xff) / 255,
    ((packed >>> 16) & 0xff) / 255,
    ((packed >>> 24) & 0xff) / 255,
  ];
}

export interface MaterialGpuInput {
  readonly baseColorFactor: readonly [number, number, number, number];
  readonly emissiveFactor: readonly [number, number, number];
  readonly metallicFactor: number;
  readonly roughnessFactor: number;
  readonly ior: number;
  readonly alphaCutoff: number;
  readonly flags: number;
  readonly baseColorTex: TextureTierHandle | null;
  readonly metallicRoughnessTex: TextureTierHandle | null;
  readonly normalTex: TextureTierHandle | null;
  readonly emissiveTex: TextureTierHandle | null;
}

/**
 * Serializes a `MaterialGpuInput` into the exact 64-byte std430 slot expected by
 * `struct MaterialGPU` in `src/shaders/common/types.wgsl`.
 */
export function writeMaterialGpu(
  target: ArrayBuffer,
  materialIndex: number,
  mat: MaterialGpuInput
): void {
  const byteOffset = materialIndex * MATERIAL_GPU_STRIDE_BYTES;
  const f32 = new Float32Array(target, byteOffset, MATERIAL_GPU_WORDS);
  const u32 = new Uint32Array(target, byteOffset, MATERIAL_GPU_WORDS);

  f32[0] = mat.baseColorFactor[0];
  f32[1] = mat.baseColorFactor[1];
  f32[2] = mat.baseColorFactor[2];
  f32[3] = mat.baseColorFactor[3];

  f32[4] = mat.emissiveFactor[0];
  f32[5] = mat.emissiveFactor[1];
  f32[6] = mat.emissiveFactor[2];
  f32[7] = mat.metallicFactor;

  f32[8] = mat.roughnessFactor;
  f32[9] = mat.ior;
  f32[10] = mat.alphaCutoff;
  u32[11] = mat.flags >>> 0;

  u32[12] = packTextureHandle(mat.baseColorTex);
  u32[13] = packTextureHandle(mat.metallicRoughnessTex);
  u32[14] = packTextureHandle(mat.normalTex);
  u32[15] = packTextureHandle(mat.emissiveTex);
}

export interface InstanceDescriptorInput {
  readonly objectToWorld: Float32Array;
  readonly worldToObject: Float32Array;
  readonly prevObjectToWorld: Float32Array;
  readonly vertexOffset: number;
  readonly indexOffset: number;
  readonly blasRootOffset: number;
  readonly materialId: number;
  readonly triCount: number;
  readonly instanceId: number;
  readonly flags: number;
  readonly triAccelOffset?: number;
}

/**
 * Serializes an `InstanceDescriptorInput` into the exact 224-byte std430 slot
 * expected by `struct InstanceDescriptor` (3 matrices + inlined mesh/BLAS offsets).
 */
export function writeInstanceDescriptor(
  target: ArrayBuffer,
  slotIndex: number,
  inst: InstanceDescriptorInput
): void {
  const byteOffset = slotIndex * INSTANCE_DESC_STRIDE_BYTES;
  const f32 = new Float32Array(target, byteOffset, INSTANCE_DESC_WORDS);
  const u32 = new Uint32Array(target, byteOffset, INSTANCE_DESC_WORDS);

  f32.set(inst.objectToWorld, 0);
  f32.set(inst.worldToObject, 16);
  f32.set(inst.prevObjectToWorld, 32);

  u32[48] = inst.vertexOffset >>> 0;
  u32[49] = inst.indexOffset >>> 0;
  u32[50] = inst.blasRootOffset >>> 0;
  u32[51] = inst.materialId >>> 0;
  u32[52] = inst.triCount >>> 0;
  u32[53] = inst.instanceId >>> 0;
  u32[54] = inst.flags >>> 0;
  u32[55] = (inst.triAccelOffset ?? 0) >>> 0;
}
