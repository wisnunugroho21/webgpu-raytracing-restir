// ============================================================================
// Shared WGSL Data Structures (1:1 mirror of src/renderer/GpuStructs.ts)
// ============================================================================

const RESTIR_FLAG_TEMPORAL : u32 = 1u << 0u;
const RESTIR_FLAG_SPATIAL : u32 = 1u << 1u;
const RESTIR_FLAG_VISIBILITY_CHECK : u32 = 1u << 2u;
const RESTIR_FLAG_DENOISER : u32 = 1u << 3u;
const RESTIR_FLAG_REFERENCE_MODE : u32 = 1u << 4u;
const RESTIR_FLAG_SUN_LIGHT : u32 = 1u << 5u;
const RESTIR_FLAG_HDRI : u32 = 1u << 6u;
const RESTIR_FLAG_MULTI_BOUNCE : u32 = 1u << 7u;

const MATERIAL_FLAG_DOUBLE_SIDED : u32 = 1u << 0u;
const MATERIAL_FLAG_ALPHA_MASK : u32 = 1u << 1u;

const TEXTURE_HANDLE_NONE : u32 = 0xffffffffu;

// 48-byte interleaved vertex layout (3 x vec4<f32>) packing UVs in `.w` slots
// to eliminate bare `vec3<f32>` alignment padding in std430 storage buffers.
struct PackedVertex {
    pos_uvX : vec4<f32>,  // xyz = position, w = uv.x
    norm_uvY : vec4<f32>, // xyz = normal, w = uv.y
    tangent : vec4<f32>,  // xyz = tangent, w = handedness
};

// 32-byte cache-aligned BVH node shared by both TLAS ([0..8192)) and BLAS ([8192..)).
// Interior nodes have `triCount == 0` with children at `leftOrFirst` and `leftOrFirst + 1`.
// Leaf nodes have `triCount > 0` referencing contiguous triangles (BLAS) or an instanceSlot (TLAS).
struct BvhNode {
    aabbMin : vec3<f32>,
    leftOrFirst : u32,
    aabbMax : vec3<f32>,
    triCount : u32,
};

// 224-byte per-primitive instance record; inlines vertex/index/BLAS offsets directly
// to avoid a second buffer indirection on every TLAS leaf hit and stay <= 8 storage buffers.
struct InstanceDescriptor {
    objectToWorld : mat4x4<f32>,
    worldToObject : mat4x4<f32>,
    prevObjectToWorld : mat4x4<f32>,
    vertexOffset : u32,
    indexOffset : u32,
    blasRootOffset : u32,
    materialId : u32,
    triCount : u32,
    instanceId : u32,
    flags : u32,
    _pad0 : u32,
};

struct MaterialGPU {
    baseColorFactor : vec4<f32>,
    emissiveFactor_metallic : vec4<f32>,      // xyz = emissive, w = metallic
    roughness_ior_alphaCut_flags : vec4<f32>, // x = roughness, y = ior, z = alphaCutoff, w = bitcast flags
    texHandles : vec4<u32>,                   // x = baseColor, y = metallicRough, z = normal, w = emissive
};

struct EmissiveTriangleGPU {
    v0_area : vec4<f32>,       // xyz = world v0, w = triangle area
    e1_pmf : vec4<f32>,        // xyz = world (v1 - v0), w = pmf
    e2_alias : vec4<f32>,      // xyz = world (v2 - v0), w = bitcast<f32>(aliasIndex)
    radiance_prob : vec4<f32>, // xyz = emissive radiance, w = alias threshold prob
};

// 48-byte bandwidth-optimized ReSTIR GI reservoir (3 x 16 bytes, zero implicit padding).
// Compresses normals via octahedral `snorm16x2` and HDR radiance via `RGB9E5` to halve
// memory traffic across Initial, Temporal, and Spatial compute passes.
struct GiReservoir {
    samplePos : vec3<f32>,
    packedSampleNorm : u32,
    visiblePos : vec3<f32>,
    packedVisNorm : u32,
    packedRadiance : u32,
    weightSum : f32,
    targetPdf : f32,
    M_and_age : u32,
};

struct FrameUniforms {
    viewProj : mat4x4<f32>,
    invViewProj : mat4x4<f32>,
    prevViewProj : mat4x4<f32>,
    unjitteredViewProj : mat4x4<f32>,
    cameraPos_near : vec4<f32>,
    cameraFwd_far : vec4<f32>,
    resolution_frame_accum : vec4<u32>, // x=w, y=h, z=frameIndex, w=accumCount
    restirConfig : vec4<u32>,           // x=flags, y=maxTemporalM, z=spatialTaps, w=debugMode
    sunDir_intensity : vec4<f32>,
    sunColor_exposure : vec4<f32>,
    sceneCounts : vec4<u32>,            // x=emissiveTriCount, y=instanceCount, z=maxBounces, w=spatialRadiusPx
    tuningParams : vec4<f32>,           // x=jacobianClamp, y=splitScreenX, z=hdriIntensity, w=tonemapMode
};

struct HitInfo {
    t : f32,
    u : f32,
    v : f32,
    instanceSlot : u32,
    triIndex : u32,
    hit : bool,
    nodesVisited : u32,
};

struct SurfaceData {
    position : vec3<f32>,
    geoNormal : vec3<f32>,
    shadingNormal : vec3<f32>,
    albedo : vec3<f32>,
    emissive : vec3<f32>,
    metallic : f32,
    roughness : f32,
};
