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
const RESTIR_FLAG_TAA : u32 = 1u << 7u;
const RESTIR_FLAG_BLOOM : u32 = 1u << 8u;
const RESTIR_FLAG_MS_GGX : u32 = 1u << 9u;
const RESTIR_FLAG_DIRECT_MIS : u32 = 1u << 10u;
const RESTIR_FLAG_VIRTUAL_REPROJ : u32 = 1u << 11u;
const RESTIR_FLAG_SCENE_STATIC : u32 = 1u << 12u;

const BVH_CHILD_EMPTY : u32 = 0xffffffffu;

const RC_TYPE_INVALID : u32 = 0u;
const RC_TYPE_SURFACE : u32 = 1u;
const RC_TYPE_NEE_LIGHT : u32 = 2u;
const RC_TYPE_PURE_REPLAY : u32 = 3u;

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

// 64-byte Aila-Laine Dual-Child BVH2 node shared by TLAS ([0..8192)) and BLAS ([8192..)).
// Both children's AABBs and inline leaf spans live in a single 64-byte cache line:
// `count == 0u` => interior child node index; `count > 0u` => inline leaf count;
// `count == BVH_CHILD_EMPTY` => unused slot.
struct BvhNode {
    c0Min_index : vec4<f32>,
    c0Max_count : vec4<f32>,
    c1Min_index : vec4<f32>,
    c1Max_count : vec4<f32>,
};

// 224-byte per-primitive instance record; inlines vertex/index/BLAS/TriAccel offsets directly
// to avoid extra buffer indirections and stay strictly <= 8 storage buffers per stage.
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
    triAccelOffset : u32,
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

// 64-byte bandwidth-optimized ReSTIR PT PathReservoir (4 x 16 bytes, zero implicit padding).
// Stores both reconnection vertex x_k and predecessor x_{k-1} plus a register-resident
// PBR material snapshot at x_k to eliminate source-path replay rays and texture fetches.
struct PathReservoir {
    rcVertexPos : vec3<f32>,
    packedRcNormal : u32,
    rcPreVertexPos : vec3<f32>,
    initSeed : u32,
    packedPathF : u32,
    packedRcIrradiance : u32,
    packedRcWi : u32,
    packedRcMat : u32,
    weightSum : f32,
    targetPdf : f32,
    rcRoughness : f32,
    M_and_flags : u32,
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
    invPrevViewProj : mat4x4<f32>,      // Unprojects prevUV for exact temporal inverse shifts
    prevCameraPos_pad : vec4<f32>,      // xyz = previous frame camera position
    ptParams : vec4<f32>,               // x=minReconnectRoughness, y=minReconnectDist, z=maxReplayBounces, w=0
    lightPower_quality : vec4<f32>,     // x=totalEmissivePower, y=totalHdriPower, z=bloomStrength, w=taaBlend
    hdriDims_pad : vec4<u32>,           // x=hdriWidth, y=hdriHeight, z=0, w=0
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
