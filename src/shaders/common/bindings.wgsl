// ============================================================================
// Standardized Frequency-Tiered Bind Groups: @group(0) & @group(1)
// Maximum storage buffers in @group(1) = 6 (leaving 2 for @group(3) => <= 8)
// ============================================================================

#include "./types.wgsl"
#include "./math.wgsl"

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(0) @binding(1) var linearSampler : sampler;
@group(0) @binding(2) var nearestSampler : sampler;

@group(1) @binding(0) var<storage, read> vertices : array<PackedVertex>;
@group(1) @binding(1) var<storage, read> indices : array<u32>;
@group(1) @binding(2) var<storage, read> bvhNodes : array<BvhNode>;
@group(1) @binding(3) var<storage, read> instances : array<InstanceDescriptor>;
@group(1) @binding(4) var<storage, read> materials : array<MaterialGPU>;
@group(1) @binding(5) var<storage, read> emissiveTris : array<EmissiveTriangleGPU>;
@group(1) @binding(6) var sceneTexTier0 : texture_2d_array<f32>;
@group(1) @binding(7) var sceneTexTier1 : texture_2d_array<f32>;
@group(1) @binding(8) var sceneTexTier2 : texture_2d_array<f32>;
@group(1) @binding(9) var hdriEnvTex : texture_2d<f32>;
// 2D sin(theta)-weighted Vose Alias Table for HDRI: rgba32float (prob, aliasFlatIdx, pdfSolidAngle, 0)
@group(1) @binding(10) var hdriAliasTex : texture_2d<f32>;
// 2D rgba32float L1 texture-cached Triangle Acceleration Atlas: 3 texels/tri (v0+flat, e1, e2)
@group(1) @binding(11) var triAccelTex : texture_2d<f32>;

struct PrepackedTri {
    v0 : vec3<f32>,
    isFlat : f32,
    e1 : vec3<f32>,
    e2 : vec3<f32>,
};

// Loads a BLAS-ordered pre-packed triangle from the L1-cached 3072-wide rgba32float atlas
// (1024 triangles per row x 3 contiguous texels per triangle, zero storage buffers used).
fn loadPrepackedTri(globalTriIdx : u32) -> PrepackedTri {
    let row = i32(globalTriIdx >> 10u);
    let col = i32((globalTriIdx & 1023u) * 3u);
    let t0 = textureLoad(triAccelTex, vec2<i32>(col, row), 0);
    let t1 = textureLoad(triAccelTex, vec2<i32>(col + 1, row), 0);
    let t2 = textureLoad(triAccelTex, vec2<i32>(col + 2, row), 0);
    var tri : PrepackedTri;
    tri.v0 = t0.xyz;
    tri.isFlat = t0.w;
    tri.e1 = t1.xyz;
    tri.e2 = t2.xyz;
    return tri;
}

// Dispatches a packed `(tier << 16) | layer` texture handle to its resolution-tiered
// `texture_2d_array<f32>` using explicit `textureSampleLevel` (mandatory in compute shaders
// where implicit screen-space derivatives do not exist).
fn sampleSceneTexture(packedHandle : u32, uv : vec2<f32>, lod : f32) -> vec4<f32> {
    if (packedHandle == TEXTURE_HANDLE_NONE) {
        return vec4<f32>(1.0);
    }
    let tier = packedHandle >> 16u;
    let layer = i32(packedHandle & 0xffffu);
    let wrappedUv = fract(uv);

    if (tier == 0u) {
        return textureSampleLevel(sceneTexTier0, linearSampler, wrappedUv, layer, lod);
    }
    if (tier == 1u) {
        return textureSampleLevel(sceneTexTier1, linearSampler, wrappedUv, layer, lod);
    }
    if (tier == 2u) {
        return textureSampleLevel(sceneTexTier2, linearSampler, wrappedUv, layer, lod);
    }
    return vec4<f32>(1.0);
}

// Returns the base resolution of a packed texture tier for Ray-Cone mip LOD calculation.
fn getTextureTierResolution(packedHandle : u32) -> f32 {
    let tier = packedHandle >> 16u;
    if (tier == 0u) { return 512.0; }
    if (tier == 1u) { return 1024.0; }
    if (tier == 2u) { return 2048.0; }
    return 512.0;
}

// Estimates texture mip LOD along a secondary ray cone based on travel distance and
// surface roughness, eliminating texture shimmering in glossy reflections while improving cache hits.
fn computeRayConeLod(hitDist : f32, roughness : f32, packedHandle : u32) -> f32 {
    if (packedHandle == TEXTURE_HANDLE_NONE) {
        return 0.0;
    }
    let texRes = getTextureTierResolution(packedHandle);
    let coneSpread = max(hitDist * (0.002 + roughness * roughness * 0.12), 1e-4);
    return clamp(log2(coneSpread * texRes * 0.5), 0.0, 8.0);
}

// Evaluates the equirectangular HDRI sky/studio dome in linear HDR space on ray misses.
fn evaluateHdriEnv(dir : vec3<f32>) -> vec3<f32> {
    if ((frame.restirConfig.x & RESTIR_FLAG_HDRI) == 0u) {
        return vec3<f32>(0.0);
    }
    let d = safeNormalize(dir);
    let phi = atan2(d.z, d.x);
    let u = fract(phi * (0.5 * INV_PI) + 1.0);
    let v = acos(clamp(d.y, -1.0, 1.0)) * INV_PI;
    let rgb = textureSampleLevel(hdriEnvTex, linearSampler, vec2<f32>(u, v), 0.0).rgb;
    return sanitizeRadiance(rgb * frame.tuningParams.z);
}
