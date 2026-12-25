// ============================================================================
// Pass 8B: Jimenez 9-Tap Tent Filter Progressive Bloom Upsample
// ============================================================================

#include "../common/types.wgsl"
#include "../common/math.wgsl"

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(0) @binding(1) var linearSampler : sampler;
@group(0) @binding(2) var nearestSampler : sampler;

struct BloomUpParams {
    dstWidth : u32,
    dstHeight : u32,
    _pad0 : u32,
    _pad1 : u32,
};

@group(1) @binding(0) var lowerTex : texture_2d<f32>;
@group(1) @binding(1) var currDownTex : texture_2d<f32>;
@group(1) @binding(2) var dstUpTex : texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var<uniform> params : BloomUpParams;

fn sampleLower(uv : vec2<f32>) -> vec3<f32> {
    return sanitizeRadiance(
        textureSampleLevel(lowerTex, linearSampler, clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    if ((frame.restirConfig.x & RESTIR_FLAG_BLOOM) == 0u) {
        textureStore(dstUpTex, coord, vec4<f32>(0.0));
        return;
    }

    let invDst = 1.0 / vec2<f32>(f32(params.dstWidth), f32(params.dstHeight));
    let uv = (vec2<f32>(gid.xy) + 0.5) * invDst;
    let dx = invDst.x * 1.25;
    let dy = invDst.y * 1.25;

    // 9-tap tent filter [1 2 1; 2 4 2; 1 2 1] / 16
    let tent = (
        sampleLower(uv + vec2<f32>(-dx,  dy)) +
        sampleLower(uv + vec2<f32>(0.0,  dy)) * 2.0 +
        sampleLower(uv + vec2<f32>( dx,  dy)) +
        sampleLower(uv + vec2<f32>(-dx, 0.0)) * 2.0 +
        sampleLower(uv)                       * 4.0 +
        sampleLower(uv + vec2<f32>( dx, 0.0)) * 2.0 +
        sampleLower(uv + vec2<f32>(-dx, -dy)) +
        sampleLower(uv + vec2<f32>(0.0, -dy)) * 2.0 +
        sampleLower(uv + vec2<f32>( dx, -dy))
    ) * (1.0 / 16.0);

    let currDown = sanitizeRadiance(textureLoad(currDownTex, coord, 0).rgb);
    textureStore(dstUpTex, coord, vec4<f32>(currDown + tent * 0.85, 1.0));
}
