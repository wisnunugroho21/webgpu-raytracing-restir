// ============================================================================
// Pass 8A: Jimenez 13-Tap Downsample with Karis Firefly Protection (Mip 0)
// ============================================================================

#include "../common/types.wgsl"
#include "../common/math.wgsl"

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(0) @binding(1) var linearSampler : sampler;
@group(0) @binding(2) var nearestSampler : sampler;

struct BloomDownParams {
    dstWidth : u32,
    dstHeight : u32,
    mipLevel : u32,
    _pad : u32,
};

@group(1) @binding(0) var srcTex : texture_2d<f32>;
@group(1) @binding(1) var dstTex : texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var<uniform> params : BloomDownParams;

fn karisWeight(c : vec3<f32>) -> f32 {
    return 1.0 / (1.0 + luminance(c));
}

fn sampleClamped(uv : vec2<f32>) -> vec3<f32> {
    let clampedUv = clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));
    return sanitizeRadiance(textureSampleLevel(srcTex, linearSampler, clampedUv, 0.0).rgb);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
        return;
    }

    let dstCoord = vec2<i32>(i32(gid.x), i32(gid.y));
    if ((frame.restirConfig.x & RESTIR_FLAG_BLOOM) == 0u) {
        textureStore(dstTex, dstCoord, vec4<f32>(0.0));
        return;
    }

    let invDst = 1.0 / vec2<f32>(f32(params.dstWidth), f32(params.dstHeight));
    let uv = (vec2<f32>(gid.xy) + 0.5) * invDst;
    let dx = invDst.x * 0.5;
    let dy = invDst.y * 0.5;

    // 13-tap Jimenez filter footprint
    let a = sampleClamped(uv + vec2<f32>(-2.0 * dx,  2.0 * dy));
    let b = sampleClamped(uv + vec2<f32>( 0.0,       2.0 * dy));
    let c = sampleClamped(uv + vec2<f32>( 2.0 * dx,  2.0 * dy));
    let d = sampleClamped(uv + vec2<f32>(-2.0 * dx,  0.0));
    let e = sampleClamped(uv);
    let f = sampleClamped(uv + vec2<f32>( 2.0 * dx,  0.0));
    let g = sampleClamped(uv + vec2<f32>(-2.0 * dx, -2.0 * dy));
    let h = sampleClamped(uv + vec2<f32>( 0.0,      -2.0 * dy));
    let i = sampleClamped(uv + vec2<f32>( 2.0 * dx, -2.0 * dy));

    let j = sampleClamped(uv + vec2<f32>(-dx,  dy));
    let k = sampleClamped(uv + vec2<f32>( dx,  dy));
    let l = sampleClamped(uv + vec2<f32>(-dx, -dy));
    let m = sampleClamped(uv + vec2<f32>( dx, -dy));

    var outColor : vec3<f32>;
    if (params.mipLevel == 0u) {
        // Karis partial-group weighting on Mip 0 prevents single bright pixels from flickering
        let g0 = (a + b + d + e) * 0.25;
        let g1 = (b + c + e + f) * 0.25;
        let g2 = (d + e + g + h) * 0.25;
        let g3 = (e + f + h + i) * 0.25;
        let g4 = (j + k + l + m) * 0.25;

        let w0 = karisWeight(g0) * 0.125;
        let w1 = karisWeight(g1) * 0.125;
        let w2 = karisWeight(g2) * 0.125;
        let w3 = karisWeight(g3) * 0.125;
        let w4 = karisWeight(g4) * 0.500;
        let wSum = max(w0 + w1 + w2 + w3 + w4, 1e-6);
        outColor = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / wSum;

        // Soft knee threshold keeps midtones clean while lifting bright emitters & specular glints
        let l = luminance(outColor);
        let knee = smoothstep(0.95, 2.2, l);
        outColor = outColor * knee;
    } else {
        outColor = e * 0.125 +
                   (a + c + g + i) * 0.03125 +
                   (b + d + f + h) * 0.0625 +
                   (j + k + l + m) * 0.125;
    }

    textureStore(dstTex, dstCoord, vec4<f32>(sanitizeRadiance(outColor), 1.0));
}
