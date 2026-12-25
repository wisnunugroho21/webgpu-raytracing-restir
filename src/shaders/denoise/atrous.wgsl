// ============================================================================
// Pass 6B: Variance-Guided Edge-Stopping À-Trous Wavelet Filter
// ============================================================================

#include "../common/types.wgsl"
#include "../common/math.wgsl"

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(0) @binding(1) var linearSampler : sampler;
@group(0) @binding(2) var nearestSampler : sampler;

@group(1) @binding(0) var gbNormalRoughDepth : texture_2d<f32>;
@group(1) @binding(1) var gbAlbedoMetallic : texture_2d<f32>;
@group(1) @binding(2) var gbMotionMeta : texture_2d<f32>;
@group(1) @binding(3) var gbEmissive : texture_2d<f32>;
@group(1) @binding(4) var gbDepth : texture_depth_2d;
@group(1) @binding(5) var gbPrevNormalRoughDepth : texture_2d<f32>;
@group(1) @binding(6) var gbPrevAlbedoMetallic : texture_2d<f32>;

@group(2) @binding(0) var inColorTex : texture_2d<f32>;
@group(2) @binding(1) var inMomentsTex : texture_2d<f32>;
@group(2) @binding(2) var outColorTex : texture_storage_2d<rgba16float, write>;
@group(2) @binding(3) var<uniform> atrousParams : vec4<u32>; // x = stepSize

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let centerSample = textureLoad(inColorTex, coord, 0);
    let centerGb = textureLoad(gbNormalRoughDepth, coord, 0);
    let centerDepth = centerGb.w;

    if (centerDepth <= 0.0 || (frame.restirConfig.x & RESTIR_FLAG_DENOISER) == 0u) {
        textureStore(outColorTex, coord, centerSample);
        return;
    }

    let centerN = octDecode(centerGb.xy);
    let centerRough = centerGb.z;
    let depthGrad = max(textureLoad(gbMotionMeta, coord, 0).z, 1e-4);
    let centerLum = luminance(centerSample.rgb);
    let variance = max(centerSample.a, 1e-4);
    let sigmaL = 4.0 * sqrt(variance) + 1e-4;

    // 5x5 B-spline À-Trous kernel (`[1/6, 2/3, 1, 2/3, 1/6]`) modulated by normal,
    // plane-aligned depth gradient, roughness, and variance-scaled luminance edge stoppers.
    let stepSize = i32(max(1u, atrousParams.x));
    let kernelWeights = array<f32, 3>(1.0, 2.0 / 3.0, 1.0 / 6.0);

    var sumColor = centerSample.rgb;
    var sumVar = variance;
    var sumW : f32 = 1.0;

    for (var dy : i32 = -2; dy <= 2; dy = dy + 1) {
        for (var dx : i32 = -2; dx <= 2; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let p = coord + vec2<i32>(dx * stepSize, dy * stepSize);
            if (p.x < 0 || p.x >= i32(width) || p.y < 0 || p.y >= i32(height)) {
                continue;
            }

            let pGb = textureLoad(gbNormalRoughDepth, p, 0);
            if (pGb.w <= 0.0) {
                continue;
            }

            let pN = octDecode(pGb.xy);
            let pSample = textureLoad(inColorTex, p, 0);

            let kW = kernelWeights[abs(dx)] * kernelWeights[abs(dy)];
            let wNormal = pow(max(0.0, dot(centerN, pN)), 64.0);
            let wDepth = exp(-abs(centerDepth - pGb.w) / (depthGrad * f32(stepSize) * 3.0 + 0.02 * centerDepth));
            let wRough = exp(-abs(centerRough - pGb.z) * 12.0);
            let wLum = exp(-abs(centerLum - luminance(pSample.rgb)) / sigmaL);

            let w = kW * wNormal * wDepth * wRough * wLum;
            sumColor += pSample.rgb * w;
            sumVar += pSample.a * (w * w);
            sumW += w;
        }
    }

    let invW = 1.0 / max(sumW, 1e-6);
    let outColor = sumColor * invW;
    let outVar = sumVar * (invW * invW);
    textureStore(outColorTex, coord, vec4<f32>(outColor, outVar));
}
