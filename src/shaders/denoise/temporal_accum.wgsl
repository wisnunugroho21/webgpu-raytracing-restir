// ============================================================================
// Pass 6A: SVGF Temporal Accumulation & Luminance Moments Estimation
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

@group(2) @binding(0) var rawIndirectTex : texture_2d<f32>;
@group(2) @binding(1) var prevColorTex : texture_2d<f32>;
@group(2) @binding(2) var prevMomentsTex : texture_2d<f32>;
@group(2) @binding(3) var outColorTex : texture_storage_2d<rgba32float, write>;
@group(2) @binding(4) var outMomentsTex : texture_storage_2d<rgba32float, write>;
@group(2) @binding(5) var directLightTex : texture_2d<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let rawIndirect = sanitizeRadiance(textureLoad(rawIndirectTex, coord, 0).rgb);
    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = gbNorm.w;
    // Demodulate total lighting (`direct + rawIndirect`, or `rawIndirect` alone in Indirect-only view)
    // before temporal/spatial filtering so high-frequency albedo textures remain razor-sharp.
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    let remodFactor = max(mix(gbAlbedo.rgb, vec3<f32>(1.0), gbAlbedo.a), vec3<f32>(0.05));
    let directDemod = sanitizeRadiance(textureLoad(directLightTex, coord, 0).rgb / remodFactor);
    let debugMode = frame.restirConfig.w;
    let currInput = select(directDemod + rawIndirect, rawIndirect, debugMode == 1u);

    if (currDepth <= 0.0 || (frame.restirConfig.x & RESTIR_FLAG_DENOISER) == 0u || (frame.restirConfig.x & RESTIR_FLAG_DENOISE_HISTORY_VALID) == 0u) {
        let l = luminance(currInput);
        textureStore(outColorTex, coord, vec4<f32>(currInput, 1.0));
        textureStore(outMomentsTex, coord, vec4<f32>(l, l * l, 1.0, 0.0));
        return;
    }

    let res = vec2<f32>(f32(width), f32(height));
    let currUv = (vec2<f32>(gid.xy) + 0.5) / res;
    let motion = textureLoad(gbMotionMeta, coord, 0).xy;
    let prevUv = currUv - motion;
    let currN = octDecode(gbNorm.xy);

    var historyColor = vec3<f32>(0.0);
    var historyMoments = vec2<f32>(0.0);
    var historyLen : f32 = 0.0;
    var weightSum : f32 = 0.0;

    if (prevUv.x >= 0.0 && prevUv.x < 1.0 && prevUv.y >= 0.0 && prevUv.y < 1.0) {
        let prevPos = prevUv * res - 0.5;
        let baseP = vec2<i32>(floor(prevPos));
        let frac = prevPos - vec2<f32>(baseP);

        for (var dy : i32 = 0; dy <= 1; dy = dy + 1) {
            for (var dx : i32 = 0; dx <= 1; dx = dx + 1) {
                let p = baseP + vec2<i32>(dx, dy);
                if (p.x < 0 || p.x >= i32(width) || p.y < 0 || p.y >= i32(height)) {
                    continue;
                }
                let prevGb = textureLoad(gbPrevNormalRoughDepth, p, 0);
                if (prevGb.w <= 0.0) {
                    continue;
                }
                let relDepth = abs(currDepth - prevGb.w) / max(currDepth, 1e-4);
                let prevN = octDecode(prevGb.xy);
                if (relDepth < 0.1 && dot(currN, prevN) > 0.9) {
                    let wx = select(1.0 - frac.x, frac.x, dx == 1);
                    let wy = select(1.0 - frac.y, frac.y, dy == 1);
                    let w = wx * wy;
                    let pc = textureLoad(prevColorTex, p, 0).rgb;
                    let pm = textureLoad(prevMomentsTex, p, 0);
                    historyColor += pc * w;
                    historyMoments += pm.xy * w;
                    historyLen += pm.z * w;
                    weightSum += w;
                }
            }
        }
    }

    let lum = luminance(currInput);
    if (weightSum > 1e-4) {
        historyColor = historyColor / weightSum;
        historyMoments = historyMoments / weightSum;
        historyLen = min(32.0, (historyLen / weightSum) + 1.0);

        let alphaColor = max(0.08, 1.0 / historyLen);
        let alphaMoments = max(0.15, 1.0 / historyLen);
        let blendedColor = mix(historyColor, currInput, alphaColor);
        let blendedMoments = mix(historyMoments, vec2<f32>(lum, lum * lum), alphaMoments);
        let variance = max(0.0, blendedMoments.y - blendedMoments.x * blendedMoments.x);

        textureStore(outColorTex, coord, vec4<f32>(blendedColor, variance));
        textureStore(outMomentsTex, coord, vec4<f32>(blendedMoments.x, blendedMoments.y, historyLen, variance));
    } else {
        textureStore(outColorTex, coord, vec4<f32>(currInput, 1.0));
        textureStore(outMomentsTex, coord, vec4<f32>(lum, lum * lum, 1.0, 1.0));
    }
}
