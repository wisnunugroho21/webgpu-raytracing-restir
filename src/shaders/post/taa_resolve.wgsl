// ============================================================================
// Pass 7: HDR Temporal Anti-Aliasing (5-Tap Catmull-Rom + 3x3 YCoCg Variance Clamp)
// Resolves 16-phase Halton jitter into supersampled geometric silhouettes while
// preventing ghosting via YCoCg neighborhood variance clipping & Karis weighting.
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

@group(2) @binding(0) var currHdrTex : texture_2d<f32>;
@group(2) @binding(1) var prevTaaTex : texture_2d<f32>;
@group(2) @binding(2) var outTaaTex : texture_storage_2d<rgba16float, write>;

fn rgbToYCoCg(c : vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
         0.25 * c.r + 0.50 * c.g + 0.25 * c.b,
         0.50 * c.r              - 0.50 * c.b,
        -0.25 * c.r + 0.50 * c.g - 0.25 * c.b
    );
}

fn yCoCgToRgb(ycc : vec3<f32>) -> vec3<f32> {
    let t = ycc.x - ycc.z;
    return max(vec3<f32>(t + ycc.y, ycc.x + ycc.z, t - ycc.y), vec3<f32>(0.0));
}

fn karisCompress(c : vec3<f32>) -> vec3<f32> {
    return c / (1.0 + luminance(c));
}

fn karisExpand(c : vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - luminance(c), 1e-4);
}

// 5-tap Catmull-Rom bicubic filter preserves crisp 1-pixel edges during history reprojection
fn sampleHistoryCatmullRom(uv : vec2<f32>, texSize : vec2<f32>) -> vec3<f32> {
    let samplePos = uv * texSize;
    let texPos1 = floor(samplePos - 0.5) + 0.5;
    let f = samplePos - texPos1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-5));
    let invSize = 1.0 / texSize;

    let minUv = vec2<f32>(0.5) * invSize;
    let maxUv = vec2<f32>(1.0) - minUv;
    let tc0 = clamp((texPos1 - 1.0) * invSize, minUv, maxUv);
    let tc3 = clamp((texPos1 + 2.0) * invSize, minUv, maxUv);
    let tc12 = clamp((texPos1 + offset12) * invSize, minUv, maxUv);

    let s0 = textureSampleLevel(prevTaaTex, linearSampler, vec2<f32>(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y);
    let s1 = textureSampleLevel(prevTaaTex, linearSampler, vec2<f32>(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y);
    let s2 = textureSampleLevel(prevTaaTex, linearSampler, vec2<f32>(tc12.x, tc12.y), 0.0).rgb * (w12.x * w12.y);
    let s3 = textureSampleLevel(prevTaaTex, linearSampler, vec2<f32>(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y);
    let s4 = textureSampleLevel(prevTaaTex, linearSampler, vec2<f32>(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);

    let totalW = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max((s0 + s1 + s2 + s3 + s4) / max(totalW, 1e-5), vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let currRaw = sanitizeRadiance(textureLoad(currHdrTex, coord, 0).rgb);
    let taaOn = (frame.restirConfig.x & RESTIR_FLAG_TAA) != 0u;
    let debugMode = frame.restirConfig.w;

    if (!taaOn || frame.resolution_frame_accum.z == 0u || (debugMode >= 3u && debugMode <= 7u)) {
        textureStore(outTaaTex, coord, vec4<f32>(currRaw, 1.0));
        return;
    }

    // Pick closest-depth pixel in 3x3 neighborhood for dilated silhouette motion vectors
    var bestCoord = coord;
    var bestDepth : f32 = 1e20;
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);

    for (var dy : i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx : i32 = -1; dx <= 1; dx = dx + 1) {
            let p = clamp(coord + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(i32(width) - 1, i32(height) - 1));
            let sRgb = sanitizeRadiance(textureLoad(currHdrTex, p, 0).rgb);
            let sYcc = rgbToYCoCg(karisCompress(sRgb));
            m1 += sYcc;
            m2 += sYcc * sYcc;

            let d = textureLoad(gbNormalRoughDepth, p, 0).w;
            if (d > 0.0 && d < bestDepth) {
                bestDepth = d;
                bestCoord = p;
            }
        }
    }

    let resF = vec2<f32>(f32(width), f32(height));
    let currUv = (vec2<f32>(gid.xy) + 0.5) / resF;
    let motion = textureLoad(gbMotionMeta, bestCoord, 0).xy;
    let prevUv = currUv - motion;

    if (prevUv.x < 0.0 || prevUv.x >= 1.0 || prevUv.y < 0.0 || prevUv.y >= 1.0) {
        textureStore(outTaaTex, coord, vec4<f32>(currRaw, 1.0));
        return;
    }

    let mean = m1 / 9.0;
    let variance = max(m2 / 9.0 - mean * mean, vec3<f32>(0.0));
    let sigma = sqrt(variance);
    let gamma = 1.25;
    let boxMin = mean - sigma * gamma;
    let boxMax = mean + sigma * gamma;

    let histRaw = sanitizeRadiance(sampleHistoryCatmullRom(prevUv, resF));
    let histYcc = clamp(rgbToYCoCg(karisCompress(histRaw)), boxMin, boxMax);
    let currYcc = rgbToYCoCg(karisCompress(currRaw));

    let histBlend = clamp(frame.lightPower_quality.w, 0.0, 0.94);
    let motionSpeed = length(motion * resF);
    // Reduce history weight slightly on fast sub-pixel motion to avoid smearing
    let adaptiveBlend = mix(histBlend, min(histBlend, 0.72), clamp(motionSpeed * 0.08, 0.0, 1.0));
    let resolvedYcc = mix(currYcc, histYcc, adaptiveBlend);
    let resolvedHdr = sanitizeRadiance(karisExpand(yCoCgToRgb(resolvedYcc)));

    textureStore(outTaaTex, coord, vec4<f32>(resolvedHdr, 1.0));
}
