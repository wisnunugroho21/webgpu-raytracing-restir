// ============================================================================
// Pass 6A: Dual-Channel Diffuse & Specular SVGF Temporal Accumulation
// - Diffuse: reprojects via surface motion vectors
// - Specular: reprojects via virtual reflected hit-point motion when glossy
// Uses 15 sampled textures (<= 16) and 4 storage textures (<= 4) — 100% baseline compliant.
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

@group(2) @binding(0) var directDiffTex : texture_2d<f32>;
@group(2) @binding(1) var directSpecTex : texture_2d<f32>;
@group(2) @binding(2) var indirectDiffTex : texture_2d<f32>;
@group(2) @binding(3) var indirectSpecTex : texture_2d<f32>;
@group(2) @binding(4) var prevDiffColorTex : texture_2d<f32>;
@group(2) @binding(5) var prevDiffMomentsTex : texture_2d<f32>;
@group(2) @binding(6) var prevSpecColorTex : texture_2d<f32>;
@group(2) @binding(7) var prevSpecMomentsTex : texture_2d<f32>;
@group(2) @binding(8) var outDiffColorTex : texture_storage_2d<rgba16float, write>;
@group(2) @binding(9) var outDiffMomentsTex : texture_storage_2d<rgba16float, write>;
@group(2) @binding(10) var outSpecColorTex : texture_storage_2d<rgba16float, write>;
@group(2) @binding(11) var outSpecMomentsTex : texture_storage_2d<rgba16float, write>;

struct TemporalAccumOut {
    colorVar : vec4<f32>,
    moments : vec4<f32>,
};

fn accumulateChannel(
    currVal : vec3<f32>,
    prevUv : vec2<f32>,
    res : vec2<f32>,
    width : i32,
    height : i32,
    currDepth : f32,
    currN : vec3<f32>,
    currRough : f32,
    isSpecular : bool,
    prevColorTex : texture_2d<f32>,
    prevMomentsTex : texture_2d<f32>
) -> TemporalAccumOut {
    var out : TemporalAccumOut;
    let lum = luminance(currVal);

    var historyColor = vec3<f32>(0.0);
    var historyMoments = vec2<f32>(0.0);
    var historyLen : f32 = 0.0;
    var weightSum : f32 = 0.0;

    let normalThresh = select(0.90, 0.94, isSpecular && currRough < 0.25);

    if (prevUv.x >= 0.0 && prevUv.x < 1.0 && prevUv.y >= 0.0 && prevUv.y < 1.0) {
        let prevPos = prevUv * res - 0.5;
        let baseP = vec2<i32>(floor(prevPos));
        let frac = prevPos - vec2<f32>(baseP);

        for (var dy : i32 = 0; dy <= 1; dy = dy + 1) {
            for (var dx : i32 = 0; dx <= 1; dx = dx + 1) {
                let p = baseP + vec2<i32>(dx, dy);
                if (p.x < 0 || p.x >= width || p.y < 0 || p.y >= height) {
                    continue;
                }
                let prevGb = textureLoad(gbPrevNormalRoughDepth, p, 0);
                if (prevGb.w <= 0.0) {
                    continue;
                }
                let relDepth = abs(currDepth - prevGb.w) / max(currDepth, 1e-4);
                let prevN = octDecode(prevGb.xy);
                let roughDiff = abs(currRough - prevGb.z);

                if (relDepth < 0.1 && dot(currN, prevN) > normalThresh && roughDiff < 0.20) {
                    let wx = select(1.0 - frac.x, frac.x, dx == 1);
                    let wy = select(1.0 - frac.y, frac.y, dy == 1);
                    let w = wx * wy;
                    historyColor += textureLoad(prevColorTex, p, 0).rgb * w;
                    let pm = textureLoad(prevMomentsTex, p, 0);
                    historyMoments += pm.xy * w;
                    historyLen += pm.z * w;
                    weightSum += w;
                }
            }
        }
    }

    if (weightSum > 1e-4) {
        historyColor = historyColor / weightSum;
        historyMoments = historyMoments / weightSum;
        let maxHist = select(32.0, mix(10.0, 24.0, currRough), isSpecular);
        historyLen = min(maxHist, (historyLen / weightSum) + 1.0);

        let minAlpha = select(0.08, mix(0.18, 0.09, currRough), isSpecular);
        let alphaColor = max(minAlpha, 1.0 / historyLen);
        let alphaMoments = max(0.15, 1.0 / historyLen);

        let blendedColor = mix(historyColor, currVal, alphaColor);
        let blendedMoments = mix(historyMoments, vec2<f32>(lum, lum * lum), alphaMoments);
        let variance = max(0.0, blendedMoments.y - blendedMoments.x * blendedMoments.x);

        out.colorVar = vec4<f32>(blendedColor, variance);
        out.moments = vec4<f32>(blendedMoments.x, blendedMoments.y, historyLen, variance);
    } else {
        out.colorVar = vec4<f32>(currVal, 1.0);
        out.moments = vec4<f32>(lum, lum * lum, 1.0, 1.0);
    }
    return out;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let debugMode = frame.restirConfig.w;

    let dDiff = textureLoad(directDiffTex, coord, 0);
    let dSpec = textureLoad(directSpecTex, coord, 0);
    let iDiff = textureLoad(indirectDiffTex, coord, 0);
    let iSpec = textureLoad(indirectSpecTex, coord, 0);

    var currDiff : vec3<f32>;
    var currSpec : vec3<f32>;
    if (debugMode == 1u) {
        // Indirect PT only
        currDiff = sanitizeRadiance(iDiff.rgb);
        currSpec = sanitizeRadiance(iSpec.rgb);
    } else if (debugMode == 2u) {
        // Direct only
        currDiff = sanitizeRadiance(dDiff.rgb);
        currSpec = sanitizeRadiance(dSpec.rgb);
    } else {
        currDiff = sanitizeRadiance(dDiff.rgb + iDiff.rgb);
        currSpec = sanitizeRadiance(dSpec.rgb + iSpec.rgb);
    }

    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = gbNorm.w;
    let denoiserOn = (frame.restirConfig.x & RESTIR_FLAG_DENOISER) != 0u;

    if (currDepth <= 0.0 || !denoiserOn || frame.resolution_frame_accum.z == 0u) {
        let lD = luminance(currDiff);
        let lS = luminance(currSpec);
        textureStore(outDiffColorTex, coord, vec4<f32>(currDiff, 0.0));
        textureStore(outDiffMomentsTex, coord, vec4<f32>(lD, lD * lD, 1.0, 0.0));
        textureStore(outSpecColorTex, coord, vec4<f32>(currSpec, 0.0));
        textureStore(outSpecMomentsTex, coord, vec4<f32>(lS, lS * lS, 1.0, 0.0));
        return;
    }

    let res = vec2<f32>(f32(width), f32(height));
    let currUv = (vec2<f32>(gid.xy) + 0.5) / res;
    let motion = textureLoad(gbMotionMeta, coord, 0).xy;
    let surfacePrevUv = currUv - motion;
    let currN = octDecode(gbNorm.xy);
    let currRough = gbNorm.z;

    // 1. Diffuse channel uses surface motion vectors
    let diffRes = accumulateChannel(
        currDiff, surfacePrevUv, res, i32(width), i32(height),
        currDepth, currN, currRough, false, prevDiffColorTex, prevDiffMomentsTex
    );

    // 2. Specular channel uses Virtual Reflected Hit-Point reprojection on glossy surfaces!
    var specPrevUv = surfacePrevUv;
    let useVirtual = (frame.restirConfig.x & RESTIR_FLAG_VIRTUAL_REPROJ) != 0u;
    let hitDist = max(iSpec.a, dSpec.a);
    if (useVirtual && currRough < 0.35 && hitDist > 0.05) {
        let ndcDepth = textureLoad(gbDepth, coord, 0);
        let worldPos = reconstructWorldPos(currUv, ndcDepth, frame.invViewProj);
        let camPos = frame.cameraPos_near.xyz;
        let toSurf = worldPos - camPos;
        let viewDist = length(toSurf);
        let rayDir = toSurf / max(viewDist, 1e-5);
        // Virtual image lies behind the reflector at total optical path length (viewDist + hitDist)
        let virtualPos = camPos + rayDir * (viewDist + min(hitDist, 40.0));
        let prevClip = frame.prevViewProj * vec4<f32>(virtualPos, 1.0);
        if (prevClip.w > 1e-4) {
            let prevNdc = prevClip.xy / prevClip.w;
            let virtUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
            // Smoothly blend virtual -> surface reprojection as roughness rises toward 0.35
            let virtWeight = clamp(1.0 - (currRough / 0.35), 0.0, 0.85);
            specPrevUv = mix(surfacePrevUv, virtUv, virtWeight);
        }
    }

    let specRes = accumulateChannel(
        currSpec, specPrevUv, res, i32(width), i32(height),
        currDepth, currN, currRough, true, prevSpecColorTex, prevSpecMomentsTex
    );

    textureStore(outDiffColorTex, coord, diffRes.colorVar);
    textureStore(outDiffMomentsTex, coord, diffRes.moments);
    textureStore(outSpecColorTex, coord, specRes.colorVar);
    textureStore(outSpecMomentsTex, coord, specRes.moments);
}
