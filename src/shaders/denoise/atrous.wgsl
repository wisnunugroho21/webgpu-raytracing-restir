// ============================================================================
// Pass 6B: Dual-Channel Roughness-Adaptive À-Trous Wavelet Filter & Remodulation
// - Diffuse receives full 4-iteration wide spatial filtering
// - Specular adapts kernel footprint & edge stoppers by roughness^2 (zero blur on mirrors!)
// - Final iteration (isFinalIter == 1) remodulates Diffuse + Specular + Emissive -> hdrResolvedOut
// ============================================================================

#include "../common/types.wgsl"
#include "../common/pbr.wgsl"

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

@group(2) @binding(0) var inDiffColorTex : texture_2d<f32>;
@group(2) @binding(1) var inDiffMomentsTex : texture_2d<f32>;
@group(2) @binding(2) var inSpecColorTex : texture_2d<f32>;
@group(2) @binding(3) var inSpecMomentsTex : texture_2d<f32>;
@group(2) @binding(4) var outDiffColorTex : texture_storage_2d<rgba16float, write>;
@group(2) @binding(5) var outSpecColorTex : texture_storage_2d<rgba16float, write>;
@group(2) @binding(6) var hdrResolvedOut : texture_storage_2d<rgba16float, write>;
@group(2) @binding(7) var<uniform> atrousParams : vec4<u32>; // x = stepSize, y = isFinalIter

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let centerDiff = textureLoad(inDiffColorTex, coord, 0);
    let centerSpec = textureLoad(inSpecColorTex, coord, 0);
    let centerGb = textureLoad(gbNormalRoughDepth, coord, 0);
    let centerDepth = centerGb.w;
    let isFinalIter = atrousParams.y != 0u;
    let denoiserOn = (frame.restirConfig.x & RESTIR_FLAG_DENOISER) != 0u;

    // Sky / miss pixel: pass sky radiance stored in directDiffuse straight into hdrResolvedOut
    if (centerDepth <= 0.0) {
        textureStore(outDiffColorTex, coord, centerDiff);
        textureStore(outSpecColorTex, coord, centerSpec);
        if (isFinalIter) {
            let debugMode = frame.restirConfig.w;
            let skyRgb = select(centerDiff.rgb, vec3<f32>(0.0), debugMode == 1u);
            textureStore(hdrResolvedOut, coord, vec4<f32>(skyRgb, 1.0));
        }
        return;
    }

    var filteredDiff = centerDiff;
    var filteredSpec = centerSpec;

    if (denoiserOn) {
        let centerN = octDecode(centerGb.xy);
        let centerRough = centerGb.z;
        let depthGrad = max(textureLoad(gbMotionMeta, coord, 0).z, 1e-4);

        let diffLum = luminance(centerDiff.rgb);
        let diffVar = max(centerDiff.a, 1e-4);
        let sigmaDiffL = 4.0 * sqrt(diffVar) + 1e-4;

        let specLum = luminance(centerSpec.rgb);
        let specVar = max(centerSpec.a, 1e-4);
        let sigmaSpecL = mix(1.2, 4.0, centerRough) * sqrt(specVar) + 1e-4;

        // Roughness-adaptive specular kernel: mirrors (< 0.06) skip spatial blur completely!
        let doSpecFilter = centerRough >= 0.06 && (atrousParams.x <= 4u || centerRough >= 0.25);
        let specNormPow = mix(256.0, 48.0, centerRough);
        let specRoughScale = mix(40.0, 10.0, centerRough);

        let stepSize = i32(max(1u, atrousParams.x));
        let kernelWeights = array<f32, 3>(1.0, 2.0 / 3.0, 1.0 / 6.0);

        var sumDiff = centerDiff.rgb;
        var sumDiffVar = diffVar;
        var sumDiffW : f32 = 1.0;

        var sumSpec = centerSpec.rgb;
        var sumSpecVar = specVar;
        var sumSpecW : f32 = 1.0;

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
                let NdotP = max(0.0, dot(centerN, pN));
                let kW = kernelWeights[abs(dx)] * kernelWeights[abs(dy)];
                let wDepth = exp(-abs(centerDepth - pGb.w) / (depthGrad * f32(stepSize) * 3.0 + 0.02 * centerDepth));

                // Diffuse tap
                let pDiff = textureLoad(inDiffColorTex, p, 0);
                let wDiffN = pow(NdotP, 64.0);
                let wDiffL = exp(-abs(diffLum - luminance(pDiff.rgb)) / sigmaDiffL);
                let wD = kW * wDiffN * wDepth * wDiffL;
                sumDiff += pDiff.rgb * wD;
                sumDiffVar += pDiff.a * (wD * wD);
                sumDiffW += wD;

                // Roughness-adaptive Specular tap
                if (doSpecFilter) {
                    let pSpec = textureLoad(inSpecColorTex, p, 0);
                    let wSpecN = pow(NdotP, specNormPow);
                    let wSpecR = exp(-abs(centerRough - pGb.z) * specRoughScale);
                    let wSpecL = exp(-abs(specLum - luminance(pSpec.rgb)) / sigmaSpecL);
                    let wS = kW * wSpecN * wDepth * wSpecR * wSpecL;
                    sumSpec += pSpec.rgb * wS;
                    sumSpecVar += pSpec.a * (wS * wS);
                    sumSpecW += wS;
                }
            }
        }

        let invDW = 1.0 / max(sumDiffW, 1e-6);
        filteredDiff = vec4<f32>(sumDiff * invDW, sumDiffVar * invDW * invDW);

        let invSW = 1.0 / max(sumSpecW, 1e-6);
        filteredSpec = vec4<f32>(sumSpec * invSW, sumSpecVar * invSW * invSW);
    }

    textureStore(outDiffColorTex, coord, filteredDiff);
    textureStore(outSpecColorTex, coord, filteredSpec);

    // Final iteration: remodulate Diffuse by (1-metallic)*albedo and Specular by envBrdfApprox!
    if (isFinalIter) {
        let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
        let albedo = gbAlbedo.rgb;
        let metallic = gbAlbedo.a;
        let roughness = centerGb.z;
        let N = octDecode(centerGb.xy);

        let res = vec2<f32>(f32(width), f32(height));
        let uv = (vec2<f32>(gid.xy) + 0.5) / res;
        let ndcDepth = textureLoad(gbDepth, coord, 0);
        let worldPos = reconstructWorldPos(uv, ndcDepth, frame.invViewProj);
        let V = safeNormalize(frame.cameraPos_near.xyz - worldPos);
        let NdotV = max(dot(N, V), 1e-4);

        let diffRemod = filteredDiff.rgb * getDiffuseDemodFactor(albedo, metallic);
        let specRemod = filteredSpec.rgb * getSpecularDemodFactor(albedo, metallic, roughness, NdotV);
        let gbEmissive = textureLoad(gbEmissive, coord, 0).rgb;

        let debugMode = frame.restirConfig.w;
        var resolvedHdr : vec3<f32>;
        if (debugMode == 1u) {
            resolvedHdr = diffRemod + specRemod;
        } else {
            resolvedHdr = diffRemod + specRemod + gbEmissive;
        }
        textureStore(hdrResolvedOut, coord, vec4<f32>(sanitizeRadiance(resolvedHdr), 1.0));
    }
}
