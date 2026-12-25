// ============================================================================
// Pass 6B: Dual-Channel Roughness-Adaptive À-Trous Wavelet Filter & Remodulation
// - Diffuse receives full 4-iteration wide spatial filtering (using fast pow64Fast)
// - Specular adapts kernel footprint & edge stoppers by roughness (0 blur on mirrors!)
// - Pure metallic mirrors with zero diffuse skip all 24 wavelet taps losslessly
// - Specialized to hardware `f16` (`half`/`half3`) when `shader-f16` is supported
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
        let centerRough = centerGb.z;
        let doSpecFilter = centerRough >= 0.06 && (atrousParams.x <= 4u || centerRough >= 0.25);
        let doDiffFilter =
            centerDiff.a > 1e-7 || dot(centerDiff.rgb, centerDiff.rgb) > 1e-10;

        // Pure metallic mirrors with zero diffuse bypass all 24 wavelet taps cleanly!
        if (doDiffFilter || doSpecFilter) {
            let centerN = octDecode(centerGb.xy);
            let depthGrad = max(textureLoad(gbMotionMeta, coord, 0).z, 1e-4);

            let diffLum = luminance(centerDiff.rgb);
            let diffVar = max(centerDiff.a, 1e-4);
            let invSigmaDiffL = 1.0 / (4.0 * sqrt(diffVar) + 1e-4);

            let specLum = luminance(centerSpec.rgb);
            let specVar = max(centerSpec.a, 1e-4);
            let invSigmaSpecL = 1.0 / (mix(1.2, 4.0, centerRough) * sqrt(specVar) + 1e-4);

            let specNormPow = mix(256.0, 48.0, centerRough);
            let specRoughScale = mix(40.0, 10.0, centerRough);

            let stepSize = i32(max(1u, atrousParams.x));
            let invDepthDenom = 1.0 / (depthGrad * f32(stepSize) * 3.0 + 0.02 * centerDepth);
            let kernelWeights = array<f32, 3>(1.0, 2.0 / 3.0, 1.0 / 6.0);

            var sumDiff = half3(centerDiff.rgb);
            var sumDiffVar : f32 = diffVar;
            var sumDiffW : f32 = 1.0;

            var sumSpec = half3(centerSpec.rgb);
            var sumSpecVar : f32 = specVar;
            var sumSpecW : f32 = 1.0;

            for (var dy : i32 = -2; dy <= 2; dy = dy + 1) {
                let kWy = kernelWeights[abs(dy)];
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
                    let kW = kernelWeights[abs(dx)] * kWy;
                    let wDepth = exp(-abs(centerDepth - pGb.w) * invDepthDenom);

                    if (doDiffFilter) {
                        let pDiff = textureLoad(inDiffColorTex, p, 0);
                        let wDiffN = pow64Fast(NdotP);
                        let wDiffL = exp(-abs(diffLum - luminance(pDiff.rgb)) * invSigmaDiffL);
                        let wD = kW * wDiffN * wDepth * wDiffL;
                        sumDiff += half3(pDiff.rgb) * half(wD);
                        sumDiffVar += pDiff.a * (wD * wD);
                        sumDiffW += wD;
                    }

                    if (doSpecFilter) {
                        let pSpec = textureLoad(inSpecColorTex, p, 0);
                        let wSpecN = pow(NdotP, specNormPow);
                        let wSpecR = exp(-abs(centerRough - pGb.z) * specRoughScale);
                        let wSpecL = exp(-abs(specLum - luminance(pSpec.rgb)) * invSigmaSpecL);
                        let wS = kW * wSpecN * wDepth * wSpecR * wSpecL;
                        sumSpec += half3(pSpec.rgb) * half(wS);
                        sumSpecVar += pSpec.a * (wS * wS);
                        sumSpecW += wS;
                    }
                }
            }

            if (doDiffFilter) {
                let invDW = 1.0 / max(sumDiffW, 1e-6);
                filteredDiff = vec4<f32>(vec3<f32>(sumDiff) * invDW, sumDiffVar * invDW * invDW);
            }
            if (doSpecFilter) {
                let invSW = 1.0 / max(sumSpecW, 1e-6);
                filteredSpec = vec4<f32>(vec3<f32>(sumSpec) * invSW, sumSpecVar * invSW * invSW);
            }
        }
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
