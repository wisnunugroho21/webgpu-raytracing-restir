// ============================================================================
// Pass 5: ReSTIR GI Spatial Resampling (Jacobian |J| + Visibility + Pairwise MIS)
//         & Final Demodulated Indirect Radiance Shading
// ============================================================================

#include "../bvh/traverse.wgsl"
#include "./reservoir.wgsl"

@group(2) @binding(0) var gbNormalRoughDepth : texture_2d<f32>;
@group(2) @binding(1) var gbAlbedoMetallic : texture_2d<f32>;
@group(2) @binding(2) var gbMotionMeta : texture_2d<f32>;
@group(2) @binding(3) var gbEmissive : texture_2d<f32>;
@group(2) @binding(4) var gbDepth : texture_depth_2d;
@group(2) @binding(5) var gbPrevNormalRoughDepth : texture_2d<f32>;

struct SpatialPassUniforms {
    passIndex : u32,
    isFinalPass : u32,
    radiusPx : u32,
    tapCount : u32,
};

@group(3) @binding(0) var<storage, read> inReservoirs : array<GiReservoir>;
@group(3) @binding(1) var<storage, read_write> outReservoirs : array<GiReservoir>;
@group(3) @binding(2) var rawGiOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(3) var<uniform> spatialCfg : SpatialPassUniforms;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pixelIdx = gid.y * width + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = gbNorm.w;

    if (currDepth <= 0.0) {
        outReservoirs[pixelIdx] = emptyReservoir();
        if (spatialCfg.isFinalPass != 0u) {
            textureStore(rawGiOut, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    let centerR = inReservoirs[pixelIdx];
    let currN = octDecode(gbNorm.xy);
    let roughness = gbNorm.z;
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    let albedo = gbAlbedo.rgb;
    let metallic = gbAlbedo.a;
    let V = safeNormalize(frame.cameraPos_near.xyz - centerR.visiblePos);

    let enableSpatial = (frame.restirConfig.x & RESTIR_FLAG_SPATIAL) != 0u;
    let enableVisibility = (frame.restirConfig.x & RESTIR_FLAG_VISIBILITY_CHECK) != 0u;

    var finalR = centerR;

    if (enableSpatial && spatialCfg.tapCount > 0u) {
        let centerM = max(1u, getReservoirM(centerR));
        let centerW = getReservoirUnbiasedWeight(centerR);
        let centerRad = unpackRgb9e5(centerR.packedRadiance);
        let centerSampleNorm = unpackOctNormal(centerR.packedSampleNorm);

        var rng = initRng(gid.xy, frame.resolution_frame_accum.z, 303u + spatialCfg.passIndex * 97u);
        let rotPhi = interleavedGradientNoise(vec2<f32>(gid.xy), frame.resolution_frame_accum.z + spatialCfg.passIndex * 19u) * TWO_PI;

        // Shrink search radius slightly when temporal history M is already mature
        let radiusScale = select(1.0, 0.65, centerM >= 16u);
        let radius = f32(max(4u, spatialCfg.radiusPx)) * radiusScale;
        let taps = min(spatialCfg.tapCount, 8u);
        let jacobianClamp = frame.tuningParams.x;

        var combined = emptyReservoir();
        combined.visiblePos = centerR.visiblePos;
        combined.packedVisNorm = centerR.packedVisNorm;

        // Defensive Pairwise MIS (Bitterli 2022)
        var canonicalMisSum : f32 = 0.0;
        var validNeighbors : u32 = 0u;
        var totalM : u32 = centerM;
        let fTaps = f32(taps);

        for (var k : u32 = 0u; k < taps; k = k + 1u) {
            let offset = vogelDiskSample(k, taps, rotPhi) * radius;
            let nCoord = coord + vec2<i32>(round(offset));
            if (nCoord.x < 0 || nCoord.x >= i32(width) || nCoord.y < 0 || nCoord.y >= i32(height)) {
                continue;
            }
            if (nCoord.x == coord.x && nCoord.y == coord.y) {
                continue;
            }

            let nGb = textureLoad(gbNormalRoughDepth, nCoord, 0);
            if (nGb.w <= 0.0) {
                continue;
            }

            // Geometric similarity test: depth + normal + roughness
            let relDepth = abs(currDepth - nGb.w) / max(currDepth, 1e-4);
            let nNorm = octDecode(nGb.xy);
            if (relDepth > 0.10 || dot(currN, nNorm) < 0.85 || abs(roughness - nGb.z) > 0.25) {
                continue;
            }

            let nIdx = u32(nCoord.y) * width + u32(nCoord.x);
            let neighR = inReservoirs[nIdx];
            let neighM = getReservoirM(neighR);
            if (neighM == 0u) {
                continue;
            }

            // Plane distance rejection prevents light bleeding across parallel thin walls
            let planeDist = abs(dot(neighR.visiblePos - centerR.visiblePos, currN));
            if (planeDist > 0.15 * max(1.0, currDepth * 0.1)) {
                continue;
            }

            validNeighbors += 1u;
            let nWeightCap = min(neighM, frame.restirConfig.y);
            let neighW = getReservoirUnbiasedWeight(neighR);
            let neighRad = unpackRgb9e5(neighR.packedRadiance);
            let neighSampleNorm = unpackOctNormal(neighR.packedSampleNorm);

            // Evaluate neighbor q's sample at canonical pixel p
            var pAtCenter = computeGiTargetPdf(
                centerR.visiblePos,
                currN,
                V,
                albedo,
                metallic,
                roughness,
                neighR.samplePos,
                neighRad
            );

            let jQtoP = computeGeometryJacobian(
                centerR.visiblePos,
                neighR.visiblePos,
                neighR.samplePos,
                neighSampleNorm,
                jacobianClamp
            );

            // Visibility check prevents walls/occluders from leaking spatial samples
            if (enableVisibility && pAtCenter > 1e-6 && jQtoP > 1e-4) {
                let toSample = neighR.samplePos - centerR.visiblePos;
                let dist = length(toSample);
                if (dist > 2e-3) {
                    let rayOrig = offsetRayOrigin(centerR.visiblePos, currN);
                    let maxDist = select(dist - 3e-3, RAY_T_MAX, dist > 1e4);
                    if (traceAnyHitShadow(rayOrig, toSample / dist, maxDist)) {
                        pAtCenter = 0.0;
                    }
                }
            }

            // Defensive Pairwise MIS weight for neighbor q's candidate shifted to pixel p
            let shiftedPdfQ = pAtCenter * jQtoP;
            let denomQ = neighR.targetPdf * f32(nWeightCap) + shiftedPdfQ * (f32(centerM) / fTaps);
            let misQ = select(0.0, (shiftedPdfQ * (f32(centerM) / fTaps)) / max(denomQ, 1e-7), shiftedPdfQ > 1e-6);

            let spatialCandidateW = misQ * shiftedPdfQ * neighW * f32(nWeightCap);
            updateReservoirCandidate(&combined, neighR, spatialCandidateW, pAtCenter, &rng);

            // Accumulate defensive pairwise MIS contribution for canonical sample p
            let nAlbedo = textureLoad(gbAlbedoMetallic, nCoord, 0);
            let nV = safeNormalize(frame.cameraPos_near.xyz - neighR.visiblePos);
            let pCenterAtNeigh = computeGiTargetPdf(
                neighR.visiblePos,
                nNorm,
                nV,
                nAlbedo.rgb,
                nAlbedo.a,
                nGb.z,
                centerR.samplePos,
                centerRad
            );
            let jPtoQ = computeGeometryJacobian(
                neighR.visiblePos,
                centerR.visiblePos,
                centerR.samplePos,
                centerSampleNorm,
                jacobianClamp
            );
            let shiftedCenterAtQ = pCenterAtNeigh * jPtoQ;
            let denomP = centerR.targetPdf * (f32(centerM) / fTaps) + shiftedCenterAtQ * f32(nWeightCap);
            let misP = select(1.0, (centerR.targetPdf * (f32(centerM) / fTaps)) / max(denomP, 1e-7), denomP > 1e-7);
            canonicalMisSum += misP;
            totalM += nWeightCap;
        }

        // Add canonical sample with defensive pairwise MIS weight
        let unvisitedWeight = fTaps - f32(validNeighbors);
        let canonicalWeightFactor = (canonicalMisSum + unvisitedWeight) / fTaps;
        let canonicalW = canonicalWeightFactor * centerR.targetPdf * centerW * f32(centerM);
        updateReservoirCandidate(&combined, centerR, canonicalW, centerR.targetPdf, &rng);

        // Normalize into equivalent reservoir weightSum where W = weightSum / (M * targetPdf)
        let effectiveM = max(1u, min(totalM, frame.restirConfig.y * 2u));
        let normalizedWeightSum = select(
            0.0,
            (combined.weightSum / max(f32(totalM), 1.0)) * f32(effectiveM),
            totalM > 0u
        );
        combined.weightSum = normalizedWeightSum;
        combined.M_and_age = packMAge(effectiveM, getReservoirAge(combined));
        finalR = combined;
    }

    outReservoirs[pixelIdx] = finalR;

    // On the final spatial pass, evaluate demodulated indirect radiance and write to rawGiOut
    if (spatialCfg.isFinalPass != 0u) {
        var indirectDemod = vec3<f32>(0.0);
        let W = getReservoirUnbiasedWeight(finalR);
        if (W > 0.0) {
            let toSample = finalR.samplePos - finalR.visiblePos;
            let distSq = dot(toSample, toSample);
            if (distSq > 1e-6) {
                let L = toSample * inverseSqrt(distSq);
                let NdotL = dot(currN, L);
                if (NdotL > 1e-4) {
                    let rad = unpackRgb9e5(finalR.packedRadiance);
                    let frDemod = evalBsdfDemod(currN, V, L, albedo, metallic, roughness);
                    indirectDemod = sanitizeRadiance(frDemod * rad * NdotL * W);
                }
            }
        }
        textureStore(rawGiOut, coord, vec4<f32>(indirectDemod, 1.0));
    }
}
