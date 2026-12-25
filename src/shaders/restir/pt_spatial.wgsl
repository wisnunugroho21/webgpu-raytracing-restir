// ============================================================================
// Pass 5: ReSTIR PT Spatial Hybrid Shift Reuse (Defensive Pairwise MIS)
//         & Final Demodulated Indirect Path Shading -> rawIndirectTex
// ============================================================================

#include "./hybrid_shift.wgsl"
#include "./pt_mis.wgsl"

@group(2) @binding(0) var gbNormalRoughDepth : texture_2d<f32>;
@group(2) @binding(1) var gbAlbedoMetallic : texture_2d<f32>;
@group(2) @binding(2) var gbMotionMeta : texture_2d<f32>;
@group(2) @binding(3) var gbEmissive : texture_2d<f32>;
@group(2) @binding(4) var gbDepth : texture_depth_2d;
@group(2) @binding(5) var gbPrevNormalRoughDepth : texture_2d<f32>;
@group(2) @binding(6) var gbPrevAlbedoMetallic : texture_2d<f32>;

struct SpatialPassUniforms {
    passIndex : u32,
    isFinalPass : u32,
    radiusPx : u32,
    tapCount : u32,
};

@group(3) @binding(0) var<storage, read> inReservoirs : array<PathReservoir>;
@group(3) @binding(1) var<storage, read_write> outReservoirs : array<PathReservoir>;
@group(3) @binding(2) var indirectDiffuseOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(3) var indirectSpecularOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(4) var<uniform> spatialCfg : SpatialPassUniforms;

fn loadPrimarySurface(coord : vec2<i32>, res : vec2<f32>) -> PrimarySurface {
    var s : PrimarySurface;
    s.valid = false;
    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    if (gbNorm.w <= 0.0) {
        return s;
    }
    let uv = (vec2<f32>(coord) + 0.5) / res;
    let ndcDepth = textureLoad(gbDepth, coord, 0);
    let pos = reconstructWorldPos(uv, ndcDepth, frame.invViewProj);
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);

    s.position = pos;
    s.normal = octDecode(gbNorm.xy);
    s.roughness = gbNorm.z;
    s.albedo = gbAlbedo.rgb;
    s.metallic = gbAlbedo.a;
    s.viewDir = safeNormalize(frame.cameraPos_near.xyz - pos);
    s.valid = true;
    return s;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pixelIdx = gid.y * width + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let resF = vec2<f32>(f32(width), f32(height));

    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = gbNorm.w;
    if (currDepth <= 0.0) {
        outReservoirs[pixelIdx] = emptyPathReservoir();
        if (spatialCfg.isFinalPass != 0u) {
            textureStore(indirectDiffuseOut, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
            textureStore(indirectSpecularOut, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        }
        return;
    }

    let centerR = inReservoirs[pixelIdx];
    let pSurf = loadPrimarySurface(coord, resF);
    let enableSpatial = (frame.restirConfig.x & RESTIR_FLAG_SPATIAL) != 0u;
    var finalR = centerR;

    if (enableSpatial && spatialCfg.tapCount > 0u && pSurf.valid) {
        let centerM = max(1u, getPtM(centerR));
        let cP = f32(centerM);
        let maxCapM = max(1u, frame.restirConfig.y);

        var rng = initRng(gid.xy, frame.resolution_frame_accum.z, 811u + spatialCfg.passIndex * 131u);
        let rotPhi = interleavedGradientNoise(
            vec2<f32>(gid.xy),
            frame.resolution_frame_accum.z + spatialCfg.passIndex * 23u
        ) * TWO_PI;

        let radiusScale = select(1.0, 0.65, centerM >= 16u);
        let radius = f32(max(4u, spatialCfg.radiusPx)) * radiusScale;
        let taps = min(spatialCfg.tapCount, 8u);
        let fTaps = f32(taps);
        let invTaps = 1.0 / fTaps;

        var combined = emptyPathReservoir();
        var canonicalMisSum : f32 = 0.0;
        var validNeighbors : u32 = 0u;
        var totalM : u32 = centerM;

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

            let relDepth = abs(currDepth - nGb.w) / max(currDepth, 1e-4);
            let nNorm = octDecode(nGb.xy);
            if (relDepth > 0.10 || dot(pSurf.normal, nNorm) < 0.85 || abs(pSurf.roughness - nGb.z) > 0.25) {
                continue;
            }

            let nIdx = u32(nCoord.y) * width + u32(nCoord.x);
            let neighR = inReservoirs[nIdx];
            let neighM = getPtM(neighR);
            if (neighM == 0u) {
                continue;
            }

            let qSurf = loadPrimarySurface(nCoord, resF);
            if (!qSurf.valid) {
                continue;
            }

            // Co-planar plane-distance guard prevents sharing across thin parallel walls
            let planeDist = abs(dot(qSurf.position - pSurf.position, pSurf.normal));
            if (planeDist > 0.15 * max(1.0, currDepth * 0.1)) {
                continue;
            }

            validNeighbors += 1u;
            let nCapM = min(neighM, maxCapM);
            let cQ = f32(nCapM);
            let cPScaled = cP * invTaps;

            // Forward Hybrid Shift: neighbor q -> canonical pixel p
            var fwdPrePos = pSurf.position;
            let fwd = shiftPath(pSurf, neighR, &fwdPrePos);
            if (fwd.valid && neighR.weightSum > 0.0) {
                let misQ = invTaps * grisBalanceMisWeight(cQ, neighR.targetPdf, cPScaled, fwd.targetPdf, fwd.jacobian);
                let wQ = misQ * fwd.targetPdf * fwd.jacobian * neighR.weightSum;
                updatePathReservoir(
                    &combined,
                    neighR,
                    wQ,
                    fwd.pathF,
                    fwd.targetPdf,
                    fwdPrePos,
                    getPtAge(neighR),
                    &rng
                );
            }

            // Inverse Hybrid Shift: canonical pixel p -> neighbor q for Defensive Pairwise MIS
            var invPrePos = qSurf.position;
            let inv = shiftPath(qSurf, centerR, &invPrePos);
            let invPdf = select(0.0, inv.targetPdf, inv.valid);
            let invJac = select(0.0, inv.jacobian, inv.valid);
            let misPi = invTaps * grisBalanceMisWeight(cPScaled, centerR.targetPdf, cQ, invPdf, invJac);
            canonicalMisSum += misPi;
            totalM += nCapM;
        }

        // Canonical sample receives pairwise MIS sum + full share of rejected/unvisited taps
        let unvisitedShare = f32(taps - validNeighbors) * invTaps;
        let canonicalMisTotal = canonicalMisSum + unvisitedShare;
        let wP = canonicalMisTotal * centerR.targetPdf * centerR.weightSum;
        updatePathReservoir(
            &combined,
            centerR,
            wP,
            unpackRgb9e5(centerR.packedPathF),
            centerR.targetPdf,
            centerR.rcPreVertexPos,
            getPtAge(centerR),
            &rng
        );

        let effectiveM = max(1u, min(totalM, maxCapM * 2u));
        setPtMAge(&combined, effectiveM, getPtAge(combined));
        finalizeGrisWeight(&combined);
        finalR = combined;
    }

    outReservoirs[pixelIdx] = finalR;

    // On final spatial iteration, split full demodulated indirect F * W into Diffuse &
    // Specular channels (plus first-bounce specular hitDist in .a for virtual reprojection!).
    if (spatialCfg.isFinalPass != 0u) {
        var indDiff = vec3<f32>(0.0);
        var indSpec = vec3<f32>(0.0);
        var specHitDist : f32 = 0.0;

        if (getPtRcType(finalR) != RC_TYPE_INVALID && finalR.weightSum > 0.0) {
            let pathDemod = sanitizeRadiance(unpackRgb9e5(finalR.packedPathF) * finalR.weightSum);
            // Reconstruct physical linear indirect radiance before splitting cleanly into
            // Diffuse (demodulated by (1-m)*albedo) and Specular (demodulated by envBrdfApprox)
            let legacyDemod = getDemodFactor(pSurf.albedo, pSurf.metallic);
            let physIndirect = pathDemod * legacyDemod;

            let NdotV = max(dot(pSurf.normal, pSurf.viewDir), 1e-4);
            let diffFactor = getDiffuseDemodFactor(pSurf.albedo, pSurf.metallic);
            let specFactor = getSpecularDemodFactor(pSurf.albedo, pSurf.metallic, pSurf.roughness, NdotV);

            // Split contribution by primary lobe classification (or Fresnel ratio on k == 2 reconnection)
            let rcType = getPtRcType(finalR);
            let rcBounce = getPtRcBounce(finalR);
            if (rcBounce == 2u && rcType != RC_TYPE_PURE_REPLAY) {
                let toRc = finalR.rcVertexPos - pSurf.position;
                let dist = length(toRc);
                let L = safeNormalize(toRc);
                let enableMs = (frame.restirConfig.x & RESTIR_FLAG_MS_GGX) != 0u;
                let bsdfSp = evalBsdfSplit(
                    pSurf.normal, pSurf.viewDir, L, pSurf.albedo, pSurf.metallic, pSurf.roughness, enableMs
                );
                let dLum = luminance(bsdfSp.diffuse);
                let sLum = luminance(bsdfSp.specular);
                let sumLum = max(dLum + sLum, 1e-6);
                let specFrac = clamp(sLum / sumLum, 0.0, 1.0);
                indDiff = sanitizeRadiance((physIndirect * (1.0 - specFrac)) / diffFactor);
                indSpec = sanitizeRadiance((physIndirect * specFrac) / specFactor);
                if (specFrac > 0.05) {
                    specHitDist = dist;
                }
            } else if (isPtPrimarySpecular(finalR) || pSurf.metallic > 0.5) {
                indSpec = sanitizeRadiance(physIndirect / specFactor);
                specHitDist = select(length(finalR.rcVertexPos - pSurf.position), 50.0, rcType == RC_TYPE_PURE_REPLAY);
            } else {
                indDiff = sanitizeRadiance(physIndirect / diffFactor);
            }
        }

        textureStore(indirectDiffuseOut, coord, vec4<f32>(indDiff, 1.0));
        textureStore(indirectSpecularOut, coord, vec4<f32>(indSpec, specHitDist));
    }
}
