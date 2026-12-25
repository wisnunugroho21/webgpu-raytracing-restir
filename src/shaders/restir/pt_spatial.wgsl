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
@group(3) @binding(2) var rawIndirectOut : texture_storage_2d<rgba32float, write>;
@group(3) @binding(3) var<uniform> spatialCfg : SpatialPassUniforms;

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
        if (spatialCfg.isFinalPass == 0u) { outReservoirs[pixelIdx] = emptyPathReservoir(); }
        if (spatialCfg.isFinalPass != 0u) {
            textureStore(rawIndirectOut, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    let centerR = inReservoirs[pixelIdx];
    let pSurf = loadPrimarySurface(coord, resF);
    let enableSpatial = (frame.restirConfig.x & RESTIR_FLAG_SPATIAL) != 0u;
    var finalR = centerR;

    let scheduled = (initRng(gid.xy / 8u, frame.resolution_frame_accum.z, 3817u + spatialCfg.passIndex) & (shiftedReuseDivisor() - 1u)) == 0u;
    if (enableSpatial && scheduled && spatialCfg.tapCount > 0u && pSurf.valid) {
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
        // Defensive pairwise MIS reserves one canonical share (Eq. 38).
        let canonicalShare = 1.0 / (fTaps + 1.0);
        let pairShare = canonicalShare;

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
                let misQ = pairShare * grisBalanceMisWeight(cQ, neighR.targetPdf, cPScaled, fwd.targetPdf, fwd.jacobian);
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
            let misPi = pairShare * grisBalanceMisWeight(cPScaled, centerR.targetPdf, cQ, invPdf, invJac);
            canonicalMisSum += misPi;
            totalM += nCapM;
        }

        // Canonical sample receives pairwise MIS sum + full share of rejected/unvisited taps
        let unvisitedShare = f32(taps - validNeighbors) * pairShare;
        let canonicalMisTotal = canonicalShare + canonicalMisSum + unvisitedShare;
        let wP = canonicalMisTotal * centerR.targetPdf * centerR.weightSum;
        updatePathReservoir(
            &combined,
            centerR,
            wP,
            centerR.pathF,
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

    if (spatialCfg.isFinalPass == 0u) { outReservoirs[pixelIdx] = finalR; }

    // On final spatial iteration, unpack full demodulated path F * W directly (zero extra rays!)
    if (spatialCfg.isFinalPass != 0u) {
        var indirectDemod = vec3<f32>(0.0);
        if (getPtRcType(finalR) != RC_TYPE_INVALID && finalR.weightSum > 0.0) {
            let pathF = finalR.pathF;
            indirectDemod = sanitizeRadiance(pathF * finalR.weightSum);
        }
        textureStore(rawIndirectOut, coord, vec4<f32>(indirectDemod, 1.0));
    }
}

fn writePairResult(pixel : vec2<u32>, idx : u32, res : PathReservoir) {
    if (spatialCfg.isFinalPass == 0u) { outReservoirs[idx] = res; }
    else {
        let indirect = select(vec3<f32>(0.0), sanitizeRadiance(res.pathF * res.weightSum), getPtRcType(res) != RC_TYPE_INVALID);
        textureStore(rawIndirectOut, vec2<i32>(pixel), vec4<f32>(indirect, 1.0));
    }
}

// Avoid loading the cached suffix when the schedule leaves a pixel canonical.
fn writeCanonical(pixel : vec2<u32>, idx : u32) {
    if (spatialCfg.isFinalPass == 0u) {
        outReservoirs[idx] = inReservoirs[idx];
    } else {
        var indirect = vec3<f32>(0.0);
        if ((inReservoirs[idx].M_and_flags & 0x00300000u) != 0u) {
            indirect = sanitizeRadiance(inReservoirs[idx].pathF * inReservoirs[idx].weightSum);
        }
        textureStore(rawIndirectOut, vec2<i32>(pixel), vec4<f32>(indirect, 1.0));
    }
}

fn mergePair(
    pixel : vec2<u32>, p : PathReservoir, q : PathReservoir,
    pToQ : ShiftResult, qToP : ShiftResult, qPreAtP : vec3<f32>
) -> PathReservoir {
    let cap = max(1u, frame.restirConfig.y);
    let cP = f32(getPtM(p));
    let cQ = f32(min(getPtM(q), cap));
    // Defensive pairwise MIS with K=1. A half-share is always canonical.
    let mP = 0.5 + 0.5 * grisBalanceMisWeight(cP, p.targetPdf, cQ, pToQ.targetPdf, pToQ.jacobian);
    let mQ = 0.5 * grisBalanceMisWeight(cQ, q.targetPdf, cP, qToP.targetPdf, qToP.jacobian);
    var rng = initRng(pixel, frame.resolution_frame_accum.z, 881u + spatialCfg.passIndex);
    var combined = emptyPathReservoir();
    if (qToP.valid) {
        updatePathReservoir(&combined, q, mQ * qToP.targetPdf * qToP.jacobian * q.weightSum,
            qToP.pathF, qToP.targetPdf, qPreAtP, getPtAge(q), &rng);
    }
    updatePathReservoir(&combined, p, mP * p.targetPdf * p.weightSum,
        p.pathF, p.targetPdf, p.rcPreVertexPos, getPtAge(p), &rng);
    setPtMAge(&combined, min(getPtM(p) + min(getPtM(q), cap), cap * 2u), getPtAge(combined));
    finalizeGrisWeight(&combined);
    return combined;
}

// Symmetric one-neighbor pairing. Each unordered pair is processed once, and
// each of its two shifts supplies both pixels' forward/inverse MIS evaluations.
@compute @workgroup_size(8, 8, 1)
fn mainPair(@builtin(global_invocation_id) gid : vec3<u32>) {
    let size = frame.resolution_frame_accum.xy;
    let pixel = gid.xy;
    if (any(pixel >= size)) { return; }
    let pattern = pcgHash(frame.resolution_frame_accum.z + spatialCfg.passIndex * 719u);
    let horizontal = (pattern & 1u) == 0u;
    let maxBit = u32(floor(log2(f32(max(1u, spatialCfg.radiusPx)))));
    let stride = 1u << ((pattern >> 1u) % (min(maxBit, 5u) + 1u));
    let axis = select(pixel.y, pixel.x, horizontal);
    if ((axis & stride) != 0u) { return; }
    let neighbor = pixel + select(vec2<u32>(0u, stride), vec2<u32>(stride, 0u), horizontal);
    let pIdx = pixel.y * size.x + pixel.x;
    if (any(neighbor >= size)) { writeCanonical(pixel, pIdx); return; }
    let qIdx = neighbor.y * size.x + neighbor.x;

    let scheduled = (initRng(gid.xy / 8u, frame.resolution_frame_accum.z, 3817u + spatialCfg.passIndex) & (shiftedReuseDivisor() - 1u)) == 0u;
    if ((frame.restirConfig.x & RESTIR_FLAG_SPATIAL) != 0u && scheduled && (inReservoirs[pIdx].M_and_flags & 0xfffu) != 0u && (inReservoirs[qIdx].M_and_flags & 0xfffu) != 0u) {
        let pSurf = loadPrimarySurface(vec2<i32>(pixel), vec2<f32>(size));
        let qSurf = loadPrimarySurface(vec2<i32>(neighbor), vec2<f32>(size));
        let pDepth = textureLoad(gbNormalRoughDepth, vec2<i32>(pixel), 0).w;
        let qDepth = textureLoad(gbNormalRoughDepth, vec2<i32>(neighbor), 0).w;
        let sharedDepth = min(pDepth, qDepth);
        let delta = qSurf.position - pSurf.position;
        let planeDist = max(abs(dot(delta, pSurf.normal)), abs(dot(delta, qSurf.normal)));
        if (pSurf.valid && qSurf.valid && abs(pDepth - qDepth) < 0.10 * sharedDepth &&
            dot(pSurf.normal, qSurf.normal) > 0.85 &&
            abs(pSurf.roughness - qSurf.roughness) < 0.25 &&
            planeDist <= 0.15 * max(1.0, sharedDepth * 0.1)) {
            let p = inReservoirs[pIdx];
            let q = inReservoirs[qIdx];
            var preAtQ = qSurf.position;
            let pToQ = shiftPath(qSurf, p, &preAtQ);
            var preAtP = pSurf.position;
            let qToP = shiftPath(pSurf, q, &preAtP);
            writePairResult(pixel, pIdx, mergePair(pixel, p, q, pToQ, qToP, preAtP));
            writePairResult(neighbor, qIdx, mergePair(neighbor, q, p, qToP, pToQ, preAtQ));
            return;
        }
    }
    writeCanonical(pixel, pIdx);
    writeCanonical(neighbor, qIdx);
}
