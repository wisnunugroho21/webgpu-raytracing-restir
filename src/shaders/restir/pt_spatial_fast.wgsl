// ============================================================================
// Pass 5B: ReSTIR PT Wavefront Spatial — Fast Low-VGPR k == 2 Reconnection Kernel
// Executes via `dispatchWorkgroupsIndirect` strictly on pixels provably classified
// as k == 2 reconnection-only: compiles zero prefix-replay loops & zero traceClosestHit!
// ============================================================================

#include "./pt_spatial_common.wgsl"

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    let queueIdx = gid.x;
    if (queueIdx >= width * height) {
        return;
    }

    let qCoord = vec2<i32>(i32(queueIdx % width), i32(queueIdx / width));
    let packed = textureLoad(queueTex, qCoord, 0).r;
    if (packed == 0xffffffffu) {
        return;
    }

    let pixel = vec2<u32>(packed & 0xffffu, packed >> 16u);
    let pixelIdx = pixel.y * width + pixel.x;
    let coord = vec2<i32>(i32(pixel.x), i32(pixel.y));
    let resF = vec2<f32>(f32(width), f32(height));

    let currDepth = textureLoad(gbNormalRoughDepth, coord, 0).w;
    let centerR = inReservoirs[pixelIdx];
    let pSurf = loadPrimarySurface(coord, resF);
    let enableSpatial = (frame.restirConfig.x & RESTIR_FLAG_SPATIAL) != 0u;
    var finalR = centerR;

    if (enableSpatial && spatialCfg.tapCount > 0u && pSurf.valid) {
        let centerM = max(1u, getPtM(centerR));
        let cP = f32(centerM);
        let maxCapM = max(1u, frame.restirConfig.y);

        var rng = initRng(pixel, frame.resolution_frame_accum.z, 811u + spatialCfg.passIndex * 131u);
        let rotPhi = interleavedGradientNoise(
            vec2<f32>(pixel),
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

            let planeDist = abs(dot(qSurf.position - pSurf.position, pSurf.normal));
            if (planeDist > 0.15 * max(1.0, currDepth * 0.1)) {
                continue;
            }

            validNeighbors += 1u;
            let nCapM = min(neighM, maxCapM);
            let cQ = f32(nCapM);
            let cPScaled = cP * invTaps;

            var fwdPrePos = pSurf.position;
            let fwd = shiftPathReconnectionK2(pSurf, neighR, &fwdPrePos, false);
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

            var invPrePos = qSurf.position;
            let inv = shiftPathReconnectionK2(qSurf, centerR, &invPrePos, false);
            let invPdf = select(0.0, inv.targetPdf, inv.valid);
            let invJac = select(0.0, inv.jacobian, inv.valid);
            let misPi = invTaps * grisBalanceMisWeight(cPScaled, centerR.targetPdf, cQ, invPdf, invJac);
            canonicalMisSum += misPi;
            totalM += nCapM;
        }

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
    if (spatialCfg.isFinalPass != 0u) {
        writeSplitIndirectOutput(coord, pSurf, finalR);
    }
}
