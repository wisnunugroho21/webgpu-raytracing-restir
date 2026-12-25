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
    let q = decodeQueuedPixel(gid.x, width, height);
    if (!q.valid) {
        return;
    }

    let resF = vec2<f32>(f32(width), f32(height));
    let currDepth = textureLoad(gbNormalRoughDepth, q.coord, 0).w;
    let centerR = inReservoirs[q.pixelIdx];
    let pSurf = loadPrimarySurface(q.coord, resF);
    let enableSpatial = (frame.restirConfig.x & RESTIR_FLAG_SPATIAL) != 0u;
    var finalR = centerR;

    if (enableSpatial && spatialCfg.tapCount > 0u && pSurf.valid) {
        let centerM = max(1u, getPtM(centerR));
        let cP = f32(centerM);
        let maxCapM = max(1u, frame.restirConfig.y);

        var rng = initRng(q.pixel, frame.resolution_frame_accum.z, 811u + spatialCfg.passIndex * 131u);
        let rotPhi = interleavedGradientNoise(
            vec2<f32>(q.pixel),
            frame.resolution_frame_accum.z + spatialCfg.passIndex * 23u
        ) * TWO_PI;

        let radius = f32(max(4u, spatialCfg.radiusPx)) * select(1.0, 0.65, centerM >= 16u);
        let taps = min(spatialCfg.tapCount, 8u);
        let invTaps = 1.0 / f32(taps);

        var combined = emptyPathReservoir();
        var canonicalMisSum : f32 = 0.0;
        var validNeighbors : u32 = 0u;
        var totalM : u32 = centerM;

        for (var k : u32 = 0u; k < taps; k = k + 1u) {
            let nCoord = q.coord + vec2<i32>(round(vogelDiskSample(k, taps, rotPhi) * radius));
            let cand = fetchSpatialNeighbor(q.coord, nCoord, width, height, resF, currDepth, pSurf, maxCapM);
            if (!cand.valid) {
                continue;
            }

            validNeighbors += 1u;
            let cQ = f32(cand.cappedM);
            let cPScaled = cP * invTaps;

            var fwdPrePos = pSurf.position;
            let fwd = shiftPathReconnectionK2(pSurf, cand.reservoir, &fwdPrePos, false);
            if (fwd.valid && cand.reservoir.weightSum > 0.0) {
                let misQ = invTaps * grisBalanceMisWeight(cQ, cand.reservoir.targetPdf, cPScaled, fwd.targetPdf, fwd.jacobian);
                let wQ = misQ * fwd.targetPdf * fwd.jacobian * cand.reservoir.weightSum;
                updatePathReservoir(
                    &combined, cand.reservoir, wQ, fwd.pathF, fwd.targetPdf,
                    fwdPrePos, getPtAge(cand.reservoir), &rng
                );
            }

            var invPrePos = cand.surf.position;
            let inv = shiftPathReconnectionK2(cand.surf, centerR, &invPrePos, false);
            let invPdf = select(0.0, inv.targetPdf, inv.valid);
            let invJac = select(0.0, inv.jacobian, inv.valid);
            canonicalMisSum += invTaps * grisBalanceMisWeight(cPScaled, centerR.targetPdf, cQ, invPdf, invJac);
            totalM += cand.cappedM;
        }

        finalizeSpatialReservoir(
            &combined, centerR, taps, validNeighbors, totalM, maxCapM, canonicalMisSum, invTaps, &rng
        );
        finalR = combined;
    }

    outReservoirs[q.pixelIdx] = finalR;
    if (spatialCfg.isFinalPass != 0u) {
        writeSplitIndirectOutput(q.coord, pSurf, finalR);
    }
}
