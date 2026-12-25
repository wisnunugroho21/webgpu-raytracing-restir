// ============================================================================
// Pass 4: ReSTIR PT Temporal Hybrid Shift Reuse (In-Place 8-Buffer Merge)
// Reads initial candidate from currTemporal[p], reprojects to prevTemporal[prev],
// executes forward & inverse Hybrid Shifts with Generalized Balance MIS, and
// writes the merged 128-byte PathReservoir back in-place into currTemporal[p].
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

@group(2) @binding(7) var gbPrevDepth : texture_depth_2d;

@group(3) @binding(0) var<storage, read> prevTemporalReservoirs : array<PathReservoir>;
@group(3) @binding(1) var<storage, read_write> currTemporalReservoirs : array<PathReservoir>;

fn loadCurrentPrimarySurface(coord : vec2<i32>, res : vec2<f32>) -> PrimarySurface {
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

// Reconstruct the previous primary point from its actual raster depth.
fn loadPrevPrimarySurface(coord : vec2<i32>, res : vec2<f32>) -> PrimarySurface {
    var s : PrimarySurface;
    s.valid = false;
    let prevGb = textureLoad(gbPrevNormalRoughDepth, coord, 0);
    let viewDist = prevGb.w;
    if (viewDist <= 0.0) {
        return s;
    }
    let uv = (vec2<f32>(coord) + 0.5) / res;
    let prevCam = frame.prevCameraPos_pad.xyz;
    let pos = reconstructWorldPos(uv, textureLoad(gbPrevDepth, coord, 0), frame.invPrevViewProj);
    let prevAlbedo = textureLoad(gbPrevAlbedoMetallic, coord, 0);

    s.position = pos;
    s.normal = octDecode(prevGb.xy);
    s.roughness = prevGb.z;
    s.albedo = prevAlbedo.rgb;
    s.metallic = prevAlbedo.a;
    s.viewDir = safeNormalize(prevCam - pos);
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

    let enableTemporal = (frame.restirConfig.x & RESTIR_FLAG_TEMPORAL) != 0u;
    if (!enableTemporal || (frame.restirConfig.x & RESTIR_FLAG_HISTORY_VALID) == 0u) {
        return;
    }

    let pixelIdx = gid.y * width + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let resF = vec2<f32>(f32(width), f32(height));

    let currGb = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = currGb.w;
    if (currDepth <= 0.0) {
        return;
    }

    // Skipped domains keep their independently generated canonical estimator.
    // The schedule uses only pixel/frame indices, independent of path samples.
    if ((initRng(gid.xy / 8u, frame.resolution_frame_accum.z, 2719u) & (shiftedReuseDivisor() - 1u)) != 0u) {
        return;
    }

    let currUv = (vec2<f32>(gid.xy) + 0.5) / resF;
    let motion = textureLoad(gbMotionMeta, coord, 0).xy;
    let prevUv = currUv - motion;
    if (prevUv.x < 0.0 || prevUv.x >= 1.0 || prevUv.y < 0.0 || prevUv.y >= 1.0) {
        return;
    }

    let currN = octDecode(currGb.xy);
    let currRough = currGb.z;

    // 2x2 neighborhood geometric similarity search against previous-frame G-Buffer
    let prevCoordF = prevUv * resF - 0.5;
    let basePrev = vec2<i32>(floor(prevCoordF));
    var bestPrevCoord = vec2<i32>(-1, -1);
    var bestScore : f32 = 1e9;

    for (var dy : i32 = 0; dy <= 1; dy = dy + 1) {
        for (var dx : i32 = 0; dx <= 1; dx = dx + 1) {
            let candCoord = basePrev + vec2<i32>(dx, dy);
            if (candCoord.x < 0 || candCoord.x >= i32(width) || candCoord.y < 0 || candCoord.y >= i32(height)) {
                continue;
            }
            let prevGb = textureLoad(gbPrevNormalRoughDepth, candCoord, 0);
            if (prevGb.w <= 0.0) {
                continue;
            }
            let relDepth = abs(currDepth - prevGb.w) / max(currDepth, 1e-4);
            let prevN = octDecode(prevGb.xy);
            let normalDot = dot(currN, prevN);
            let roughDiff = abs(currRough - prevGb.z);

            if (relDepth < 0.12 && normalDot > 0.88 && roughDiff < 0.25) {
                let score = relDepth * 4.0 + (1.0 - normalDot) * 2.0;
                if (score < bestScore) {
                    bestScore = score;
                    bestPrevCoord = candCoord;
                }
            }
        }
    }

    if (bestPrevCoord.x < 0) {
        return;
    }

    let prevIdx = u32(bestPrevCoord.y) * width + u32(bestPrevCoord.x);
    let prevR = prevTemporalReservoirs[prevIdx];
    let prevM = getPtM(prevR);
    let prevAge = getPtAge(prevR);
    let maxTemporalM = max(1u, frame.restirConfig.y);

    if (prevM == 0u) {
        return;
    }

    let currR = currTemporalReservoirs[pixelIdx];
    let currSurf = loadCurrentPrimarySurface(coord, resF);
    let prevSurf = loadPrevPrimarySurface(bestPrevCoord, resF);
    if (!currSurf.valid || !prevSurf.valid) {
        return;
    }

    let clampedPrevM = min(prevM, maxTemporalM);
    let cCurr = f32(max(1u, getPtM(currR)));
    let cPrev = f32(clampedPrevM);

    var rng = initRng(gid.xy, frame.resolution_frame_accum.z, 619u);
    var combined = emptyPathReservoir();

    // 1. Canonical current-frame path with inverse-shift Generalized Balance MIS
    var invPrePos = prevSurf.position;
    let invShift = shiftPath(prevSurf, currR, &invPrePos);
    let invPdf = select(0.0, invShift.targetPdf, invShift.valid);
    let invJac = select(0.0, invShift.jacobian, invShift.valid);
    let misCurr = grisBalanceMisWeight(cCurr, currR.targetPdf, cPrev, invPdf, invJac);
    let wCurr = misCurr * currR.targetPdf * currR.weightSum;
    updatePathReservoir(
        &combined,
        currR,
        wCurr,
        currR.pathF,
        currR.targetPdf,
        currR.rcPreVertexPos,
        0u,
        &rng
    );

    // 2. Shifted previous-frame path with forward-shift Generalized Balance MIS
    var fwdPrePos = currSurf.position;
    let fwdShift = shiftPath(currSurf, prevR, &fwdPrePos);
    if (fwdShift.valid && prevR.weightSum > 0.0) {
        let misPrev = grisBalanceMisWeight(cPrev, prevR.targetPdf, cCurr, fwdShift.targetPdf, fwdShift.jacobian);
        let wPrev = misPrev * fwdShift.targetPdf * fwdShift.jacobian * prevR.weightSum;
        updatePathReservoir(
            &combined,
            prevR,
            wPrev,
            fwdShift.pathF,
            fwdShift.targetPdf,
            fwdPrePos,
            prevAge + 1u,
            &rng
        );
    }

    let finalM = min(maxTemporalM + 1u, getPtM(currR) + clampedPrevM);
    setPtMAge(&combined, finalM, getPtAge(combined));
    finalizeGrisWeight(&combined);
    currTemporalReservoirs[pixelIdx] = combined;
}

// Separate kernel keeps expensive traversal registers out of the identity pass.
@compute @workgroup_size(8, 8, 1)
fn mainIdentity(@builtin(global_invocation_id) gid : vec3<u32>) {
    let size = frame.resolution_frame_accum.xy;
    let flags = frame.restirConfig.x;
    if (any(gid.xy >= size) || (flags & RESTIR_FLAG_TEMPORAL) == 0u ||
        (flags & RESTIR_FLAG_IDENTICAL_PRIMARY_DOMAIN) == 0u) { return; }

    // Bind group roles are reversed here: read the fresh sample and update the
    // actual history at the same pixel. Different invocations never share it.
    let idx = gid.y * size.x + gid.x;
    let currM = prevTemporalReservoirs[idx].M_and_flags & 0xfffu;
    let prevFlags = currTemporalReservoirs[idx].M_and_flags;
    let cap = max(1u, frame.restirConfig.y);
    let prevM = min(prevFlags & 0xfffu, cap);
    if (currM == 0u && prevM == 0u) { return; }
    if (currM == 0u || prevM == 0u) {
        currTemporalReservoirs[idx] = prevTemporalReservoirs[idx];
        return;
    }
    let total = f32(currM + prevM);
    let wCurr = prevTemporalReservoirs[idx].targetPdf * prevTemporalReservoirs[idx].weightSum * f32(currM) / total;
    let wPrev = currTemporalReservoirs[idx].targetPdf * currTemporalReservoirs[idx].weightSum * f32(prevM) / total;
    let sum = wCurr + wPrev;
    var rng = initRng(gid.xy, frame.resolution_frame_accum.z, 619u);
    let count = min(cap + 1u, currM + prevM);
    if (sum <= 0.0) {
        currTemporalReservoirs[idx].M_and_flags = count;
        currTemporalReservoirs[idx].targetPdf = 0.0;
        currTemporalReservoirs[idx].weightSum = 0.0;
        return;
    }
    if (wPrev > 0.0 && randF32(&rng) * sum < wPrev) {
        let targetValue = currTemporalReservoirs[idx].targetPdf;
        let age = min((prevFlags >> 22u) + 1u, 1023u);
        currTemporalReservoirs[idx].M_and_flags = (prevFlags & 0x003ff000u) | count | (age << 22u);
        currTemporalReservoirs[idx].weightSum = sanitizeScalar(sum / targetValue);
    } else {
        var combined = prevTemporalReservoirs[idx];
        setPtMAge(&combined, count, 0u);
        combined.weightSum = sum;
        finalizeGrisWeight(&combined);
        currTemporalReservoirs[idx] = combined;
    }
}
