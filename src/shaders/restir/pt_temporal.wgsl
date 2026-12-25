// ============================================================================
// Pass 4: ReSTIR PT Temporal Hybrid Shift Reuse (In-Place 8-Buffer Merge)
// Reads initial candidate from currTemporal[p], reprojects to prevTemporal[prev],
// executes forward & inverse Hybrid Shifts with Generalized Balance MIS, and
// writes the merged 64-byte PathReservoir back in-place into currTemporal[p].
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

// Reconstructs the complete previous-frame primary hit x_1^{prev} using ping-ponged
// prevNormalRoughDepth + prevAlbedoMetallic + invPrevViewProj + prevCameraPos (no 2nd depth buffer!).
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
    let worldFar = reconstructWorldPos(uv, 0.999, frame.invPrevViewProj);
    let rayDir = safeNormalize(worldFar - prevCam);
    let pos = prevCam + rayDir * viewDist;
    let prevAlbedo = textureLoad(gbPrevAlbedoMetallic, coord, 0);

    s.position = pos;
    s.normal = octDecode(prevGb.xy);
    s.roughness = prevGb.z;
    s.albedo = prevAlbedo.rgb;
    s.metallic = prevAlbedo.a;
    s.viewDir = -rayDir;
    s.valid = true;
    return s;
}

@compute @workgroup_size(8, 4, 1)
fn main(
    @builtin(workgroup_id) wgId : vec3<u32>,
    @builtin(local_invocation_index) localIdx : u32
) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    let pixel = wgId.xy * vec2<u32>(8u, 4u) + mortonTile8x4(localIdx);
    if (pixel.x >= width || pixel.y >= height) {
        return;
    }

    let flags = frame.restirConfig.x;
    let enableTemporal = (flags & RESTIR_FLAG_TEMPORAL) != 0u;
    if (!enableTemporal || frame.resolution_frame_accum.z == 0u || (flags & RESTIR_FLAG_REFERENCE_MODE) != 0u) {
        return;
    }

    let debugMode = frame.restirConfig.w;
    if (debugMode == 8u) {
        let splitPx = i32(clamp(frame.tuningParams.y, 0.0, 1.0) * f32(width));
        if (i32(pixel.x) + 48 < splitPx) {
            return;
        }
    }

    let pixelIdx = pixel.y * width + pixel.x;
    let coord = vec2<i32>(i32(pixel.x), i32(pixel.y));
    let resF = vec2<f32>(f32(width), f32(height));

    let currGb = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = currGb.w;
    if (currDepth <= 0.0) {
        return;
    }

    let currUv = (vec2<f32>(pixel) + 0.5) / resF;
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

    if (prevM == 0u || prevAge > 60u) {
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

    var rng = initRng(pixel, frame.resolution_frame_accum.z, 619u);
    var combined = emptyPathReservoir();

    // Exact stationary-surface visibility reuse: when scene geometry did not move and
    // currSurf == prevSurf within floating-point epsilon, k == 2 reconnection segments
    // are geometrically identical to the already-validated rays (zero bias!).
    let sceneStatic = (flags & RESTIR_FLAG_SCENE_STATIC) != 0u;
    let posDiff = currSurf.position - prevSurf.position;
    let isStaticSurface =
        sceneStatic &&
        dot(posDiff, posDiff) < 1e-8 &&
        dot(currSurf.normal, prevSurf.normal) > 0.9999;

    let invSkipVis =
        isStaticSurface &&
        getPtRcType(currR) != RC_TYPE_PURE_REPLAY &&
        getPtRcBounce(currR) == 2u;
    let fwdSkipVis =
        isStaticSurface &&
        getPtRcType(prevR) != RC_TYPE_PURE_REPLAY &&
        getPtRcBounce(prevR) == 2u;

    // 1. Canonical current-frame path with inverse-shift Generalized Balance MIS
    var invPrePos = prevSurf.position;
    let invShift = shiftPathWithVis(prevSurf, currR, &invPrePos, invSkipVis);
    let invPdf = select(0.0, invShift.targetPdf, invShift.valid);
    let invJac = select(0.0, invShift.jacobian, invShift.valid);
    let misCurr = grisBalanceMisWeight(cCurr, currR.targetPdf, cPrev, invPdf, invJac);
    let wCurr = misCurr * currR.targetPdf * currR.weightSum;
    updatePathReservoir(
        &combined,
        currR,
        wCurr,
        unpackRgb9e5(currR.packedPathF),
        currR.targetPdf,
        currR.rcPreVertexPos,
        0u,
        &rng
    );

    // 2. Shifted previous-frame path with forward-shift Generalized Balance MIS
    var fwdPrePos = currSurf.position;
    let fwdShift = shiftPathWithVis(currSurf, prevR, &fwdPrePos, fwdSkipVis);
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
