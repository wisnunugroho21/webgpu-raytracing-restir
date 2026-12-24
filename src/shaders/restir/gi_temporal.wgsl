// ============================================================================
// Pass 4: ReSTIR GI Temporal Resampling (Motion Reprojection + M-Clamping)
// ============================================================================

#include "./reservoir.wgsl"

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(0) @binding(1) var linearSampler : sampler;
@group(0) @binding(2) var nearestSampler : sampler;

@group(1) @binding(0) var gbNormalRoughDepth : texture_2d<f32>;
@group(1) @binding(1) var gbAlbedoMetallic : texture_2d<f32>;
@group(1) @binding(2) var gbMotionMeta : texture_2d<f32>;
@group(1) @binding(3) var gbEmissive : texture_2d<f32>;
@group(1) @binding(4) var gbDepth : texture_depth_2d;
@group(1) @binding(5) var gbPrevNormalRoughDepth : texture_2d<f32>;

@group(2) @binding(0) var<storage, read> initReservoirs : array<GiReservoir>;
@group(2) @binding(1) var<storage, read> prevTemporalReservoirs : array<GiReservoir>;
@group(2) @binding(2) var<storage, read_write> currTemporalReservoirs : array<GiReservoir>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pixelIdx = gid.y * width + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let initR = initReservoirs[pixelIdx];

    let enableTemporal = (frame.restirConfig.x & RESTIR_FLAG_TEMPORAL) != 0u;
    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = gbNorm.w;

    if (!enableTemporal || currDepth <= 0.0 || frame.resolution_frame_accum.z == 0u) {
        currTemporalReservoirs[pixelIdx] = initR;
        return;
    }

    let res = vec2<f32>(f32(width), f32(height));
    let currUv = (vec2<f32>(gid.xy) + 0.5) / res;
    let motion = textureLoad(gbMotionMeta, coord, 0).xy;
    let prevUv = currUv - motion;

    if (prevUv.x < 0.0 || prevUv.x >= 1.0 || prevUv.y < 0.0 || prevUv.y >= 1.0) {
        currTemporalReservoirs[pixelIdx] = initR;
        return;
    }

    let currN = octDecode(gbNorm.xy);
    let roughness = gbNorm.z;
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    let V = safeNormalize(frame.cameraPos_near.xyz - initR.visiblePos);

    // Search 2x2 neighborhood around reprojected pixel for closest valid geometric match
    let prevCoordF = prevUv * res - 0.5;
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

            let relDepthDiff = abs(currDepth - prevGb.w) / max(currDepth, 1e-4);
            let prevN = octDecode(prevGb.xy);
            let normalDot = dot(currN, prevN);
            let roughDiff = abs(roughness - prevGb.z);

            if (relDepthDiff < 0.12 && normalDot > 0.88 && roughDiff < 0.25) {
                let score = relDepthDiff * 4.0 + (1.0 - normalDot) * 2.0;
                if (score < bestScore) {
                    bestScore = score;
                    bestPrevCoord = candCoord;
                }
            }
        }
    }

    if (bestPrevCoord.x < 0) {
        currTemporalReservoirs[pixelIdx] = initR;
        return;
    }

    let prevIdx = u32(bestPrevCoord.y) * width + u32(bestPrevCoord.x);
    var prevR = prevTemporalReservoirs[prevIdx];
    let prevM = getReservoirM(prevR);
    let prevAge = getReservoirAge(prevR);
    let maxTemporalM = max(1u, frame.restirConfig.y);

    if (prevM == 0u || prevAge > 60u) {
        currTemporalReservoirs[pixelIdx] = initR;
        return;
    }

    // Clamp temporal M to bound correlation & stay responsive to dynamic lighting
    let clampedPrevM = min(prevM, maxTemporalM);
    let prevW = getReservoirUnbiasedWeight(prevR);
    let prevRad = unpackRgb9e5(prevR.packedRadiance);
    let prevSampleNorm = unpackOctNormal(prevR.packedSampleNorm);

    // Re-evaluate previous frame's sample x_s at current pixel's visible surface x_v
    // and adjust density by the Geometry Shift Jacobian |J_{prev -> curr}|.
    let reevalTargetPdf = computeGiTargetPdf(
        initR.visiblePos,
        currN,
        V,
        gbAlbedo.rgb,
        gbAlbedo.a,
        roughness,
        prevR.samplePos,
        prevRad
    );

    let jacobian = computeGeometryJacobian(
        initR.visiblePos,
        prevR.visiblePos,
        prevR.samplePos,
        prevSampleNorm,
        frame.tuningParams.x
    );

    var combined = emptyReservoir();
    combined.visiblePos = initR.visiblePos;
    combined.packedVisNorm = initR.packedVisNorm;

    var rng = initRng(gid.xy, frame.resolution_frame_accum.z, 202u);

    // 1. Add current frame initial candidate (M = 1)
    let initWeight = initR.weightSum;
    updateReservoirCandidate(&combined, initR, initWeight, initR.targetPdf, &rng);

    // 2. Merge clamped temporal reservoir with Jacobian-adjusted target PDF
    var prevMergedM : u32 = 0u;
    if (reevalTargetPdf > 1e-6 && jacobian > 1e-4 && prevW > 0.0) {
        let temporalWeight = reevalTargetPdf * jacobian * prevW * f32(clampedPrevM);
        let pickedPrev = updateReservoirCandidate(&combined, prevR, temporalWeight, reevalTargetPdf, &rng);
        if (pickedPrev) {
            combined.M_and_age = packMAge(0u, prevAge + 1u);
        }
        prevMergedM = clampedPrevM;
    }

    let finalM = min(maxTemporalM + 1u, getReservoirM(initR) + prevMergedM);
    let finalAge = getReservoirAge(combined);
    combined.M_and_age = packMAge(finalM, finalAge);
    currTemporalReservoirs[pixelIdx] = combined;
}
