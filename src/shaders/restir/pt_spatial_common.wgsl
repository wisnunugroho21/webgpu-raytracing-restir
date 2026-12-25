// ============================================================================
// Shared Wavefront Spatial Pass Bindings, Queue Decoding, Neighbor Validation,
// Canonical Finalization & Split Diffuse/Specular Output
// Included by both `pt_spatial_fast.wgsl` (k == 2) and `pt_spatial_heavy.wgsl`.
// ============================================================================

#include "./hybrid_shift.wgsl"
#include "./pt_mis.wgsl"
#include "../common/gbuffer_group2.wgsl"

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
@group(3) @binding(5) var queueTex : texture_2d<u32>;

struct QueuedPixel {
    pixel : vec2<u32>,
    coord : vec2<i32>,
    pixelIdx : u32,
    valid : bool,
};

// Decodes a `(y << 16) | x` coordinate from the 2D `r32uint` wavefront queue texture,
// returning `valid = false` for trailing `0xffffffffu` partial-workgroup sentinel lanes.
fn decodeQueuedPixel(queueIdx : u32, width : u32, height : u32) -> QueuedPixel {
    var q : QueuedPixel;
    q.valid = false;
    q.pixel = vec2<u32>(0u);
    q.coord = vec2<i32>(0);
    q.pixelIdx = 0u;

    if (queueIdx >= width * height) {
        return q;
    }
    let qCoord = vec2<i32>(i32(queueIdx % width), i32(queueIdx / width));
    let packed = textureLoad(queueTex, qCoord, 0).r;
    if (packed == 0xffffffffu) {
        return q;
    }

    q.pixel = vec2<u32>(packed & 0xffffu, packed >> 16u);
    q.coord = vec2<i32>(i32(q.pixel.x), i32(q.pixel.y));
    q.pixelIdx = q.pixel.y * width + q.pixel.x;
    q.valid = true;
    return q;
}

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

struct SpatialNeighborCandidate {
    surf : PrimarySurface,
    reservoir : PathReservoir,
    cappedM : u32,
    valid : bool,
};

// Validates bounds, G-Buffer geometric similarity (depth, normal, roughness),
// non-empty reservoir confidence, and co-planar plane-distance guard.
fn fetchSpatialNeighbor(
    centerCoord : vec2<i32>,
    nCoord : vec2<i32>,
    width : u32,
    height : u32,
    resF : vec2<f32>,
    currDepth : f32,
    pSurf : PrimarySurface,
    maxCapM : u32
) -> SpatialNeighborCandidate {
    var out : SpatialNeighborCandidate;
    out.valid = false;
    out.cappedM = 0u;
    out.reservoir = emptyPathReservoir();
    out.surf.valid = false;

    if (nCoord.x < 0 || nCoord.x >= i32(width) || nCoord.y < 0 || nCoord.y >= i32(height)) {
        return out;
    }
    if (nCoord.x == centerCoord.x && nCoord.y == centerCoord.y) {
        return out;
    }

    let nGb = textureLoad(gbNormalRoughDepth, nCoord, 0);
    if (nGb.w <= 0.0) {
        return out;
    }

    let relDepth = abs(currDepth - nGb.w) / max(currDepth, 1e-4);
    let nNorm = octDecode(nGb.xy);
    if (relDepth > 0.10 || dot(pSurf.normal, nNorm) < 0.85 || abs(pSurf.roughness - nGb.z) > 0.25) {
        return out;
    }

    let nIdx = u32(nCoord.y) * width + u32(nCoord.x);
    let neighR = inReservoirs[nIdx];
    let neighM = getPtM(neighR);
    if (neighM == 0u) {
        return out;
    }

    let qSurf = loadPrimarySurface(nCoord, resF);
    if (!qSurf.valid) {
        return out;
    }

    let planeDist = abs(dot(qSurf.position - pSurf.position, pSurf.normal));
    if (planeDist > 0.15 * max(1.0, currDepth * 0.1)) {
        return out;
    }

    out.surf = qSurf;
    out.reservoir = neighR;
    out.cappedM = min(neighM, maxCapM);
    out.valid = true;
    return out;
}

// Merges canonical reservoir with Defensive Pairwise MIS share + clamps M and finalizes W.
fn finalizeSpatialReservoir(
    combined : ptr<function, PathReservoir>,
    centerR : PathReservoir,
    taps : u32,
    validNeighbors : u32,
    totalM : u32,
    maxCapM : u32,
    canonicalMisSum : f32,
    invTaps : f32,
    rng : ptr<function, u32>
) {
    let unvisitedShare = f32(taps - validNeighbors) * invTaps;
    let canonicalMisTotal = canonicalMisSum + unvisitedShare;
    let wP = canonicalMisTotal * centerR.targetPdf * centerR.weightSum;
    updatePathReservoir(
        combined,
        centerR,
        wP,
        unpackRgb9e5(centerR.packedPathF),
        centerR.targetPdf,
        centerR.rcPreVertexPos,
        getPtAge(centerR),
        rng
    );

    let effectiveM = max(1u, min(totalM, maxCapM * 2u));
    setPtMAge(combined, effectiveM, getPtAge(*combined));
    finalizeGrisWeight(combined);
}

// Demodulates final winning reservoir radiance F * W into separate Diffuse & Specular
// targets (with first-bounce specular hit distance in `.a` for virtual reprojection).
fn writeSplitIndirectOutput(
    coord : vec2<i32>,
    pSurf : PrimarySurface,
    finalR : PathReservoir
) {
    var indDiff = vec3<f32>(0.0);
    var indSpec = vec3<f32>(0.0);
    var specHitDist : f32 = 0.0;

    if (getPtRcType(finalR) != RC_TYPE_INVALID && finalR.weightSum > 0.0) {
        let pathDemod = sanitizeRadiance(unpackRgb9e5(finalR.packedPathF) * finalR.weightSum);
        let legacyDemod = getDemodFactor(pSurf.albedo, pSurf.metallic);
        let physIndirect = pathDemod * legacyDemod;

        let NdotV = max(dot(pSurf.normal, pSurf.viewDir), 1e-4);
        let diffFactor = getDiffuseDemodFactor(pSurf.albedo, pSurf.metallic);
        let specFactor = getSpecularDemodFactor(pSurf.albedo, pSurf.metallic, pSurf.roughness, NdotV);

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
