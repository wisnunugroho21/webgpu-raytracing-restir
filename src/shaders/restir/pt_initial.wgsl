// ============================================================================
// Pass 3: ReSTIR PT Initial Multi-Bounce Path Generation (Intra-Walk WRS)
// Traces a seeded multi-bounce indirect walk, classifies the first reconnectable
// edge (x_{k-1} -> x_k), and streams each bounce sub-path into a single-branch
// 128-byte PathReservoir written directly to pathReservoirTemporalBuffers[curr].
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

@group(3) @binding(0) var<storage, read_write> outReservoirs : array<PathReservoir>;

// Stream one branch with its density in the mixed path measure.
fn streamBranch(
    dst : ptr<function, PathReservoir>, cand : PathReservoir,
    F : vec3<f32>, pdf : f32, rng : ptr<function, u32>
) {
    let targetPdf = luminance(F);
    if (targetPdf > 0.0 && pdf > 0.0) {
        updatePathReservoir(dst, cand, targetPdf / pdf, F, targetPdf, cand.rcPreVertexPos, 0u, rng);
    }
}

fn replayCandidate(seed : u32, bounce : u32, kind : u32) -> PathReservoir {
    var cand = emptyPathReservoir();
    cand.initSeed = seed;
    cand.replayKind = kind;
    cand.M_and_flags = packPtFlags(1u, 0u, bounce, RC_TYPE_PURE_REPLAY, 0u);
    return cand;
}

fn streamSurfaceBranch(
    dst : ptr<function, PathReservoir>, connection : PathReservoir,
    edgeFactor : vec3<f32>, wo : vec3<f32>, wi : vec3<f32>, incoming : vec3<f32>,
    pathLen : u32, kind : u32, pdf : f32, rng : ptr<function, u32>
) {
    var cand = connection;
    cand.replayKind = kind;
    cand.rcWi = wi;
    cand.rcIrradiance = incoming;
    cand.M_and_flags = packPtFlags(1u, getPtRcBounce(connection), pathLen, RC_TYPE_SURFACE, 0u);
    let fr = evalBsdf(cand.rcNormal, wo, wi, cand.rcAlbedo, cand.rcMetallic, cand.rcRoughness);
    let F = sanitizeRadiance(edgeFactor * fr * max(0.0, dot(cand.rcNormal, wi)) * incoming);
    streamBranch(dst, cand, F, pdf, rng);
}

fn traceInitial(pixel : vec2<u32>, inverseProbability : f32) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (pixel.x >= width || pixel.y >= height) { return; }

    let idx = pixel.y * width + pixel.x;
    let coord = vec2<i32>(pixel);
    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    var res = emptyPathReservoir();
    if (gbNorm.w <= 0.0) {
        outReservoirs[idx] = res;
        return;
    }

    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(f32(width), f32(height));
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    var curr : SurfaceData;
    curr.position = reconstructWorldPos(uv, textureLoad(gbDepth, coord, 0), frame.invViewProj);
    curr.shadingNormal = octDecode(gbNorm.xy);
    curr.geoNormal = curr.shadingNormal;
    curr.albedo = gbAlbedo.rgb;
    curr.metallic = gbAlbedo.a;
    curr.roughness = gbNorm.z;
    var V = safeNormalize(frame.cameraPos_near.xyz - curr.position);

    let seed = initRng(pixel, frame.resolution_frame_accum.z, 509u);
    var selectRng = initRng(pixel, frame.resolution_frame_accum.z, 733u);
    let maxBounces = clamp(frame.sceneCounts.z, 1u, 6u);
    let minRoughness = frame.ptParams.x;
    let minDistance = frame.ptParams.y;
    let demod = getDemodFactor(curr.albedo, curr.metallic);

    var prefix = vec3<f32>(1.0);
    var connection = emptyPathReservoir();
    var rcWo = vec3<f32>(0.0);
    var rcEdgePdf = 1.0;
    var rcEdgeFactor = vec3<f32>(0.0);

    // The outgoing direction at the fixed reconnection vertex is also a solid-angle
    // coordinate. Its source BSDF PDF belongs in the contribution weight, not cached F.
    var suffix = vec3<f32>(1.0);
    var rcContWi = vec3<f32>(0.0);
    var rcContPdf = 1.0;

    var walkProbability = 1.0;
    for (var b = 1u; b <= maxBounces; b += 1u) {
        // Extra roulette at depth in the sparse real-time budget. Keep the
        // same integrand and include survival in each branch's proposal density.
        if (b > 1u && inverseProbability > 1.0) {
            if (sampleBounceRand(seed, b, RNG_DIM_WALK_BUDGET) >= 0.5) { break; }
            walkProbability *= 0.5;
        }
        let bsdf = sampleBsdf(curr.shadingNormal, V, curr.albedo, curr.metallic, curr.roughness,
            sampleBounceRand(seed, b, RNG_DIM_BSDF_LOBE),
            sampleBounceVec2(seed, b, RNG_DIM_BSDF_U1, RNG_DIM_BSDF_U2));
        if (bsdf.pdf <= 0.0) { break; }

        let origin = offsetRayOrigin(curr.position, curr.geoNormal);
        let hit = traceClosestHit(origin, bsdf.dir, RAY_T_MAX);
        let rcBounce = getPtRcBounce(connection);
        let foundRc = rcBounce != 0u;

        if (foundRc) {
            if (b == rcBounce) {
                rcContWi = bsdf.dir;
                rcContPdf = bsdf.pdf;
            } else {
                suffix *= bsdf.weight;
            }
        }

        if (!hit.hit) {
            let sky = evaluateHdriEnv(bsdf.dir);
            if (foundRc) {
                streamSurfaceBranch(&res, connection, rcEdgeFactor, rcWo, rcContWi,
                    suffix * sky, b, REPLAY_SKY, walkProbability * rcEdgePdf * rcContPdf, &selectRng);
            } else {
                let F = sanitizeRadiance(prefix * select(bsdf.weight, bsdf.weight / demod, b == 1u) * sky);
                streamBranch(&res, replayCandidate(seed, b, REPLAY_SKY), F, walkProbability, &selectRng);
            }
            break;
        }

        let surf = evaluateHitSurface(hit, bsdf.dir);
        let nextV = -bsdf.dir;
        if (!foundRc) {
            let connectionDelta = surf.position - origin;
            let connectionDist = length(connectionDelta);
            if (isReconnectableEdge(curr.roughness, surf.roughness, connectionDist, minRoughness, minDistance)) {
                connection.rcVertexPos = surf.position;
                connection.rcPreVertexPos = origin;
                connection.initSeed = seed;
                connection.rcNormal = surf.shadingNormal;
                connection.rcGeoNormal = surf.geoNormal;
                connection.rcAlbedo = surf.albedo;
                connection.rcMetallic = surf.metallic;
                connection.rcRoughness = surf.roughness;
                connection.M_and_flags = packPtFlags(1u, b + 1u, 0u, RC_TYPE_SURFACE, 0u);
                // Evaluate the canonical edge in exactly the same coordinates as a shift.
                let dir = connectionDelta / connectionDist;
                rcWo = -dir;
                rcEdgePdf = bsdf.pdf;
                let fr = select(
                    evalBsdf(curr.shadingNormal, V, dir, curr.albedo, curr.metallic, curr.roughness),
                    evalBsdfDemod(curr.shadingNormal, V, dir, curr.albedo, curr.metallic, curr.roughness),
                    b == 1u
                );
                rcEdgeFactor = prefix * fr * max(0.0, dot(curr.shadingNormal, dir));
            } else {
                prefix *= select(bsdf.weight, bsdf.weight / demod, b == 1u);
            }
        }

        let neeOrigin = offsetRayOrigin(surf.position, surf.geoNormal);
        let light = sampleDeterministicEmissive(surf.position, seed, b);
        // Stream emissive and sun NEE as distinct strategies.
        for (var kind = REPLAY_EMISSIVE; kind <= REPLAY_SUN; kind += 1u) {
            var dir : vec3<f32>;
            var incoming : vec3<f32>;
            var dist : f32;
            var pdf = 1.0;
            if (kind == REPLAY_EMISSIVE) {
                if (!light.valid) { continue; }
                dir = light.dir;
                incoming = light.radiance;
                dist = light.dist - 2e-3;
                pdf = light.pdfSolid;
            } else {
                if ((frame.restirConfig.x & RESTIR_FLAG_SUN_LIGHT) == 0u) { continue; }
                dir = deterministicSunDirection(seed, b);
                incoming = frame.sunColor_exposure.rgb * frame.sunDir_intensity.w;
                dist = RAY_T_MAX;
            }
            let cosL = dot(surf.shadingNormal, dir);
            if (cosL <= 0.0 || traceAnyHitShadow(neeOrigin, dir, dist)) { continue; }
            let localF = evalBsdf(surf.shadingNormal, nextV, dir, surf.albedo, surf.metallic, surf.roughness) * cosL * incoming;
            let k = getPtRcBounce(connection);
            if (k == b + 1u) {
                // NEE at the fixed vertex uses its original PSS light sample.
                streamSurfaceBranch(&res, connection, rcEdgeFactor, rcWo, dir,
                    incoming / pdf, b + 1u, kind, walkProbability * rcEdgePdf, &selectRng);
            } else if (k != 0u) {
                streamSurfaceBranch(&res, connection, rcEdgeFactor, rcWo, rcContWi,
                    suffix * localF / pdf, b + 1u, kind, walkProbability * rcEdgePdf * rcContPdf, &selectRng);
            } else if (kind == REPLAY_EMISSIVE &&
                       isReconnectableEdge(surf.roughness, 1.0, light.dist, minRoughness, minDistance)) {
                var cand = emptyPathReservoir();
                cand.rcVertexPos = light.pos;
                cand.rcPreVertexPos = surf.position;
                cand.rcNormal = light.normal;
                cand.rcGeoNormal = light.normal;
                cand.rcRoughness = 1.0;
                cand.replayKind = REPLAY_EMISSIVE;
                cand.rcIrradiance = light.radiance;
                cand.initSeed = seed;
                cand.M_and_flags = packPtFlags(1u, b + 2u, b + 1u, RC_TYPE_NEE_LIGHT, 0u);
                streamBranch(&res, cand, prefix * localF, walkProbability * pdf, &selectRng);
            } else {
                streamBranch(&res, replayCandidate(seed, b, kind), prefix * localF / pdf, walkProbability, &selectRng);
            }
        }

        // Roulette only in the invariant suffix. Its survival probability is
        // independent of the prefix and incoming direction at the connection.
        if (foundRc && b > rcBounce) {
            let pSurvive = clamp(max(suffix.r, max(suffix.g, suffix.b)), 0.1, 0.95);
            if (sampleBounceRand(seed, b, RNG_DIM_RR) >= pSurvive) { break; }
            suffix /= pSurvive;
        }

        curr = surf;
        V = nextV;
    }

    setPtMAge(&res, 1u, 0u);
    finalizeGrisWeight(&res);
    // The Bernoulli/tile selection probability is part of the initial proposal.
    // Null reservoirs at unsampled pixels retain the same confidence as sampled ones.
    res.weightSum *= inverseProbability;
    outReservoirs[idx] = res;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let divisor = initialSamplingDivisor();
    if (divisor == 1u) {
        traceInitial(gid.xy, 1.0);
        return;
    }
    let tileWidth = select(2u, 4u, divisor >= 8u);
    let tileHeight = divisor / tileWidth;
    let start = gid.xy * vec2<u32>(tileWidth, tileHeight);
    let size = frame.resolution_frame_accum.xy;
    if (any(start >= size)) { return; }

    // Independent per-tile random choice, before inspecting any path or radiance.
    let chosen = initRng(gid.xy, frame.resolution_frame_accum.z, 1907u) & (divisor - 1u);
    for (var lane = 0u; lane < divisor; lane += 1u) {
        let pixel = start + vec2<u32>(lane % tileWidth, lane / tileWidth);
        if (any(pixel >= size) || lane == chosen) { continue; }
        let idx = pixel.y * size.x + pixel.x;
        let hit = textureLoad(gbNormalRoughDepth, vec2<i32>(pixel), 0).w > 0.0;
        outReservoirs[idx].M_and_flags = select(0u, 1u, hit);
        outReservoirs[idx].weightSum = 0.0;
        outReservoirs[idx].targetPdf = 0.0;
    }
    let selected = start + vec2<u32>(chosen % tileWidth, chosen / tileWidth);
    traceInitial(selected, f32(divisor));
}
