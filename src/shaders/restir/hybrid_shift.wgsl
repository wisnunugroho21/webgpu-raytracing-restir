// ============================================================================
// ReSTIR PT Invertible Hybrid Shift Mapping T_{q -> p}
// Combines Primary-Sample-Space Random Replay (prefix 1..k-2) with Solid-Angle
// Vertex Reconnection at x_k (surface, NEE light, or pure specular sky replay).
// ============================================================================

#include "../lights/light_sampling.wgsl"
#include "./pt_types.wgsl"
#include "./pt_rng.wgsl"
#include "./pt_classify.wgsl"

struct DeterministicLightHit {
    pos : vec3<f32>,
    normal : vec3<f32>,
    dir : vec3<f32>,
    dist : f32,
    radiance : vec3<f32>,
    pdfSolid : f32,
    valid : bool,
};

fn sampleDeterministicEmissive(
    shadePos : vec3<f32>,
    initSeed : u32,
    bounce : u32
) -> DeterministicLightHit {
    var out : DeterministicLightHit;
    out.valid = false;
    out.pos = vec3<f32>(0.0);
    out.normal = vec3<f32>(0.0, 1.0, 0.0);
    out.dir = vec3<f32>(0.0, 1.0, 0.0);
    out.dist = 0.0;
    out.radiance = vec3<f32>(0.0);
    out.pdfSolid = 0.0;

    let count = frame.sceneCounts.x;
    if (count == 0u) {
        return out;
    }

    let uCol = sampleBounceRand(initSeed, bounce, RNG_DIM_NEE_COL);
    let uCoin = sampleBounceRand(initSeed, bounce, RNG_DIM_NEE_COIN);
    let col = min(count - 1u, u32(floor(uCol * f32(count))));
    var tri = emissiveTris[col];
    if (uCoin >= tri.radiance_prob.w) {
        let aliasIdx = min(count - 1u, bitcast<u32>(tri.e2_alias.w));
        tri = emissiveTris[aliasIdx];
    }

    let uTri = sampleBounceVec2(initSeed, bounce, RNG_DIM_NEE_TRI_U, RNG_DIM_NEE_TRI_V);
    let su = sqrt(clamp(uTri.x, 0.0, 1.0));
    let b0 = 1.0 - su;
    let b1 = uTri.y * su;
    let lightPos = tri.v0_area.xyz + tri.e1_pmf.xyz * b0 + tri.e2_alias.xyz * b1;

    let toLight = lightPos - shadePos;
    let distSq = dot(toLight, toLight);
    if (distSq <= 0.0) {
        return out;
    }
    let dist = sqrt(distSq);
    let dir = toLight / dist;
    let lightN = safeNormalize(cross(tri.e1_pmf.xyz, tri.e2_alias.xyz));
    let cosLight = abs(dot(lightN, -dir));
    if (cosLight <= 0.0) {
        return out;
    }

    let area = tri.v0_area.w;
    let pmf = tri.e1_pmf.w;
    let pdfSolid = ((pmf / area) * distSq) / cosLight;
    if (pdfSolid <= 0.0) {
        return out;
    }

    out.pos = lightPos;
    out.normal = lightN;
    out.dir = dir;
    out.dist = dist;
    out.radiance = tri.radiance_prob.xyz;
    out.pdfSolid = pdfSolid;
    out.valid = true;
    return out;
}

// The selected light strategy is part of the path identity.
fn deterministicSunDirection(seed : u32, bounce : u32) -> vec3<f32> {
    let basis = buildOrthonormalBasis(safeNormalize(frame.sunDir_intensity.xyz));
    let u = sampleBounceVec2(seed, bounce, RNG_DIM_SUN_U1, RNG_DIM_SUN_U2);
    let disk = vogelDiskSample(0u, 1u, u.x * TWO_PI) * 0.018 * sqrt(u.y);
    return safeNormalize(basis * vec3<f32>(disk, 1.0));
}

fn evalDeterministicNeeForReplay(
    surf : SurfaceData, V : vec3<f32>, seed : u32, bounce : u32, kind : u32
) -> vec3<f32> {
    let origin = offsetRayOrigin(surf.position, surf.geoNormal);
    if (kind == REPLAY_EMISSIVE) {
        let light = sampleDeterministicEmissive(surf.position, seed, bounce);
        if (!light.valid || isReconnectableEdge(surf.roughness, 1.0, light.dist, frame.ptParams.x, frame.ptParams.y)) {
            return vec3<f32>(0.0);
        }
        let cosL = dot(surf.shadingNormal, light.dir);
        if (cosL <= 0.0 || traceAnyHitShadow(origin, light.dir, light.dist - 2e-3)) {
            return vec3<f32>(0.0);
        }
        return evalBsdf(surf.shadingNormal, V, light.dir, surf.albedo, surf.metallic, surf.roughness)
            * light.radiance * cosL / light.pdfSolid;
    }
    if (kind == REPLAY_SUN && (frame.restirConfig.x & RESTIR_FLAG_SUN_LIGHT) != 0u) {
        let dir = deterministicSunDirection(seed, bounce);
        let cosL = dot(surf.shadingNormal, dir);
        if (cosL > 0.0 && !traceAnyHitShadow(origin, dir, RAY_T_MAX)) {
            return evalBsdf(surf.shadingNormal, V, dir, surf.albedo, surf.metallic, surf.roughness)
                * frame.sunColor_exposure.rgb * frame.sunDir_intensity.w * cosL;
        }
    }
    return vec3<f32>(0.0);
}

// Executes the invertible Hybrid Shift T_{q -> p}(R_q) onto `targetSurf` (x_1^p).
// Returns ShiftResult { pathF, targetPdf, jacobian, valid } plus writes the shifted
// predecessor vertex `outPrePos` (x_{k-1}^p) so a winning shifted reservoir remains
// self-consistent for downstream spatial/temporal shifts.
fn shiftPath(
    targetSurf : PrimarySurface,
    srcR : PathReservoir,
    outPrePos : ptr<function, vec3<f32>>
) -> ShiftResult {
    var result : ShiftResult;
    result.pathF = vec3<f32>(0.0);
    result.targetPdf = 0.0;
    result.jacobian = 0.0;
    result.valid = false;
    *outPrePos = targetSurf.position;

    let rcType = getPtRcType(srcR);
    if (!targetSurf.valid || rcType == RC_TYPE_INVALID || srcR.targetPdf <= 0.0) {
        return result;
    }

    let minRoughness = frame.ptParams.x;
    let minDistance = frame.ptParams.y;
    let maxReplay = u32(clamp(frame.ptParams.z, 1.0, 5.0));
    let jacobianClamp = frame.tuningParams.x;
    let enableReconnection = (frame.restirConfig.x & RESTIR_FLAG_VISIBILITY_CHECK) != 0u;

    let rcBounce = getPtRcBounce(srcR);
    let pathLen = getPtPathLen(srcR);
    let initSeed = srcR.initSeed;

    // ------------------------------------------------------------------------
    // Case A: Pure Random Replay (specular sky escape or glossy-to-glossy NEE)
    // Parameterized purely in Primary Sample Space => Jacobian = 1.0
    // ------------------------------------------------------------------------
    if (rcType == RC_TYPE_PURE_REPLAY) {
        if (pathLen == 0u || pathLen > maxReplay + 1u) {
            return result;
        }

        var currPos = targetSurf.position;
        var currGeoN = targetSurf.normal;
        var currShadeN = targetSurf.normal;
        var currV = targetSurf.viewDir;
        var currAlbedo = targetSurf.albedo;
        var currMetal = targetSurf.metallic;
        var currRough = targetSurf.roughness;
        var throughput = vec3<f32>(1.0);
        let demod1 = getDemodFactor(targetSurf.albedo, targetSurf.metallic);

        for (var b : u32 = 1u; b <= pathLen; b = b + 1u) {
            let uLobe = sampleBounceRand(initSeed, b, RNG_DIM_BSDF_LOBE);
            let uDir = sampleBounceVec2(initSeed, b, RNG_DIM_BSDF_U1, RNG_DIM_BSDF_U2);
            let bsdf = sampleBsdf(currShadeN, currV, currAlbedo, currMetal, currRough, uLobe, uDir);
            if (bsdf.pdf <= 0.0) {
                return result;
            }

            let stepW = select(bsdf.weight, bsdf.weight / demod1, b == 1u);
            throughput = sanitizeRadiance(throughput * stepW);

            let hit = traceClosestHit(offsetRayOrigin(currPos, currGeoN), bsdf.dir, RAY_T_MAX);
            if (!hit.hit) {
                // Only valid if this pure replay path escaped on its exact canonical bounce
                if (b == pathLen && srcR.replayKind == REPLAY_SKY) {
                    let skyF = sanitizeRadiance(throughput * evaluateHdriEnv(bsdf.dir));
                    let pHat = luminance(skyF);
                    if (pHat > 0.0) {
                        result.pathF = skyF;
                        result.targetPdf = pHat;
                        result.jacobian = 1.0;
                        result.valid = true;
                    }
                }
                return result;
            }

            let surf = evaluateHitSurface(hit, bsdf.dir);
            // Bijection guard: if this replayed edge became reconnectable, it belongs
            // to the Surface Reconnection domain, not Pure Replay!
            if (isReconnectableEdge(currRough, surf.roughness, length(surf.position - offsetRayOrigin(currPos, currGeoN)), minRoughness, minDistance)) {
                return result;
            }

            if (b == pathLen && srcR.replayKind != REPLAY_SKY) {
                let nee = evalDeterministicNeeForReplay(surf, -bsdf.dir, initSeed, b, srcR.replayKind);
                let pathF = sanitizeRadiance(throughput * nee);
                let pHat = luminance(pathF);
                if (pHat > 0.0) {
                    result.pathF = pathF;
                    result.targetPdf = pHat;
                    result.jacobian = 1.0;
                    result.valid = true;
                }
                return result;
            }

            currPos = surf.position;
            currGeoN = surf.geoNormal;
            currShadeN = surf.shadingNormal;
            currV = -bsdf.dir;
            currAlbedo = surf.albedo;
            currMetal = surf.metallic;
            currRough = surf.roughness;
        }
        return result;
    }

    // ------------------------------------------------------------------------
    // Case B: Hybrid Shift (Optional Prefix Random Replay 1..k-2 + Reconnection x_{k-1} -> x_k)
    // ------------------------------------------------------------------------
    if (!enableReconnection || rcBounce < 2u || rcBounce > maxReplay + 2u) {
        return result;
    }

    var prePos = targetSurf.position;
    var preGeoN = targetSurf.normal;
    var preShadeN = targetSurf.normal;
    var preV = targetSurf.viewDir;
    var preAlbedo = targetSurf.albedo;
    var preMetal = targetSurf.metallic;
    var preRough = targetSurf.roughness;
    var prefixThroughput = vec3<f32>(1.0);
    let demod1 = getDemodFactor(targetSurf.albedo, targetSurf.metallic);

    // Fast diffuse path skips this loop completely whenever rcBounce == 2u!
    let replaySteps = rcBounce - 2u;
    for (var b : u32 = 1u; b <= replaySteps; b = b + 1u) {
        let uLobe = sampleBounceRand(initSeed, b, RNG_DIM_BSDF_LOBE);
        let uDir = sampleBounceVec2(initSeed, b, RNG_DIM_BSDF_U1, RNG_DIM_BSDF_U2);
        let bsdf = sampleBsdf(preShadeN, preV, preAlbedo, preMetal, preRough, uLobe, uDir);
        if (bsdf.pdf <= 0.0) {
            return result;
        }

        let stepW = select(bsdf.weight, bsdf.weight / demod1, b == 1u);
        prefixThroughput = sanitizeRadiance(prefixThroughput * stepW);

        let hit = traceClosestHit(offsetRayOrigin(prePos, preGeoN), bsdf.dir, RAY_T_MAX);
        if (!hit.hit) {
            return result;
        }

        let surf = evaluateHitSurface(hit, bsdf.dir);
        // Strict bijection guard: reject if the shifted prefix hits a reconnectable edge early!
        if (isReconnectableEdge(preRough, surf.roughness, length(surf.position - offsetRayOrigin(prePos, preGeoN)), minRoughness, minDistance)) {
            return result;
        }

        prePos = surf.position;
        preGeoN = surf.geoNormal;
        preShadeN = surf.shadingNormal;
        preV = -bsdf.dir;
        preAlbedo = surf.albedo;
        preMetal = surf.metallic;
        preRough = surf.roughness;
    }

    let rayOrigin = offsetRayOrigin(prePos, preGeoN);
    let connectionOrigin = select(rayOrigin, prePos, rcType == RC_TYPE_NEE_LIGHT);
    *outPrePos = connectionOrigin;

    // Connect x_{k-1}^p -> x_k^q
    let toRc = srcR.rcVertexPos - connectionOrigin;
    let distSq = dot(toRc, toRc);
    if (distSq <= 0.0) {
        return result;
    }
    let dist = sqrt(distSq);
    let dirToRc = toRc / dist;

    let rcEndRough = select(srcR.rcRoughness, 1.0, rcType == RC_TYPE_NEE_LIGHT);
    if (!isReconnectableEdge(preRough, rcEndRough, dist, minRoughness, minDistance)) {
        return result;
    }

    let NdotL = dot(preShadeN, dirToRc);
    if (NdotL <= 0.0) {
        return result;
    }

    let rcNormal = srcR.rcNormal;
    let jacobian = computeReconnectionJacobian(
        connectionOrigin,
        srcR.rcPreVertexPos,
        srcR.rcVertexPos,
        srcR.rcGeoNormal,
        jacobianClamp,
        rcType == RC_TYPE_NEE_LIGHT
    );
    if (jacobian <= 0.0) {
        return result;
    }

    // Shadow-ray visibility validation prevents light leaking through walls/occluders
    if (traceAnyHitShadow(rayOrigin, dirToRc, dist - 2e-3)) {
        return result;
    }

    // Evaluate BSDF at x_{k-1}^p (albedo-demodulated when k == 2, full BSDF when k > 2)
    let frPre = select(
        evalBsdf(preShadeN, preV, dirToRc, preAlbedo, preMetal, preRough),
        evalBsdfDemod(preShadeN, preV, dirToRc, preAlbedo, preMetal, preRough),
        rcBounce == 2u
    );

    // Evaluate outgoing radiance L_o(x_k^q -> x_{k-1}^p) purely in registers
    var rcOutgoing = srcR.rcIrradiance;
    if (rcType == RC_TYPE_SURFACE) {
        let rcWi = srcR.rcWi;
        let rcWo = -dirToRc;
        let cosRcWi = max(0.0, dot(rcNormal, rcWi));
        let frRc = evalBsdf(rcNormal, rcWo, rcWi, srcR.rcAlbedo, srcR.rcMetallic, srcR.rcRoughness);
        rcOutgoing = frRc * rcOutgoing * cosRcWi;
    }

    let shiftedF = sanitizeRadiance(prefixThroughput * frPre * NdotL * rcOutgoing);
    let pHat = luminance(shiftedF);
    if (pHat <= 0.0) {
        return result;
    }

    result.pathF = shiftedF;
    result.targetPdf = pHat;
    result.jacobian = jacobian;
    result.valid = true;
    return result;
}
