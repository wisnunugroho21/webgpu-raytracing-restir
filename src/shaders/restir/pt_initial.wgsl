// ============================================================================
// Pass 3: ReSTIR PT Initial Multi-Bounce Path Generation (Intra-Walk WRS)
// Traces a seeded multi-bounce indirect walk, classifies the first reconnectable
// edge (x_{k-1} -> x_k), and streams each bounce sub-path into a single-branch
// 64-byte PathReservoir written directly to pathReservoirTemporalBuffers[curr].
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
    if (distSq < 1e-6) {
        return out;
    }
    let dist = sqrt(distSq);
    let dir = toLight / dist;
    let lightN = safeNormalize(cross(tri.e1_pmf.xyz, tri.e2_alias.xyz));
    let cosLight = abs(dot(lightN, -dir));
    if (cosLight < 1e-4) {
        return out;
    }

    let area = max(tri.v0_area.w, 1e-6);
    let pmf = max(tri.e1_pmf.w, 1e-7);
    let pdfSolid = ((pmf / area) * distSq) / cosLight;
    if (pdfSolid <= 1e-6) {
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

    let pixelIdx = pixel.y * width + pixel.x;
    let coord = vec2<i32>(i32(pixel.x), i32(pixel.y));

    var res = emptyPathReservoir();
    let flags = frame.restirConfig.x;
    let debugMode = frame.restirConfig.w;
    if ((flags & RESTIR_FLAG_REFERENCE_MODE) != 0u) {
        outReservoirs[pixelIdx] = res;
        return;
    }
    if (debugMode == 8u) {
        let splitPx = i32(clamp(frame.tuningParams.y, 0.0, 1.0) * f32(width));
        if (i32(pixel.x) + 48 < splitPx) {
            outReservoirs[pixelIdx] = res;
            return;
        }
    }

    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    if (gbNorm.w <= 0.0) {
        outReservoirs[pixelIdx] = res;
        return;
    }

    let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(f32(width), f32(height));
    let ndcDepth = textureLoad(gbDepth, coord, 0);
    let visPos = reconstructWorldPos(uv, ndcDepth, frame.invViewProj);
    let visNorm = octDecode(gbNorm.xy);
    let visRough = gbNorm.z;
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    let visAlbedo = gbAlbedo.rgb;
    let visMetal = gbAlbedo.a;
    let visV = safeNormalize(frame.cameraPos_near.xyz - visPos);

    let initSeed = initRng(pixel, frame.resolution_frame_accum.z, 509u);
    var selectRng = initRng(pixel, frame.resolution_frame_accum.z, 733u);

    let maxBounces = clamp(frame.sceneCounts.z, 1u, 6u);
    let minRoughness = frame.ptParams.x;
    let minDistance = frame.ptParams.y;
    let demod1 = getDemodFactor(visAlbedo, visMetal);

    // Current random-walk vertex state (starts at primary surface x_1)
    var currPos = visPos;
    var currGeoN = visNorm;
    var currShadeN = visNorm;
    var currV = visV;
    var currAlbedo = visAlbedo;
    var currMetal = visMetal;
    var currRough = visRough;

    var prefixThroughput = vec3<f32>(1.0);
    var foundRc = false;
    var primaryIsSpec = false;

    // Locked-in reconnection vertex x_k state once first rough edge is crossed
    var rcBounce : u32 = 0u;
    var rcPos = vec3<f32>(0.0);
    var rcNormal = vec3<f32>(0.0, 1.0, 0.0);
    var rcPrePos = vec3<f32>(0.0);
    var rcMat : u32 = 0u;
    var rcRough : f32 = 1.0;
    var rcWo = vec3<f32>(0.0, 1.0, 0.0);
    var rcEdgePdf : f32 = 1.0;
    var rcEdgeFactor = vec3<f32>(0.0); // prefixThroughput * fr(x_{k-1}) * cos(x_{k-1})

    // Continuation state downstream of x_k (b > k)
    var rcContWi = vec3<f32>(0.0, 1.0, 0.0);
    var suffixAfterK = vec3<f32>(1.0); // (1 / pdf_k) * prod_{j > k} bsdf_j.weight

    for (var b : u32 = 1u; b <= maxBounces; b = b + 1u) {
        let uLobe = sampleBounceRand(initSeed, b, RNG_DIM_BSDF_LOBE);
        let uDir = sampleBounceVec2(initSeed, b, RNG_DIM_BSDF_U1, RNG_DIM_BSDF_U2);
        let bsdf = sampleBsdf(currShadeN, currV, currAlbedo, currMetal, currRough, uLobe, uDir);
        if (bsdf.pdf <= 1e-6) {
            break;
        }
        if (b == 1u) {
            primaryIsSpec = bsdf.isSpecular;
        }

        let rayOrig = offsetRayOrigin(currPos, currGeoN);
        let hit = traceClosestHit(rayOrig, bsdf.dir, RAY_T_MAX);

        // --- Case 1: Ray escapes to HDRI environment dome ---
        if (!hit.hit) {
            var skyRad = evaluateHdriEnv(bsdf.dir);
            if (b == 1u && (frame.restirConfig.x & RESTIR_FLAG_DIRECT_MIS) != 0u) {
                skyRad = skyRad * powerHeuristic(bsdf.pdf, pdfHdriLight(bsdf.dir));
            }
            if (luminance(skyRad) > 1e-6) {
                if (!foundRc) {
                    // Pure Random Replay sky escape (rcRoughness = -1.0 marks sky escape)
                    let stepW = select(bsdf.weight, bsdf.weight / demod1, b == 1u);
                    let pathF = sanitizeRadiance(prefixThroughput * stepW * skyRad);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        cand.initSeed = initSeed;
                        cand.rcRoughness = -1.0;
                        cand.M_and_flags = packPtFlagsEx(1u, 0u, b, RC_TYPE_PURE_REPLAY, 0u, primaryIsSpec);
                        updatePathReservoir(&res, cand, pHat, pathF, pHat, currPos, 0u, &selectRng);
                    }
                } else {
                    // Reconnected at x_k earlier; sky radiance flows back into x_k along rcContWi
                    var L_in : vec3<f32>;
                    var wi : vec3<f32>;
                    if (b == rcBounce) {
                        wi = bsdf.dir;
                        L_in = sanitizeRadiance(skyRad / bsdf.pdf);
                    } else {
                        wi = rcContWi;
                        L_in = sanitizeRadiance(suffixAfterK * bsdf.weight * skyRad);
                    }
                    let rcMatUnpacked = unpackMaterialSnapshot(rcMat);
                    let frRc = evalBsdf(rcNormal, rcWo, wi, rcMatUnpacked.rgb, rcMatUnpacked.a, max(rcRough, 0.12));
                    let cosRc = max(0.0, dot(rcNormal, wi));
                    let pathF = sanitizeRadiance(rcEdgeFactor * frRc * L_in * cosRc);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        cand.rcVertexPos = rcPos;
                        cand.packedRcNormal = packOctNormal(rcNormal);
                        cand.rcPreVertexPos = rcPrePos;
                        cand.initSeed = initSeed;
                        cand.packedRcIrradiance = packRgb9e5(L_in);
                        cand.packedRcWi = packOctNormal(wi);
                        cand.packedRcMat = rcMat;
                        cand.rcRoughness = rcRough;
                        cand.M_and_flags = packPtFlagsEx(1u, rcBounce, b, RC_TYPE_SURFACE, 0u, primaryIsSpec);
                        updatePathReservoir(&res, cand, pHat / rcEdgePdf, pathF, pHat, rcPrePos, 0u, &selectRng);
                    }
                }
            }
            break;
        }

        // --- Case 2: Ray hits surface vertex x_{b+1} ---
        let surf = evaluateHitSurface(hit, bsdf.dir);
        let regRough = max(surf.roughness, 0.12);
        let nextV = -bsdf.dir;

        // Check if this edge (currPos -> surf.position) is the FIRST reconnectable surface edge
        if (!foundRc && isReconnectableEdge(currRough, surf.roughness, hit.t, minRoughness, minDistance)) {
            foundRc = true;
            rcBounce = b + 1u;
            rcPos = surf.position;
            rcNormal = surf.shadingNormal;
            rcPrePos = currPos;
            rcMat = packMaterialSnapshot(surf.albedo, surf.metallic);
            rcRough = surf.roughness;
            rcWo = nextV;
            rcEdgePdf = bsdf.pdf;

            let NdotL = max(0.0, dot(currShadeN, bsdf.dir));
            let frPre = select(
                evalBsdf(currShadeN, currV, bsdf.dir, currAlbedo, currMetal, currRough),
                evalBsdfDemod(currShadeN, currV, bsdf.dir, currAlbedo, currMetal, currRough),
                b == 1u
            );
            rcEdgeFactor = sanitizeRadiance(prefixThroughput * frPre * NdotL);
        } else if (!foundRc) {
            let stepW = select(bsdf.weight, bsdf.weight / demod1, b == 1u);
            prefixThroughput = sanitizeRadiance(prefixThroughput * stepW);
        } else {
            // Downstream of x_k: record continuation direction at x_k (when b == rcBounce)
            // and accumulate suffix throughput for bounces b > rcBounce
            if (b == rcBounce) {
                rcContWi = bsdf.dir;
                suffixAfterK = vec3<f32>(1.0 / bsdf.pdf);
            } else {
                suffixAfterK = sanitizeRadiance(suffixAfterK * bsdf.weight);
            }
        }

        // --- Evaluate NEE at hit vertex `surf` (x_{b+1}) and stream into PathReservoir ---
        let neeOrig = offsetRayOrigin(surf.position, surf.geoNormal);
        let emLight = sampleDeterministicEmissive(surf.position, initSeed, b);
        var emUnoccluded = false;
        if (emLight.valid) {
            let NdotL = dot(surf.shadingNormal, emLight.dir);
            if (NdotL > 1e-4 && !traceAnyHitShadow(neeOrig, emLight.dir, emLight.dist - 2e-3)) {
                emUnoccluded = true;
            }
        }

        if (emUnoccluded) {
            if (!foundRc) {
                if (isReconnectableEdge(surf.roughness, 1.0, emLight.dist, minRoughness, minDistance)) {
                    // Glossy prefix followed by rough surface connecting to NEE light -> RC_TYPE_NEE_LIGHT
                    let NdotL = max(0.0, dot(surf.shadingNormal, emLight.dir));
                    let frSurf = evalBsdf(surf.shadingNormal, nextV, emLight.dir, surf.albedo, surf.metallic, regRough);
                    let pathF = sanitizeRadiance(prefixThroughput * frSurf * NdotL * emLight.radiance);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        cand.rcVertexPos = emLight.pos;
                        cand.packedRcNormal = packOctNormal(emLight.normal);
                        cand.rcPreVertexPos = surf.position;
                        cand.initSeed = initSeed;
                        cand.packedRcIrradiance = packRgb9e5(emLight.radiance);
                        cand.rcRoughness = 1.0;
                        cand.M_and_flags = packPtFlagsEx(1u, b + 2u, b + 1u, RC_TYPE_NEE_LIGHT, 0u, primaryIsSpec);
                        updatePathReservoir(&res, cand, pHat / emLight.pdfSolid, pathF, pHat, surf.position, 0u, &selectRng);
                    }
                } else {
                    // Pure glossy chain NEE (replayed deterministically via initSeed)
                    let NdotL = max(0.0, dot(surf.shadingNormal, emLight.dir));
                    let frSurf = evalBsdf(surf.shadingNormal, nextV, emLight.dir, surf.albedo, surf.metallic, regRough);
                    let pathF = sanitizeRadiance(prefixThroughput * (frSurf * emLight.radiance * NdotL) / emLight.pdfSolid);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        cand.initSeed = initSeed;
                        cand.rcRoughness = 0.0;
                        cand.M_and_flags = packPtFlags(1u, 0u, b, RC_TYPE_PURE_REPLAY, 0u);
                        updatePathReservoir(&res, cand, pHat, pathF, pHat, surf.position, 0u, &selectRng);
                    }
                }
            } else {
                // Already reconnected at x_k (RC_TYPE_SURFACE)
                let rcMatUnpacked = unpackMaterialSnapshot(rcMat);
                if (b + 1u == rcBounce) {
                    // Direct NEE at the reconnection vertex x_k itself
                    let L_in = sanitizeRadiance(emLight.radiance / emLight.pdfSolid);
                    let frRc = evalBsdf(rcNormal, rcWo, emLight.dir, rcMatUnpacked.rgb, rcMatUnpacked.a, max(rcRough, 0.12));
                    let cosRc = max(0.0, dot(rcNormal, emLight.dir));
                    let pathF = sanitizeRadiance(rcEdgeFactor * frRc * L_in * cosRc);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        cand.rcVertexPos = rcPos;
                        cand.packedRcNormal = packOctNormal(rcNormal);
                        cand.rcPreVertexPos = rcPrePos;
                        cand.initSeed = initSeed;
                        cand.packedRcIrradiance = packRgb9e5(L_in);
                        cand.packedRcWi = packOctNormal(emLight.dir);
                        cand.packedRcMat = rcMat;
                        cand.rcRoughness = rcRough;
                        cand.M_and_flags = packPtFlagsEx(1u, rcBounce, b + 1u, RC_TYPE_SURFACE, 0u, primaryIsSpec);
                        updatePathReservoir(&res, cand, pHat / rcEdgePdf, pathF, pHat, rcPrePos, 0u, &selectRng);
                    }
                } else {
                    // Downstream bounce NEE flowing back into x_k along rcContWi
                    let NdotL = max(0.0, dot(surf.shadingNormal, emLight.dir));
                    let frSurf = evalBsdf(surf.shadingNormal, nextV, emLight.dir, surf.albedo, surf.metallic, regRough);
                    let L_hit = (frSurf * emLight.radiance * NdotL) / emLight.pdfSolid;
                    let L_in = sanitizeRadiance(suffixAfterK * L_hit);
                    let frRc = evalBsdf(rcNormal, rcWo, rcContWi, rcMatUnpacked.rgb, rcMatUnpacked.a, max(rcRough, 0.12));
                    let cosRc = max(0.0, dot(rcNormal, rcContWi));
                    let pathF = sanitizeRadiance(rcEdgeFactor * frRc * L_in * cosRc);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        cand.rcVertexPos = rcPos;
                        cand.packedRcNormal = packOctNormal(rcNormal);
                        cand.rcPreVertexPos = rcPrePos;
                        cand.initSeed = initSeed;
                        cand.packedRcIrradiance = packRgb9e5(L_in);
                        cand.packedRcWi = packOctNormal(rcContWi);
                        cand.packedRcMat = rcMat;
                        cand.rcRoughness = rcRough;
                        cand.M_and_flags = packPtFlagsEx(1u, rcBounce, b + 1u, RC_TYPE_SURFACE, 0u, primaryIsSpec);
                        updatePathReservoir(&res, cand, pHat / rcEdgePdf, pathF, pHat, rcPrePos, 0u, &selectRng);
                    }
                }
            }
        }

        // Optional Directional Sun NEE at hit vertex `surf`
        if ((frame.restirConfig.x & RESTIR_FLAG_SUN_LIGHT) != 0u && frame.sunDir_intensity.w > 1e-4) {
            let sunBaseDir = safeNormalize(frame.sunDir_intensity.xyz);
            let sunBasis = buildOrthonormalBasis(sunBaseDir);
            let uSun = sampleBounceVec2(initSeed, b, RNG_DIM_SUN_U1, RNG_DIM_SUN_U2);
            let disk = vogelDiskSample(0u, 1u, uSun.x * TWO_PI) * 0.018 * sqrt(uSun.y);
            let sunDir = safeNormalize(sunBasis * vec3<f32>(disk.x, disk.y, 1.0));
            let sunNdotL = dot(surf.shadingNormal, sunDir);
            if (sunNdotL > 1e-4 && !traceAnyHitShadow(neeOrig, sunDir, RAY_T_MAX)) {
                let sunRad = frame.sunColor_exposure.rgb * frame.sunDir_intensity.w;
                if (!foundRc) {
                    let frSurf = evalBsdf(surf.shadingNormal, nextV, sunDir, surf.albedo, surf.metallic, regRough);
                    let pathF = sanitizeRadiance(prefixThroughput * frSurf * sunNdotL * sunRad);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        if (surf.roughness >= minRoughness) {
                            cand.rcVertexPos = surf.position + sunDir * 1e5;
                            cand.packedRcNormal = packOctNormal(-sunDir);
                            cand.rcPreVertexPos = surf.position;
                            cand.initSeed = initSeed;
                            cand.packedRcIrradiance = packRgb9e5(sunRad);
                            cand.rcRoughness = 1.0;
                            cand.M_and_flags = packPtFlagsEx(1u, b + 2u, b + 1u, RC_TYPE_NEE_LIGHT, 0u, primaryIsSpec);
                        } else {
                            cand.initSeed = initSeed;
                            cand.rcRoughness = 0.0;
                            cand.M_and_flags = packPtFlags(1u, 0u, b, RC_TYPE_PURE_REPLAY, 0u);
                        }
                        updatePathReservoir(&res, cand, pHat, pathF, pHat, surf.position, 0u, &selectRng);
                    }
                } else {
                    let rcMatUnpacked = unpackMaterialSnapshot(rcMat);
                    let wi = select(rcContWi, sunDir, b + 1u == rcBounce);
                    let frSurf = evalBsdf(surf.shadingNormal, nextV, sunDir, surf.albedo, surf.metallic, regRough);
                    let L_in = select(
                        sanitizeRadiance(suffixAfterK * frSurf * sunNdotL * sunRad),
                        sunRad,
                        b + 1u == rcBounce
                    );
                    let frRc = evalBsdf(rcNormal, rcWo, wi, rcMatUnpacked.rgb, rcMatUnpacked.a, max(rcRough, 0.12));
                    let cosRc = max(0.0, dot(rcNormal, wi));
                    let pathF = sanitizeRadiance(rcEdgeFactor * frRc * L_in * cosRc);
                    let pHat = luminance(pathF);
                    if (pHat > 1e-6) {
                        var cand = emptyPathReservoir();
                        cand.rcVertexPos = rcPos;
                        cand.packedRcNormal = packOctNormal(rcNormal);
                        cand.rcPreVertexPos = rcPrePos;
                        cand.initSeed = initSeed;
                        cand.packedRcIrradiance = packRgb9e5(L_in);
                        cand.packedRcWi = packOctNormal(wi);
                        cand.packedRcMat = rcMat;
                        cand.rcRoughness = rcRough;
                        cand.M_and_flags = packPtFlagsEx(1u, rcBounce, b + 1u, RC_TYPE_SURFACE, 0u, primaryIsSpec);
                        updatePathReservoir(&res, cand, pHat / rcEdgePdf, pathF, pHat, rcPrePos, 0u, &selectRng);
                    }
                }
            }
        }

        // Russian Roulette ONLY downstream of x_k so prefix Random Replay stays 100% deterministic
        if (foundRc && b > rcBounce) {
            let maxT = max(suffixAfterK.r, max(suffixAfterK.g, suffixAfterK.b));
            let pSurvive = clamp(maxT, 0.1, 0.95);
            if (sampleBounceRand(initSeed, b, RNG_DIM_RR) > pSurvive) {
                break;
            }
            suffixAfterK = suffixAfterK / pSurvive;
        }

        currPos = surf.position;
        currGeoN = surf.geoNormal;
        currShadeN = surf.shadingNormal;
        currV = nextV;
        currAlbedo = surf.albedo;
        currMetal = surf.metallic;
        currRough = surf.roughness;
    }

    // Finalize into unbiased contribution weight W with canonical confidence M = 1
    setPtMAge(&res, 1u, 0u);
    finalizeGrisWeight(&res);
    outReservoirs[pixelIdx] = res;
}
