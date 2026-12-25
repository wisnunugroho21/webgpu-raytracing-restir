// ============================================================================
// O(1) Vose Alias Table Emissive & 2D HDRI Samplers + Veach Power-Heuristic MIS
// ============================================================================

#include "../common/pbr.wgsl"
#include "../common/rng.wgsl"
#include "../bvh/traverse.wgsl"

struct DirectLightSample {
    radiance : vec3<f32>,
    dir : vec3<f32>,
    dist : f32,
    pdf : f32,
    valid : bool,
};

struct SplitDirectResult {
    diffuse : vec3<f32>,
    specular : vec3<f32>,
    specHitDist : f32,
};

// Veach Power Heuristic (beta = 2) for combining Light Sampling and BSDF Sampling.
fn powerHeuristic(pdfA : f32, pdfB : f32) -> f32 {
    let a2 = pdfA * pdfA;
    let b2 = pdfB * pdfB;
    return select(0.0, a2 / max(a2 + b2, 1e-12), pdfA > 1e-7);
}

// Importance-samples a world-space point on an emissive triangle in O(1) time via
// Vose's Alias Table and converts its area PDF `(pmf / area)` into solid-angle PDF
// `(pdfArea * dist^2) / |cos(theta_light)|` for direct NEE evaluation.
fn sampleEmissiveTriangleLight(
    shadePos : vec3<f32>,
    rng : ptr<function, u32>
) -> DirectLightSample {
    var out : DirectLightSample;
    out.valid = false;
    out.radiance = vec3<f32>(0.0);
    out.dir = vec3<f32>(0.0, 1.0, 0.0);
    out.dist = 0.0;
    out.pdf = 0.0;

    let count = frame.sceneCounts.x;
    if (count == 0u) {
        return out;
    }

    let uCol = randF32(rng);
    let uCoin = randF32(rng);
    let col = min(count - 1u, u32(floor(uCol * f32(count))));
    var tri = emissiveTris[col];
    if (uCoin >= tri.radiance_prob.w) {
        let aliasIdx = min(count - 1u, bitcast<u32>(tri.e2_alias.w));
        tri = emissiveTris[aliasIdx];
    }

    let uTri = randVec2(rng);
    let su = sqrt(clamp(uTri.x, 0.0, 1.0));
    let b0 = 1.0 - su;
    let b1 = uTri.y * su;

    let v0 = tri.v0_area.xyz;
    let e1 = tri.e1_pmf.xyz;
    let e2 = tri.e2_alias.xyz;
    let lightPos = v0 + e1 * b0 + e2 * b1;

    let toLight = lightPos - shadePos;
    let distSq = dot(toLight, toLight);
    if (distSq < 1e-6) {
        return out;
    }

    let dist = sqrt(distSq);
    let dir = toLight / dist;
    let lightN = safeNormalize(cross(e1, e2));
    let cosLight = abs(dot(lightN, -dir));
    if (cosLight < 1e-4) {
        return out;
    }

    let area = max(tri.v0_area.w, 1e-6);
    let pmf = max(tri.e1_pmf.w, 1e-7);
    let pdfArea = pmf / area;
    let pdfSolidAngle = (pdfArea * distSq) / cosLight;

    out.radiance = tri.radiance_prob.xyz;
    out.dir = dir;
    out.dist = dist;
    out.pdf = pdfSolidAngle;
    out.valid = true;
    return out;
}

// Evaluates exact solid-angle PDF of hitting an emissive surface via the Emissive Alias Table,
// enabling Veach Power-Heuristic MIS when a BSDF ray strikes an emissive triangle.
fn pdfEmissiveSurfaceHit(
    hitDist : f32,
    hitGeoNormal : vec3<f32>,
    rayDir : vec3<f32>,
    emissiveRadiance : vec3<f32>
) -> f32 {
    let totalPower = frame.lightPower_quality.x;
    if (totalPower <= 1e-6) {
        return 0.0;
    }
    let lum = luminance(emissiveRadiance);
    if (lum <= 1e-5) {
        return 0.0;
    }
    let cosLight = abs(dot(hitGeoNormal, -rayDir));
    if (cosLight <= 1e-4) {
        return 0.0;
    }
    // Since pmf = (area * lum) / totalPower, pdfArea = pmf / area = lum / totalPower (area cancels!)
    let pdfArea = lum / totalPower;
    return (pdfArea * hitDist * hitDist) / cosLight;
}

// Importance-samples the 2D equirectangular HDRI sky/studio dome in O(1) time via
// `hdriAliasTex` (rgba32float: prob, bitcast aliasFlatIdx, pdfSolidAngle, 0).
fn sampleHdriLight(rng : ptr<function, u32>) -> DirectLightSample {
    var out : DirectLightSample;
    out.valid = false;
    out.radiance = vec3<f32>(0.0);
    out.dir = vec3<f32>(0.0, 1.0, 0.0);
    out.dist = RAY_T_MAX;
    out.pdf = 0.0;

    let hdriW = frame.hdriDims_pad.x;
    let hdriH = frame.hdriDims_pad.y;
    if ((frame.restirConfig.x & RESTIR_FLAG_HDRI) == 0u || hdriW == 0u || hdriH == 0u || frame.tuningParams.z <= 1e-5) {
        return out;
    }

    let totalTexels = hdriW * hdriH;
    let col = min(totalTexels - 1u, u32(floor(randF32(rng) * f32(totalTexels))));
    let colCoord = vec2<i32>(i32(col % hdriW), i32(col / hdriW));
    var entry = textureLoad(hdriAliasTex, colCoord, 0);
    var chosenIdx = col;
    if (randF32(rng) >= entry.x) {
        chosenIdx = min(totalTexels - 1u, bitcast<u32>(entry.y));
        let aliasCoord = vec2<i32>(i32(chosenIdx % hdriW), i32(chosenIdx / hdriW));
        entry = textureLoad(hdriAliasTex, aliasCoord, 0);
    }

    let tx = chosenIdx % hdriW;
    let ty = chosenIdx / hdriW;
    let sub = randVec2(rng);
    let u = (f32(tx) + sub.x) / f32(hdriW);
    let v = (f32(ty) + sub.y) / f32(hdriH);

    let phi = u * TWO_PI;
    let theta = v * PI;
    let sinTheta = sin(theta);
    let dir = safeNormalize(vec3<f32>(sinTheta * cos(phi), cos(theta), sinTheta * sin(phi)));
    let rad = evaluateHdriEnv(dir);
    let pdfSolid = entry.z;

    if (pdfSolid <= 1e-7 || luminance(rad) <= 1e-6) {
        return out;
    }

    out.radiance = rad;
    out.dir = dir;
    out.dist = RAY_T_MAX;
    out.pdf = pdfSolid;
    out.valid = true;
    return out;
}

// Evaluates exact O(1) solid-angle PDF of sampling `dir` from `hdriAliasTex` for MIS.
fn pdfHdriLight(dir : vec3<f32>) -> f32 {
    let hdriW = frame.hdriDims_pad.x;
    let hdriH = frame.hdriDims_pad.y;
    if ((frame.restirConfig.x & RESTIR_FLAG_HDRI) == 0u || hdriW == 0u || hdriH == 0u || frame.tuningParams.z <= 1e-5) {
        return 0.0;
    }
    let d = safeNormalize(dir);
    let u = fract(atan2(d.z, d.x) * (0.5 * INV_PI) + 1.0);
    let v = clamp(acos(clamp(d.y, -1.0, 1.0)) * INV_PI, 0.0, 0.999999);
    let coord = vec2<i32>(
        min(i32(hdriW) - 1, i32(floor(u * f32(hdriW)))),
        min(i32(hdriH) - 1, i32(floor(v * f32(hdriH))))
    );
    return max(0.0, textureLoad(hdriAliasTex, coord, 0).z);
}

/**
 * Evaluates 1-spp direct illumination (Emissive Triangle NEE + Directional Sun)
 * for secondary path hits or Reference PT.
 */
fn evaluateDirectLighting(
    pos : vec3<f32>,
    geoN : vec3<f32>,
    shadeN : vec3<f32>,
    V : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32,
    rng : ptr<function, u32>,
    demodulate : bool
) -> vec3<f32> {
    var totalLight = vec3<f32>(0.0);
    let rayOrig = offsetRayOrigin(pos, geoN);
    let enableMs = (frame.restirConfig.x & RESTIR_FLAG_MS_GGX) != 0u;

    if (frame.sceneCounts.x > 0u) {
        let ls = sampleEmissiveTriangleLight(pos, rng);
        if (ls.valid && ls.pdf > 1e-6) {
            let NdotL = dot(shadeN, ls.dir);
            if (NdotL > 1e-4 && !traceAnyHitShadow(rayOrig, ls.dir, ls.dist - 2e-3)) {
                let sp = evalBsdfSplit(shadeN, V, ls.dir, albedo, metallic, roughness, enableMs);
                var fr = sp.diffuse + sp.specular;
                if (demodulate) {
                    fr = fr / max(mix(albedo, vec3<f32>(1.0), metallic), vec3<f32>(0.05));
                }
                totalLight += (fr * ls.radiance * NdotL) / ls.pdf;
            }
        }
    }

    if ((frame.restirConfig.x & RESTIR_FLAG_SUN_LIGHT) != 0u && frame.sunDir_intensity.w > 1e-4) {
        let sunBaseDir = safeNormalize(frame.sunDir_intensity.xyz);
        let sunBasis = buildOrthonormalBasis(sunBaseDir);
        let disk = vogelDiskSample(0u, 1u, randF32(rng) * TWO_PI) * 0.018 * sqrt(randF32(rng));
        let sunDir = safeNormalize(sunBasis * vec3<f32>(disk.x, disk.y, 1.0));
        let NdotL = dot(shadeN, sunDir);
        if (NdotL > 1e-4 && !traceAnyHitShadow(rayOrig, sunDir, RAY_T_MAX)) {
            let sp = evalBsdfSplit(shadeN, V, sunDir, albedo, metallic, roughness, enableMs);
            var fr = sp.diffuse + sp.specular;
            if (demodulate) {
                fr = fr / max(mix(albedo, vec3<f32>(1.0), metallic), vec3<f32>(0.05));
            }
            totalLight += fr * (frame.sunColor_exposure.rgb * frame.sunDir_intensity.w) * NdotL;
        }
    }

    return sanitizeRadiance(totalLight);
}

/**
 * Primary-hit Direct Illumination with Veach Power-Heuristic MIS (NEE Emissive +
 * 2D HDRI Alias Table + GGX VNDF BSDF Sampling + Sun) returning split Diffuse and
 * Specular radiance + specular hit distance for dual-channel SVGF denoising.
 */
fn evaluateDirectLightingSplitMis(
    pos : vec3<f32>,
    geoN : vec3<f32>,
    shadeN : vec3<f32>,
    V : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32,
    rng : ptr<function, u32>
) -> SplitDirectResult {
    var out : SplitDirectResult;
    out.diffuse = vec3<f32>(0.0);
    out.specular = vec3<f32>(0.0);
    out.specHitDist = 0.0;

    let rayOrig = offsetRayOrigin(pos, geoN);
    let enableMs = (frame.restirConfig.x & RESTIR_FLAG_MS_GGX) != 0u;
    let enableMis = (frame.restirConfig.x & RESTIR_FLAG_DIRECT_MIS) != 0u;
    let hasEmissives = frame.sceneCounts.x > 0u && frame.lightPower_quality.x > 1e-5;
    let hasHdri = (frame.restirConfig.x & RESTIR_FLAG_HDRI) != 0u &&
                  frame.lightPower_quality.y > 1e-5 &&
                  frame.tuningParams.z > 1e-4;

    // 1. NEE Emissive Triangle Light Sampling (weighted by Power Heuristic when Direct MIS is on)
    if (hasEmissives) {
        let ls = sampleEmissiveTriangleLight(pos, rng);
        if (ls.valid && ls.pdf > 1e-6) {
            let NdotL = dot(shadeN, ls.dir);
            if (NdotL > 1e-4 && !traceAnyHitShadow(rayOrig, ls.dir, ls.dist - 2e-3)) {
                let sp = evalBsdfSplit(shadeN, V, ls.dir, albedo, metallic, roughness, enableMs);
                var misW = 1.0;
                if (enableMis) {
                    let bsdfP = pdfBsdf(shadeN, V, ls.dir, albedo, metallic, roughness);
                    misW = powerHeuristic(ls.pdf, bsdfP);
                }
                let scale = (misW * NdotL) / ls.pdf;
                out.diffuse += sp.diffuse * ls.radiance * scale;
                out.specular += sp.specular * ls.radiance * scale;
                if (luminance(sp.specular * ls.radiance) > 1e-4) {
                    out.specHitDist = ls.dist;
                }
            }
        }
    }

    // 2. Direct BSDF Sampling for crisp glossy area-light highlights (Veach MIS complement)
    if (enableMis && hasEmissives) {
        let bsdfSample = sampleBsdf(shadeN, V, albedo, metallic, roughness, randF32(rng), randVec2(rng));
        if (bsdfSample.pdf > 1e-6) {
            let hit = traceClosestHit(rayOrig, bsdfSample.dir, RAY_T_MAX);
            if (hit.hit) {
                let surf = evaluateHitSurface(hit, bsdfSample.dir);
                if (luminance(surf.emissive) > 1e-5) {
                    let lightP = pdfEmissiveSurfaceHit(hit.t, surf.geoNormal, bsdfSample.dir, surf.emissive);
                    if (lightP > 1e-7) {
                        let misW = powerHeuristic(bsdfSample.pdf, lightP);
                        let NdotL = max(0.0, dot(shadeN, bsdfSample.dir));
                        let sp = evalBsdfSplit(shadeN, V, bsdfSample.dir, albedo, metallic, roughness, enableMs);
                        let scale = (misW * NdotL) / bsdfSample.pdf;
                        out.diffuse += sp.diffuse * surf.emissive * scale;
                        out.specular += sp.specular * surf.emissive * scale;
                        if (bsdfSample.isSpecular) {
                            out.specHitDist = hit.t;
                        }
                    }
                }
            }
        }
    }

    // 3. 2D HDRI Alias Table NEE (gives crisp direct shadows from HDRI sun/studio softboxes)
    //    Weighted with MIS against ReSTIR PT's BSDF sky escapes when HDRI is active
    if (enableMis && hasHdri) {
        let hs = sampleHdriLight(rng);
        if (hs.valid && hs.pdf > 1e-6) {
            let NdotL = dot(shadeN, hs.dir);
            if (NdotL > 1e-4 && !traceAnyHitShadow(rayOrig, hs.dir, RAY_T_MAX)) {
                let sp = evalBsdfSplit(shadeN, V, hs.dir, albedo, metallic, roughness, enableMs);
                let bsdfP = pdfBsdf(shadeN, V, hs.dir, albedo, metallic, roughness);
                let misW = powerHeuristic(hs.pdf, bsdfP);
                let scale = (misW * NdotL) / hs.pdf;
                out.diffuse += sp.diffuse * hs.radiance * scale;
                out.specular += sp.specular * hs.radiance * scale;
            }
        }
    }

    // 4. Analytic Directional Sun (soft angular disk)
    if ((frame.restirConfig.x & RESTIR_FLAG_SUN_LIGHT) != 0u && frame.sunDir_intensity.w > 1e-4) {
        let sunBaseDir = safeNormalize(frame.sunDir_intensity.xyz);
        let sunBasis = buildOrthonormalBasis(sunBaseDir);
        let disk = vogelDiskSample(0u, 1u, randF32(rng) * TWO_PI) * 0.018 * sqrt(randF32(rng));
        let sunDir = safeNormalize(sunBasis * vec3<f32>(disk.x, disk.y, 1.0));
        let NdotL = dot(shadeN, sunDir);
        if (NdotL > 1e-4 && !traceAnyHitShadow(rayOrig, sunDir, RAY_T_MAX)) {
            let sp = evalBsdfSplit(shadeN, V, sunDir, albedo, metallic, roughness, enableMs);
            let sunRad = frame.sunColor_exposure.rgb * frame.sunDir_intensity.w;
            out.diffuse += sp.diffuse * sunRad * NdotL;
            out.specular += sp.specular * sunRad * NdotL;
            if (out.specHitDist <= 0.0) {
                out.specHitDist = 100.0;
            }
        }
    }

    out.diffuse = sanitizeRadiance(out.diffuse);
    out.specular = sanitizeRadiance(out.specular);
    return out;
}
