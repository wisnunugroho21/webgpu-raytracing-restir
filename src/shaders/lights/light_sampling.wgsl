// ============================================================================
// O(1) Vose Alias Table Emissive Triangle Sampler + Analytic Sun Direct Light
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

    // O(1) Vose Alias Table lookup
    let uCol = randF32(rng);
    let uCoin = randF32(rng);
    let col = min(count - 1u, u32(floor(uCol * f32(count))));
    var tri = emissiveTris[col];
    if (uCoin >= tri.radiance_prob.w) {
        let aliasIdx = min(count - 1u, bitcast<u32>(tri.e2_alias.w));
        tri = emissiveTris[aliasIdx];
    }

    // Uniform point on triangle via square-root barycentric mapping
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
    // Double-sided area light falloff (abs ensures inward-pointing panels emit cleanly)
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

/**
 * Evaluates 1-spp direct illumination (Emissive Triangle NEE + Directional Sun)
 * at any surface point using early-exit `traceAnyHitShadow`.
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

    // 1. Emissive Triangle Area Light (Alias Table O(1) NEE)
    if (frame.sceneCounts.x > 0u) {
        let ls = sampleEmissiveTriangleLight(pos, rng);
        if (ls.valid && ls.pdf > 1e-6) {
            let NdotL = dot(shadeN, ls.dir);
            if (NdotL > 1e-4) {
                let occluded = traceAnyHitShadow(rayOrig, ls.dir, ls.dist - 2e-3);
                if (!occluded) {
                    let fr = select(
                        evalBsdf(shadeN, V, ls.dir, albedo, metallic, roughness),
                        evalBsdfDemod(shadeN, V, ls.dir, albedo, metallic, roughness),
                        demodulate
                    );
                    totalLight += (fr * ls.radiance * NdotL) / ls.pdf;
                }
            }
        }
    }

    // 2. Analytic Directional Sun (soft angular disk sampling)
    if ((frame.restirConfig.x & RESTIR_FLAG_SUN_LIGHT) != 0u && frame.sunDir_intensity.w > 1e-4) {
        let sunBaseDir = safeNormalize(frame.sunDir_intensity.xyz);
        let sunBasis = buildOrthonormalBasis(sunBaseDir);
        let disk = vogelDiskSample(0u, 1u, randF32(rng) * TWO_PI) * 0.018 * sqrt(randF32(rng));
        let sunDir = safeNormalize(sunBasis * vec3<f32>(disk.x, disk.y, 1.0));
        let NdotL = dot(shadeN, sunDir);
        if (NdotL > 1e-4) {
            let occluded = traceAnyHitShadow(rayOrig, sunDir, RAY_T_MAX);
            if (!occluded) {
                let fr = select(
                    evalBsdf(shadeN, V, sunDir, albedo, metallic, roughness),
                    evalBsdfDemod(shadeN, V, sunDir, albedo, metallic, roughness),
                    demodulate
                );
                totalLight += fr * (frame.sunColor_exposure.rgb * frame.sunDir_intensity.w) * NdotL;
            }
        }
    }

    return sanitizeRadiance(totalLight);
}
