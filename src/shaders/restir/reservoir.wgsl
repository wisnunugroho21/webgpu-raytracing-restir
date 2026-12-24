// ============================================================================
// ReSTIR GI 48-Byte Reservoir Operations, WRS Merge & Geometry Shift Jacobian
// ============================================================================

#include "../common/types.wgsl"
#include "../common/math.wgsl"
#include "../common/pbr.wgsl"
#include "../common/rng.wgsl"

fn emptyReservoir() -> GiReservoir {
    var r : GiReservoir;
    r.samplePos = vec3<f32>(0.0);
    r.packedSampleNorm = 0u;
    r.visiblePos = vec3<f32>(0.0);
    r.packedVisNorm = 0u;
    r.packedRadiance = 0u;
    r.weightSum = 0.0;
    r.targetPdf = 0.0;
    r.M_and_age = 0u;
    return r;
}

fn getReservoirM(r : GiReservoir) -> u32 {
    return r.M_and_age & 0xffffu;
}

fn getReservoirAge(r : GiReservoir) -> u32 {
    return (r.M_and_age >> 16u) & 0xffffu;
}

fn packMAge(M : u32, age : u32) -> u32 {
    return (min(age, 65535u) << 16u) | min(M, 65535u);
}

/**
 * Evaluates target function p_hat(x_s) at visible point x_v with albedo-demodulated
 * BSDF so dark diffuse textures preserve high-quality indirect irradiance resampling.
 */
fn computeGiTargetPdf(
    visPos : vec3<f32>,
    visNorm : vec3<f32>,
    V : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32,
    samplePos : vec3<f32>,
    radiance : vec3<f32>
) -> f32 {
    let dirVec = samplePos - visPos;
    let distSq = dot(dirVec, dirVec);
    if (distSq < 1e-6) {
        return 0.0;
    }
    let L = dirVec * inverseSqrt(distSq);
    let NdotL = dot(visNorm, L);
    if (NdotL <= 1e-4) {
        return 0.0;
    }

    let frDemod = evalBsdfDemod(visNorm, V, L, albedo, metallic, roughness);
    let contrib = frDemod * radiance * NdotL;
    return max(0.0, sanitizeScalar(luminance(contrib)));
}

/**
 * Geometry shift Jacobian determinant |J_{q -> p}| converting solid-angle sample
 * density generated at neighbor q's visible point x_v^q to target pixel p's x_v^p:
 *
 *   |J_{q -> p}| = (|cos(theta_s^p)| / ||x_s - x_v^p||^2) *
 *                  (||x_s - x_v^q||^2 / |cos(theta_s^q)|)
 *
 * Returns 0.0 if the shift crosses a back-face or degenerates.
 */
fn computeGeometryJacobian(
    targetVisPos : vec3<f32>,
    sourceVisPos : vec3<f32>,
    samplePos : vec3<f32>,
    sampleNorm : vec3<f32>,
    jacobianClamp : f32
) -> f32 {
    let toTarget = targetVisPos - samplePos;
    let toSource = sourceVisPos - samplePos;
    let distSqTarget = dot(toTarget, toTarget);
    let distSqSource = dot(toSource, toSource);

    if (distSqTarget < 1e-5 || distSqSource < 1e-5) {
        return 0.0;
    }

    // Distant environment virtual samples (placed far away) have unit Jacobian
    if (distSqSource > 1e8 && distSqTarget > 1e8) {
        return 1.0;
    }

    let dirTarget = toTarget * inverseSqrt(distSqTarget);
    let dirSource = toSource * inverseSqrt(distSqSource);
    let cosTarget = dot(sampleNorm, dirTarget);
    let cosSource = dot(sampleNorm, dirSource);

    // Reject back-facing shifts so light does not wrap around corners
    if (cosTarget <= 1e-3 || cosSource <= 1e-3) {
        return 0.0;
    }

    let jacobian = (cosTarget * distSqSource) / max(cosSource * distSqTarget, 1e-6);
    if (!(jacobian == jacobian) || jacobian <= 1e-4) {
        return 0.0;
    }
    return clamp(jacobian, 1.0 / max(jacobianClamp, 1.0), max(jacobianClamp, 1.0));
}

// Weighted Reservoir Sampling (WRS) streaming update: replaces the reservoir's
// selected sample with probability `weight / dst.weightSum` (Chao / Talbot RIS).
fn updateReservoirCandidate(
    dst : ptr<function, GiReservoir>,
    cand : GiReservoir,
    weight : f32,
    newTargetPdf : f32,
    rng : ptr<function, u32>
) -> bool {
    let safeW = max(0.0, sanitizeScalar(weight));
    (*dst).weightSum += safeW;
    if (safeW > 0.0 && randF32(rng) * (*dst).weightSum < safeW) {
        (*dst).samplePos = cand.samplePos;
        (*dst).packedSampleNorm = cand.packedSampleNorm;
        (*dst).packedRadiance = cand.packedRadiance;
        (*dst).targetPdf = newTargetPdf;
        let age = getReservoirAge(cand);
        (*dst).M_and_age = packMAge(getReservoirM(*dst), age);
        return true;
    }
    return false;
}

/**
 * Computes unbiased contribution weight W = weightSum / (M * targetPdf).
 */
fn getReservoirUnbiasedWeight(r : GiReservoir) -> f32 {
    let M = f32(getReservoirM(r));
    if (M < 0.5 || r.targetPdf <= 1e-6) {
        return 0.0;
    }
    let W = r.weightSum / (M * r.targetPdf);
    return clamp(sanitizeScalar(W), 0.0, 20.0);
}
