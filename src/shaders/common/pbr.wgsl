// ============================================================================
// Physically Based glTF 2.0 Metallic-Roughness BSDF (GGX VNDF + Lambert)
// ============================================================================

#include "./math.wgsl"

struct BsdfSample {
    dir : vec3<f32>,
    pdf : f32,
    weight : vec3<f32>,      // f_r * cosTheta / pdf
    isSpecular : bool,
};

fn fresnelSchlick(cosTheta : f32, F0 : vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cosTheta, 0.0, 1.0);
    let m2 = m * m;
    return F0 + (vec3<f32>(1.0) - F0) * (m2 * m2 * m);
}

// Trowbridge-Reitz (GGX) microfacet normal distribution function D(h).
fn ggxD(NdotH : f32, alpha : f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-7);
}

fn smithG1(NdotX : f32, alpha : f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = NdotX + sqrt(a2 + (1.0 - a2) * NdotX * NdotX);
    return (2.0 * NdotX) / max(denom, 1e-7);
}

// Smith height-correlated masking-shadowing function G2(v, l) for GGX microfacets.
fn smithG2(NdotV : f32, NdotL : f32, alpha : f32) -> f32 {
    let a2 = alpha * alpha;
    let lambdaV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    let lambdaL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return (2.0 * NdotL * NdotV) / max(lambdaV + lambdaL, 1e-7);
}

// Chooses specular vs. diffuse BSDF lobe sampling probability based on Fresnel reflectance
// vs. diffuse albedo energy so metallic surfaces focus rays into the GGX specular lobe.
fn computeSpecLobeProb(albedo : vec3<f32>, metallic : f32, NdotV : f32) -> f32 {
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    let F = fresnelSchlick(NdotV, F0);
    let specWeight = luminance(F);
    let diffWeight = luminance(albedo * (1.0 - metallic));
    let total = specWeight + diffWeight;
    if (total < 1e-6) {
        return 0.5;
    }
    return clamp(specWeight / total, 0.08, 0.95);
}

// Evaluates the combined energy-conserving glTF 2.0 Metallic-Roughness BSDF:
//   f_r(v, l) = (1 - F) * (1 - metallic) * albedo / pi + (D * G2 * F) / (4 * NdotV * NdotL)
fn evalBsdf(
    N : vec3<f32>,
    V : vec3<f32>,
    L : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32
) -> vec3<f32> {
    let NdotL = dot(N, L);
    let NdotV = dot(N, V);
    if (NdotL <= 1e-5 || NdotV <= 1e-5) {
        return vec3<f32>(0.0);
    }

    let H = safeNormalize(V + L);
    let NdotH = max(dot(N, H), 0.0);
    let VdotH = max(dot(V, H), 0.0);

    let alpha = max(0.0025, roughness * roughness);
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    let F = fresnelSchlick(VdotH, F0);
    let D = ggxD(NdotH, alpha);
    let G = smithG2(NdotV, NdotL, alpha);

    let spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-6);
    let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);
    let diff = kD * albedo * INV_PI;
    return diff + spec;
}

/**
 * Albedo-demodulated BSDF evaluation used for ReSTIR GI target PDF & denoiser
 * irradiance separation so dark surface textures preserve indirect GI sharpness.
 */
fn evalBsdfDemod(
    N : vec3<f32>,
    V : vec3<f32>,
    L : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32
) -> vec3<f32> {
    let full = evalBsdf(N, V, L, albedo, metallic, roughness);
    let demodFactor = max(mix(albedo, vec3<f32>(1.0), metallic), vec3<f32>(0.05));
    return full / demodFactor;
}

fn pdfBsdf(
    N : vec3<f32>,
    V : vec3<f32>,
    L : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32
) -> f32 {
    let NdotL = dot(N, L);
    let NdotV = dot(N, V);
    if (NdotL <= 1e-5 || NdotV <= 1e-5) {
        return 0.0;
    }

    let pSpec = computeSpecLobeProb(albedo, metallic, NdotV);
    let alpha = max(0.0025, roughness * roughness);
    let H = safeNormalize(V + L);
    let NdotH = max(dot(N, H), 0.0);

    let pdfDiff = NdotL * INV_PI;
    let pdfSpec = (ggxD(NdotH, alpha) * smithG1(NdotV, alpha)) / max(4.0 * NdotV, 1e-6);
    return (1.0 - pSpec) * pdfDiff + pSpec * pdfSpec;
}

// Eric Heitz 2018 GGX Visible Normal Distribution Function (VNDF) sampling
fn sampleGgxVndf(Ve : vec3<f32>, alpha : f32, u : vec2<f32>) -> vec3<f32> {
    let Vh = safeNormalize(vec3<f32>(alpha * Ve.x, alpha * Ve.y, Ve.z));
    let lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    let T1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-Vh.y, Vh.x, 0.0) * inverseSqrt(lensq), lensq > 1e-10);
    let T2 = cross(Vh, T1);

    let r = sqrt(clamp(u.x, 0.0, 0.999999));
    let phi = TWO_PI * u.y;
    var t1 = r * cos(phi);
    var t2 = r * sin(phi);
    let s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;

    let Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return safeNormalize(vec3<f32>(alpha * Nh.x, alpha * Nh.y, max(0.0, Nh.z)));
}

fn sampleCosineHemisphere(u : vec2<f32>) -> vec3<f32> {
    let r = sqrt(clamp(u.x, 0.0, 1.0));
    let phi = TWO_PI * u.y;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - x * x - y * y));
    return vec3<f32>(x, y, z);
}

// One-sample MIS-consistent BSDF importance sampler combining GGX VNDF specular
// and cosine-weighted Lambertian diffuse lobes.
fn sampleBsdf(
    N : vec3<f32>,
    V : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32,
    uLobe : f32,
    uDir : vec2<f32>
) -> BsdfSample {
    var result : BsdfSample;
    result.pdf = 0.0;
    result.weight = vec3<f32>(0.0);
    result.dir = N;
    result.isSpecular = false;

    let NdotV = dot(N, V);
    if (NdotV <= 1e-5) {
        return result;
    }

    let basis = buildOrthonormalBasis(N);
    let pSpec = computeSpecLobeProb(albedo, metallic, NdotV);
    let alpha = max(0.0025, roughness * roughness);

    var L : vec3<f32>;
    if (uLobe < pSpec) {
        let Vlocal = transpose(basis) * V;
        let Hlocal = sampleGgxVndf(Vlocal, alpha, uDir);
        let H = safeNormalize(basis * Hlocal);
        L = reflect(-V, H);
        result.isSpecular = true;
    } else {
        let localDir = sampleCosineHemisphere(uDir);
        L = safeNormalize(basis * localDir);
        result.isSpecular = false;
    }

    let NdotL = dot(N, L);
    if (NdotL <= 1e-5) {
        return result;
    }

    let pdf = pdfBsdf(N, V, L, albedo, metallic, roughness);
    if (pdf <= 1e-6) {
        return result;
    }

    let fr = evalBsdf(N, V, L, albedo, metallic, roughness);
    result.dir = L;
    result.pdf = pdf;
    result.weight = sanitizeRadiance((fr * NdotL) / pdf);
    return result;
}
