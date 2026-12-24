// ============================================================================
// Pass 3: ReSTIR GI Initial Candidate Generation (1-Bounce BSDF + NEE at x_s)
// ============================================================================

#include "../lights/light_sampling.wgsl"
#include "./reservoir.wgsl"

@group(2) @binding(0) var gbNormalRoughDepth : texture_2d<f32>;
@group(2) @binding(1) var gbAlbedoMetallic : texture_2d<f32>;
@group(2) @binding(2) var gbMotionMeta : texture_2d<f32>;
@group(2) @binding(3) var gbEmissive : texture_2d<f32>;
@group(2) @binding(4) var gbDepth : texture_depth_2d;
@group(2) @binding(5) var gbPrevNormalRoughDepth : texture_2d<f32>;

@group(3) @binding(0) var<storage, read_write> outReservoirs : array<GiReservoir>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pixelIdx = gid.y * width + gid.x;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);

    var r = emptyReservoir();
    if (gbNorm.w <= 0.0) {
        outReservoirs[pixelIdx] = r;
        return;
    }

    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(width), f32(height));
    let ndcDepth = textureLoad(gbDepth, coord, 0);
    let visPos = reconstructWorldPos(uv, ndcDepth, frame.invViewProj);
    let visNorm = octDecode(gbNorm.xy);
    let roughness = gbNorm.z;

    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    let albedo = gbAlbedo.rgb;
    let metallic = gbAlbedo.a;
    let V = safeNormalize(frame.cameraPos_near.xyz - visPos);

    r.visiblePos = visPos;
    r.packedVisNorm = packOctNormal(visNorm);

    var rng = initRng(gid.xy, frame.resolution_frame_accum.z, 101u);

    // Sample 1st indirect bounce direction from visible surface x_v
    let bsdf = sampleBsdf(
        visNorm,
        V,
        albedo,
        metallic,
        roughness,
        randF32(&rng),
        randVec2(&rng)
    );

    if (bsdf.pdf <= 1e-6) {
        r.M_and_age = packMAge(1u, 0u);
        outReservoirs[pixelIdx] = r;
        return;
    }

    let rayOrig = offsetRayOrigin(visPos, visNorm);
    let hit = traceClosestHit(rayOrig, bsdf.dir, RAY_T_MAX);

    var samplePos : vec3<f32>;
    var sampleNorm : vec3<f32>;
    var outgoingRad : vec3<f32>;

    if (!hit.hit) {
        // Distant HDRI environment sample placed at virtual infinity sphere
        samplePos = visPos + bsdf.dir * 1e5;
        sampleNorm = -bsdf.dir;
        outgoingRad = evaluateHdriEnv(bsdf.dir);
    } else {
        let surf = evaluateHitSurface(hit, bsdf.dir);
        samplePos = surf.position;
        sampleNorm = surf.shadingNormal;

        // Regularize secondary roughness to prevent glossy-to-glossy caustic fireflies
        let regRoughness = max(surf.roughness, 0.18);
        let Vs = -bsdf.dir;

        // Direct illumination at secondary hit point x_s
        var lo = evaluateDirectLighting(
            surf.position,
            surf.geoNormal,
            surf.shadingNormal,
            Vs,
            surf.albedo,
            surf.metallic,
            regRoughness,
            &rng,
            false
        );

        // Optional 2nd indirect bounce for rich multi-bounce color bleeding
        if ((frame.restirConfig.x & RESTIR_FLAG_MULTI_BOUNCE) != 0u && frame.sceneCounts.z >= 2u) {
            let bounce2 = sampleBsdf(
                surf.shadingNormal,
                Vs,
                surf.albedo,
                surf.metallic,
                regRoughness,
                randF32(&rng),
                randVec2(&rng)
            );
            if (bounce2.pdf > 1e-6) {
                let hit2 = traceClosestHit(offsetRayOrigin(surf.position, surf.geoNormal), bounce2.dir, RAY_T_MAX);
                if (!hit2.hit) {
                    lo += bounce2.weight * evaluateHdriEnv(bounce2.dir);
                } else {
                    let surf2 = evaluateHitSurface(hit2, bounce2.dir);
                    let direct2 = evaluateDirectLighting(
                        surf2.position,
                        surf2.geoNormal,
                        surf2.shadingNormal,
                        -bounce2.dir,
                        surf2.albedo,
                        surf2.metallic,
                        max(surf2.roughness, 0.25),
                        &rng,
                        false
                    );
                    lo += bounce2.weight * (surf2.emissive + direct2);
                }
            }
        }

        outgoingRad = sanitizeRadiance(lo);
    }

    let targetPdf = computeGiTargetPdf(
        visPos,
        visNorm,
        V,
        albedo,
        metallic,
        roughness,
        samplePos,
        outgoingRad
    );

    // Initialize 1-sample RIS reservoir: w_init = p_hat(x_s) / p_bsdf(omega_i)
    r.samplePos = samplePos;
    r.packedSampleNorm = packOctNormal(sampleNorm);
    r.packedRadiance = packRgb9e5(outgoingRad);
    r.targetPdf = targetPdf;
    r.weightSum = select(0.0, targetPdf / bsdf.pdf, targetPdf > 1e-6);
    r.M_and_age = packMAge(1u, 0u);

    outReservoirs[pixelIdx] = r;
}
