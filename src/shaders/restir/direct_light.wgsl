// ============================================================================
// Pass 2: Split Direct Illumination (Veach Power-Heuristic MIS + 2D HDRI NEE)
//         & Progressive Ground-Truth Reference Path Tracer
// ============================================================================

#include "../lights/light_sampling.wgsl"

@group(2) @binding(0) var gbNormalRoughDepth : texture_2d<f32>;
@group(2) @binding(1) var gbAlbedoMetallic : texture_2d<f32>;
@group(2) @binding(2) var gbMotionMeta : texture_2d<f32>;
@group(2) @binding(3) var gbEmissive : texture_2d<f32>;
@group(2) @binding(4) var gbDepth : texture_depth_2d;
@group(2) @binding(5) var gbPrevNormalRoughDepth : texture_2d<f32>;
@group(2) @binding(6) var gbPrevAlbedoMetallic : texture_2d<f32>;

@group(3) @binding(0) var directDiffuseOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(1) var directSpecularOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(2) var referenceAccumPrev : texture_2d<f32>;
@group(3) @binding(3) var referenceAccumOut : texture_storage_2d<rgba32float, write>;

// Progressive unbiased multi-bounce Monte Carlo path tracer used as ground-truth
// reference (`referenceMode` / `splitReference`) to validate ReSTIR PT energy conservation.
fn traceReferencePath(
    pixel : vec2<u32>,
    res : vec2<f32>,
    rng : ptr<function, u32>
) -> vec3<f32> {
    let jitter = randVec2(rng);
    let uv = (vec2<f32>(pixel) + jitter) / res;
    let worldNear = reconstructWorldPos(uv, 0.0, frame.invViewProj);
    let worldFar = reconstructWorldPos(uv, 0.999, frame.invViewProj);
    var rayOrig = frame.cameraPos_near.xyz;
    var rayDir = safeNormalize(worldFar - worldNear);

    var radiance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    let maxBounces = clamp(frame.sceneCounts.z, 1u, 6u);

    for (var bounce : u32 = 0u; bounce <= maxBounces; bounce = bounce + 1u) {
        let hit = traceClosestHit(rayOrig, rayDir, RAY_T_MAX);
        if (!hit.hit) {
            radiance += throughput * evaluateHdriEnv(rayDir);
            break;
        }

        let surf = evaluateHitSurface(hit, rayDir);
        let V = -rayDir;

        if (bounce == 0u) {
            radiance += throughput * surf.emissive;
        }

        let direct = evaluateDirectLighting(
            surf.position,
            surf.geoNormal,
            surf.shadingNormal,
            V,
            surf.albedo,
            surf.metallic,
            surf.roughness,
            rng,
            false
        );
        radiance += throughput * direct;

        if (bounce == maxBounces) {
            break;
        }

        let bsdf = sampleBsdf(
            surf.shadingNormal,
            V,
            surf.albedo,
            surf.metallic,
            surf.roughness,
            randF32(rng),
            randVec2(rng)
        );
        if (bsdf.pdf <= 1e-6) {
            break;
        }

        throughput = throughput * bsdf.weight;

        if (bounce >= 1u) {
            let pSurvive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
            if (randF32(rng) > pSurvive) {
                break;
            }
            throughput = throughput / pSurvive;
        }

        rayOrig = offsetRayOrigin(surf.position, surf.geoNormal);
        rayDir = bsdf.dir;
    }

    return sanitizeRadiance(radiance);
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

    let coord = vec2<i32>(i32(pixel.x), i32(pixel.y));
    let res = vec2<f32>(f32(width), f32(height));
    let uv = (vec2<f32>(pixel) + 0.5) / res;
    var rng = initRng(pixel, frame.resolution_frame_accum.z, 17u);

    let flags = frame.restirConfig.x;
    let debugMode = frame.restirConfig.w;
    let isRefMode = (flags & RESTIR_FLAG_REFERENCE_MODE) != 0u;
    let splitPx = u32(clamp(frame.tuningParams.y, 0.0, 1.0) * f32(width));

    // Progressive Ground-Truth Reference Path Tracer: in Split Ref|PT mode, only trace
    // pixels left of the split boundary (saves ~50% RefPT rays with pixel-identical output).
    let wantReference = isRefMode || (debugMode == 8u && pixel.x <= splitPx + 2u);
    if (wantReference) {
        let sampleRad = traceReferencePath(pixel, res, &rng);
        let accumCount = frame.resolution_frame_accum.w;
        var accum : vec3<f32>;
        if (accumCount <= 1u) {
            accum = sampleRad;
        } else {
            let prev = textureLoad(referenceAccumPrev, coord, 0).rgb;
            let blend = 1.0 / f32(accumCount);
            accum = mix(prev, sampleRad, blend);
        }
        textureStore(referenceAccumOut, coord, vec4<f32>(accum, f32(accumCount)));
    }

    // In full Reference Mode, skip live direct lighting completely
    if (isRefMode && debugMode != 7u) {
        return;
    }

    // In Split Ref|PT mode, skip live direct lighting far left of the split guard apron
    if (debugMode == 8u && i32(pixel.x) + 48 < i32(splitPx)) {
        textureStore(directDiffuseOut, coord, vec4<f32>(0.0));
        textureStore(directSpecularOut, coord, vec4<f32>(0.0));
        return;
    }

    // BVH Traversal Heatmap debug view (debugMode == 7)
    if (debugMode == 7u) {
        let worldFar = reconstructWorldPos(uv, 0.999, frame.invViewProj);
        let rayDir = safeNormalize(worldFar - frame.cameraPos_near.xyz);
        let hit = traceClosestHit(frame.cameraPos_near.xyz, rayDir, RAY_T_MAX);
        let heat = clamp(f32(hit.nodesVisited) / 64.0, 0.0, 1.0);
        let heatColor = vec3<f32>(
            clamp(heat * 2.0, 0.0, 1.0),
            clamp(1.0 - abs(heat - 0.5) * 2.0, 0.0, 1.0),
            clamp(1.0 - heat * 2.0, 0.0, 1.0)
        );
        textureStore(directDiffuseOut, coord, vec4<f32>(heatColor, 1.0));
        textureStore(directSpecularOut, coord, vec4<f32>(0.0));
        return;
    }

    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let viewDist = gbNorm.w;
    if (viewDist <= 0.0) {
        let worldFar = reconstructWorldPos(uv, 0.999, frame.invViewProj);
        let skyDir = safeNormalize(worldFar - frame.cameraPos_near.xyz);
        textureStore(directDiffuseOut, coord, vec4<f32>(evaluateHdriEnv(skyDir), 0.0));
        textureStore(directSpecularOut, coord, vec4<f32>(0.0));
        return;
    }

    let ndcDepth = textureLoad(gbDepth, coord, 0);
    let worldPos = reconstructWorldPos(uv, ndcDepth, frame.invViewProj);
    let N = octDecode(gbNorm.xy);
    let roughness = gbNorm.z;
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    let albedo = gbAlbedo.rgb;
    let metallic = gbAlbedo.a;
    let V = safeNormalize(frame.cameraPos_near.xyz - worldPos);
    let NdotV = max(dot(N, V), 1e-4);

    let split = evaluateDirectLightingSplitMis(
        worldPos, N, N, V, albedo, metallic, roughness, &rng
    );

    // Demodulate Diffuse and Specular separately for dual-channel SVGF denoising!
    let diffDemod = sanitizeRadiance(split.diffuse / getDiffuseDemodFactor(albedo, metallic));
    let specDemod = sanitizeRadiance(split.specular / getSpecularDemodFactor(albedo, metallic, roughness, NdotV));

    textureStore(directDiffuseOut, coord, vec4<f32>(diffDemod, 1.0));
    textureStore(directSpecularOut, coord, vec4<f32>(specDemod, split.specHitDist));
}
