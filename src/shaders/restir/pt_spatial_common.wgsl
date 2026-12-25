// ============================================================================
// Shared Spatial Pass Bindings, Surface Loader & Split Diffuse/Specular Output
// Included by both `pt_spatial_fast.wgsl` (k == 2) and `pt_spatial_heavy.wgsl`.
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
