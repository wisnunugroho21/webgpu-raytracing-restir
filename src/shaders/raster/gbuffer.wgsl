// ============================================================================
// Pass 1: Hardware-Rasterized Hybrid G-Buffer + Motion Vectors
// ============================================================================

#include "../common/bindings.wgsl"
#include "../common/pbr.wgsl"

// Fragment-only hardware anisotropic texture lookup (uses screen-space quad derivatives
// across full GPU mip chains with maxAnisotropy = 16 for crisp oblique surfaces).
fn sampleSceneTextureAniso(packedHandle : u32, uv : vec2<f32>) -> vec4<f32> {
    let tier = packedHandle >> 16u;
    let layer = i32(packedHandle & 0xffffu);
    // Compute derivatives outside divergent branches via uniform-safe fallback sampling
    let s0 = textureSample(sceneTexTier0, linearSampler, uv, select(0, layer, tier == 0u));
    let s1 = textureSample(sceneTexTier1, linearSampler, uv, select(0, layer, tier == 1u));
    let s2 = textureSample(sceneTexTier2, linearSampler, uv, select(0, layer, tier == 2u));
    if (packedHandle == TEXTURE_HANDLE_NONE) {
        return vec4<f32>(1.0);
    }
    if (tier == 0u) { return s0; }
    if (tier == 1u) { return s1; }
    if (tier == 2u) { return s2; }
    return vec4<f32>(1.0);
}

struct VertexInput {
    @location(0) pos_uvX : vec4<f32>,
    @location(1) norm_uvY : vec4<f32>,
    @location(2) tangent : vec4<f32>,
    @builtin(instance_index) instanceSlot : u32,
};

struct VertexOutput {
    @builtin(position) clipPos : vec4<f32>,
    @location(0) worldPos : vec3<f32>,
    @location(1) worldNormal : vec3<f32>,
    @location(2) worldTangent : vec4<f32>,
    @location(3) uv : vec2<f32>,
    @location(4) currUnjitteredClip : vec4<f32>,
    @location(5) prevClip : vec4<f32>,
    @location(6) @interpolate(flat) materialId : u32,
    @location(7) @interpolate(flat) instanceId : u32,
};

struct GBufferOutput {
    @location(0) normalRoughDepth : vec4<f32>, // xy = octNormal, z = roughness, w = linearViewDist
    @location(1) albedoMetallic : vec4<f32>,   // rgb = linearAlbedo, a = metallic
    @location(2) motionMeta : vec4<f32>,       // xy = currUV - prevUV, z = depthGrad, w = instanceId
    @location(3) emissive : vec4<f32>,         // rgb = emissive radiance, a = 1.0 (valid hit)
};

@vertex
fn vs_main(in : VertexInput) -> VertexOutput {
    let inst = instances[in.instanceSlot];
    let localPos = vec4<f32>(in.pos_uvX.xyz, 1.0);
    let worldPos4 = inst.objectToWorld * localPos;
    let prevWorldPos4 = inst.prevObjectToWorld * localPos;

    let normalMat = transpose(mat3x3<f32>(
        inst.worldToObject[0].xyz,
        inst.worldToObject[1].xyz,
        inst.worldToObject[2].xyz
    ));

    var out : VertexOutput;
    out.clipPos = frame.viewProj * worldPos4;
    out.worldPos = worldPos4.xyz;
    out.worldNormal = safeNormalize(normalMat * in.norm_uvY.xyz);
    out.worldTangent = vec4<f32>(
        safeNormalize((inst.objectToWorld * vec4<f32>(in.tangent.xyz, 0.0)).xyz),
        in.tangent.w
    );
    out.uv = vec2<f32>(in.pos_uvX.w, in.norm_uvY.w);
    out.currUnjitteredClip = frame.unjitteredViewProj * worldPos4;
    out.prevClip = frame.prevViewProj * prevWorldPos4;
    out.materialId = inst.materialId;
    out.instanceId = inst.instanceId;
    return out;
}

@fragment
fn fs_main(in : VertexOutput) -> GBufferOutput {
    let mat = materials[in.materialId];
    let flags = bitcast<u32>(mat.roughness_ior_alphaCut_flags.w);

    // Sample all 4 texture slots in uniform control flow BEFORE any alpha-mask discard
    let baseSample = sampleSceneTextureAniso(mat.texHandles.x, in.uv);
    let mrSample = sampleSceneTextureAniso(mat.texHandles.y, in.uv);
    let normSample = sampleSceneTextureAniso(mat.texHandles.z, in.uv);
    let emSample = sampleSceneTextureAniso(mat.texHandles.w, in.uv);

    var baseColor = mat.baseColorFactor;
    if (mat.texHandles.x != TEXTURE_HANDLE_NONE) {
        baseColor = vec4<f32>(baseColor.rgb * srgbToLinear(baseSample.rgb), baseColor.a * baseSample.a);
    }

    if ((flags & MATERIAL_FLAG_ALPHA_MASK) != 0u && baseColor.a < mat.roughness_ior_alphaCut_flags.z) {
        discard;
    }

    var metallic = mat.emissiveFactor_metallic.w;
    var roughness = mat.roughness_ior_alphaCut_flags.x;
    if (mat.texHandles.y != TEXTURE_HANDLE_NONE) {
        roughness = roughness * mrSample.g;
        metallic = metallic * mrSample.b;
    }
    roughness = clamp(roughness, 0.04, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);

    var emissive = mat.emissiveFactor_metallic.xyz;
    if (mat.texHandles.w != TEXTURE_HANDLE_NONE) {
        emissive = emissive * srgbToLinear(emSample.rgb);
    }

    // Orient shading normal toward the camera and smoothly clamp grazing silhouettes
    let viewVec = safeNormalize(frame.cameraPos_near.xyz - in.worldPos);
    var N = safeNormalize(in.worldNormal);
    if (dot(N, viewVec) < 0.0) {
        N = -N;
    }
    let geoN = N;

    if (mat.texHandles.z != TEXTURE_HANDLE_NONE) {
        let T = safeNormalize(in.worldTangent.xyz - N * dot(N, in.worldTangent.xyz));
        let B = cross(N, T) * in.worldTangent.w;
        let mapN = normSample.xyz * 2.0 - 1.0;
        N = safeNormalize(T * mapN.x + B * mapN.y + N * mapN.z);
    }
    N = sanitizeGrazingNormal(N, geoN, viewVec);

    // Compute unjittered screen-space velocity (`currUV - prevUV`) for temporal reprojection
    // in both ReSTIR PT Temporal Reuse and SVGF Temporal Accumulation.
    let currNdc = in.currUnjitteredClip.xy / max(abs(in.currUnjitteredClip.w), 1e-6);
    let prevNdc = in.prevClip.xy / max(abs(in.prevClip.w), 1e-6);
    let currUv = vec2<f32>(currNdc.x * 0.5 + 0.5, 0.5 - currNdc.y * 0.5);
    let prevUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
    let motion = currUv - prevUv;

    let viewDist = length(in.worldPos - frame.cameraPos_near.xyz);
    let depthGrad = max(abs(dpdx(viewDist)), abs(dpdy(viewDist)));

    var out : GBufferOutput;
    out.normalRoughDepth = vec4<f32>(octEncode(N), roughness, viewDist);
    out.albedoMetallic = vec4<f32>(clamp(baseColor.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), metallic);
    out.motionMeta = vec4<f32>(motion, depthGrad, f32(in.instanceId + 1u));
    out.emissive = vec4<f32>(emissive, 1.0);
    return out;
}
