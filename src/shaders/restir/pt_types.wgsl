// ============================================================================
// ReSTIR PT 64-Byte PathReservoir Helpers, Bitfield & Material Snapshot Packers
// ============================================================================

#include "../common/types.wgsl"
#include "../common/math.wgsl"

struct PrimarySurface {
    position : vec3<f32>,
    normal : vec3<f32>,
    albedo : vec3<f32>,
    metallic : f32,
    roughness : f32,
    viewDir : vec3<f32>,
    valid : bool,
};

struct ShiftResult {
    pathF : vec3<f32>,
    targetPdf : f32,
    jacobian : f32,
    valid : bool,
};

fn emptyPathReservoir() -> PathReservoir {
    var r : PathReservoir;
    r.rcVertexPos = vec3<f32>(0.0);
    r.packedRcNormal = 0u;
    r.rcPreVertexPos = vec3<f32>(0.0);
    r.initSeed = 0u;
    r.packedPathF = 0u;
    r.packedRcIrradiance = 0u;
    r.packedRcWi = 0u;
    r.packedRcMat = 0u;
    r.weightSum = 0.0;
    r.targetPdf = 0.0;
    r.rcRoughness = 1.0;
    r.M_and_flags = 0u;
    return r;
}

// Bitfield layout of PathReservoir.M_and_flags:
// [0..11]: M (0..4095) | [12..15]: rcBounce k (0..15) | [16..19]: pathLen L (0..15)
// [20..21]: rcType (0..3) | [22..30]: frame age (0..511) | [31]: isPrimarySpecular (0..1)

fn getPtM(r : PathReservoir) -> u32 {
    return r.M_and_flags & 0xfffu;
}

fn getPtRcBounce(r : PathReservoir) -> u32 {
    return (r.M_and_flags >> 12u) & 0xfu;
}

fn getPtPathLen(r : PathReservoir) -> u32 {
    return (r.M_and_flags >> 16u) & 0xfu;
}

fn getPtRcType(r : PathReservoir) -> u32 {
    return (r.M_and_flags >> 20u) & 0x3u;
}

fn getPtAge(r : PathReservoir) -> u32 {
    return (r.M_and_flags >> 22u) & 0x1ffu;
}

fn isPtPrimarySpecular(r : PathReservoir) -> bool {
    return ((r.M_and_flags >> 31u) & 1u) != 0u;
}

fn packPtFlagsEx(
    M : u32,
    rcBounce : u32,
    pathLen : u32,
    rcType : u32,
    age : u32,
    isSpec : bool
) -> u32 {
    let m = min(M, 4095u) & 0xfffu;
    let k = min(rcBounce, 15u) & 0xfu;
    let l = min(pathLen, 15u) & 0xfu;
    let t = (rcType & 0x3u);
    let a = min(age, 511u) & 0x1ffu;
    let s = select(0u, 1u, isSpec);
    return (s << 31u) | (a << 22u) | (t << 20u) | (l << 16u) | (k << 12u) | m;
}

fn packPtFlags(M : u32, rcBounce : u32, pathLen : u32, rcType : u32, age : u32) -> u32 {
    return packPtFlagsEx(M, rcBounce, pathLen, rcType, age, false);
}

fn setPtMAge(r : ptr<function, PathReservoir>, M : u32, age : u32) {
    let k = getPtRcBounce(*r);
    let l = getPtPathLen(*r);
    let t = getPtRcType(*r);
    let s = isPtPrimarySpecular(*r);
    (*r).M_and_flags = packPtFlagsEx(M, k, l, t, age, s);
}

// Packs linear albedo RGB + metallic into unorm8x4 so BSDF re-evaluation at x_k
// runs purely in registers without texture/buffer indirections.
fn packMaterialSnapshot(albedo : vec3<f32>, metallic : f32) -> u32 {
    let c = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    let m = clamp(metallic, 0.0, 1.0);
    let r = u32(round(c.r * 255.0)) & 0xffu;
    let g = u32(round(c.g * 255.0)) & 0xffu;
    let b = u32(round(c.b * 255.0)) & 0xffu;
    let a = u32(round(m * 255.0)) & 0xffu;
    return (a << 24u) | (b << 16u) | (g << 8u) | r;
}

fn unpackMaterialSnapshot(packed : u32) -> vec4<f32> {
    let r = f32(packed & 0xffu) / 255.0;
    let g = f32((packed >> 8u) & 0xffu) / 255.0;
    let b = f32((packed >> 16u) & 0xffu) / 255.0;
    let m = f32((packed >> 24u) & 0xffu) / 255.0;
    return vec4<f32>(r, g, b, m);
}

fn getDemodFactor(albedo : vec3<f32>, metallic : f32) -> vec3<f32> {
    return max(mix(albedo, vec3<f32>(1.0), metallic), vec3<f32>(0.05));
}
