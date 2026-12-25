// ============================================================================
// Math, Octahedral Encoding, RGB9E5 Packing & Ray Offset Helpers
// ============================================================================

const PI : f32 = 3.14159265359;
const TWO_PI : f32 = 6.28318530718;
const INV_PI : f32 = 0.31830988618;
const EPSILON : f32 = 1e-6;
const RAY_T_MAX : f32 = 1e20;

// Rec. 709 relative luminance used as the scalar ReSTIR PT target function p_hat
// and for SVGF temporal variance estimation.
fn luminance(c : vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn safeNormalize(v : vec3<f32>) -> vec3<f32> {
    let lenSq = dot(v, v);
    if (lenSq < 1e-12) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return v * inverseSqrt(lenSq);
}

fn sanitizeScalar(x : f32) -> f32 {
    if (!(x == x) || abs(x) > 1e12) {
        return 0.0;
    }
    return x;
}

// Guards temporal and spatial reuse buffers against NaN/Inf fireflies: a single
// invalid pixel would otherwise spread across neighboring pixels via spatial reuse.
fn sanitizeRadiance(c : vec3<f32>) -> vec3<f32> {
    let r = max(0.0, sanitizeScalar(c.x));
    let g = max(0.0, sanitizeScalar(c.y));
    let b = max(0.0, sanitizeScalar(c.z));
    return min(vec3<f32>(r, g, b), vec3<f32>(500.0));
}

// Duff et al. (2017) branchless Pixar orthonormal basis construction from a unit normal `n`.
fn buildOrthonormalBasis(n : vec3<f32>) -> mat3x3<f32> {
    let signZ = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (signZ + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + signZ * n.x * n.x * a, signZ * b, -signZ * n.x);
    let bt = vec3<f32>(b, signZ + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn signNotZero2(v : vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0)
    );
}

// Octahedral unit-vector projection onto [-1, 1]^2 (Cigolle et al., 2014): folds the
// negative-Z hemisphere onto the corners of the square for uniform angular precision.
fn octEncode(n : vec3<f32>) -> vec2<f32> {
    let invL1 = 1.0 / (abs(n.x) + abs(n.y) + abs(n.z) + 1e-12);
    var p = n.xy * invL1;
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * signNotZero2(p);
    }
    return p;
}

fn octDecode(e : vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let wrapped = (1.0 - abs(v.yx)) * signNotZero2(v.xy);
        v.x = wrapped.x;
        v.y = wrapped.y;
    }
    return safeNormalize(v);
}

fn packOctNormal(n : vec3<f32>) -> u32 {
    let o = clamp(octEncode(n), vec2<f32>(-1.0), vec2<f32>(1.0));
    let sx = u32(i32(round(o.x * 32767.0))) & 0xffffu;
    let sy = u32(i32(round(o.y * 32767.0))) & 0xffffu;
    return (sy << 16u) | sx;
}

fn unpackOctNormal(packed : u32) -> vec3<f32> {
    let rawX = (i32(packed) << 16) >> 16;
    let rawY = i32(packed) >> 16;
    let o = clamp(vec2<f32>(f32(rawX), f32(rawY)) / 32767.0, vec2<f32>(-1.0), vec2<f32>(1.0));
    return octDecode(o);
}

fn packRgb9e5(color : vec3<f32>) -> u32 {
    let c = clamp(sanitizeRadiance(color), vec3<f32>(0.0), vec3<f32>(65408.0));
    let maxCh = max(c.r, max(c.g, c.b));
    if (maxCh < 1e-7) {
        return 0u;
    }
    let expShared = clamp(i32(floor(log2(maxCh))) + 16, 0, 31);
    let denom = exp2(f32(expShared - 15 - 9));
    let mr = min(511u, u32(floor(c.r / denom + 0.5)));
    let mg = min(511u, u32(floor(c.g / denom + 0.5)));
    let mb = min(511u, u32(floor(c.b / denom + 0.5)));
    return (u32(expShared) << 27u) | (mb << 18u) | (mg << 9u) | mr;
}

fn unpackRgb9e5(packed : u32) -> vec3<f32> {
    let expShared = i32((packed >> 27u) & 0x1fu);
    let mr = f32(packed & 0x1ffu);
    let mg = f32((packed >> 9u) & 0x1ffu);
    let mb = f32((packed >> 18u) & 0x1ffu);
    let scale = exp2(f32(expShared - 15 - 9));
    return vec3<f32>(mr, mg, mb) * scale;
}

// Scale-adaptive normal offset to prevent ray self-intersection (shadow acne) at
// both millimeter-scale closeups and large world coordinates.
fn offsetRayOrigin(pos : vec3<f32>, geoNormal : vec3<f32>) -> vec3<f32> {
    let scale = max(1e-4, 5e-4 * max(1.0, length(pos)));
    return pos + geoNormal * scale;
}

// Unprojects a screen-space UV + WebGPU [0, 1] NDC depth back into world space.
fn reconstructWorldPos(uv : vec2<f32>, ndcDepth : f32, invViewProj : mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, ndcDepth, 1.0);
    let worldH = invViewProj * ndc;
    return worldH.xyz / max(abs(worldH.w), 1e-6) * select(-1.0, 1.0, worldH.w >= 0.0);
}

fn srgbToLinear(c : vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// 2D Morton Z-order pixel mapping inside an (8, 4, 1) 32-thread workgroup:
// packs threads 0..15 into the left 4x4 tile and 16..31 into the right 4x4 tile
// so SIMD16/32 subgroups trace spatially coherent rays with higher L1 cache hit rates.
fn mortonTile8x4(localIdx : u32) -> vec2<u32> {
    let quad = localIdx >> 4u;
    let sub = localIdx & 15u;
    let x = ((sub & 1u) | ((sub & 4u) >> 1u)) + (quad << 2u);
    let y = ((sub & 2u) >> 1u) | ((sub & 8u) >> 2u);
    return vec2<u32>(x, y);
}

// Exact x^64 via 6 squarings, avoiding expensive transcendental SFU pow() in À-Trous loops.
fn pow64Fast(x : f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let x16 = x8 * x8;
    let x32 = x16 * x16;
    return x32 * x32;
}
