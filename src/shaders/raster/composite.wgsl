// ============================================================================
// Pass 9: Bloom Composite, AgX / ACES Tone Mapping, 1-LSB Dithering & Debug Views
// ============================================================================

#include "../common/types.wgsl"
#include "../common/math.wgsl"
#include "../common/rng.wgsl"

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(0) @binding(1) var linearSampler : sampler;
@group(0) @binding(2) var nearestSampler : sampler;

@group(1) @binding(0) var gbNormalRoughDepth : texture_2d<f32>;
@group(1) @binding(1) var gbAlbedoMetallic : texture_2d<f32>;
@group(1) @binding(2) var gbMotionMeta : texture_2d<f32>;
@group(1) @binding(3) var gbEmissive : texture_2d<f32>;
@group(1) @binding(4) var gbDepth : texture_depth_2d;
@group(1) @binding(5) var gbPrevNormalRoughDepth : texture_2d<f32>;
@group(1) @binding(6) var gbPrevAlbedoMetallic : texture_2d<f32>;

@group(2) @binding(0) var taaHdrTex : texture_2d<f32>;
@group(2) @binding(1) var bloomTex : texture_2d<f32>;
@group(2) @binding(2) var directDiffDebugTex : texture_2d<f32>;
@group(2) @binding(3) var referenceAccumTex : texture_2d<f32>;

struct FullscreenOut {
    @builtin(position) pos : vec4<f32>,
    @location(0) uv : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> FullscreenOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out : FullscreenOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

// ACES Filmic approximation (Krzysztof Narkowicz)
fn tonemapAces(x : vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// AgX Minimal Filmic approximation (Troy Sobotka / Benjamin Wrensch)
fn agxDefaultContrastApprox(x : vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn tonemapAgx(val : vec3<f32>) -> vec3<f32> {
    let agxMat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
    );
    let agxMatInv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
    );

    var c = agxMat * max(val, vec3<f32>(1e-6));
    c = clamp(log2(c), vec3<f32>(-12.47393), vec3<f32>(4.026069));
    c = (c - vec3<f32>(-12.47393)) / (4.026069 - (-12.47393));
    c = agxDefaultContrastApprox(c);
    c = agxMatInv * c;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Applies exposure, filmic tone mapping, sRGB gamma, and 1-LSB triangular IGN dithering
// to eliminate 8-bit Mach-band color stepping on smooth wall gradients.
fn applyTonemapAndDither(hdrColor : vec3<f32>, pixelPos : vec2<f32>) -> vec3<f32> {
    let exposure = exp2(frame.sunColor_exposure.w);
    let exposed = max(hdrColor * exposure, vec3<f32>(0.0));
    let mapped = select(tonemapAgx(exposed), tonemapAces(exposed), frame.tuningParams.w > 0.5);
    let gamma = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));

    let f = frame.resolution_frame_accum.z;
    let n1 = interleavedGradientNoise(pixelPos, f);
    let n2 = interleavedGradientNoise(pixelPos + vec2<f32>(17.0, 31.0), f);
    let dither = (n1 - n2) / 255.0;
    return clamp(gamma + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in : FullscreenOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(floor(in.pos.xy));
    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let gbAlbedo = textureLoad(gbAlbedoMetallic, coord, 0);
    let gbMotion = textureLoad(gbMotionMeta, coord, 0);

    // Sample bloom outside non-uniform branches for WGSL fragment uniformity compliance
    let bloomSample = textureSample(bloomTex, linearSampler, in.uv).rgb;

    let debugMode = frame.restirConfig.w;
    let flags = frame.restirConfig.x;
    let isHit = gbNorm.w > 0.0;

    // G-Buffer & Diagnostic Debug Modes (no tonemap distortion)
    if (debugMode == 3u) {
        return vec4<f32>(pow(gbAlbedo.rgb, vec3<f32>(1.0 / 2.2)), 1.0);
    }
    if (debugMode == 4u) {
        let N = select(vec3<f32>(0.0), octDecode(gbNorm.xy) * 0.5 + 0.5, isHit);
        return vec4<f32>(N, 1.0);
    }
    if (debugMode == 5u) {
        return vec4<f32>(gbNorm.z, gbAlbedo.a, 0.0, 1.0);
    }
    if (debugMode == 6u) {
        let m = abs(gbMotion.xy) * 40.0;
        return vec4<f32>(m.x, m.y, 0.0, 1.0);
    }
    if (debugMode == 7u) {
        let heat = textureLoad(directDiffDebugTex, coord, 0).rgb;
        return vec4<f32>(heat, 1.0);
    }

    var restirHdr = sanitizeRadiance(textureLoad(taaHdrTex, coord, 0).rgb);
    if ((flags & RESTIR_FLAG_BLOOM) != 0u && debugMode == 0u) {
        let bloomStrength = clamp(frame.lightPower_quality.z, 0.0, 0.35);
        restirHdr = mix(restirHdr, sanitizeRadiance(bloomSample), bloomStrength);
    }

    var hdrColor : vec3<f32>;
    if ((flags & RESTIR_FLAG_REFERENCE_MODE) != 0u && debugMode != 8u) {
        hdrColor = textureLoad(referenceAccumTex, coord, 0).rgb;
    } else if (debugMode == 8u) {
        let splitX = frame.tuningParams.y;
        if (abs(in.uv.x - splitX) < 0.0018) {
            return vec4<f32>(0.25, 0.85, 1.0, 1.0);
        }
        let refFull = textureLoad(referenceAccumTex, coord, 0).rgb;
        hdrColor = select(restirHdr, refFull, in.uv.x < splitX);
    } else {
        hdrColor = restirHdr;
    }

    return vec4<f32>(applyTonemapAndDither(hdrColor, in.pos.xy), 1.0);
}
