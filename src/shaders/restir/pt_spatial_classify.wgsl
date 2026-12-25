// ============================================================================
// Pass 5A: ReSTIR PT Wavefront Spatial Classifier & Indirect Args Builder
// Provably partitions pixels into:
//   - fastQueueTex (r32uint): k == 2 reconnection-only center & neighbors (~85-92%)
//   - heavyQueueTex (r32uint): k > 2 prefix-replay or PURE_REPLAY glossy warps (~8-15%)
// Sky / skipped pixels write empty outputs directly. Uses 0 scene buffers (3 storage total).
// ============================================================================

#include "../common/rng.wgsl"
#include "./pt_types.wgsl"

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

struct SpatialPassUniforms {
    passIndex : u32,
    isFinalPass : u32,
    radiusPx : u32,
    tapCount : u32,
};

struct SpatialIndirectArgs {
    fastWgX : u32,
    fastWgY : u32,
    fastWgZ : u32,
    fastCount : atomic<u32>,
    heavyWgX : u32,
    heavyWgY : u32,
    heavyWgZ : u32,
    heavyCount : atomic<u32>,
};

@group(2) @binding(0) var<storage, read> inReservoirs : array<PathReservoir>;
@group(2) @binding(1) var<storage, read_write> outReservoirs : array<PathReservoir>;
@group(2) @binding(2) var<storage, read_write> indirectArgs : SpatialIndirectArgs;
@group(2) @binding(3) var fastQueueTex : texture_storage_2d<r32uint, write>;
@group(2) @binding(4) var heavyQueueTex : texture_storage_2d<r32uint, write>;
@group(2) @binding(5) var indirectDiffuseOut : texture_storage_2d<rgba16float, write>;
@group(2) @binding(6) var indirectSpecularOut : texture_storage_2d<rgba16float, write>;
@group(2) @binding(7) var<uniform> spatialCfg : SpatialPassUniforms;

fn isK2ReconnectionOnly(r : PathReservoir) -> bool {
    let rcType = getPtRcType(r);
    if (rcType == RC_TYPE_INVALID) {
        return true;
    }
    return rcType != RC_TYPE_PURE_REPLAY && getPtRcBounce(r) == 2u;
}

@compute @workgroup_size(1, 1, 1)
fn resetArgs() {
    indirectArgs.fastWgX = 0u;
    indirectArgs.fastWgY = 1u;
    indirectArgs.fastWgZ = 1u;
    atomicStore(&indirectArgs.fastCount, 0u);
    indirectArgs.heavyWgX = 0u;
    indirectArgs.heavyWgY = 1u;
    indirectArgs.heavyWgZ = 1u;
    atomicStore(&indirectArgs.heavyCount, 0u);
}

@compute @workgroup_size(8, 4, 1)
fn classifyMain(
    @builtin(workgroup_id) wgId : vec3<u32>,
    @builtin(local_invocation_index) localIdx : u32
) {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    let pixel = wgId.xy * vec2<u32>(8u, 4u) + mortonTile8x4(localIdx);
    if (pixel.x >= width || pixel.y >= height) {
        return;
    }

    let pixelIdx = pixel.y * width + pixel.x;
    let coord = vec2<i32>(i32(pixel.x), i32(pixel.y));

    let flags = frame.restirConfig.x;
    let debugMode = frame.restirConfig.w;
    var skipPixel = (flags & RESTIR_FLAG_REFERENCE_MODE) != 0u;
    if (!skipPixel && debugMode == 8u) {
        let splitPx = i32(clamp(frame.tuningParams.y, 0.0, 1.0) * f32(width));
        if (i32(pixel.x) + 48 < splitPx) {
            skipPixel = true;
        }
    }

    let gbNorm = textureLoad(gbNormalRoughDepth, coord, 0);
    let currDepth = gbNorm.w;
    if (skipPixel || currDepth <= 0.0) {
        outReservoirs[pixelIdx] = emptyPathReservoir();
        if (spatialCfg.isFinalPass != 0u) {
            textureStore(indirectDiffuseOut, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
            textureStore(indirectSpecularOut, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        }
        return;
    }

    let centerR = inReservoirs[pixelIdx];
    let enableSpatial = (flags & RESTIR_FLAG_SPATIAL) != 0u;
    let taps = min(spatialCfg.tapCount, 8u);

    var isFast = true;
    if (enableSpatial && taps > 0u) {
        if (!isK2ReconnectionOnly(centerR)) {
            isFast = false;
        } else {
            let currN = octDecode(gbNorm.xy);
            let currRough = gbNorm.z;
            let centerM = max(1u, getPtM(centerR));
            let rotPhi = interleavedGradientNoise(
                vec2<f32>(pixel),
                frame.resolution_frame_accum.z + spatialCfg.passIndex * 23u
            ) * TWO_PI;
            let radiusScale = select(1.0, 0.65, centerM >= 16u);
            let radius = f32(max(4u, spatialCfg.radiusPx)) * radiusScale;

            for (var k : u32 = 0u; k < taps; k = k + 1u) {
                let offset = vogelDiskSample(k, taps, rotPhi) * radius;
                let nCoord = coord + vec2<i32>(round(offset));
                if (nCoord.x < 0 || nCoord.x >= i32(width) || nCoord.y < 0 || nCoord.y >= i32(height)) {
                    continue;
                }
                if (nCoord.x == coord.x && nCoord.y == coord.y) {
                    continue;
                }
                let nGb = textureLoad(gbNormalRoughDepth, nCoord, 0);
                if (nGb.w <= 0.0) {
                    continue;
                }
                let relDepth = abs(currDepth - nGb.w) / max(currDepth, 1e-4);
                let nNorm = octDecode(nGb.xy);
                if (relDepth > 0.10 || dot(currN, nNorm) < 0.85 || abs(currRough - nGb.z) > 0.25) {
                    continue;
                }
                let nIdx = u32(nCoord.y) * width + u32(nCoord.x);
                let neighR = inReservoirs[nIdx];
                if (getPtM(neighR) > 0u && !isK2ReconnectionOnly(neighR)) {
                    isFast = false;
                    break;
                }
            }
        }
    }

    let packedCoord = (pixel.y << 16u) | pixel.x;
    if (isFast) {
        let slot = atomicAdd(&indirectArgs.fastCount, 1u);
        let qCoord = vec2<i32>(i32(slot % width), i32(slot / width));
        textureStore(fastQueueTex, qCoord, vec4<u32>(packedCoord, 0u, 0u, 0u));
    } else {
        let slot = atomicAdd(&indirectArgs.heavyCount, 1u);
        let qCoord = vec2<i32>(i32(slot % width), i32(slot / width));
        textureStore(heavyQueueTex, qCoord, vec4<u32>(packedCoord, 0u, 0u, 0u));
    }
}

@compute @workgroup_size(1, 1, 1)
fn finalizeArgs() {
    let width = frame.resolution_frame_accum.x;
    let height = frame.resolution_frame_accum.y;
    let totalPixels = width * height;

    let fastCount = atomicLoad(&indirectArgs.fastCount);
    let fastWgX = (fastCount + 31u) / 32u;
    indirectArgs.fastWgX = fastWgX;
    let fastEnd = min(totalPixels, fastWgX * 32u);
    for (var i : u32 = fastCount; i < fastEnd; i = i + 1u) {
        textureStore(
            fastQueueTex,
            vec2<i32>(i32(i % width), i32(i / width)),
            vec4<u32>(0xffffffffu, 0u, 0u, 0u)
        );
    }

    let heavyCount = atomicLoad(&indirectArgs.heavyCount);
    let heavyWgX = (heavyCount + 31u) / 32u;
    indirectArgs.heavyWgX = heavyWgX;
    let heavyEnd = min(totalPixels, heavyWgX * 32u);
    for (var i : u32 = heavyCount; i < heavyEnd; i = i + 1u) {
        textureStore(
            heavyQueueTex,
            vec2<i32>(i32(i % width), i32(i / width)),
            vec4<u32>(0xffffffffu, 0u, 0u, 0u)
        );
    }
}
