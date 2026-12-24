// ============================================================================
// PCG32 Spatiotemporal PRNG & Blue-Noise-Style Low-Discrepancy Helpers
// ============================================================================

// 32-bit PCG hash (O'Neill) providing fast, statistically uncorrelated per-pixel PRNG states.
fn pcgHash(input : u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn initRng(pixel : vec2<u32>, frameIndex : u32, passSalt : u32) -> u32 {
    let seed = pixel.x * 1973u + pixel.y * 9277u + frameIndex * 26699u + passSalt * 374761393u;
    return pcgHash(seed);
}

fn randF32(rng : ptr<function, u32>) -> f32 {
    *rng = pcgHash(*rng);
    return f32(*rng & 0x00ffffffu) / f32(0x01000000u);
}

fn randVec2(rng : ptr<function, u32>) -> vec2<f32> {
    return vec2<f32>(randF32(rng), randF32(rng));
}

// Jorge Jimenez Interleaved Gradient Noise (IGN) used to rotate spatial Vogel disks
// with blue-noise-like high-frequency spatial distribution that SVGF easily filters out.
fn interleavedGradientNoise(pixel : vec2<f32>, frameIndex : u32) -> f32 {
    let f = f32(frameIndex & 63u);
    let p = pixel + vec2<f32>(f * 5.588238, f * 5.588238);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Generates evenly distributed sunflower-spiral disk offsets for ReSTIR spatial neighbor taps.
fn vogelDiskSample(sampleIdx : u32, sampleCount : u32, rotationPhi : f32) -> vec2<f32> {
    const GOLDEN_ANGLE : f32 = 2.39996322973;
    let r = sqrt((f32(sampleIdx) + 0.5) / f32(max(sampleCount, 1u)));
    let theta = f32(sampleIdx) * GOLDEN_ANGLE + rotationPhi;
    return vec2<f32>(cos(theta), sin(theta)) * r;
}
