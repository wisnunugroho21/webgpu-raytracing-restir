// ============================================================================
// Dimension-Strided Deterministic PRNG for ReSTIR PT Random Replay
// Ensures bounce `b` consumes the exact same random floats in source and
// shifted paths regardless of NEE or Russian Roulette branches.
// ============================================================================

#include "../common/rng.wgsl"

const RNG_DIM_BSDF_LOBE : u32 = 0u;
const RNG_DIM_BSDF_U1   : u32 = 1u;
const RNG_DIM_BSDF_U2   : u32 = 2u;
const RNG_DIM_NEE_COL   : u32 = 3u;
const RNG_DIM_NEE_COIN  : u32 = 4u;
const RNG_DIM_NEE_TRI_U : u32 = 5u;
const RNG_DIM_NEE_TRI_V : u32 = 6u;
const RNG_DIM_SUN_U1    : u32 = 7u;
const RNG_DIM_SUN_U2    : u32 = 8u;
const RNG_DIM_RR        : u32 = 9u;
const RNG_DIM_WALK_BUDGET : u32 = 10u;

fn sampleBounceRand(initSeed : u32, bounce : u32, dim : u32) -> f32 {
    let h = pcgHash(initSeed ^ (bounce * 747796405u + dim * 2891336453u));
    return f32(h & 0x00ffffffu) / f32(0x01000000u);
}

fn sampleBounceVec2(initSeed : u32, bounce : u32, dim0 : u32, dim1 : u32) -> vec2<f32> {
    return vec2<f32>(
        sampleBounceRand(initSeed, bounce, dim0),
        sampleBounceRand(initSeed, bounce, dim1)
    );
}
