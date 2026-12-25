# WebGPU ReSTIR PT Path-Tracing Renderer — Implementation Plan

## 1. Executive Summary & Architectural Vision

This plan specifies the step-by-step migration of this WebGPU path tracer into a **pure ReSTIR PT (Path-Space Resampled Importance Sampling with Hybrid Shift Mappings)** renderer based on *Generalized Resampled Importance Sampling: Foundations of ReSTIR* (Lin, Kettunen, Bitterli, Pantaleoni, Yuksel, and Wyman, SIGGRAPH 2022). All legacy ReSTIR GI passes, shaders, buffers, and UI options are cleanly removed so the codebase has a single, streamlined, maintainable path-resampling architecture.

### Why Pure ReSTIR PT?
- **Handles Arbitrary Multi-Bounce Transport**: Resamples **entire multi-bounce light paths** ($x_1 \to x_2 \to \dots \to x_L$) in path space—accurately resolving both diffuse color bleeding and multi-bounce glossy/specular reflections (brushed gold, chrome `.glb` models, glossy floors, caustics) via an invertible **Hybrid Shift Mapping**:
  1. **Random Replay Shift** along specular/glossy/short prefix segments in Primary Sample Space (replaying a deterministic dimension-strided PRNG seed so reflections naturally bend across curved surfaces), and
  2. **Vertex Reconnection Shift** in solid-angle measure at the *first* sufficiently rough, well-separated edge $(x_{k-1} \to x_k)$ (reusing the cached downstream suffix radiance without re-tracing suffix bounces).
- **Simpler, Leaner Codebase (KISS & YAGNI)**: Removing all legacy ReSTIR GI code eliminates dual reservoir formats, dual pass lists, and redundant `reservoirInitBuffer` VRAM (~32 MB saved at 1080p).
- **WebGPU Best Practices**: Strictly respects baseline WebGPU's **8 storage buffers per shader stage** ceiling via 2-buffer in-place temporal merging, ping-pongs full G-Buffer surface state for exact temporal inverse shifts, eliminates intra-frame uniform buffer clobbering, and uses a $k = 2$ zero-replay fast path to minimize subgroup divergence.

---

## 2. High-Level Frame Pipeline

Primary visibility remains hardware-rasterized (`GBufferPass`), direct 0-bounce illumination remains crisp in `DirectLightPass` (alongside the Ground-Truth Reference Path Tracer for A/B split-screen validation), and **ReSTIR PT** drives all multi-bounce indirect path resampling into `rawIndirectTex` for SVGF denoising and AgX/ACES tone mapping:

```mermaid
flowchart TD
    Pass1["1. GBufferPass (Hardware Raster)\nPing-Pong NormalRoughDepth & AlbedoMetallic + Motion + Emissive"]
    Pass2["2. DirectLightPass (Compute)\nAlias Table NEE + Sun + Optional Reference PT"]

    subgraph ReSTIRPT["ReSTIR PT Path-Space Resampling (64B PathReservoir)"]
        Pass3["3. RestirPtInitPass (Compute)\nIntra-Walk WRS Over Multi-Bounce Sub-Paths + Capture x_k\nWrites directly into pathReservoirs[curr]"]
        Pass4["4. RestirPtTemporalPass (Compute — In-Place)\nMotion Reprojection + Forward/Inverse Hybrid Shift + Balance MIS\nReads pathReservoirs[prev], merges into pathReservoirs[curr]"]
        Pass5["5. RestirPtSpatialPass (Compute — x1-2 Ping-Pong)\nForward/Inverse Hybrid Shifts + Defensive Pairwise MIS\nWrites demodulated indirect F * W -> rawIndirectTex"]
        Pass3 --> Pass4 --> Pass5
    end

    Pass6["6. DenoiserPass (SVGF)\nDemodulated Temporal Moments + 4x À-Trous Wavelet"]
    Pass7["7. TonemapPass (Fullscreen Raster)\nAlbedo Remodulation + AgX / ACES + Split Ref|PT"]

    Pass1 --> Pass2
    Pass1 --> Pass3
    Pass2 --> Pass6
    Pass5 --> Pass6
    Pass6 --> Pass7
```

---

## 3. Codebase Changes: Clean Removal & ReSTIR PT Module Structure

### 3.1 Legacy ReSTIR GI Files to Remove
Delete all ReSTIR GI-specific passes, shaders, and controls to keep the repository free of dead code:
- `src/renderer/passes/RestirGiInitPass.ts` *(delete)*
- `src/renderer/passes/RestirGiTemporalPass.ts` *(delete)*
- `src/renderer/passes/RestirGiSpatialPass.ts` *(delete)*
- `src/shaders/restir/reservoir.wgsl` *(delete)*
- `src/shaders/restir/gi_initial.wgsl` *(delete)*
- `src/shaders/restir/gi_temporal.wgsl` *(delete)*
- `src/shaders/restir/gi_spatial.wgsl` *(delete)*
- `src/ui/components/RestirControls.vue` *(replace with `RestirPtControls.vue`)*

### 3.2 Target ReSTIR PT File Tree
```text
src/
├── core/
│   └── FrameGraph.ts                     # [UPDATE] Drop reservoirInitBuffer; allocate 64B pathReservoirTemporal[2]
│                                         #          & pathReservoirSpatial[2]; ping-pong gbufferAlbedoMetallic[2];
│                                         #          rename rawGiTex -> rawIndirectTex
├── renderer/
│   ├── GpuStructs.ts                     # [UPDATE] Replace GiReservoir with 64B PathReservoir; expand FrameUniforms
│   │                                     #          to 480B (invPrevViewProj, prevCameraPos, ptParams); add packers
│   ├── SharedBindGroups.ts               # [UPDATE] Add @binding(6) gbPrevAlbedoMetallic to gbufferLayout
│   ├── PathTracerRenderer.ts             # [UPDATE] Wire 7-pass ReSTIR PT FrameGraph & PT settings
│   └── passes/
│       ├── GBufferPass.ts                # [UPDATE] Target ping-pong gbufferAlbedoMetallicView[currPingPong]
│       ├── DirectLightPass.ts            # [KEEP]   O(1) Alias Table NEE + Sun + Reference PT
│       ├── RestirPtInitPass.ts           # [NEW]    Multi-bounce candidate paths -> pathReservoirs[curr]
│       ├── RestirPtTemporalPass.ts       # [NEW]    Motion-reprojected Hybrid Shift + in-place temporal GRIS
│       ├── RestirPtSpatialPass.ts        # [NEW]    Ping-pong spatial Hybrid Shift + Pairwise MIS -> rawIndirectTex
│       ├── DenoiserPass.ts               # [UPDATE] Read rawIndirectView & updated gbufferLayout
│       └── TonemapPass.ts                # [UPDATE] Read rawIndirectView & updated gbufferLayout
├── shaders/
│   ├── common/
│   │   ├── types.wgsl                    # [UPDATE] Replace GiReservoir with PathReservoir + 480B FrameUniforms
│   │   ├── bindings.wgsl                 # [KEEP]   @group(0) Frame & @group(1) 6-buffer SceneDatabase
│   │   ├── math.wgsl                     # [KEEP]   Octahedral, RGB9E5, ONB, ray offset
│   │   ├── rng.wgsl                      # [KEEP]   PCG32, IGN, Vogel disk
│   │   └── pbr.wgsl                      # [KEEP]   glTF 2.0 GGX VNDF + Lambertian BSDF
│   ├── restir/                           # [PURE ReSTIR PT SHADERS]
│   │   ├── pt_types.wgsl                 # [NEW]    64B PathReservoir helpers, bitfields, material unpack
│   │   ├── pt_rng.wgsl                   # [NEW]    Dimension-strided deterministic BounceRng for Random Replay
│   │   ├── pt_classify.wgsl              # [NEW]    Roughness & distance reconnectability classifier
│   │   ├── hybrid_shift.wgsl             # [NEW]    Invertible Hybrid Shift T_{q->p} (PSS Replay + Reconnection)
│   │   ├── pt_mis.wgsl                   # [NEW]    Generalized RIS & Defensive Pairwise MIS
│   │   ├── direct_light.wgsl             # [UPDATE] Add @binding(6) gbPrevAlbedoMetallic declaration
│   │   ├── pt_initial.wgsl               # [NEW]    Entry: intra-walk WRS multi-bounce path tracer + x_k capture
│   │   ├── pt_temporal.wgsl              # [NEW]    Entry: temporal forward/inverse Hybrid Shift & in-place merge
│   │   └── pt_spatial.wgsl               # [NEW]    Entry: spatial Hybrid Shifts, Pairwise MIS & final shading
│   ├── denoise/                          # [UPDATE] Declare @binding(6) gbPrevAlbedoMetallic in G-Buffer group
│   └── raster/                           # [UPDATE] Declare @binding(6) in composite.wgsl
├── ui/
│   ├── App.vue                           # [UPDATE] ReSTIR PT branding, HUD badge & tab title
│   ├── stores/useRendererStore.ts        # [UPDATE] Pure ReSTIR PT settings (bounces, roughness/dist thresholds)
│   └── components/
│       ├── RestirPtControls.vue          # [NEW]    ReSTIR PT toggles & tuning sliders (replaces RestirControls.vue)
│       ├── DebugModeSelector.vue         # [UPDATE] Labels: 'Indirect PT', 'Split Ref|PT'
│       └── ViewportCanvas.vue            # [UPDATE] Split-screen label: 'Live ReSTIR PT'
└── tests/
    ├── structAlignment.test.ts           # [UPDATE] Verify 64B PathReservoir & 480B FrameUniforms + PT #includes
    ├── pathReservoirPacking.test.ts      # [NEW]    Bitfield (M, k, L, rcType, age) & packedRcMat tests
    └── hybridShiftMath.test.ts           # [NEW]    Shift bijection invertibility & Jacobian reciprocity tests
```

---

## 4. Deep-Dive Technical Design & Verified Mathematics

### 4.1 Mixed Primary-Sample-Space + Solid-Angle Formulation (Exact GRIS Measure)

To avoid double-counting prefix BSDF PDFs, each multi-bounce sub-path of length $L$ with reconnection bounce $k \in [2, L]$ is parameterized in the **mixed PSS + Solid-Angle space** $\mathbf{z} = (\bar{u}_1, \dots, \bar{u}_{k-2}, \omega_{k-1}, \bar{u}_{\text{suffix}})$ (Lin et al., 2022, Sec. 6.3):

1. **Prefix Bounces ($1 \dots k-2$, Primary Sample Space)**:
   - Driven by uniform random vectors $\bar{u}_i \in [0, 1)^3$ with unit proposal density $p(\bar{u}_i) = 1$.
   - Each replayed prefix bounce contributes standard Monte Carlo throughput $\beta_i^p = \frac{f_r(x_i^p, \omega_{i-1}^p, \omega_i^p)\,|\cos\theta_i^p|}{p_{\text{bsdf}}(\omega_i^p)}$.
   - Because Random Replay maps $\bar{u}_i^p = \bar{u}_i^q$ via the identity, the **prefix Jacobian determinant is $1$**.
2. **Reconnection Edge ($k - 1$, Solid-Angle Measure around $x_{k-1}$)**:
   - Parameterized by solid-angle direction $\omega_{k-1} = \text{normalize}(x_k - x_{k-1})$ with canonical proposal PDF $p_{k-1}^q$ (BSDF PDF if `rcType == 1`, or NEE solid-angle light PDF if `rcType == 2`).
   - Its un-divided integrand factor is $f_r(x_{k-1}^p, \omega_{k-2}^p, \omega_{k-1}^p)\,|\cos\theta_{k-1}^p|$ (leaving $1 / p_{k-1}^q$ inside the reservoir's RIS weight $W_q$, never inside $F_p$).
   - Keeping world point $x_k$ fixed ($x_k^p = x_k^q$) yields a block-triangular shift Jacobian whose determinant is **purely the Reconnection Geometry Ratio**:
     $$|J_{T_{q \to p}}| = \left|\frac{\partial \omega_{k-1}^p}{\partial \omega_{k-1}^q}\right| = \frac{|\cos\theta_k^p|}{\|x_k - x_{k-1}^p\|^2} \cdot \frac{\|x_k - x_{k-1}^q\|^2}{|\cos\theta_k^q|}$$
3. **Suffix Bounces ($\ge k$, Primary Sample Space)**:
   - Held fixed at $x_k$ with unit Jacobian ($1$), contributing cached incident radiance $L_{\text{in}}(x_k, \omega_i)$ along a **single unique incident direction** $\omega_i$.
4. **Intra-Walk Single-Branch Selection in `pt_initial.wgsl`**:
   - A random walk of up to `maxBounces` generates one candidate sub-path term $Y_L$ at each bounce (e.g., 1-bounce NEE at $x_2$, 2-bounce NEE at $x_3$, ..., or sky escape).
   - Streaming each bounce term $Y_L$ into the pixel's initial `PathReservoir` via WRS with weight $w_L = \text{luminance}(Y_L)$ (while keeping canonical $M = 1$ for the walk) yields an **exact, unbiased estimator of $\sum_{L=2}^{L_{\max}} Y_L$** while guaranteeing that the winning reservoir stores **one pure single-branch path** with a single unambiguous incident direction $\omega_i$ (`packedRcWi`) at $x_k$!

---

### 4.2 Bandwidth-Optimized 64-Byte `PathReservoir` Layout

`PathReservoir` packs everything required for zero-source-replay Hybrid Shifting and full-precision GGX re-evaluation at $x_k$ into **64 bytes** (`4 x 16B`, 100% std430-aligned):

- **Zero Source-Path Replay Rays**: Storing `rcPreVertexPos` ($x_{k-1}^q$) alongside `rcVertexPos` ($x_k^q$) eliminates re-tracing source path $q$ during $T_{q \to p}$.
- **Zero Texture/Material Fetches & Zero Roughness Quantization at $x_k$**: Storing `packedRcMat` (`rgb = 8-bit albedo`, `a = 8-bit metallic`) plus a full 32-bit float `rcRoughness` lets `shiftPath()` re-evaluate sharp GGX lobes $f_r(x_k, \omega_o^{\text{shifted}}, \omega_i)$ purely in registers.

```wgsl
// Exactly 64 bytes (4 x vec4, 16-byte aligned for std430 storage buffers)
struct PathReservoir {
    // Vec4 #0 (Bytes 0..15): Reconnection vertex x_k
    rcVertexPos        : vec3<f32>, // World-space position of reconnection vertex x_k (12B)
    packedRcNormal     : u32,       // Octahedral snorm16x2 shading normal n_k at x_k (4B)

    // Vec4 #1 (Bytes 16..31): Pre-reconnection vertex x_{k-1} & Replay Seed
    rcPreVertexPos     : vec3<f32>, // World-space position of x_{k-1} in canonical path (12B)
    initSeed           : u32,       // Deterministic PRNG seed to replay prefix x_1..x_{k-1} (4B)

    // Vec4 #2 (Bytes 32..47): Radiance, Incident Direction & Local PBR Material Snapshot
    packedPathF        : u32,       // Full albedo-demodulated path integrand F in RGB9E5 (4B)
    packedRcIrradiance : u32,       // Suffix incident radiance L_in(x_k, omega_i) in RGB9E5 (4B)
    packedRcWi         : u32,       // Octahedral snorm16x2 incident direction omega_i at x_k (4B)
    packedRcMat        : u32,       // unorm8x4 at x_k: rgb = linear albedo, a = metallic (4B)

    // Vec4 #3 (Bytes 48..63): Generalized RIS Weights, Full-Float Roughness & Topology Flags
    weightSum          : f32,       // Running GRIS weight sum or finalized unbiased weight W (4B)
    targetPdf          : f32,       // Canonical scalar target PDF p_hat = luminance(F) (4B)
    rcRoughness        : f32,       // Full-precision roughness at x_k for exact GGX evaluation (4B)
    M_and_flags        : u32,       // [0..11]: M | [12..15]: rcBounce k | [16..19]: pathLen L
                                    // [20..21]: rcType | [22..31]: frame age (4B)
};
```

#### Packed `rcType` Values (Bits `20..21`)
- `0u`: **Invalid / Empty** path ($M$ may still be $> 0$ if walk found zero light)
- `1u`: **Surface Vertex Reconnection** ($x_k$ is a rough surface hit; re-evaluate $f_r(x_k, \omega_o^{\text{shifted}}, \omega_i) \cdot L_{\text{in}}$)
- `2u`: **NEE Light Reconnection** ($x_k$ is an explicit point on an emissive triangle sampled at $x_{k-1}$ when $x_1 \dots x_{k-1}$ had glossy bounces; `packedRcNormal` holds light normal $n_{\text{light}}$, `packedRcIrradiance` holds emitted $L_e$)
- `3u`: **Pure Random Replay Escape** (Path escaped to HDRI sky or hit emission via pure specular bounces without ever reaching a rough reconnection edge; replayed end-to-end via `initSeed` with $|J| = 1.0$)

---

### 4.3 Dimension-Strided Deterministic PRNG (`pt_rng.wgsl`)

So that bounce $b$ in target path $p$ consumes the exact same random floats `(uLobe, uDir.x, uDir.y)` as bounce $b$ in source path $q$, `pt_rng.wgsl` hashes `(initSeed, bounceIndex, dimensionSlot)` statelessly:

```wgsl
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

fn sampleBounceRand(initSeed : u32, bounce : u32, dim : u32) -> f32 {
    let h = pcgHash(initSeed ^ (bounce * 747796405u + dim * 2891336453u));
    return f32(h & 0x00ffffffu) / f32(0x01000000u);
}
```

---

### 4.4 Reconnectability & Invertible Hybrid Shift (`pt_classify.wgsl` & `hybrid_shift.wgsl`)

An edge $(x_{i-1} \to x_i)$ is reconnectable iff both vertices are sufficiently rough (or $x_i$ is an NEE light point and $x_{i-1}$ is rough) and separated by at least `minDistance`:

```wgsl
fn isReconnectableEdge(
    prevRoughness : f32,
    currRoughness : f32,
    segmentDist   : f32,
    minRoughness  : f32, // Default: 0.20
    minDistance   : f32  // Default: 0.08 m
) -> bool {
    return prevRoughness >= minRoughness &&
           currRoughness >= minRoughness &&
           segmentDist   >= minDistance;
}
```

Given target primary surface `targetSurf` ($x_1^p, n_1^p, \text{albedo}_1^p, \text{metallic}_1^p, \text{roughness}_1^p$, camera pos) and source reservoir $R_q$:

1. **Fast Path ($k == 2$, `rcType` $\in \{1, 2\}$)**:
   - Skips Random Replay completely ($\beta_{\text{prefix}} = 1$, $x_{k-1}^p = x_1^p$).
2. **Specular Prefix Random Replay ($k > 2$ or `rcType == 3u`, capped at `MAX_REPLAY_BOUNCES = 4`)**:
   - Replays bounces $b = 1 \dots k - 2$ from $x_1^p$ using `sampleBounceRand(R_q.initSeed, b, ...)` (using `evalBsdfDemod` on bounce 1 so total path output remains albedo-demodulated for SVGF!).
   - **Strict Bijection / Invertibility Guard**: If any replayed prefix bounce $b < k - 1$ satisfies `isReconnectableEdge(...)`, the shifted path would have chosen an earlier reconnection index $< k$ in `pt_initial`, meaning $T_{p \to q}(T_{q \to p}(X_q)) \neq X_q$. Immediately reject (`jacobian = 0`) to preserve 100% unbiasedness.
   - If `rcType == 3u` (Pure Random Replay to HDRI sky), replay all $L$ bounces; if the final ray escapes to the sky without hitting an earlier reconnectable edge, return shifted demodulated sky contribution with $|J| = 1.0$.
3. **Vertex Reconnection ($x_{k-1}^p \to x_k^q$)**:
   - Verify `isReconnectableEdge(rough_{k-1}^p, R_q.rcRoughness, dist(x_{k-1}^p, x_k^q))` (for `rcType == 2u` NEE light reconnection, pass `1.0` for light roughness).
   - Reject back-facing shifts ($\cos\theta_k^p \le 0$ or $n_{k-1}^p \cdot \omega_{k-1}^p \le 0$).
   - Trace `traceAnyHitShadow(x_{k-1}^p, x_k^q)` (when `RESTIR_FLAG_VISIBILITY_CHECK` is enabled). If occluded, reject.
   - Evaluate BSDF at $x_{k-1}^p$ (albedo-demodulated when $k == 2$, full BSDF when $k > 2$).
   - Evaluate outgoing radiance $L_o(x_k^q \to x_{k-1}^p)$:
     - `rcType == 1u`: `evalBsdf(n_k, wo_shifted, wi_k, albedo_k, metal_k, R_q.rcRoughness) * L_in * max(0, dot(n_k, wi_k))`
     - `rcType == 2u`: `L_emitted` stored in `packedRcIrradiance`
   - Multiply by $|J_{T_{q \to p}}| = \frac{|\cos\theta_k^p|}{\|x_k^q - x_{k-1}^p\|^2} \cdot \frac{\|x_k^q - x_{k-1}^q\|^2}{|\cos\theta_k^q|}$.

---

### 4.5 WebGPU Best Practices: 8-Buffer Budget & Complete History G-Buffer

#### A. 2-Buffer In-Place Temporal Merge ($\le 8$ Storage Buffers Everywhere)
Baseline WebGPU caps `maxStorageBuffersPerShaderStage` at **8**, and `@group(1)` (`SceneDatabase`) binds **6** `read-only-storage` buffers:
- **`RestirPtInitPass`**: `@group(1)` (6) + `pathReservoirTemporal[curr]` (`read_write`, 1) = **7 storage buffers**.
- **`RestirPtTemporalPass`**: `@group(1)` (6) + `pathReservoirTemporal[prev]` (`read`, 1) + `pathReservoirTemporal[curr]` (`read_write`, 1) = **8 storage buffers exact**!
- **`RestirPtSpatialPass`**: `@group(1)` (6) + `inPathReservoirs` (`read`, 1) + `outPathReservoirs` (`read_write`, 1) = **8 storage buffers exact**!

#### B. Complete Previous-Frame Surface Reconstruction for Unbiased Temporal Inverse Shifts
Unbiased Temporal Balance / Pairwise MIS requires executing the **inverse shift** $T_{\text{curr} \to \text{prev}}(X_{\text{curr}})$ onto the previous frame's primary surface $x_1^{\text{prev}}$, which requires $x_1^{\text{prev}}$'s world position, normal, roughness, **albedo, and metallic**:
- Ping-pong `gbufferAlbedoMetallic: readonly [GPUTexture, GPUTexture]` in [FrameGraph.ts](./src/core/FrameGraph.ts) (only +8 MB at 1080p) and expose `@binding(6) gbPrevAlbedoMetallic` in `gbufferLayout` ([SharedBindGroups.ts](./src/renderer/SharedBindGroups.ts)).
- Expand `FrameUniforms` from `384` to `480` bytes (`30 x 16B`, 16-byte aligned) to add:
  - `invPrevViewProj : mat4x4<f32>` (64B) — reconstructs previous-frame primary ray direction from `prevUV`
  - `prevCameraPos_pad : vec4<f32>` (16B) — reconstructs $x_1^{\text{prev}} = \text{prevCamPos} + \text{prevRayDir} \cdot \text{prevViewDist}$ (`gbPrevNormalRoughDepth.w`) without needing a second `depth32float` buffer!
  - `ptParams : vec4<f32>` (16B) — `x = minReconnectRoughness (0.20)`, `y = minReconnectDist (0.08)`, `z = maxReplayBounces (4.0)`, `w = reserved`

---

## 5. Step-by-Step Implementation Roadmap

### Phase 1: Remove ReSTIR GI Legacy Code, Update G-Buffer History & Establish 64-Byte `PathReservoir`
1. Delete legacy ReSTIR GI files (`RestirGi*Pass.ts`, `reservoir.wgsl`, `gi_*.wgsl`, `RestirControls.vue`).
2. Update [FrameGraph.ts](./src/core/FrameGraph.ts), [SharedBindGroups.ts](./src/renderer/SharedBindGroups.ts), and [GBufferPass.ts](./src/renderer/passes/GBufferPass.ts):
   - Remove `reservoirInitBuffer`; allocate 64-byte `pathReservoirTemporalBuffers[2]` and `pathReservoirSpatialBuffers[2]`.
   - Ping-pong `gbufferAlbedoMetallic[2]` and add `@binding(6) gbPrevAlbedoMetallic` to `gbufferLayout`.
   - Rename `rawGiTex`/`rawGiView` → `rawIndirectTex`/`rawIndirectView` and update [DenoiserPass.ts](./src/renderer/passes/DenoiserPass.ts) and [TonemapPass.ts](./src/renderer/passes/TonemapPass.ts).
3. Update [GpuStructs.ts](./src/renderer/GpuStructs.ts) and [types.wgsl](./src/shaders/common/types.wgsl) with 64-byte `PathReservoir`, 480-byte `FrameUniforms`, bitfield packers, and material snapshot packers.
4. Author `pt_types.wgsl`, `pt_rng.wgsl`, and `pt_classify.wgsl`.
5. Add `tests/pathReservoirPacking.test.ts` and update `tests/structAlignment.test.ts`.

---

### Phase 2: Intra-Walk WRS Multi-Bounce Initial Path Pass (`RestirPtInitPass`)
1. Author `src/shaders/restir/pt_initial.wgsl`:
   - Generate `initSeed` per pixel/frame and trace `bounce = 1 .. maxBounces` (default `3`, configurable `2..6`) using `sampleBounceRand(initSeed, bounce, dim)` with Russian Roulette after bounce 2.
   - Stream each bounce's NEE light contribution (and sky escape on miss) into the pixel's `PathReservoir` via WRS so the winning reservoir represents one clean single-branch path with exact `packedRcWi`, `packedRcIrradiance`, `rcRoughness`, and `rcType` (`1u`, `2u`, or `3u`).
   - Finalize initial reservoir weight $W_q = w_{\text{sum}} / \hat{p}_q$ with $M = 1$.
2. Implement `src/renderer/passes/RestirPtInitPass.ts` writing into `pathReservoirTemporalBuffers[currPingPong]`.
3. **Verification**: With Temporal & Spatial disabled, `Split Ref | PT` confirms 1-spp `RestirPtInitPass` matches `Reference PT` energy across diffuse walls, gold sphere, ceramic sphere, and `.glb` assets.

---

### Phase 3: Invertible Hybrid Shift Mapping & In-Place Temporal Reuse (`RestirPtTemporalPass`)
1. Author `src/shaders/restir/hybrid_shift.wgsl` and `src/shaders/restir/pt_mis.wgsl`:
   - Implement `shiftPath()` supporting `rcType == 1u` (Surface Reconnection), `rcType == 2u` (NEE Light Reconnection), and `rcType == 3u` (Pure Random Replay Escape), with $k == 2$ fast path and strict bijection checks.
   - Add `tests/hybridShiftMath.test.ts` testing shift invertibility ($T_{p \to q}(T_{q \to p}(X)) = X$), early-reconnection rejection, and Jacobian reciprocity ($|J_{q \to p}| \cdot |J_{p \to q}| = 1$).
2. Author `src/shaders/restir/pt_temporal.wgsl` and `src/renderer/passes/RestirPtTemporalPass.ts`:
   - Reconstruct previous-frame primary surface $x_1^{\text{prev}}$ from `gbPrevNormalRoughDepth`, `gbPrevAlbedoMetallic`, `invPrevViewProj`, and `prevCameraPos`.
   - Execute forward shift `shiftPath(currSurf, R_prev)` and inverse shift `shiftPath(prevSurf, R_curr)` with Generalized Balance MIS weights, clamp $M \le M_{\text{temporal}}$, and write **in-place** to `pathReservoirTemporalBuffers[currPingPong]`.

---

### Phase 4: Spatial Hybrid Reuse, Defensive Pairwise MIS & Final Shading (`RestirPtSpatialPass`)
1. Author `src/shaders/restir/pt_spatial.wgsl` and `src/renderer/passes/RestirPtSpatialPass.ts`:
   - Sample $K$ IGN-rotated Vogel-disk neighbors (`K = 3` default, 1x or 2x ping-pong passes).
   - Execute forward shift `shiftPath(pSurf, R_q)` and inverse shift `shiftPath(qSurf, R_p)` and combine via **Generalized Defensive Pairwise MIS**:
     $$m_q = \frac{c_q\, \hat{p}_p(T_{q \to p}(X_q))\, |J_{T_{q \to p}}|}{c_q\, \hat{p}_p(T_{q \to p}(X_q))\, |J_{T_{q \to p}}| + \frac{c_p}{K}\, \hat{p}_q(X_q)}$$
   - On the final pass (`isFinalPass == 1`), unpack `finalR.packedPathF`, multiply by finalized unbiased weight $W$, and store demodulated indirect radiance into `rawIndirectTex`.

---

### Phase 5: Renderer Wiring, Vue 3 `RestirPtControls` UI & Full Verification
1. Update [PathTracerRenderer.ts](./src/renderer/PathTracerRenderer.ts) and [Camera.ts](./src/scene/Camera.ts) (exposing `prevCameraPos` & `invPrevViewProj`).
2. Create `src/ui/components/RestirPtControls.vue` and update [useRendererStore.ts](./src/ui/stores/useRendererStore.ts), [App.vue](./src/ui/App.vue), [DebugModeSelector.vue](./src/ui/components/DebugModeSelector.vue), and [ViewportCanvas.vue](./src/ui/components/ViewportCanvas.vue) with pure ReSTIR PT controls (`Max Path Bounces`, `Reconnection Roughness`, `Min Reconnection Distance`, `Temporal/Spatial Reuse`, `Spatial Taps/Passes/Radius`, `Jacobian Clamp`) and `WebGPU ReSTIR PT` branding.
3. Run `npm run typecheck && npm run test && npm run build` and verify live WebGPU rendering and `Split Ref | PT` convergence in the browser.

---

## 6. Target GPU Frame Budget (1920×1080, Mid-Range Discrete GPU, $L = 3$ Bounces, $K = 3$ Spatial Taps)

| Frame Pass | Target GPU Time | Key WebGPU Optimization |
| :--- | :---: | :--- |
| 1. Primary G-Buffer Raster Pass | `~0.5 ms` | Hardware depth + MRT rasterization |
| 2. Direct Lighting (Alias Table NEE + Sun) | `~1.2 ms` | O(1) Vose Alias Table + early-exit `anyHit` shadow ray |
| 3. ReSTIR PT: Initial Path Candidates | `~3.4 ms` | Dimension-strided PRNG + intra-walk WRS + Russian Roulette |
| 4. ReSTIR PT: Temporal Hybrid Shift | `~1.8 ms` | $k = 2$ zero-replay fast path + in-place 8-buffer merge |
| 5. ReSTIR PT: Spatial Hybrid Shift ($K = 3$) | `~4.2 ms` | Zero source-path replay (`rcPreVertexPos` + `packedRcMat`) |
| 6. SVGF Spatiotemporal Denoiser (4x À-Trous) | `~1.4 ms` | Shared albedo-demodulated `rawIndirectTex` pipeline |
| 7. Remodulate + AgX / ACES Composite | `~0.2 ms` | Single fullscreen triangle |
| **Total ReSTIR PT Frame Budget** | **~12.7 ms (~78 FPS)** | Comfortably within 16.6 ms (60 FPS) budget |
