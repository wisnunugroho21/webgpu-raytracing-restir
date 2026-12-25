# WebGPU ReSTIR PT — Visual Quality Upgrade Implementation Plan

## 1. Executive Summary & Objectives

This document specifies a modular, production-grade **5-Pillar Visual Quality Upgrade** for our pure **WebGPU ReSTIR PT** path-tracing renderer ([RESTIR_PT_IMPLEMENTATION_PLAN.md](./RESTIR_PT_IMPLEMENTATION_PLAN.md)). Every upgrade is engineered to maximize physical accuracy and image sharpness while respecting **100% of baseline WebGPU hardware limits** ($\le 8$ storage buffers, $\le 16$ sampled textures, $\le 4$ storage textures, and $\le 4$ MRT color attachments per stage).

### The 5 Visual Quality Pillars
1. **PBR Shading Realism & Mesh Artifact Elimination**:
   - **Multi-Scattering GGX Energy Compensation** (Turquin 2019) restoring the ~35% lost energy on rough metals (`roughness > 0.3`).
   - **Shadow-Terminator & Grazing Horizon Normal Smoothing** (Estevez & Kulla 2019) eliminating dark facets and UV-seam creases on curved `.glb` meshes.
2. **Direct-Light BSDF + NEE Multiple Importance Sampling (MIS) & 2D HDRI Importance Sampling**:
   - **2D Equirectangular HDRI Alias Table Texture** (`hdriAliasTex`) enabling $O(1)$ importance sampling and exact PDF lookups of bright `.hdr` sun disks and studio softboxes with **zero extra storage buffers**.
   - **Veach Power-Heuristic ($\beta = 2$) MIS** combining Light Sampling (Emissive Alias Table + HDRI Alias Table + Sun) with GGX VNDF BSDF Sampling for crisp mirror/glossy area-light highlights.
3. **Dual-Channel Diffuse / Specular Split Denoising + Virtual Reflection Reprojection**:
   - Splits demodulated lighting into separate **Diffuse** and **Specular + HitDistance** channels (NRD / ReBLUR style).
   - Uses **virtual reflected hit-point reprojection** on curved/flat glossy surfaces and **roughness-adaptive À-Trous kernels** (zero spatial blur on mirrors, tight lobe filter on brushed metals, wide filter on matte walls).
4. **GPU Mipmap Pyramids, 16× Anisotropic Filtering & Ray-Cone Texture LODs**:
   - Full mipmap generation across all 3 `texture_2d_array` tiers (`512`, `1024`, `2048`), `maxAnisotropy: 16` hardware sampling in `GBufferPass` (`textureSample`), and distance/roughness **Ray-Cone LODs** on secondary ray hits.
5. **HDR Temporal Anti-Aliasing (TAA), Physical Jimenez Bloom & Blue-Noise Dithering**:
   - **5-Tap Catmull-Rom + YCoCg Variance-Clamped TAA** resolving 16-phase Halton jitter into supersampled geometric silhouettes without ghosting.
   - **5-Level Dual-Filter HDR Bloom** adding subtle physical glow around high-HDR emitters and specular glints, finished with **1-LSB triangular blue-noise dithering** to eliminate 8-bit swapchain banding.

---

## 2. Upgraded 9-Pass FrameGraph Pipeline

```mermaid
flowchart TD
    Pass1["1. GBufferPass (Hardware Raster + 16x Aniso Mips)\nPing-Pong NormalRoughDepth & AlbedoMetallic + Motion + Emissive"]
    Pass2["2. DirectLightPass (Compute — NEE + HDRI + BSDF MIS)\ndirectDiffuseTex + directSpecularTex + Optional Reference PT"]

    subgraph ReSTIRPT["ReSTIR PT Path-Space Resampling (64B PathReservoir)"]
        Pass3["3. RestirPtInitPass (Compute)\nMulti-Bounce + Multi-Scatter GGX + Ray-Cone Mip LODs"]
        Pass4["4. RestirPtTemporalPass (Compute — In-Place)\nForward/Inverse Hybrid Shifts + Balance MIS"]
        Pass5["5. RestirPtSpatialPass (Compute — Ping-Pong)\nDefensive Pairwise MIS -> indirectDiffuseTex + indirectSpecularTex"]
        Pass3 --> Pass4 --> Pass5
    end

    Pass6["6. DenoiserPass (Dual-Channel Split SVGF)\nSurface-Reprojected Diffuse + Virtual-Hit Specular + Roughness-Adaptive À-Trous\nRemodulates -> hdrNoisyResolvedTex"]
    Pass7["7. TaaPass (Compute — HDR Temporal AA)\n5-Tap Catmull-Rom History + 3x3 YCoCg Variance Clamp -> taaHistory[curr]"]
    Pass8["8. BloomPass (Compute — 5-Mip Jimenez Pyramid)\n13-Tap Karis Downsample + 9-Tap Tent Upsample -> bloomMip0"]
    Pass9["9. TonemapPass (Fullscreen Raster)\nBloom Composite + AgX / ACES + 1-LSB Dithering + Split Ref|PT"]

    Pass1 --> Pass2
    Pass1 --> Pass3
    Pass2 --> Pass6
    Pass5 --> Pass6
    Pass6 --> Pass7
    Pass7 --> Pass8
    Pass7 --> Pass9
    Pass8 --> Pass9
```

---

## 3. Codebase Organization & File Changes

All new passes and WGSL headers slot cleanly into our modular directory layout without bloating existing files:

```text
src/
├── core/
│   ├── FrameGraph.ts                     # [UPDATE] Split Diffuse/Specular targets, TAA history[2], 5-mip Bloom chain
│   ├── MipmapGenerator.ts                # [NEW]    Reusable GPU render/blit mipmap generator for 2d-array layers
│   └── TextureTierManager.ts             # [UPDATE] Full mipLevelCount allocation + automatic GPU mip generation
├── scene/
│   └── LightManager.ts                   # [UPDATE] Build 2D sin(theta)-weighted HDRI Alias Table texture + totalEmissivePower
├── renderer/
│   ├── GpuStructs.ts                     # [UPDATE] Add totalEmissivePower, TAA/Bloom/Quality flags & params to FrameUniforms
│   ├── SharedBindGroups.ts               # [UPDATE] Add @group(1) @binding(10) hdriAliasTex (0 extra storage buffers!)
│   ├── PathTracerRenderer.ts             # [UPDATE] 16x anisotropic sampler, wire TaaPass & BloomPass, quality settings
│   └── passes/
│       ├── GBufferPass.ts                # [KEEP]   Uses hardware derivatives + 16x anisotropic mipmapped textures
│       ├── DirectLightPass.ts            # [UPDATE] Outputs split directDiffuseTex & directSpecularTex
│       ├── RestirPtInitPass.ts           # [UPDATE] Records primary lobe flag (diffuse vs specular) + 1st hit distance
│       ├── RestirPtTemporalPass.ts       # [KEEP]   Preserves lobe flag & specular hit distance across shifts
│       ├── RestirPtSpatialPass.ts        # [UPDATE] Outputs split indirectDiffuseTex & indirectSpecularTex (.a = hitDist)
│       ├── DenoiserPass.ts               # [UPDATE] Dual-channel Diffuse/Specular temporal + roughness-adaptive À-Trous + remodulate
│       ├── TaaPass.ts                    # [NEW]    Catmull-Rom + YCoCg variance-clamped HDR TAA resolve pass
│       ├── BloomPass.ts                  # [NEW]    5-level Jimenez HDR downsample/upsample bloom pyramid
│       └── TonemapPass.ts                # [UPDATE] Reads TAA + Bloom textures, applies AgX/ACES + 1-LSB dithering
├── shaders/
│   ├── common/
│   │   ├── types.wgsl                    # [UPDATE] Quality flags (TAA, Bloom, MS-GGX, Direct MIS) & bloom/TAA params
│   │   ├── bindings.wgsl                 # [UPDATE] Declare hdriAliasTex, hardware-derivative gbuffer sampler, ray-cone LOD helper
│   │   └── pbr.wgsl                      # [UPDATE] Analytical directional albedo E(mu, alpha), Turquin MS-GGX, envBrdfApprox,
│   │                                     #          diffuse/specular split BSDF evaluators, Estevez shadow-terminator offset
│   ├── bvh/
│   │   └── traverse.wgsl                 # [UPDATE] Ray-cone mip LOD calculation + shadow-terminator normal smoothing
│   ├── lights/
│   │   └── light_sampling.wgsl           # [UPDATE] O(1) 2D HDRI Alias Table sampler + pdfHdriLight + pdfEmissiveLight + Veach MIS
│   ├── restir/
│   │   ├── direct_light.wgsl             # [UPDATE] NEE + HDRI + GGX BSDF Power-Heuristic MIS -> split Diffuse & Specular
│   │   ├── pt_types.wgsl                 # [UPDATE] Pack primary isSpecular bit + f16 firstHitDist for virtual reprojection
│   │   ├── pt_initial.wgsl               # [UPDATE] HDRI NEE MIS + record primary specular hit distance
│   │   ├── hybrid_shift.wgsl             # [UPDATE] Propagate primary specular flag & shifted hit distance
│   │   └── pt_spatial.wgsl               # [UPDATE] Write split demodulated Diffuse & Specular (+ hitDist) targets
│   ├── denoise/
│   │   ├── temporal_accum.wgsl           # [UPDATE] Dual-channel: surface reprojection (Diffuse) + virtual-hit reprojection (Spec)
│   │   └── atrous.wgsl                   # [UPDATE] Roughness-cone kernel scaling for Specular + final HDR remodulation step
│   ├── post/                             # [NEW]    Post-processing compute shaders
│   │   ├── taa_resolve.wgsl              # [NEW]    5-tap Catmull-Rom + 3x3 YCoCg variance clamp + anti-flicker blend
│   │   ├── bloom_downsample.wgsl         # [NEW]    13-tap Karis partial-average firefly-safe HDR downsample
│   │   └── bloom_upsample.wgsl           # [NEW]    9-tap tent-filter progressive mip upsample
│   └── raster/
│       ├── gbuffer.wgsl                  # [UPDATE] Hardware `textureSample` for 16x anisotropic mip filtering + horizon clamp
│       └── composite.wgsl                # [UPDATE] Linear bloom blend + AgX/ACES + triangular 1-LSB dithering
├── ui/
│   ├── stores/useRendererStore.ts        # [UPDATE] Quality settings (TAA, Bloom strength, MS-GGX, Anisotropy)
│   └── components/RestirPtControls.vue   # [UPDATE] Add "Visual Quality & Post-FX" section
└── tests/
    ├── pbrFurnace.test.ts                # [NEW]    Verifies Multi-Scatter GGX White Furnace energy conservation (~1.0)
    └── hdriAliasTable.test.ts            # [NEW]    Verifies 2D sin(theta)-weighted HDRI Alias Table PDF & sampling
```

---

## 4. Deep-Dive Technical Specifications

### 4.1 Pillar 1 — Multi-Scattering GGX & Shadow-Terminator Smoothing

#### A. Closed-Form Turquin Multi-Scattering GGX (`pbr.wgsl`)
Single-scattering microfacet GGX ignores light bouncing multiple times between microfacets, losing up to 35–40% energy when `roughness > 0.4`. Using Karis/Lazarov's analytical directional albedo fit $E(\mu, r)$ (requiring **zero extra LUT texture bindings** and 6 ALU ops):
```wgsl
// Analytical fit of directional hemispherical GGX albedo E(NdotV, roughness) for F0 = 1
fn ggxDirectionalAlbedo(NdotV : f32, roughness : f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn envBrdfApprox(F0 : vec3<f32>, roughness : f32, NdotV : f32) -> vec3<f32> {
    let ab = ggxDirectionalAlbedo(NdotV, roughness);
    return F0 * ab.x + ab.y;
}
```
Let $E_1 = \max(ab.x + ab.y, 0.05)$ be the white-metal directional albedo. Turquin's multi-scattering specular multiplier scales the single-scatter GGX lobe by:
$$f_{\text{spec}}^{\text{MS}}(\omega_o, \omega_i) = f_{\text{spec}}^{\text{SS}}(\omega_o, \omega_i) \cdot \left(1 + F_0 \cdot \left(\frac{1}{E_1(\omega_o, \alpha)} - 1\right)\right)$$
This passes the White Furnace test across all roughnesses (`0.04..1.0`) while adding negligible ALU overhead.

#### B. Estevez & Kulla Shadow-Terminator Normal Offset (`pbr.wgsl` & `traverse.wgsl`)
On low/mid-poly smooth-shaded `.glb` models (spheres, torus knots, character assets), vertex normal interpolation bends `shadingNormal` ($N_s$) away from `geoNormal` ($N_g$), causing hard dark polygon facets near shadow terminators. Before launching shadow or bounce rays from $(P, N_g, N_s)$, we compute a smooth local Hermite bump displacement above the triangle plane:
```wgsl
fn shadowTerminatorOffset(pos : vec3<f32>, vertPos : array<vec3<f32>, 3>, vertNorm : array<vec3<f32>, 3>, bary : vec3<f32>) -> vec3<f32>
```
And at grazing camera/reflection angles (`dot(N_s, V) < 0.02`), smoothly bend $N_s$ toward $N_g$ so normal maps never reflect rays beneath the geometric triangle horizon!

---

### 4.2 Pillar 2 — 2D HDRI Alias Table Texture & Direct-Light Veach MIS

#### A. Zero-Storage-Buffer 2D HDRI Alias Table (`LightManager.ts`)
To stay strictly within baseline WebGPU's **8 storage buffers** (`@group(1)` already uses 6 storage buffers), the 2D HDRI Alias Table is stored as an unfilterable `rgba32float` 2D texture `hdriAliasTex` (`@group(1) @binding(10)`) matching the HDRI dimensions `(W, H)`:
- For each texel $(x, y)$ with polar angle $\theta_y = \pi \frac{y + 0.5}{H}$, compute solid-angle area $\Delta\omega_y = \frac{2\pi^2}{W \cdot H} \sin\theta_y$ and importance weight $w_{x,y} = \text{luminance}(L_{\text{hdr}}(x,y)) \cdot \sin\theta_y$.
- Run `buildAliasTable(weights)` once on CPU when the HDRI loads.
- Store `(prob, bitcast<f32>(aliasFlatIdx), pmf / max(deltaOmega_y, 1e-8), 0.0)` at texel $(x, y)$.
- **Result**:
  - `sampleHdriLight()` picks an HDRI texel in **$O(1)$ time** (1 `textureLoad` + 1 optional alias `textureLoad`) and jitters sub-texel `(u, v)`.
  - `pdfHdriLight(dir)` maps any world direction `dir` to `(x, y)` and reads `.z` (`pdfSolidAngle`) in **1 `textureLoad`**!

#### B. Direct-Light Power-Heuristic MIS (`direct_light.wgsl`)
At each primary G-Buffer surface $x_1$:
1. **Light Sample (NEE)**: Stochastically selects between Emissive Triangles ($p_{\text{em}}$) and HDRI ($1 - p_{\text{em}}$) according to total power, traces `traceAnyHitShadow`, evaluates `pdfBsdf`, and weights by Veach's power heuristic:
   $$w_{\text{light}} = \frac{p_{\text{light}}^2}{p_{\text{light}}^2 + p_{\text{bsdf}}^2}$$
2. **BSDF Sample**: Draws 1 direction from `sampleBsdf()` (focusing into the sharp GGX VNDF lobe on metals/plastics!), traces `traceClosestHit`:
   - If it hits an emissive triangle (or escapes to the HDRI sky), evaluates `pdfLight` in $O(1)$ (`(area * lum / totalEmissivePower) * dist^2 / (area * cosLight)` or `pdfHdriLight(dir)`) and weights by:
     $$w_{\text{bsdf}} = \frac{p_{\text{bsdf}}^2}{p_{\text{bsdf}}^2 + p_{\text{light}}^2}$$
- **Visual Result**: Mirror-like surfaces (`roughness = 0.04–0.16`) show razor-sharp reflections of rectangular area lights and HDRI studio lights at 1 spp!

---

### 4.3 Pillar 3 — Dual-Channel Diffuse / Specular Split Denoising + Virtual Reprojection

#### A. Clean Diffuse vs. Specular Demodulation
Instead of lumping diffuse and glossy energy into one blurred target:
- **Diffuse Channel** (`rgba16float`): Demodulated by `max((1.0 - metallic) * albedo, vec3(0.04))`. Pure metals (`metallic == 1.0`) emit `0` into the diffuse channel, preventing diffuse filter bleed onto chrome/gold!
- **Specular Channel** (`rgba16float`): `.rgb` stores specular radiance demodulated by `max(envBrdfApprox(F0, roughness, NdotV), vec3(0.04))`; `.a` stores the **first-bounce specular hit distance** $d_{\text{hit}}$!

#### B. Virtual Reflection Motion Reprojection (`temporal_accum.wgsl`)
On a glossy surface at world position $x_1$ with camera distance $d_{\text{cam}} = \|x_1 - C_{\text{curr}}\|$ and reflected hit distance $d_{\text{hit}}$, the reflected image appears to lie at a **virtual world point** behind the reflector:
$$x_{\text{virt}} = C_{\text{curr}} + \text{normalize}(x_1 - C_{\text{curr}}) \cdot (d_{\text{cam}} + d_{\text{hit}})$$
- Projecting $x_{\text{virt}}$ through `frame.prevViewProj` yields `virtualPrevUV`!
- `temporal_accum.wgsl` blends between `virtualPrevUV` (on low-roughness planar/low-curvature surfaces) and surface `prevUV` (on rough or highly curved surfaces, choosing whichever yields higher history confidence / smaller luminance residual), keeping reflections inside the gold sphere, glossy floors, and `.glb` metals sharp during camera orbit!

#### C. Roughness-Adaptive À-Trous Kernel (`atrous.wgsl`)
- **Diffuse**: Runs all 4 dyadic wavelet steps (`1, 2, 4, 8`) for wide, noise-free indirect irradiance.
- **Specular**: Computes effective specular lobe cone radius `specFilterScale = clamp(roughness * roughness * 6.0, 0.0, 1.0)`. Pixels with `roughness < 0.06` bypass spatial blur (`w = 0` for off-center taps), while medium-roughness metals tighten normal and roughness edge-stopping exponents proportionally.
- On the final À-Trous iteration (`stepSize == 8`), `atrous.wgsl` **remodulates** Diffuse (by `(1 - metallic) * albedo`) + Specular (by `envBrdfApprox(F0, roughness, NdotV)`) + `gbEmissive` directly into `hdrResolvedTex` (`rgba16float`) for TAA!

---

### 4.4 Pillar 4 — GPU Mipmap Pyramids, 16× Anisotropic Filtering & Ray-Cone LODs

1. **Full Mip Chains (`MipmapGenerator.ts` & `TextureTierManager.ts`)**:
   - Allocate `Tier0` (`512`, 10 mips), `Tier1` (`1024`, 11 mips), and `Tier2` (`2048`, 12 mips).
   - `MipmapGenerator.ts` compiles a tiny cached downsample render pipeline once and generates all mip levels for any newly uploaded array layer `(tier, layer)` on the GPU in `< 0.1 ms`!
2. **16× Hardware Anisotropic G-Buffer Sampling (`gbuffer.wgsl`)**:
   - Configure `linearSampler` with `maxAnisotropy: 16`.
   - Switch `gbuffer.wgsl` (fragment shader, where hardware screen-space quad derivatives exist!) from `textureSampleLevel(..., 0.0)` to `textureSampleSceneAniso(handle, uv)` using `textureSample()`, giving crisp 16× anisotropic texture filtering on floors, walls, and `.glb` models!
3. **Ray-Cone Mip LODs in Compute Shaders (`traverse.wgsl`)**:
   - Compute ray-cone width at hit distance $t$ and bounce roughness $r$:
     $$\text{lod} = \text{clamp}\Big(\log_2\big(\max(t \cdot \tan\theta_{\text{pixel}} + t \cdot r^2, 10^{-5}) \cdot \text{tierResolution}\big),\; 0.0,\; 8.0\Big)$$
   - Eliminates shimmering in distant/glossy reflections and reduces texture cache misses on incoherent secondary bounces.

---

### 4.5 Pillar 5 — HDR TAA, Physical 5-Mip Jimenez Bloom & 1-LSB Dithering

1. **5-Tap Catmull-Rom + YCoCg Variance-Clamped TAA (`TaaPass.ts` / `taa_resolve.wgsl`)**:
   - Samples ping-pong `taaHistoryTex[prevPingPong]` at `currUV - motion` using a **5-tap Catmull-Rom bicubic filter** (preserving crisp 1-pixel edges unlike bilinear TAA).
   - Converts the $3\times 3$ current-frame neighborhood into **YCoCg** color space, computes mean $\mu$ and standard deviation $\sigma$, and clips history to $[\mu - \gamma\sigma, \mu + \gamma\sigma]$ ($\gamma = 1.25$).
   - Applies Karis perceptual luminance weighting $w = \frac{1}{1 + \text{lum}(c)}$ during the `0.90` history blend to prevent sub-pixel specular glints from flickering, then inverts back to linear HDR RGB.
2. **5-Level Dual-Filter Jimenez HDR Bloom (`BloomPass.ts` / `bloom_downsample.wgsl` & `bloom_upsample.wgsl`)**:
   - Allocates a 5-mip half-resolution chain (`W/2` down to `W/32`, `rgba16float`).
   - **Downsample**: 13-tap bilinear box filter with **Karis partial-group firefly weighting** on Mip 0 so single bright sub-pixel highlights never explode into pulsing bloom crosses.
   - **Upsample**: 9-tap tent filter (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`) accumulating from Mip 4 back up to Mip 0 with configurable internal scatter radius.
3. **Final Composite & 1-LSB Triangular Blue-Noise Dithering (`composite.wgsl`)**:
   - Energy-conserving linear composite: `hdrFinal = mix(taaHdr, bloomHdr, bloomIntensity)` (default `bloomIntensity = 0.04`).
   - Applies Exposure + AgX / ACES tone mapping + sRGB gamma, then adds **2-sample triangular Interleaved Gradient Noise dithering** (`(ign1 - ign2) / 255.0`) before writing to the 8-bit swapchain—completely eliminating gradient banding.

---

## 5. WebGPU Hardware Limit Verification Matrix

| WebGPU Limit (Baseline Spec) | Spec Ceiling | Upgraded Max Usage | Verified Headroom |
| :--- | :---: | :---: | :--- |
| `maxStorageBuffersPerShaderStage` | **8** | **8** (`6` Scene + `2` Reservoirs in PT Temporal/Spatial) | **100% Compliant** (HDRI Alias Table uses `texture_2d`) |
| `maxSampledTexturesPerShaderStage` | **16** | **12** (`5` Scene + `7` G-Buffer) | **4 slots spare** |
| `maxStorageTexturesPerShaderStage` | **4** | **4** (`outDiffColor`, `outDiffMom`, `outSpecColor`, `outSpecMom` in DenoiseTemporal) | **100% Compliant** |
| `maxColorAttachments` (MRT) | **4** | **4** (`GBufferPass`) | **100% Compliant** |

---

## 6. Phased Implementation Roadmap

### Phase 1: Multi-Scatter GGX, Shadow-Terminator Fix & GPU Mipmaps / 16× Anisotropy
1. Implement `ggxDirectionalAlbedo`, `envBrdfApprox`, Turquin Multi-Scattering GGX compensation, and Estevez shadow-terminator/horizon normal guards in [pbr.wgsl](./src/shaders/common/pbr.wgsl), [traverse.wgsl](./src/shaders/bvh/traverse.wgsl), and [gbuffer.wgsl](./src/shaders/raster/gbuffer.wgsl).
2. Implement `src/core/MipmapGenerator.ts`, upgrade [TextureTierManager.ts](./src/core/TextureTierManager.ts) to full mip chains, enable `maxAnisotropy: 16` in [PathTracerRenderer.ts](./src/renderer/PathTracerRenderer.ts), and add ray-cone LODs in `evaluateHitSurface()`.
3. Add `tests/pbrFurnace.test.ts` validating Multi-Scatter GGX energy conservation ($\approx 1.0$) across roughness `0.05..1.0`.

### Phase 2: 2D HDRI Alias Table Texture & Direct-Light Veach Power-Heuristic MIS
1. Upgrade [LightManager.ts](./src/scene/LightManager.ts) to build `hdriAliasTex` (`rgba32float` 2D texture) weighted by $\text{luminance} \times \sin\theta$ and expose `totalEmissivePower` for exact emissive triangle hit PDFs.
2. Add `@group(1) @binding(10) hdriAliasTex` to [SharedBindGroups.ts](./src/renderer/SharedBindGroups.ts) and [bindings.wgsl](./src/shaders/common/bindings.wgsl).
3. Upgrade [light_sampling.wgsl](./src/shaders/lights/light_sampling.wgsl), [direct_light.wgsl](./src/shaders/restir/direct_light.wgsl), and [pt_initial.wgsl](./src/shaders/restir/pt_initial.wgsl) with $O(1)$ HDRI NEE sampling and Veach Power-Heuristic ($\beta = 2$) BSDF + Light MIS.
4. Add `tests/hdriAliasTable.test.ts` verifying $\sin\theta$-weighted solid-angle PDF normalization and empirical sampling accuracy.

### Phase 3: Dual-Channel Diffuse / Specular Split Denoising + Virtual Reflection Reprojection
1. Expand [FrameGraph.ts](./src/core/FrameGraph.ts) to allocate split `directDiffuse` / `directSpecular`, `indirectDiffuse` / `indirectSpecular`, and dual-channel `denoiseDiffuse[2]` / `denoiseSpecular[2]` targets.
2. Pack the primary-bounce `isSpecular` flag and half-float `firstHitDist` into `PathReservoir` ([pt_types.wgsl](./src/shaders/restir/pt_types.wgsl)) and output split Diffuse / Specular (+ `hitDist`) from `DirectLightPass` and `RestirPtSpatialPass`.
3. Upgrade [DenoiserPass.ts](./src/renderer/passes/DenoiserPass.ts), [temporal_accum.wgsl](./src/shaders/denoise/temporal_accum.wgsl), and [atrous.wgsl](./src/shaders/denoise/atrous.wgsl) with virtual reflected hit-point reprojection, roughness-adaptive specular kernel scaling, and final `envBrdfApprox` remodulation into `hdrResolvedTex`.

### Phase 4: HDR Temporal Anti-Aliasing (`TaaPass`), Physical Bloom (`BloomPass`) & Dithering
1. Implement `src/renderer/passes/TaaPass.ts` and `src/shaders/post/taa_resolve.wgsl` (5-tap Catmull-Rom bicubic history + $3\times 3$ YCoCg variance clamping).
2. Implement `src/renderer/passes/BloomPass.ts`, `src/shaders/post/bloom_downsample.wgsl`, and `src/shaders/post/bloom_upsample.wgsl` (5-mip Karis-weighted downsample + tent upsample).
3. Update [TonemapPass.ts](./src/renderer/passes/TonemapPass.ts) and [composite.wgsl](./src/shaders/raster/composite.wgsl) to blend physical HDR bloom and apply 1-LSB triangular dithering after gamma encoding.

### Phase 5: Vue 3 Quality Controls & End-to-End Visual Verification
1. Update [useRendererStore.ts](./src/ui/stores/useRendererStore.ts) and [RestirPtControls.vue](./src/ui/components/RestirPtControls.vue) with toggles/sliders for **TAA**, **Multi-Scatter GGX**, **Direct BSDF+NEE MIS**, **HDR Bloom** (`0.00 – 0.20`), and **Specular Virtual Reprojection**.
2. Run `npm run typecheck && npm run test && npm run build` and verify in live WebGPU browser view (`Split Ref|PT` energy match, crisp glossy reflections on the gold sphere and copper torus knot, supersampled TAA silhouettes, and smooth band-free Cornell gradients).

---

## 7. Incremental GPU Cost Budget (1920×1080, Discrete GPU)

| Upgrade Component | Est. Delta GPU Time | Visual ROI |
| :--- | :---: | :--- |
| Pillar 1: Multi-Scatter GGX + Shadow-Terminator Fix | `+0.05 ms` | Rich rough metals; zero dark curved-mesh creases |
| Pillar 2: 2D HDRI Alias Table + Direct BSDF/NEE MIS | `+0.35 ms` | Crisp mirror area-light highlights & HDRI sun shadows |
| Pillar 3: Dual Diffuse/Specular Split + Virtual Reproj | `+0.55 ms` | Razor-sharp moving glossy reflections |
| Pillar 4: GPU Mipmaps + 16× Anisotropy + Ray-Cone LOD | `-0.10 ms` (net cache win) | Zero texture moiré/shimmering on `.glb` assets |
| Pillar 5: Catmull-Rom YCoCg TAA + 5-Mip Bloom + Dither | `+0.45 ms` | Supersampled edges, natural emitter glow, zero banding |
| **Total Incremental Cost** | **~+1.30 ms** | Cinema-grade real-time path-traced presentation |
