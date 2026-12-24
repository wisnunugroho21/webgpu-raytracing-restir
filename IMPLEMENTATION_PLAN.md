# WebGPU ReSTIR GI Path-Tracing Renderer — Implementation Plan

## 1. Executive Summary & Architectural Vision

This document defines the step-by-step architecture and engineering roadmap for building a real-time **ReSTIR GI (Reservoir-based Spatiotemporal Importance Resampling for Global Illumination)** path-tracing renderer in the browser using **WebGPU**, **WGSL**, **TypeScript**, and **Vue 3**.

### Core Objectives
1. **Physically Based Global Illumination in Real Time**: Implement ReSTIR GI (Ouyang et al., 2021) alongside Next Event Estimation (NEE) / ReSTIR DI to achieve real-time indirect diffuse and glossy global illumination at 1 sample per pixel (1 spp) per frame.
2. **Scalable Multi-Model `.gltf` & `.glb` Pipeline**: Support loading, instancing, transforming, and unloading dozens of complex `.gltf` and `.glb` assets dynamically at runtime without blocking the main UI thread or rebuilding unchanged geometry acceleration structures.
3. **WebGPU & Ray Tracing Best Practices**: Leverage a **Hybrid Raster + Compute Ray Tracing** architecture, **Two-Level Acceleration Structures (TLAS / BLAS)** in WGSL compute shaders, bandwidth-optimized packed reservoirs, frequency-tiered `GPUBindGroup` layouts, and ring-buffered GPU timestamp profiling.
4. **Clean, Maintainable, Extensible Codebase**: Enforce strict TypeScript typing, immutable CPU state transitions (with explicit, isolated typed-array arena builders for GPU uploads), modular render passes via a lightweight FrameGraph, and testable WGSL/CPU data contracts.

---

## 2. Technology Stack & Tooling

| Layer | Technology | Rationale |
| :--- | :--- | :--- |
| **Build & Bundler** | **Vite** + Custom WGSL `#include` Plugin | Instant HMR, native ES modules, clean static shader composition (`?raw` or `vite-plugin-glsl`). |
| **Language** | **TypeScript 5.x (`strict: true`)** | Compile-time guarantees for buffer layouts, bind group contracts, and scene graph state. |
| **Graphics API** | **WebGPU** + **WGSL** | Compute shaders, storage buffers, `texture_2d_array`, hardware raster G-Buffer, and `timestamp-query`. |
| **Math Library** | **`wgpu-matrix`** | WebGPU-native column-major matrix conventions (0-to-1 clip-space depth) without extra coordinate conversions. |
| **glTF / Asset Parsing** | **`@gltf-transform/core`** + **`@gltf-transform/extensions`** + **`draco3dgltf`** + **`meshoptimizer`** | Industry-standard, extensible `.gltf` & `.glb` parsing, Draco/Meshopt decompression, and texture extraction in Web Workers. |
| **UI & State** | **Vue 3** (`<script setup lang="ts">`) + **Pinia** | Decoupled reactive inspector UI (scene tree, transform gizmos, ReSTIR debug views, GPU frame profiler) using `shallowRef` / `markRaw` so Vue proxies never touch WebGPU objects or throttle `requestAnimationFrame`. |
| **Testing & Quality** | **Vitest** + **`vue-tsc`** + **ESLint** + **Prettier** | Unit testing for SAH BVH builders, byte-alignment verification, alias tables, SFC type-checking, and WGSL syntax validation. |

---

## 3. High-Level System Architecture

Because standard WebGPU does not yet expose hardware ray-tracing pipelines (DXR / `VK_KHR_ray_tracing_pipeline`) cross-browser, the renderer uses a **Hybrid Rasterization + Compute Ray Tracing** design:
- **Primary Rays** are resolved via **WebGPU Hardware Rasterization** into a fat G-Buffer with motion vectors (maximizing hardware raster throughput and avoiding primary ray BVH traversal cost).
- **Secondary, Shadow, and Indirect Rays** are traced in **WGSL Compute Shaders** against a packed **Two-Level BVH (TLAS over BLASes)**.

```mermaid
flowchart TD
    subgraph WorkerPool["Web Worker Pool (Off-Main-Thread)"]
        GLTF["glTF / GLB Parser\n(Draco / Meshopt / KTX2)"]
        BLAS["SAH BLAS Builder\n(32-Byte Wide Nodes)"]
        Alias["Emissive Triangle &\nHDRI Alias Table Builder"]
        GLTF --> BLAS
        GLTF --> Alias
    end

    subgraph MainThread["CPU Engine Core (TypeScript)"]
        Scene["Immutable Scene Graph\n(Models, Instances, Transforms, Lights)"]
        Arena["GPU Scene Arena\n(Sub-Allocated Mega-Buffers & Texture Tiers)"]
        TLAS["Dynamic TLAS Builder\n(Per-Frame Instance AABBs)"]
        FG["Render FrameGraph\n(Ping-Pong Buffers & BindGroups)"]
        Scene --> TLAS
        BLAS --> Arena
        Alias --> Arena
        TLAS --> Arena
        Arena --> FG
    end

    subgraph GPUPipeline["WebGPU Frame Execution (WGSL)"]
        Pass1["1. G-Buffer Raster Pass\n(Depth, Normal, Albedo, PBR, Motion Vectors)"]
        Pass2["2. Direct Lighting / ReSTIR DI Pass\n(NEE Emissive + Sun/Analytic + HDRI)"]
        Pass3["3. ReSTIR GI: Initial Candidates\n(1-Bounce BSDF Sampling + NEE at Hit)"]
        Pass4["4. ReSTIR GI: Temporal Reuse\n(Motion Reprojection + M-Clamping)"]
        Pass5["5. ReSTIR GI: Spatial Reuse (x1-2)\n(Jacobian Shift + Shadow Ray Validation)"]
        Pass6["6. Spatial-Temporal Denoiser\n(SVGF / À-Trous Wavelet Filter)"]
        Pass7["7. Composite & Post-Process\n(Demodulate Combine + AgX Tone Map)"]

        Pass1 --> Pass2
        Pass1 --> Pass3
        Pass3 --> Pass4
        Pass4 --> Pass5
        Pass2 --> Pass6
        Pass5 --> Pass6
        Pass6 --> Pass7
    end

    FG --> Pass1
```

---

## 4. Directory & Codebase Structure

The codebase strictly separates **UI**, **Scene/Asset Management**, **Core WebGPU Abstractions**, **Render Passes**, and **Modular WGSL Shaders**:

```text
restir-webgpu/
├── public/
│   ├── models/                       # Sample .glb / .gltf scenes (CornellBox, Sponza, Props)
│   └── hdri/                         # Default .hdr environment maps
├── src/
│   ├── core/                         # Low-level WebGPU abstractions (Zero scene knowledge)
│   │   ├── GpuContext.ts             # Adapter/Device init, feature negotiation, device-lost recovery
│   │   ├── BufferArena.ts            # Free-list sub-allocator for large GPU storage buffers
│   │   ├── TextureTierManager.ts     # Resolution-tiered texture_2d_array allocator for glTF textures
│   │   ├── PipelineCache.ts          # Hash-cached Render & Compute pipeline creation + error scopes
│   │   ├── GpuProfiler.ts            # Ring-buffered timestamp-query profiler
│   │   └── FrameGraph.ts             # Declarative pass scheduler & ping-pong resource tracker
│   ├── scene/                        # Multi-model Scene Graph & CPU data structures
│   │   ├── SceneManager.ts           # Immutable scene state, instance registry, dirty flags
│   │   ├── Camera.ts                 # Orbit/Fly camera, jittered Halton matrices, prev-frame history
│   │   ├── MaterialRegistry.ts       # glTF Metallic-Roughness PBR material table
│   │   └── LightManager.ts           # Emissive triangle collector, analytic lights, HDRI CDF/Alias
│   ├── loaders/                      # Multi-.gltf / .glb asset pipeline
│   │   ├── GltfLoaderService.ts      # Coordinates parallel loading, caching, and worker dispatch
│   │   ├── workers/
│   │   │   ├── gltfParse.worker.ts   # Parses .gltf/.glb, decodes Draco/Meshopt, generates tangents
│   │   │   └── bvhBuild.worker.ts    # Builds binned-SAH BLAS off-thread and returns transferable buffers
│   │   └── TextureTranscoder.ts      # Resizes/pads images into TextureTierManager layers + mipmaps
│   ├── accel/                        # Ray Tracing Acceleration Structures
│   │   ├── BvhTypes.ts               # AABB, BvhNode (32-byte aligned), InstanceNode types
│   │   ├── BlasBuilder.ts            # Binned Surface Area Heuristic (SAH) triangle BVH builder
│   │   ├── TlasBuilder.ts            # Fast per-frame Top-Level BVH builder over active instances
│   │   └── AliasTable.ts             # Vose's Alias Method builder for O(1) light sampling
│   ├── renderer/                     # ReSTIR GI Renderer & Modular Passes
│   │   ├── PathTracerRenderer.ts     # Orchestrates FrameGraph, resize, accumulation, debug modes
│   │   ├── GpuStructs.ts             # Exact TypeScript mirrors of WGSL structs + byte-offset writers
│   │   └── passes/
│   │       ├── GBufferPass.ts        # Hardware raster primary visibility + velocity
│   │       ├── DirectLightPass.ts    # NEE / ReSTIR DI compute pass
│   │       ├── RestirGiInitPass.ts   # Initial GI candidate sampling & shading at secondary hit
│   │       ├── RestirGiTemporalPass.ts # Motion-vector temporal reservoir resampling
│   │       ├── RestirGiSpatialPass.ts  # Jacobian-corrected spatial reservoir resampling
│   │       ├── DenoiserPass.ts       # Temporal accumulation + À-Trous wavelet spatial filter
│   │       └── TonemapPass.ts        # Albedo remodulation, AgX/ACES tonemapping, debug views
│   ├── shaders/                      # Modular WGSL library
│   │   ├── common/
│   │   │   ├── types.wgsl            # Shared structs (Camera, Vertex, Material, BvhNode, Reservoir)
│   │   │   ├── bindings.wgsl         # Standardized @group(0) and @group(1) declarations
│   │   │   ├── math.wgsl             # Octahedral encoding, RGB9E5, ONB basis, constants
│   │   │   ├── rng.wgsl              # PCG32 / Blue-noise spatiotemporal sampler
│   │   │   └── pbr.wgsl              # glTF PBR BSDF (GGX VNDF sampling, Smith G2, Fresnel, MIS)
│   │   ├── bvh/
│   │   │   ├── intersect.wgsl        # Ray-Triangle (Möller-Trumbore) & Ray-AABB slab test
│   │   │   └── traverse.wgsl         # Short-stack TLAS -> BLAS instanced ray traversal & shadow ray
│   │   ├── lights/
│   │   │   └── light_sampling.wgsl   # Alias table O(1) emissive triangle + HDRI importance sampling
│   │   ├── restir/
│   │   │   ├── reservoir.wgsl        # GI Reservoir packing/unpacking, WRS update, Jacobian math
│   │   │   ├── gi_initial.wgsl       # Initial BSDF bounce + direct light evaluation at x_s
│   │   │   ├── gi_temporal.wgsl      # Reprojection, geometric rejection, temporal WRS merge
│   │   │   └── gi_spatial.wgsl       # Neighbor search, Jacobian |J|, visibility ray, pairwise MIS
│   │   ├── denoise/
│   │   │   ├── temporal_accum.wgsl   # Moments & history length accumulation
│   │   │   └── atrous.wgsl           # Edge-stopping À-Trous wavelet filter
│   │   └── raster/
│   │       ├── gbuffer.wgsl          # Vertex/Fragment shaders for primary G-Buffer + velocity
│   │       └── composite.wgsl        # Fullscreen triangle tonemap & debug visualizer
│   ├── ui/                           # Vue 3 Frontend (Decoupled Overlay)
│   │   ├── App.vue
│   │   ├── composables/
│   │   │   └── useWebGpuRenderer.ts  # Lifecycle composable holding PathTracerRenderer via shallowRef/markRaw
│   │   ├── stores/
│   │   │   └── useRendererStore.ts   # Pinia Setup Store (readonly state + immutable update actions)
│   │   └── components/
│   │       ├── ViewportCanvas.vue    # WebGPU <canvas>, ResizeObserver, drag-and-drop .glb/.gltf handler
│   │       ├── SceneOutliner.vue     # Multi-model tree, add/duplicate/remove, transform editor
│   │       ├── RestirControls.vue    # Toggle Temporal/Spatial, M-cap, bounce count, denoiser
│   │       ├── DebugModeSelector.vue # Final, GI Only, Direct Only, Normals, Motion, BVH Heatmap
│   │       └── ProfilerPanel.vue     # Throttled per-pass ms breakdown, FPS, VRAM & triangle counts
│   └── main.ts
├── tests/
│   ├── structAlignment.test.ts       # Verifies CPU ArrayBuffer writers match WGSL std430/std140 offsets
│   ├── blasTlas.test.ts              # Ray-BVH intersection correctness against brute-force triangles
│   ├── aliasTable.test.ts            # Verifies PDF normalization & sampling distribution
│   └── reservoirMath.test.ts         # Verifies WRS, octahedral packing, and Jacobian edge cases
├── package.json
├── tsconfig.json
└── vite.config.ts
```

---

## 5. Deep-Dive Technical Design

### 5.1 Multi-Model `.gltf` / `.glb` Loading & Memory Architecture

Loading **many** distinct `.gltf` and `.glb` files requires solving three WebGPU constraints:
1. **No arbitrary unbounded bindless texture arrays** in baseline WebGPU.
2. **`maxStorageBuffersPerShaderStage` limit** (default is 8 in baseline WebGPU; we request adapter limits up to hardware max, and consolidate geometry into unified mega-buffers).
3. **Dynamic instancing & transforms** without stalling the render loop.

#### Unified Geometry Mega-Buffers (`BufferArena`)
Instead of creating per-mesh `GPUBuffer` bindings (which cannot be indexed dynamically in WGSL), all loaded models sub-allocate into global storage buffers managed by a free-list `BufferArena` (auto-growing via `copyBufferToBuffer` when capacity is exceeded):
- `GlobalVertexBuffer` (`array<PackedVertex>`): 48 bytes/vertex (16-byte aligned: `pos_uvX: vec4<f32>`, `norm_uvY: vec4<f32>`, `tangent: vec4<f32>`).
- `GlobalIndexBuffer` (`array<u32>`): Contiguous triangle indices.
- `GlobalBlasNodeBuffer` (`array<BvhNode>`): All models' BLAS nodes live in one global buffer; each mesh stores a `blasRootOffset: u32`.
- `GlobalMeshDescBuffer` (`array<MeshDescriptor>`): Maps `meshId -> { vertexOffset, indexOffset, blasRootOffset, materialId }`.
- `GlobalInstanceBuffer` (`array<InstanceDescriptor>`): Maps `instanceId -> { objectToWorld, worldToObject, prevObjectToWorld, meshId, materialOverrideId }`.

#### Tiered `texture_2d_array` System (`TextureTierManager`)
To render dozens of `.gltf` models with unique textures inside a single WGSL compute shader without exceeding texture binding limits:
- Create **3 global `texture_2d_array<f32>` bindings** organized by resolution tier:
  - `Tier0`: `512 x 512` (up to `maxTextureArrayLayers`, typically 256 layers)
  - `Tier1`: `1024 x 1024` (up to 256 layers)
  - `Tier2`: `2048 x 2048` (up to 128–256 layers)
- When a `.gltf` or `.glb` texture is loaded, it is transcoded/resampled (in a worker via `OffscreenCanvas` / `createImageBitmap`) into the closest tier (or BC7 compressed tier if `texture-compression-bc` is enabled).
- Each material texture slot (BaseColor, Normal, MetallicRoughness, Emissive) stores a compact `TextureHandle { tier: u32, layer: u32, uvTransformIndex: u32 }` inside `MaterialGPU`.
- A single shared WGSL helper `sampleSceneTexture(handle: TextureHandle, uv: vec2<f32>, lod: f32) -> vec4<f32>` switches on `handle.tier` (`0`, `1`, `2`, or `NONE`) using `textureSampleLevel` (mandatory in compute shaders where implicit derivatives do not exist!).

---

### 5.2 Two-Level Acceleration Structure (TLAS & BLAS)

#### BLAS (Bottom-Level Acceleration Structure — Per Unique Mesh)
- Built **once** in `bvhBuild.worker.ts` when a `.gltf`/`.glb` primitive is imported, using **16-bin Surface Area Heuristic (SAH)**.
- Triangles are reordered in the mesh's index slice so leaf nodes reference contiguous triangles (`firstTriOffset`, `triCount`).
- **32-Byte Cache-Aligned `BvhNode` Layout**:
  ```wgsl
  struct BvhNode {
      aabbMin : vec3<f32>,
      leftOrFirst : u32,   // Interior: left child index | Leaf: first triangle offset
      aabbMax : vec3<f32>,
      triCount : u32,      // 0 = Interior node (right child is leftOrFirst + 1 or explicit), >0 = Leaf
  }; // Exactly 32 bytes (2 x vec4)
  ```
- Ordering children during traversal by ray-AABB entry distance (`tNearLeft < tNearRight`) pushes the farther child onto a small thread-local stack (`array<u32, 24>`) and visits the closer child immediately, dramatically shortening shadow and GI ray traversal.

#### TLAS (Top-Level Acceleration Structure — Scene Instances)
- Built over all active `SceneInstance` world-space AABBs (`N` is typically $10$ to $5,000$ instances).
- Rebuilding a TLAS for $2,000$ instances on CPU with binned SAH takes **< 0.3 ms** and uploads a tiny buffer (`~64 KB`).
- Moving, rotating, scaling, duplicating, or deleting any `.gltf` model updates `InstanceDescriptor` (`prevObjectToWorld` preserved for accurate motion vectors!) and rebuilds **only the TLAS**—zero BLAS rebuilds.
- **Two-Level Traversal in WGSL (`traverse.wgsl`)**:
  1. Traverse TLAS in world space.
  2. Upon hitting a TLAS leaf (`instanceId`), transform the ray origin and direction into object space via `instance.worldToObject` and enter the target mesh's `blasRootOffset` in `GlobalBlasNodeBuffer`.
  3. Provide two specialized entry points:
     - `traceClosestHit(ray) -> HitInfo` (for GI candidate rays).
     - `traceAnyHitShadow(ray, maxDist) -> bool` (early-exit as soon as *any* opaque/alpha-tested triangle blocks the segment, ~2x faster for NEE & ReSTIR spatial visibility rays).

---

### 5.3 WebGPU BindGroup Frequency Architecture

Following WebGPU best practices, bind groups are partitioned by **update frequency** to minimize state churn across passes:

| Group | Frequency | Contents |
| :--- | :--- | :--- |
| `@group(0)` | **Per-Frame Global** | `FrameUniforms` (jittered/unjittered ViewProj, prevViewProj, cameraPos, frameIndex, resolution, ReSTIR flags, blue-noise offsets) + Blue-Noise Texture + Linear/Nearest Samplers. |
| `@group(1)` | **Scene Database** | `GlobalVertexBuffer`, `GlobalIndexBuffer`, `GlobalBlasNodeBuffer`, `TlasNodeBuffer`, `GlobalMeshDescBuffer`, `GlobalInstanceBuffer`, `MaterialBuffer`, `EmissiveAliasBuffer`, `Tier0/1/2` Texture Arrays, `HdriTexture` + `HdriAliasBuffer`. |
| `@group(2)` | **G-Buffer & History** | Current G-Buffer textures (`Depth`, `NormalRoughness`, `AlbedoMetallic`, `EmissiveId`, `MotionVectors`) + Previous Frame G-Buffer (`PrevDepth`, `PrevNormalRoughness`) for temporal validation. |
| `@group(3)` | **Pass-Specific IO** | Ping-pong Reservoir storage buffers (`ReservoirsInit`, `ReservoirsPrev`, `ReservoirsCurr`) or Denoiser ping-pong irradiance `storage_texture`s. |

---

### 5.4 ReSTIR GI Mathematical & Algorithmic Specification

Based on *ReSTIR GI: Path Resampling for Real-Time Path Tracing* (Ouyang et al., HPG 2021), each pixel maintains a **GI Reservoir** representing a resampled indirect sub-path starting at primary visible surface point $x_v$ and hitting secondary surface point $x_s$.

#### Memory-Optimized GPU GI Reservoir Struct (48 Bytes, 16-Byte Aligned)
Storing uncompressed `vec3<f32>` fields would consume ~96 bytes/pixel (~600 MB/s extra bandwidth per pass at 1080p60). We pack normals and radiance cleanly:

```wgsl
struct GiReservoir {
    samplePos       : vec3<f32>, // World-space secondary hit position x_s (12B)
    packedSampleNorm: u32,       // Octahedral encoded normal n_s (2x snorm16 -> 4B)
    visiblePos      : vec3<f32>, // World-space primary hit position x_v (12B)
    packedVisNorm   : u32,       // Octahedral encoded normal n_v (2x snorm16 -> 4B)
    packedRadiance  : u32,       // Outgoing radiance L_o(x_s -> x_v) in RGB9E5 shared-exponent HDR format (4B)
    weightSum       : f32,       // Running RIS weight sum w_sum (or unbiased contribution weight W) (4B)
    targetPdf       : f32,       // Cached target function p_hat at selected sample (4B)
    M_and_age       : u32,       // Low 16 bits: sample count M | High 16 bits: sample age (4B)
}; // Total: 48 bytes (3 x 16 bytes, zero implicit WGSL padding bugs!)
```

#### Target Function $\hat{p}_p(x_s)$ at Pixel $p$
At pixel $p$ with visible surface $(x_v^p, n_v^p)$ and outgoing view direction $\omega_o$, for candidate sample $(x_s, L_o(x_s))$ with direction $\omega_i = \text{normalize}(x_s - x_v^p)$:
$$\hat{p}_p(x_s) = \text{luminance}\Big( f_r^{\text{demod}}(x_v^p, \omega_o, \omega_i) \cdot L_o(x_s) \cdot \max(0, n_v^p \cdot \omega_i) \Big)$$
*(Using albedo-demodulated BSDF evaluation ensures dark textures do not starve indirect irradiance reservoirs, preserving crisp texture detail during denoising and final remodulation.)*

#### Pass-by-Pass ReSTIR GI Pipeline

1. **Pass 1 — Primary G-Buffer Raster Pass (`GBufferPass`)**
   - Hardware rasterizes all active instances using `@builtin(instance_index)` to index `GlobalInstanceBuffer`.
   - Outputs MRTs:
     - `rt0` (`rgba16float`): Octahedral Normal (`.xy`), Linear Roughness (`.z`), Linear View-Z Depth (`.w`).
     - `rt1` (`rgba8unorm`): BaseColor (`.rgb`), Metallic (`.a`).
     - `rt2` (`rgba16float`): Screen-space Motion Vector `currUV - prevUV` (`.xy`), Depth Gradient `fwidth(z)` (`.z`), Material/Instance hash (`.w`).
     - `rt3` (`rgba16float`): Direct Emissive Radiance (`.rgb`).

2. **Pass 2 — Direct Illumination Pass (`DirectLightPass`)**
   - Evaluates 1-bounce direct lighting at $x_v$ via Multiple Importance Sampling (MIS) between **Light Sampling** (Vose's Alias Table over emissive triangles + Analytic Sun/Lights + HDRI Alias Table) and **BSDF Sampling** (optional ReSTIR DI 1-tap temporal/spatial pass for scenes with thousands of emissive triangles).
   - Writes demodulated direct diffuse & specular lighting.

3. **Pass 3 — ReSTIR GI: Initial Candidate Generation (`RestirGiInitPass`)**
   - For each valid G-Buffer pixel $x_v$:
     1. Importance-sample the glTF PBR BSDF (choosing between VNDF GGX specular lobe and cosine-weighted diffuse lobe according to Fresnel lobe weights) to get direction $\omega_i$ and solid-angle PDF $p(\omega_i)$.
     2. Trace closest-hit ray $(x_v + n_v \epsilon, \omega_i)$ through `TLAS -> BLAS`.
     3. **Environment Miss**: If the ray escapes to the sky, evaluate HDRI radiance (weighted with MIS against Pass 2 if direct HDRI is enabled, or treated as distant sample with large virtual distance).
     4. **Surface Hit $x_s$**: Interpolate vertex attributes & material at $x_s$. Evaluate outgoing radiance $L_o(x_s \to x_v)$ using NEE (1 shadow ray to alias-sampled light/HDRI) + optional 2nd-bounce Russian Roulette path continuation for multi-bounce color bleeding.
     5. Initialize reservoir $R_{\text{init}}$ with $M = 1$ and RIS weight $w = \frac{\hat{p}(x_s)}{p(\omega_i)}$.

4. **Pass 4 — ReSTIR GI: Temporal Resampling (`RestirGiTemporalPass`)**
   - Compute previous-frame pixel coordinates via `prevUV = currUV - motionVector`.
   - Perform $2\times 2$ bilinear footprint lookup in `PrevGBuffer` to find valid temporal history pixel(s) passing geometric similarity thresholds:
     - Relative depth difference $|z_{\text{curr}} - z_{\text{prev}}| / z_{\text{curr}} < 0.1$
     - Normal similarity $\text{dot}(n_v^{\text{curr}}, n_v^{\text{prev}}) > 0.9$
   - **Temporal clamping & staleness control**:
     - Clamp `R_prev.M = min(R_prev.M, M_TEMPORAL_MAX)` (default `20`) so dynamic moving `.glb` models and moving lights update rapidly without ghosting.
     - Periodic or age-based validation (`age > MAX_SAMPLE_AGE`): optionally re-evaluate or decay stale samples so moving shadows at $x_s$ update cleanly.
   - Merge $R_{\text{prev}}$ into $R_{\text{init}}$ via Weighted Reservoir Sampling (WRS), computing unbiased contribution weight:
     $$W = \frac{w_{\text{sum}}}{M \cdot \hat{p}_p(x_s^*)}$$

5. **Pass 5 — ReSTIR GI: Spatial Resampling (`RestirGiSpatialPass`, 1–2 Ping-Pong Iterations)**
   - Select $K$ spatial neighbors ($K = 3\text{ to }5$) in a blue-noise rotated disk of radius $R_{\text{spatial}}$ (e.g. `32 px`, shrinking dynamically when $M$ is already saturated).
   - Reject neighbors failing plane-distance or normal thresholds ($\text{dot}(n_v^p, n_v^q) < 0.85$).
   - **Geometry Shift Jacobian Determinant $|J_{q \to p}|$**:
     - Neighbor $q$'s sample $x_s^q$ was generated wrt solid angle at $x_v^q$. Converting solid-angle density from $x_v^q$ to $x_v^p$ requires the Jacobian determinant:
       $$|J_{q \to p}| = \frac{|\cos \theta_s^p|}{\|x_s^q - x_v^p\|^2} \cdot \frac{\|x_s^q - x_v^q\|^2}{|\cos \theta_s^q|}$$
       where $\theta_s^p$ is the angle between sample normal $n_s^q$ and $(x_v^p - x_s^q)$, and $\theta_s^q$ is the angle between $n_s^q$ and $(x_v^q - x_s^q)$.
     - Reject invalid shifts ($\cos \theta_s^p \le 0$ back-facing shifts) and clamp extreme Jacobians ($|J_{q \to p}| \in [0.1, 10.0]$) to eliminate correlation fireflies in tight corners.
   - **Visibility Validation Ray**:
     - Trace an early-exit shadow ray `traceAnyHitShadow(x_v^p, x_s^q)` to verify that $x_s^q$ is mutually visible from $x_v^p$. If occluded, set shifted target PDF $\hat{p}_p(x_s^q) = 0$ so light never leaks through thin walls!
   - **Pairwise MIS Weights**:
     - Combine canonical pixel reservoir $p$ and valid spatial neighbors $q_1 \dots q_k$ using defensive pairwise MIS weights (Bitterli 2022) to maintain unbiasedness across heterogeneous surfaces.

6. **Pass 6 & Pass 7 — Demodulated Shading, SVGF / À-Trous Denoising & Composition**
   - Evaluate final GI contribution using the surviving reservoir sample $x_s^*$:
     $$L_{\text{GI}}(x_v) = f_r^{\text{demod}}(x_v, \omega_o, \omega_i^*) \cdot L_o(x_s^*) \cdot \max(0, n_v \cdot \omega_i^*) \cdot W$$
   - Separate Diffuse GI and Specular GI (or run a roughness-adaptive variance-guided **À-Trous Wavelet Filter** over 3–4 iterations with step sizes $1, 2, 4, 8$).
   - Remodulate with G-Buffer `BaseColor` / Fresnel specular albedo, add Direct Illumination + Emissive, apply **AgX / ACES Filmic Tone Mapping**, and output to the swapchain texture.

---

## 6. Step-by-Step Implementation Roadmap

Each phase produces a **runnable, visually verifiable milestone** before adding the next layer of complexity.

### Phase 1: Project Scaffolding, WebGPU Core & WGSL Build Pipeline
**Goal**: Initialize the application shell, WebGPU device negotiation, WGSL module bundler, and GPU timestamp profiler.
1. Initialize Vite + Vue 3 (`@vitejs/plugin-vue`) + Pinia + TypeScript (`strict: true`, `noUncheckedIndexedAccess: true`, `vue-tsc`).
2. Implement `GpuContext.ts`:
   - Request high-performance `GPUAdapter`.
   - Negotiate optional features gracefully (`timestamp-query`, `texture-compression-bc`, `float32-filterable`, `shader-f16`) and request elevated `maxStorageBufferBindingSize` & `maxBufferSize` limits for large multi-glTF scenes.
   - Register `device.lost` and `uncapturederror` handlers with descriptive UI error reporting.
3. Write a lightweight Vite WGSL `#include` preprocessor plugin (`vite-plugin-wgsl-include`) supporting line-mapped imports across `src/shaders/**`.
4. Implement `BufferArena.ts`, `PipelineCache.ts` (wrapping `device.pushErrorScope('validation')` in dev mode), `GpuProfiler.ts`, and `FrameGraph.ts`.
5. **Deliverable & Verification**: Blank canvas rendering a procedural fullscreen triangle with live FPS & GPU pass timestamp readout in the Vue 3 UI (`ProfilerPanel.vue`), plus Vitest test suite passing struct byte-alignment checks.

---

### Phase 2: Multi-Model `.gltf` / `.glb` Asset Pipeline & Hybrid G-Buffer
**Goal**: Load multiple `.gltf` and `.glb` files concurrently, manage instances/transforms, and render the complete primary G-Buffer + Motion Vectors.
1. Implement `gltfParse.worker.ts` using `@gltf-transform/core`:
   - Support `.glb` binary buffers, external/embedded `.gltf` URIs, Draco (`KHR_draco_mesh_compression`), and Meshopt (`EXT_meshopt_compression`).
   - Triangulate primitives, compute missing MikkTSpace/Lengyel tangents and flat/smooth normals, and extract PBR material properties + texture blobs.
2. Implement `TextureTierManager.ts` (`512`, `1024`, `2048` `texture_2d_array` pools) and `BufferArena` geometry uploaders.
3. Implement `SceneManager.ts` & `Camera.ts`:
   - Immutable scene state operations (`addModel`, `instantiateModel`, `updateInstanceTransform`, `removeInstance`).
   - Store previous frame `ViewProj` and `prevObjectToWorld` per instance.
4. Implement `GBufferPass.ts` and `gbuffer.wgsl` + debug visualization modes in `composite.wgsl` (Albedo, Octahedral Normals, Roughness/Metallic, Depth, Screen-Space Motion Vectors).
5. Build Vue 3 drag-and-drop loader (`ViewportCanvas.vue`) + `SceneOutliner.vue` to load 5–10 distinct `.glb` models simultaneously and move/rotate them interactively.
6. **Deliverable & Verification**: Dragging multiple `.glb`/`.gltf` assets onto the viewport renders crisp G-Buffer channels and verified zero-velocity on static objects / accurate pixel-delta velocity on moving instances or camera motion.

---

### Phase 3: Two-Level BVH (BLAS + TLAS) & Reference Compute Path Tracer
**Goal**: Trace rays accurately in WGSL across all loaded `.gltf`/`.glb` instances and establish a **ground-truth Monte Carlo Path Tracer** (progressive accumulation) to validate ReSTIR GI against.
1. Implement `BlasBuilder.ts` (16-bin SAH, 32-byte `BvhNode` packing) inside `bvhBuild.worker.ts` so loading heavy models never drops frames.
2. Implement `TlasBuilder.ts` on CPU over active `SceneInstance` world AABBs; trigger automatic TLAS rebuild whenever any instance transform changes.
3. Implement `intersect.wgsl` and `traverse.wgsl`:
   - Watertight/Möller-Trumbore ray-triangle intersection, ordered ray-AABB slab test, short-stack TLAS-to-BLAS instanced traversal, and BVH traversal heatmap counter (`nodesVisited`).
4. Implement `pbr.wgsl` (glTF 2.0 Metallic-Roughness BSDF: GGX Smith height-correlated $G_2$, VNDF specular importance sampling, Schlick Fresnel, cosine-weighted diffuse, energy conservation).
5. Implement `AliasTable.ts` + `light_sampling.wgsl` for $O(1)$ importance sampling of emissive mesh triangles across all loaded `.glb` instances + Equirectangular `.hdr` environment map.
6. Build a **Reference Progressive Path Tracer mode** (accumulating N frames when camera/scene is static).
7. **Deliverable & Verification**: Toggleable "Ground Truth Reference PT" mode and "BVH Heatmap" debug mode. Unit tests verify ray-TLAS/BLAS hits match brute-force intersection 100%, and converged multi-bounce Cornell Box + glTF props show zero energy loss or black NaN pixels.

---

### Phase 4: Direct Illumination & ReSTIR GI Core (Initial + Temporal Reuse)
**Goal**: Achieve real-time 1-spp indirect global illumination with temporal resampling.
1. Implement `DirectLightPass.ts` (MIS between NEE Alias Table light sampling and BSDF sampling, with `traceAnyHitShadow` visibility).
2. Implement `reservoir.wgsl`:
   - `GiReservoir` 48-byte struct, RGB9E5 radiance packing, `snorm16x2` octahedral normal packing, WRS `updateReservoir()`, and unbiased weight calculation.
3. Implement `RestirGiInitPass.ts` (`gi_initial.wgsl`):
   - Sample 1st bounce from primary G-Buffer surface $x_v \to x_s$.
   - Evaluate direct NEE lighting at secondary hit $x_s$ (plus optional 2nd-bounce throughput cache/continuation) and store initial reservoir.
4. Implement `RestirGiTemporalPass.ts` (`gi_temporal.wgsl`):
   - Motion-vector reprojection using `PrevGBuffer` depth/normal rejection.
   - Ping-pong reservoir buffers (`Reservoirs[frame % 2]`, `Reservoirs[(frame + 1) % 2]`).
   - Temporal $M$-capping (`M_max = 20`) and sample age tracking.
5. **Deliverable & Verification**: Real-time indirect bounce lighting at 60 FPS; compare converged frame average against Phase 3 Ground Truth Reference PT to verify zero systematic darkening or color shift.

---

### Phase 5: ReSTIR GI Spatial Reuse, Jacobian Validation & Unbiased MIS
**Goal**: Rapidly converge indirect lighting in disoccluded regions and dynamic scenes in 1–2 frames via spatial neighbor sharing.
1. Implement `RestirGiSpatialPass.ts` (`gi_spatial.wgsl`):
   - Blue-noise rotated Vogel disk neighbor selection ($K = 3\text{--}5$ taps, configurable 1 or 2 spatial ping-pong passes).
   - Surface similarity rejection (normal dot product & co-planar depth plane check).
   - Implement exact **Geometry Shift Jacobian Determinant $|J_{q \to p}|$** with back-face rejection and configurable Jacobian clamp threshold.
   - Trace `traceAnyHitShadow(x_v^p, x_s^q)` visibility check to prevent light leaking across occluders.
   - Implement **Pairwise MIS weights** so spatial reuse remains unbiased where surface roughness or orientation varies.
2. Add interactive UI toggles in `RestirControls.vue` to inspect:
   - *Initial Candidates Only* vs. *Temporal Only* vs. *Temporal + Spatial (1 pass)* vs. *Temporal + Spatial (2 passes)* vs. *Ground Truth Reference*.
3. **Deliverable & Verification**: Moving a bright emissive `.glb` model or opening a door in a multi-model room updates global illumination smoothly without light leaks through walls or corner fireflies.

---

### Phase 6: Spatiotemporal Denoising, Post-Processing & Polish
**Goal**: Transform 1-spp ReSTIR GI output into clean, presentation-grade real-time imagery with production UX.
1. Implement `DenoiserPass.ts`:
   - `temporal_accum.wgsl`: Accumulate demodulated GI irradiance + luminance 1st/2nd moments ($\mu, \sigma^2$) with history-length tracking on disocclusions.
   - `atrous.wgsl`: Variance-guided 4-iteration À-Trous wavelet filter using edge-stopping weights (normal power, plane-aligned depth gradient, roughness, and variance-normalized luminance difference).
2. Implement `TonemapPass.ts` (`composite.wgsl`):
   - Remodulate denoised indirect irradiance with G-Buffer albedo/specular reflectance.
   - Combine Direct + Indirect + Emissive.
   - Support **AgX** (default, superior highlight desaturation) and **ACES Filmic** tone mappers, exposure EV slider, and sRGB gamma output.
3. Add **Preset Multi-Model Scenes** (e.g., *Cornell Box + DamagedHelmet + FlightHelmet*, *Modular Architectural Interior with Dynamic Emissive Lamps*) and JSON scene layout save/load.
4. Perform final GPU optimization pass using `GpuProfiler.ts` (workgroup size tuning `8x8` vs `16x8`, occupancy checks, dead buffer cleanup on model removal).

---

## 7. WebGPU, WGSL & Engineering Best Practices Checklist

### 7.1 WGSL Struct Alignment & Memory Safety (Critical Pitfall Prevention)
- **Never use bare `vec3<f32>` without an adjacent 4-byte scalar (`f32`/`u32`/`i32`)** inside `storage` or `uniform` structs. In WGSL, `vec3<f32>` has `align(16)` and `size(12)`, which silently shifts trailing fields if padded incorrectly on the TypeScript side.
- Every shared struct in `src/shaders/common/types.wgsl` **must** have a 1-to-1 TypeScript layout descriptor in `src/renderer/GpuStructs.ts` covered by `tests/structAlignment.test.ts` validating exact byte size (`% 16 === 0`) and field offsets.
- **No implicit derivatives in Compute Shaders**: Always use `textureSampleLevel(..., lod)` in ray-tracing compute passes (using `lod = 0.0` or ray-cone / distance-estimated mip level at secondary hits to reduce texture cache thrashing).

### 7.2 Ray Tracing Numerical Stability & Firefly Control
- **Self-Intersection Avoidance**: Offset ray origins along geometric normal (`x + n * max(1e-4, 1e-3 * length(x))` or Wächter & Binder `offset_ray()` bit-manipulation) to prevent shadow acne at large world coordinates.
- **NaN / Inf Guards**: Guard every division (`max(denom, 1e-6)`), normalize safe vectors, and clamp `isnan` / negative radiance values before storing into `GiReservoir` or temporal history buffers—a single `NaN` in temporal ReSTIR or SVGF spreads across the screen via spatial reuse!
- **Roughness Clamping / Path Regularization**: Clamp secondary hit roughness (`roughness_s = max(roughness_s, 0.15)`) when evaluating NEE at $x_s$ so caustic-like glossy-to-glossy paths do not create high-variance fireflies in GI reservoirs.

### 7.3 Code Quality & Software Architecture Standards
- **Immutability & Vue Reactivity Isolation**:
  - Scene graph metadata, camera configs, UI settings, and model manifests follow strict immutability (`readonly` properties, immutable spread updates in Pinia Setup Store actions).
  - **Never wrap WebGPU host objects (`GPUDevice`, `GPUBuffer`, `GPUTexture`), typed arrays, or `PathTracerRenderer` inside deep Vue `ref()` / `reactive()` proxies**—Vue's `Proxy` interception breaks native WebGPU internal slots and adds overhead to hot paths. Always store engine instances using `markRaw()` / `shallowRef()` inside `useWebGpuRenderer.ts`, and throttle GPU profiler metric pushes to Pinia (`~4–10 Hz`) so DOM updates never compete with the 60+ FPS render loop.
  - Explicit typed-array mutations (`Float32Array` / `Uint32Array`) are strictly isolated inside `BufferArena`, `BlasBuilder`, and `TlasBuilder` with clear rationale comments for zero-GC frame budgets.
- **Zero Main-Thread Stalls**:
  - Never call `buffer.mapAsync()` synchronously in the render loop; use a 3-slot ring buffer for `GpuProfiler` timestamp readbacks.
  - Offload all `.gltf`/`.glb` binary decompression, tangent generation, and SAH BLAS construction to Web Workers using `Transferable` `ArrayBuffer`s (`postMessage(payload, [buffer])` — zero copy).
- **Explicit GPU Resource Lifecycle**: Every dynamically unloaded `.gltf` model frees its `BufferArena` slices and `TextureTierManager` array layers; resizing the viewport cleanly destroys old G-Buffer and reservoir textures via `FrameGraph.resize()`.
- **Descriptive Naming & Modularity**: Follow verb-noun function naming (`buildTopLevelBvh`, `reprojectTemporalReservoir`, `allocateTextureLayer`), keep functions focused (< 50 lines), and replace all magic numbers with named constants (`MAX_TEMPORAL_M = 20`, `BVH_STACK_SIZE = 24`, `JACOBIAN_MAX_CLAMP = 10.0`).

---

## 8. Testing, Validation & Performance Targets

### 8.1 Automated & Visual Verification Strategy
1. **Unit Tests (Vitest)**:
   - `structAlignment.test.ts`: Validates byte offsets of `CameraUniforms`, `PackedVertex`, `MaterialGPU`, `BvhNode`, `InstanceDescriptor`, and `GiReservoir`.
   - `blasTlas.test.ts`: Generates randomized multi-instance transformed meshes and verifies 10,000 random rays against `TlasBuilder` + `BlasBuilder` match brute-force triangle intersection (`t`, `instanceId`, `primId`, `barycentrics`).
   - `aliasTable.test.ts`: Chi-squared distribution test confirming Vose's Alias Table samples emissive triangles proportional to `area * luminance`.
   - `reservoirMath.test.ts`: Tests octahedral normal round-trip error (< `1e-4`), RGB9E5 dynamic range, WRS selection probabilities, and Jacobian determinant symmetry ($|J_{q \to p}| \cdot |J_{p \to q}| = 1$).
2. **Ground-Truth Furnace & Convergence Tests**:
   - **White Furnace Test**: Smooth and rough spheres inside a uniform `1.0` white environment must render uniformly `1.0` (verifying GGX VNDF energy conservation).
   - **Reference PT A/B Split-Screen**: Built-in split-screen slider comparing live **ReSTIR GI** against **1024-spp Converged Reference Path Tracer** to catch bias, energy loss, or light leaks during shader edits.

### 8.2 Target Performance Budget (1920×1080, Mid-Range Discrete GPU, ~500K Triangles across 25 `.glb` Instances)

| Frame Pass | Target GPU Time | Bandwidth / Optimization Note |
| :--- | :---: | :--- |
| CPU TLAS Update & Uniform Upload | `< 0.3 ms` | Only rebuilds TLAS over instance AABBs |
| 1. Primary G-Buffer Raster Pass | `~0.5 ms` | Hardware depth + MRT rasterization |
| 2. Direct Lighting (NEE / ReSTIR DI) | `~1.2 ms` | O(1) Alias Table + early-exit `anyHit` shadow ray |
| 3. ReSTIR GI: Initial Candidates | `~2.5 ms` | 1 BSDF ray + 1 NEE shadow ray at $x_s$ |
| 4. ReSTIR GI: Temporal Reuse | `~0.4 ms` | 48-byte packed reservoirs, coalesced `8x8` tiles |
| 5. ReSTIR GI: Spatial Reuse (1 pass, $K=4$) | `~2.2 ms` | Jacobian filter rejects invalid neighbors *before* shadow ray |
| 6. Spatiotemporal Denoiser (4x À-Trous) | `~1.4 ms` | `rgba16float` ping-pong compute |
| 7. Remodulate + AgX Tonemap | `~0.2 ms` | Single fullscreen triangle pass |
| **Total Frame Budget** | **~8.7 ms (> 100 FPS)** | Comfortably within 16.6 ms (60 FPS) budget |
