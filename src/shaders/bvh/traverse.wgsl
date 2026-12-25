// ============================================================================
// Unified Single-Stack 64-Byte Dual-Child BVH2 Traversal (TLAS + Instanced BLAS)
// + L1 Texture-Cached Pre-Packed Triangle Intersection & Fast Surface Eval
// ============================================================================

#include "../common/bindings.wgsl"
#include "../common/pbr.wgsl"
#include "./intersect.wgsl"

// Bit 31 tags deferred TLAS leaf instance slots pushed onto the unified stack so one
// `array<u32, 24>` serves both TLAS and BLAS without allocating two separate private stacks.
const BVH_STACK_SIZE : u32 = 24u;
const TLAS_LEAF_TAG : u32 = 0x80000000u;

// Reciprocal ray direction with tiny signed clamp to avoid IEEE-754 div-by-zero NaNs
// when a ray travels strictly parallel to a world or object-space AABB slab axis.
fn safeInvDir(d : vec3<f32>) -> vec3<f32> {
    let sx = select(d.x, select(-1e-8, 1e-8, d.x >= 0.0), abs(d.x) < 1e-8);
    let sy = select(d.y, select(-1e-8, 1e-8, d.y >= 0.0), abs(d.y) < 1e-8);
    let sz = select(d.z, select(-1e-8, 1e-8, d.z >= 0.0), abs(d.z) < 1e-8);
    return vec3<f32>(1.0 / sx, 1.0 / sy, 1.0 / sz);
}

fn testBlasLeafClosest(
    instSlot : u32,
    triAccelOffset : u32,
    firstTri : u32,
    triCount : u32,
    localOrigin : vec3<f32>,
    localDir : vec3<f32>,
    bestHit : ptr<function, HitInfo>
) {
    let baseGlobalTri = triAccelOffset + firstTri;
    for (var i : u32 = 0u; i < triCount; i = i + 1u) {
        let tri = loadPrepackedTri(baseGlobalTri + i);
        let th = intersectTrianglePrepacked(
            localOrigin, localDir, tri.v0, tri.e1, tri.e2, 1e-4, (*bestHit).t
        );
        if (th.hit) {
            (*bestHit).t = th.t;
            (*bestHit).u = th.u;
            (*bestHit).v = th.v;
            (*bestHit).instanceSlot = instSlot;
            (*bestHit).triIndex = firstTri + i;
            (*bestHit).hit = true;
        }
    }
}

fn testBlasLeafAnyHit(
    triAccelOffset : u32,
    firstTri : u32,
    triCount : u32,
    localOrigin : vec3<f32>,
    localDir : vec3<f32>,
    maxDist : f32
) -> bool {
    let baseGlobalTri = triAccelOffset + firstTri;
    for (var i : u32 = 0u; i < triCount; i = i + 1u) {
        let tri = loadPrepackedTri(baseGlobalTri + i);
        if (intersectTriangleAnyHitPrepacked(
            localOrigin, localDir, tri.v0, tri.e1, tri.e2, 1e-4, maxDist
        )) {
            return true;
        }
    }
    return false;
}

// Single-loop unified-stack closest-hit ray query over 64-byte Dual-Child TLAS & BLAS.
// Holds only 8B of instance state (instSlot + triAccelOffset) instead of a 224B struct,
// cuts private stack memory from 192B (2x24) -> 96B (1x24), performs 1 node fetch per
// interior step (both child AABBs tested together), and executes 0 leaf-node fetches.
fn traceClosestHit(worldOrigin : vec3<f32>, worldDir : vec3<f32>, tMax : f32) -> HitInfo {
    var best : HitInfo;
    best.t = tMax;
    best.u = 0.0;
    best.v = 0.0;
    best.instanceSlot = 0u;
    best.triIndex = 0u;
    best.hit = false;
    best.nodesVisited = 0u;

    if (frame.sceneCounts.y == 0u) {
        return best;
    }

    let worldInvDir = safeInvDir(worldDir);
    var rayOrig = worldOrigin;
    var rayDir = worldDir;
    var invDir = worldInvDir;

    var stack : array<u32, 24>;
    var sp : u32 = 0u;
    var nodeIdx : u32 = 0u;
    var inBlas : bool = false;
    var blasStackFloor : u32 = 0u;
    var curInstSlot : u32 = 0u;
    var curTriAccelOffset : u32 = 0u;

    loop {
        best.nodesVisited += 1u;
        let node = bvhNodes[nodeIdx];

        let c0Idx = bitcast<u32>(node.c0Min_index.w);
        let c0Count = bitcast<u32>(node.c0Max_count.w);
        let c1Idx = bitcast<u32>(node.c1Min_index.w);
        let c1Count = bitcast<u32>(node.c1Max_count.w);

        var t0 : f32 = 1e30;
        var t1 : f32 = 1e30;
        if (c0Count != BVH_CHILD_EMPTY) {
            t0 = intersectAabb(rayOrig, invDir, node.c0Min_index.xyz, node.c0Max_count.xyz, best.t);
        }
        if (c1Count != BVH_CHILD_EMPTY) {
            t1 = intersectAabb(rayOrig, invDir, node.c1Min_index.xyz, node.c1Max_count.xyz, best.t);
        }

        let hit0 = t0 < best.t;
        let hit1 = t1 < best.t;
        var needPop = false;

        if (!inBlas) {
            if (hit0 && hit1) {
                let c0Closer = t0 <= t1;
                let nearIdx = select(c1Idx, c0Idx, c0Closer);
                let nearCount = select(c1Count, c0Count, c0Closer);
                let farIdx = select(c0Idx, c1Idx, c0Closer);
                let farCount = select(c0Count, c1Count, c0Closer);

                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = select(farIdx, farIdx | TLAS_LEAF_TAG, farCount > 0u);
                    sp += 1u;
                }
                if (nearCount > 0u) {
                    let w2o = instances[nearIdx].worldToObject;
                    curInstSlot = instances[nearIdx].instanceId;
                    curTriAccelOffset = instances[nearIdx].triAccelOffset;
                    rayOrig = (w2o * vec4<f32>(worldOrigin, 1.0)).xyz;
                    rayDir = (w2o * vec4<f32>(worldDir, 0.0)).xyz;
                    invDir = safeInvDir(rayDir);
                    inBlas = true;
                    blasStackFloor = sp;
                    nodeIdx = instances[nearIdx].blasRootOffset;
                } else {
                    nodeIdx = nearIdx;
                }
            } else if (hit0 || hit1) {
                let hIdx = select(c1Idx, c0Idx, hit0);
                let hCount = select(c1Count, c0Count, hit0);
                if (hCount > 0u) {
                    let w2o = instances[hIdx].worldToObject;
                    curInstSlot = instances[hIdx].instanceId;
                    curTriAccelOffset = instances[hIdx].triAccelOffset;
                    rayOrig = (w2o * vec4<f32>(worldOrigin, 1.0)).xyz;
                    rayDir = (w2o * vec4<f32>(worldDir, 0.0)).xyz;
                    invDir = safeInvDir(rayDir);
                    inBlas = true;
                    blasStackFloor = sp;
                    nodeIdx = instances[hIdx].blasRootOffset;
                } else {
                    nodeIdx = hIdx;
                }
            } else {
                needPop = true;
            }
        } else {
            let isLeaf0 = hit0 && (c0Count > 0u);
            let isLeaf1 = hit1 && (c1Count > 0u);
            let isInt0 = hit0 && (c0Count == 0u);
            let isInt1 = hit1 && (c1Count == 0u);

            if (isLeaf0 && isLeaf1) {
                if (t0 <= t1) {
                    testBlasLeafClosest(curInstSlot, curTriAccelOffset, c0Idx, c0Count, rayOrig, rayDir, &best);
                    if (t1 < best.t) {
                        testBlasLeafClosest(curInstSlot, curTriAccelOffset, c1Idx, c1Count, rayOrig, rayDir, &best);
                    }
                } else {
                    testBlasLeafClosest(curInstSlot, curTriAccelOffset, c1Idx, c1Count, rayOrig, rayDir, &best);
                    if (t0 < best.t) {
                        testBlasLeafClosest(curInstSlot, curTriAccelOffset, c0Idx, c0Count, rayOrig, rayDir, &best);
                    }
                }
                needPop = true;
            } else if (isLeaf0) {
                testBlasLeafClosest(curInstSlot, curTriAccelOffset, c0Idx, c0Count, rayOrig, rayDir, &best);
                if (isInt1 && t1 < best.t) {
                    nodeIdx = c1Idx;
                } else {
                    needPop = true;
                }
            } else if (isLeaf1) {
                testBlasLeafClosest(curInstSlot, curTriAccelOffset, c1Idx, c1Count, rayOrig, rayDir, &best);
                if (isInt0 && t0 < best.t) {
                    nodeIdx = c0Idx;
                } else {
                    needPop = true;
                }
            } else if (isInt0 && isInt1) {
                let nearIdx = select(c1Idx, c0Idx, t0 <= t1);
                let farIdx = select(c0Idx, c1Idx, t0 <= t1);
                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = farIdx;
                    sp += 1u;
                }
                nodeIdx = nearIdx;
            } else if (isInt0) {
                nodeIdx = c0Idx;
            } else if (isInt1) {
                nodeIdx = c1Idx;
            } else {
                needPop = true;
            }
        }

        if (needPop) {
            if (sp == 0u) {
                break;
            }
            // Leaving a BLAS subtree: once `sp` returns to `blasStackFloor`, all pushed
            // BLAS nodes for this instance are exhausted so we restore the world-space ray.
            if (inBlas && sp == blasStackFloor) {
                inBlas = false;
                rayOrig = worldOrigin;
                rayDir = worldDir;
                invDir = worldInvDir;
            }
            sp -= 1u;
            let popped = stack[sp];
            if (!inBlas && (popped & TLAS_LEAF_TAG) != 0u) {
                let slot = popped & 0x7fffffffu;
                let w2o = instances[slot].worldToObject;
                curInstSlot = instances[slot].instanceId;
                curTriAccelOffset = instances[slot].triAccelOffset;
                rayOrig = (w2o * vec4<f32>(worldOrigin, 1.0)).xyz;
                rayDir = (w2o * vec4<f32>(worldDir, 0.0)).xyz;
                invDir = safeInvDir(rayDir);
                inBlas = true;
                blasStackFloor = sp;
                nodeIdx = instances[slot].blasRootOffset;
            } else {
                nodeIdx = popped;
            }
        }
    }

    return best;
}

/**
 * Early-exit visibility ray test (returns true if OCCLUDED between origin and maxDist)
 * using the unified single-stack 64-byte Dual-Child BVH2 traversal.
 */
fn traceAnyHitShadow(worldOrigin : vec3<f32>, worldDir : vec3<f32>, maxDist : f32) -> bool {
    if (frame.sceneCounts.y == 0u || maxDist <= 2e-4) {
        return false;
    }

    let worldInvDir = safeInvDir(worldDir);
    var rayOrig = worldOrigin;
    var rayDir = worldDir;
    var invDir = worldInvDir;

    var stack : array<u32, 24>;
    var sp : u32 = 0u;
    var nodeIdx : u32 = 0u;
    var inBlas : bool = false;
    var blasStackFloor : u32 = 0u;
    var curTriAccelOffset : u32 = 0u;

    loop {
        let node = bvhNodes[nodeIdx];

        let c0Idx = bitcast<u32>(node.c0Min_index.w);
        let c0Count = bitcast<u32>(node.c0Max_count.w);
        let c1Idx = bitcast<u32>(node.c1Min_index.w);
        let c1Count = bitcast<u32>(node.c1Max_count.w);

        var t0 : f32 = 1e30;
        var t1 : f32 = 1e30;
        if (c0Count != BVH_CHILD_EMPTY) {
            t0 = intersectAabb(rayOrig, invDir, node.c0Min_index.xyz, node.c0Max_count.xyz, maxDist);
        }
        if (c1Count != BVH_CHILD_EMPTY) {
            t1 = intersectAabb(rayOrig, invDir, node.c1Min_index.xyz, node.c1Max_count.xyz, maxDist);
        }

        let hit0 = t0 < maxDist;
        let hit1 = t1 < maxDist;
        var needPop = false;

        if (!inBlas) {
            if (hit0 && hit1) {
                let c0Closer = t0 <= t1;
                let nearIdx = select(c1Idx, c0Idx, c0Closer);
                let nearCount = select(c1Count, c0Count, c0Closer);
                let farIdx = select(c0Idx, c1Idx, c0Closer);
                let farCount = select(c0Count, c1Count, c0Closer);

                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = select(farIdx, farIdx | TLAS_LEAF_TAG, farCount > 0u);
                    sp += 1u;
                }
                if (nearCount > 0u) {
                    let w2o = instances[nearIdx].worldToObject;
                    curTriAccelOffset = instances[nearIdx].triAccelOffset;
                    rayOrig = (w2o * vec4<f32>(worldOrigin, 1.0)).xyz;
                    rayDir = (w2o * vec4<f32>(worldDir, 0.0)).xyz;
                    invDir = safeInvDir(rayDir);
                    inBlas = true;
                    blasStackFloor = sp;
                    nodeIdx = instances[nearIdx].blasRootOffset;
                } else {
                    nodeIdx = nearIdx;
                }
            } else if (hit0 || hit1) {
                let hIdx = select(c1Idx, c0Idx, hit0);
                let hCount = select(c1Count, c0Count, hit0);
                if (hCount > 0u) {
                    let w2o = instances[hIdx].worldToObject;
                    curTriAccelOffset = instances[hIdx].triAccelOffset;
                    rayOrig = (w2o * vec4<f32>(worldOrigin, 1.0)).xyz;
                    rayDir = (w2o * vec4<f32>(worldDir, 0.0)).xyz;
                    invDir = safeInvDir(rayDir);
                    inBlas = true;
                    blasStackFloor = sp;
                    nodeIdx = instances[hIdx].blasRootOffset;
                } else {
                    nodeIdx = hIdx;
                }
            } else {
                needPop = true;
            }
        } else {
            let isLeaf0 = hit0 && (c0Count > 0u);
            let isLeaf1 = hit1 && (c1Count > 0u);
            let isInt0 = hit0 && (c0Count == 0u);
            let isInt1 = hit1 && (c1Count == 0u);

            if (isLeaf0) {
                if (testBlasLeafAnyHit(curTriAccelOffset, c0Idx, c0Count, rayOrig, rayDir, maxDist)) {
                    return true;
                }
            }
            if (isLeaf1) {
                if (testBlasLeafAnyHit(curTriAccelOffset, c1Idx, c1Count, rayOrig, rayDir, maxDist)) {
                    return true;
                }
            }

            if (isInt0 && isInt1) {
                let nearIdx = select(c1Idx, c0Idx, t0 <= t1);
                let farIdx = select(c0Idx, c1Idx, t0 <= t1);
                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = farIdx;
                    sp += 1u;
                }
                nodeIdx = nearIdx;
            } else if (isInt0) {
                nodeIdx = c0Idx;
            } else if (isInt1) {
                nodeIdx = c1Idx;
            } else {
                needPop = true;
            }
        }

        if (needPop) {
            if (sp == 0u) {
                break;
            }
            // Leaving a BLAS subtree: once `sp` returns to `blasStackFloor`, all pushed
            // BLAS nodes for this instance are exhausted so we restore the world-space ray.
            if (inBlas && sp == blasStackFloor) {
                inBlas = false;
                rayOrig = worldOrigin;
                rayDir = worldDir;
                invDir = worldInvDir;
            }
            sp -= 1u;
            let popped = stack[sp];
            if (!inBlas && (popped & TLAS_LEAF_TAG) != 0u) {
                let slot = popped & 0x7fffffffu;
                let w2o = instances[slot].worldToObject;
                curTriAccelOffset = instances[slot].triAccelOffset;
                rayOrig = (w2o * vec4<f32>(worldOrigin, 1.0)).xyz;
                rayDir = (w2o * vec4<f32>(worldDir, 0.0)).xyz;
                invDir = safeInvDir(rayDir);
                inBlas = true;
                blasStackFloor = sp;
                nodeIdx = instances[slot].blasRootOffset;
            } else {
                nodeIdx = popped;
            }
        }
    }

    return false;
}

// Reconstructs world position, geometric & tangent-mapped shading normals, and PBR
// material properties at a BVH hit. Skips 3 extra matrix multiplies for shadow-terminator
// smoothing on flat-shaded triangles where vertex normals coincide.
fn evaluateHitSurface(hit : HitInfo, rayDir : vec3<f32>) -> SurfaceData {
    let inst = instances[hit.instanceSlot];
    let idxBase = inst.indexOffset + hit.triIndex * 3u;
    let v0 = vertices[inst.vertexOffset + indices[idxBase]];
    let v1 = vertices[inst.vertexOffset + indices[idxBase + 1u]];
    let v2 = vertices[inst.vertexOffset + indices[idxBase + 2u]];

    let w = 1.0 - hit.u - hit.v;
    let localPos = v0.pos_uvX.xyz * w + v1.pos_uvX.xyz * hit.u + v2.pos_uvX.xyz * hit.v;
    var worldPos = (inst.objectToWorld * vec4<f32>(localPos, 1.0)).xyz;

    let e1 = v1.pos_uvX.xyz - v0.pos_uvX.xyz;
    let e2 = v2.pos_uvX.xyz - v0.pos_uvX.xyz;
    let localGeoN = cross(e1, e2);
    let normalMat = transpose(mat3x3<f32>(
        inst.worldToObject[0].xyz,
        inst.worldToObject[1].xyz,
        inst.worldToObject[2].xyz
    ));

    var geoN = safeNormalize(normalMat * localGeoN);

    // Check precomputed flat-shaded bit from triAccelTex to skip 3 world-pos/normal transforms
    let globalTriIdx = inst.triAccelOffset + hit.triIndex;
    let flatFlag = textureLoad(
        triAccelTex,
        vec2<i32>(i32((globalTriIdx & 1023u) * 3u), i32(globalTriIdx >> 10u)),
        0
    ).w;

    var shadeN : vec3<f32>;
    if (flatFlag > 0.5) {
        shadeN = safeNormalize(normalMat * v0.norm_uvY.xyz);
    } else {
        let bary = vec3<f32>(w, hit.u, hit.v);
        let wPos0 = (inst.objectToWorld * vec4<f32>(v0.pos_uvX.xyz, 1.0)).xyz;
        let wPos1 = (inst.objectToWorld * vec4<f32>(v1.pos_uvX.xyz, 1.0)).xyz;
        let wPos2 = (inst.objectToWorld * vec4<f32>(v2.pos_uvX.xyz, 1.0)).xyz;
        let wN0 = safeNormalize(normalMat * v0.norm_uvY.xyz);
        let wN1 = safeNormalize(normalMat * v1.norm_uvY.xyz);
        let wN2 = safeNormalize(normalMat * v2.norm_uvY.xyz);
        shadeN = safeNormalize(wN0 * w + wN1 * hit.u + wN2 * hit.v);
        worldPos = shadowTerminatorFix(worldPos, wPos0, wPos1, wPos2, wN0, wN1, wN2, bary);
    }

    let uv = vec2<f32>(
        v0.pos_uvX.w * w + v1.pos_uvX.w * hit.u + v2.pos_uvX.w * hit.v,
        v0.norm_uvY.w * w + v1.norm_uvY.w * hit.u + v2.norm_uvY.w * hit.v
    );

    let mat = materials[inst.materialId];
    let baseRough = mat.roughness_ior_alphaCut_flags.x;
    var albedo = mat.baseColorFactor.rgb;
    if (mat.texHandles.x != TEXTURE_HANDLE_NONE) {
        let albedoLod = computeRayConeLod(hit.t, baseRough, mat.texHandles.x);
        let texColor = sampleSceneTexture(mat.texHandles.x, uv, albedoLod).rgb;
        albedo = albedo * srgbToLinear(texColor);
    }

    var metallic = mat.emissiveFactor_metallic.w;
    var roughness = baseRough;
    if (mat.texHandles.y != TEXTURE_HANDLE_NONE) {
        let mrLod = computeRayConeLod(hit.t, baseRough, mat.texHandles.y);
        let mr = sampleSceneTexture(mat.texHandles.y, uv, mrLod);
        roughness = roughness * mr.g;
        metallic = metallic * mr.b;
    }
    roughness = clamp(roughness, 0.04, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);

    var emissive = mat.emissiveFactor_metallic.xyz;
    if (mat.texHandles.w != TEXTURE_HANDLE_NONE) {
        let emLod = computeRayConeLod(hit.t, roughness, mat.texHandles.w);
        let emTex = sampleSceneTexture(mat.texHandles.w, uv, emLod).rgb;
        emissive = emissive * srgbToLinear(emTex);
    }

    if (mat.texHandles.z != TEXTURE_HANDLE_NONE) {
        let localTan = v0.tangent.xyz * w + v1.tangent.xyz * hit.u + v2.tangent.xyz * hit.v;
        let T = safeNormalize((inst.objectToWorld * vec4<f32>(localTan, 0.0)).xyz);
        let orthoT = safeNormalize(T - shadeN * dot(shadeN, T));
        let B = cross(shadeN, orthoT) * v0.tangent.w;
        let normLod = computeRayConeLod(hit.t, roughness, mat.texHandles.z);
        let mapN = sampleSceneTexture(mat.texHandles.z, uv, normLod).xyz * 2.0 - 1.0;
        shadeN = safeNormalize(orthoT * mapN.x + B * mapN.y + shadeN * mapN.z);
    }

    if (dot(geoN, rayDir) > 0.0) {
        geoN = -geoN;
    }
    if (dot(shadeN, geoN) < 0.0) {
        shadeN = -shadeN;
    }
    shadeN = sanitizeGrazingNormal(shadeN, geoN, -rayDir);

    var surf : SurfaceData;
    surf.position = worldPos;
    surf.geoNormal = geoN;
    surf.shadingNormal = shadeN;
    surf.albedo = albedo;
    surf.emissive = emissive;
    surf.metallic = metallic;
    surf.roughness = roughness;
    return surf;
}
