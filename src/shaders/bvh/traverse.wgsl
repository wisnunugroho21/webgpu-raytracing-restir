// ============================================================================
// Short-Stack Two-Level BVH Traversal (TLAS -> Instanced BLAS) + Surface Eval
// ============================================================================

#include "../common/bindings.wgsl"
#include "../common/pbr.wgsl"
#include "./intersect.wgsl"

const BVH_STACK_SIZE : u32 = 24u;

fn safeInvDir(d : vec3<f32>) -> vec3<f32> {
    let sx = select(d.x, select(-1e-8, 1e-8, d.x >= 0.0), abs(d.x) < 1e-8);
    let sy = select(d.y, select(-1e-8, 1e-8, d.y >= 0.0), abs(d.y) < 1e-8);
    let sz = select(d.z, select(-1e-8, 1e-8, d.z >= 0.0), abs(d.z) < 1e-8);
    return vec3<f32>(1.0 / sx, 1.0 / sy, 1.0 / sz);
}

// Traverses an instance's object-space BLAS using a fixed 24-deep thread-local stack.
// Always visits the closer child AABB first and pushes the farther child so `bestHit.t`
// shrinks aggressively, pruning distant subtrees early.
fn traverseBlasClosest(
    inst : InstanceDescriptor,
    localOrigin : vec3<f32>,
    localDir : vec3<f32>,
    bestHit : ptr<function, HitInfo>
) {
    let invDir = safeInvDir(localDir);
    var stack : array<u32, 24>;
    var sp : u32 = 0u;
    var nodeIdx : u32 = inst.blasRootOffset;

    let root = bvhNodes[nodeIdx];
    if (intersectAabb(localOrigin, invDir, root.aabbMin, root.aabbMax, (*bestHit).t) >= (*bestHit).t) {
        return;
    }

    loop {
        (*bestHit).nodesVisited += 1u;
        let node = bvhNodes[nodeIdx];

        if (node.triCount > 0u) {
            let firstTri = node.leftOrFirst;
            for (var i : u32 = 0u; i < node.triCount; i = i + 1u) {
                let triIdx = firstTri + i;
                let idxBase = inst.indexOffset + triIdx * 3u;
                let v0 = vertices[inst.vertexOffset + indices[idxBase]].pos_uvX.xyz;
                let v1 = vertices[inst.vertexOffset + indices[idxBase + 1u]].pos_uvX.xyz;
                let v2 = vertices[inst.vertexOffset + indices[idxBase + 2u]].pos_uvX.xyz;

                let th = intersectTriangle(localOrigin, localDir, v0, v1, v2, 1e-4, (*bestHit).t);
                if (th.hit) {
                    (*bestHit).t = th.t;
                    (*bestHit).u = th.u;
                    (*bestHit).v = th.v;
                    (*bestHit).instanceSlot = inst.instanceId;
                    (*bestHit).triIndex = triIdx;
                    (*bestHit).hit = true;
                }
            }

            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            nodeIdx = stack[sp];
        } else {
            let leftIdx = node.leftOrFirst;
            let rightIdx = leftIdx + 1u;
            let leftNode = bvhNodes[leftIdx];
            let rightNode = bvhNodes[rightIdx];

            let tLeft = intersectAabb(localOrigin, invDir, leftNode.aabbMin, leftNode.aabbMax, (*bestHit).t);
            let tRight = intersectAabb(localOrigin, invDir, rightNode.aabbMin, rightNode.aabbMax, (*bestHit).t);

            let hitLeft = tLeft < (*bestHit).t;
            let hitRight = tRight < (*bestHit).t;

            if (hitLeft && hitRight) {
                let nearChild = select(rightIdx, leftIdx, tLeft < tRight);
                let farChild = select(leftIdx, rightIdx, tLeft < tRight);
                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = farChild;
                    sp += 1u;
                }
                nodeIdx = nearChild;
            } else if (hitLeft) {
                nodeIdx = leftIdx;
            } else if (hitRight) {
                nodeIdx = rightIdx;
            } else {
                if (sp == 0u) {
                    break;
                }
                sp -= 1u;
                nodeIdx = stack[sp];
            }
        }
    }
}

// Two-level world-space closest-hit ray query: traverses TLAS nodes `[0..MAX_TLAS_NODES)`,
// transforms the ray into object space via `worldToObject` at each leaf instance, and
// invokes `traverseBlasClosest()` (sharing the same `t` parameter because `localDir` is
// intentionally unnormalized).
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

    let invDir = safeInvDir(worldDir);
    var tlasStack : array<u32, 24>;
    var sp : u32 = 0u;
    var nodeIdx : u32 = 0u;

    let root = bvhNodes[0u];
    if (intersectAabb(worldOrigin, invDir, root.aabbMin, root.aabbMax, best.t) >= best.t) {
        return best;
    }

    loop {
        best.nodesVisited += 1u;
        let node = bvhNodes[nodeIdx];

        if (node.triCount > 0u) {
            let inst = instances[node.leftOrFirst];
            let localOrigin = (inst.worldToObject * vec4<f32>(worldOrigin, 1.0)).xyz;
            let localDir = (inst.worldToObject * vec4<f32>(worldDir, 0.0)).xyz;
            traverseBlasClosest(inst, localOrigin, localDir, &best);

            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            nodeIdx = tlasStack[sp];
        } else {
            let leftIdx = node.leftOrFirst;
            let rightIdx = leftIdx + 1u;
            let leftNode = bvhNodes[leftIdx];
            let rightNode = bvhNodes[rightIdx];

            let tLeft = intersectAabb(worldOrigin, invDir, leftNode.aabbMin, leftNode.aabbMax, best.t);
            let tRight = intersectAabb(worldOrigin, invDir, rightNode.aabbMin, rightNode.aabbMax, best.t);

            let hitLeft = tLeft < best.t;
            let hitRight = tRight < best.t;

            if (hitLeft && hitRight) {
                let nearChild = select(rightIdx, leftIdx, tLeft < tRight);
                let farChild = select(leftIdx, rightIdx, tLeft < tRight);
                if (sp < BVH_STACK_SIZE) {
                    tlasStack[sp] = farChild;
                    sp += 1u;
                }
                nodeIdx = nearChild;
            } else if (hitLeft) {
                nodeIdx = leftIdx;
            } else if (hitRight) {
                nodeIdx = rightIdx;
            } else {
                if (sp == 0u) {
                    break;
                }
                sp -= 1u;
                nodeIdx = tlasStack[sp];
            }
        }
    }

    return best;
}

fn traverseBlasAnyHit(
    inst : InstanceDescriptor,
    localOrigin : vec3<f32>,
    localDir : vec3<f32>,
    maxDist : f32
) -> bool {
    let invDir = safeInvDir(localDir);
    var stack : array<u32, 24>;
    var sp : u32 = 0u;
    var nodeIdx : u32 = inst.blasRootOffset;

    let root = bvhNodes[nodeIdx];
    if (intersectAabb(localOrigin, invDir, root.aabbMin, root.aabbMax, maxDist) >= maxDist) {
        return false;
    }

    loop {
        let node = bvhNodes[nodeIdx];
        if (node.triCount > 0u) {
            let firstTri = node.leftOrFirst;
            for (var i : u32 = 0u; i < node.triCount; i = i + 1u) {
                let triIdx = firstTri + i;
                let idxBase = inst.indexOffset + triIdx * 3u;
                let v0 = vertices[inst.vertexOffset + indices[idxBase]].pos_uvX.xyz;
                let v1 = vertices[inst.vertexOffset + indices[idxBase + 1u]].pos_uvX.xyz;
                let v2 = vertices[inst.vertexOffset + indices[idxBase + 2u]].pos_uvX.xyz;

                let th = intersectTriangle(localOrigin, localDir, v0, v1, v2, 1e-4, maxDist);
                if (th.hit) {
                    return true;
                }
            }
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            nodeIdx = stack[sp];
        } else {
            let leftIdx = node.leftOrFirst;
            let rightIdx = leftIdx + 1u;
            let leftNode = bvhNodes[leftIdx];
            let rightNode = bvhNodes[rightIdx];

            let hitLeft = intersectAabb(localOrigin, invDir, leftNode.aabbMin, leftNode.aabbMax, maxDist) < maxDist;
            let hitRight = intersectAabb(localOrigin, invDir, rightNode.aabbMin, rightNode.aabbMax, maxDist) < maxDist;

            if (hitLeft && hitRight) {
                if (sp < BVH_STACK_SIZE) {
                    stack[sp] = rightIdx;
                    sp += 1u;
                }
                nodeIdx = leftIdx;
            } else if (hitLeft) {
                nodeIdx = leftIdx;
            } else if (hitRight) {
                nodeIdx = rightIdx;
            } else {
                if (sp == 0u) {
                    break;
                }
                sp -= 1u;
                nodeIdx = stack[sp];
            }
        }
    }
    return false;
}

/**
 * Early-exit visibility ray test (returns true if OCCLUDED between origin and maxDist).
 */
fn traceAnyHitShadow(worldOrigin : vec3<f32>, worldDir : vec3<f32>, maxDist : f32) -> bool {
    if (frame.sceneCounts.y == 0u || maxDist <= 2e-4) {
        return false;
    }

    let invDir = safeInvDir(worldDir);
    var tlasStack : array<u32, 24>;
    var sp : u32 = 0u;
    var nodeIdx : u32 = 0u;

    let root = bvhNodes[0u];
    if (intersectAabb(worldOrigin, invDir, root.aabbMin, root.aabbMax, maxDist) >= maxDist) {
        return false;
    }

    loop {
        let node = bvhNodes[nodeIdx];
        if (node.triCount > 0u) {
            let inst = instances[node.leftOrFirst];
            let localOrigin = (inst.worldToObject * vec4<f32>(worldOrigin, 1.0)).xyz;
            let localDir = (inst.worldToObject * vec4<f32>(worldDir, 0.0)).xyz;
            if (traverseBlasAnyHit(inst, localOrigin, localDir, maxDist)) {
                return true;
            }
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            nodeIdx = tlasStack[sp];
        } else {
            let leftIdx = node.leftOrFirst;
            let rightIdx = leftIdx + 1u;
            let leftNode = bvhNodes[leftIdx];
            let rightNode = bvhNodes[rightIdx];

            let hitLeft = intersectAabb(worldOrigin, invDir, leftNode.aabbMin, leftNode.aabbMax, maxDist) < maxDist;
            let hitRight = intersectAabb(worldOrigin, invDir, rightNode.aabbMin, rightNode.aabbMax, maxDist) < maxDist;

            if (hitLeft && hitRight) {
                if (sp < BVH_STACK_SIZE) {
                    tlasStack[sp] = rightIdx;
                    sp += 1u;
                }
                nodeIdx = leftIdx;
            } else if (hitLeft) {
                nodeIdx = leftIdx;
            } else if (hitRight) {
                nodeIdx = rightIdx;
            } else {
                if (sp == 0u) {
                    break;
                }
                sp -= 1u;
                nodeIdx = tlasStack[sp];
            }
        }
    }
    return false;
}

// Reconstructs world position, geometric & tangent-mapped shading normals, and PBR
// material properties at a BVH hit using barycentric interpolation and explicit LOD=1
// texture sampling (reducing texture cache pressure on incoherent secondary rays).
fn evaluateHitSurface(hit : HitInfo, rayDir : vec3<f32>) -> SurfaceData {
    let inst = instances[hit.instanceSlot];
    let idxBase = inst.indexOffset + hit.triIndex * 3u;
    let v0 = vertices[inst.vertexOffset + indices[idxBase]];
    let v1 = vertices[inst.vertexOffset + indices[idxBase + 1u]];
    let v2 = vertices[inst.vertexOffset + indices[idxBase + 2u]];

    let w = 1.0 - hit.u - hit.v;
    let bary = vec3<f32>(w, hit.u, hit.v);
    let localPos = v0.pos_uvX.xyz * w + v1.pos_uvX.xyz * hit.u + v2.pos_uvX.xyz * hit.v;
    let wPos0 = (inst.objectToWorld * vec4<f32>(v0.pos_uvX.xyz, 1.0)).xyz;
    let wPos1 = (inst.objectToWorld * vec4<f32>(v1.pos_uvX.xyz, 1.0)).xyz;
    let wPos2 = (inst.objectToWorld * vec4<f32>(v2.pos_uvX.xyz, 1.0)).xyz;
    var worldPos = (inst.objectToWorld * vec4<f32>(localPos, 1.0)).xyz;

    let e1 = v1.pos_uvX.xyz - v0.pos_uvX.xyz;
    let e2 = v2.pos_uvX.xyz - v0.pos_uvX.xyz;
    let localGeoN = cross(e1, e2);
    // Transform normals via transpose(worldToObject)
    let normalMat = transpose(mat3x3<f32>(
        inst.worldToObject[0].xyz,
        inst.worldToObject[1].xyz,
        inst.worldToObject[2].xyz
    ));

    var geoN = safeNormalize(normalMat * localGeoN);
    let wN0 = safeNormalize(normalMat * v0.norm_uvY.xyz);
    let wN1 = safeNormalize(normalMat * v1.norm_uvY.xyz);
    let wN2 = safeNormalize(normalMat * v2.norm_uvY.xyz);
    var shadeN = safeNormalize(wN0 * w + wN1 * hit.u + wN2 * hit.v);

    // Apply Estevez & Kulla smooth shadow-terminator offset on convex smooth-shaded meshes
    worldPos = shadowTerminatorFix(worldPos, wPos0, wPos1, wPos2, wN0, wN1, wN2, bary);

    let uv = vec2<f32>(
        v0.pos_uvX.w * w + v1.pos_uvX.w * hit.u + v2.pos_uvX.w * hit.v,
        v0.norm_uvY.w * w + v1.norm_uvY.w * hit.u + v2.norm_uvY.w * hit.v
    );

    let mat = materials[inst.materialId];
    let baseRough = mat.roughness_ior_alphaCut_flags.x;
    let albedoLod = computeRayConeLod(hit.t, baseRough, mat.texHandles.x);
    var albedo = mat.baseColorFactor.rgb;
    if (mat.texHandles.x != TEXTURE_HANDLE_NONE) {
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

    // Orient normals toward incoming ray and clamp grazing normals above geometric horizon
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
