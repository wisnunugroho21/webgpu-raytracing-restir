// Depth-first threaded TLAS and BLAS traversal. Each node is loaded once;
// escape indices prune whole subtrees without per-ray local memory stacks.
#include "../common/bindings.wgsl"
#include "./intersect.wgsl"

fn safeInvDir(d : vec3<f32>) -> vec3<f32> {
    let tiny = select(vec3<f32>(-1e-8), vec3<f32>(1e-8), d >= vec3<f32>(0.0));
    return vec3<f32>(1.0) / select(d, tiny, abs(d) < vec3<f32>(1e-8));
}

fn treeEnd(rootIdx : u32) -> u32 {
    let root = bvhNodes[rootIdx];
    return select(root.leftOrFirst, rootIdx + 1u, root.triCount > 0u);
}

fn traverseBlasClosest(
    inst : InstanceDescriptor, origin : vec3<f32>, dir : vec3<f32>,
    best : ptr<function, HitInfo>
) {
    let invDir = safeInvDir(dir);
    let end = treeEnd(inst.blasRootOffset);
    var idx = inst.blasRootOffset;
    while (idx < end) {
        let node = bvhNodes[idx];
        (*best).nodesVisited += 1u;
        let hitBox = intersectAabb(origin, invDir, node.aabbMin, node.aabbMax, (*best).t) < (*best).t;
        if (!hitBox) {
            idx = select(node.leftOrFirst, idx + 1u, node.triCount > 0u);
            continue;
        }
        if (node.triCount > 0u) {
            for (var i = 0u; i < node.triCount; i += 1u) {
                let tri = node.leftOrFirst + i;
                let base = inst.indexOffset + tri * 3u;
                let v0 = vertices[inst.vertexOffset + indices[base]].pos_uvX.xyz;
                let v1 = vertices[inst.vertexOffset + indices[base + 1u]].pos_uvX.xyz;
                let v2 = vertices[inst.vertexOffset + indices[base + 2u]].pos_uvX.xyz;
                let th = intersectTriangle(origin, dir, v0, v1, v2, 1e-4, (*best).t);
                if (th.hit) {
                    (*best).t = th.t;
                    (*best).u = th.u;
                    (*best).v = th.v;
                    (*best).instanceSlot = inst.instanceId;
                    (*best).triIndex = tri;
                    (*best).hit = true;
                }
            }
        }
        idx += 1u;
    }
}

fn traceClosestHit(worldOrigin : vec3<f32>, worldDir : vec3<f32>, tMax : f32) -> HitInfo {
    var best : HitInfo;
    best.t = tMax;
    if (frame.sceneCounts.y == 0u) { return best; }

    let invDir = safeInvDir(worldDir);
    let end = treeEnd(0u);
    var idx = 0u;
    while (idx < end) {
        let node = bvhNodes[idx];
        best.nodesVisited += 1u;
        let hitBox = intersectAabb(worldOrigin, invDir, node.aabbMin, node.aabbMax, best.t) < best.t;
        if (!hitBox) {
            idx = select(node.leftOrFirst, idx + 1u, node.triCount > 0u);
            continue;
        }
        if (node.triCount > 0u) {
            let inst = instances[node.leftOrFirst];
            let origin = (inst.worldToObject * vec4<f32>(worldOrigin, 1.0)).xyz;
            let dir = (inst.worldToObject * vec4<f32>(worldDir, 0.0)).xyz;
            traverseBlasClosest(inst, origin, dir, &best);
        }
        idx += 1u;
    }
    return best;
}

fn traverseBlasAnyHit(inst : InstanceDescriptor, origin : vec3<f32>, dir : vec3<f32>, maxDist : f32) -> bool {
    let invDir = safeInvDir(dir);
    let end = treeEnd(inst.blasRootOffset);
    var idx = inst.blasRootOffset;
    while (idx < end) {
        let node = bvhNodes[idx];
        let hitBox = intersectAabb(origin, invDir, node.aabbMin, node.aabbMax, maxDist) < maxDist;
        if (!hitBox) {
            idx = select(node.leftOrFirst, idx + 1u, node.triCount > 0u);
            continue;
        }
        if (node.triCount > 0u) {
            for (var i = 0u; i < node.triCount; i += 1u) {
                let base = inst.indexOffset + (node.leftOrFirst + i) * 3u;
                let v0 = vertices[inst.vertexOffset + indices[base]].pos_uvX.xyz;
                let v1 = vertices[inst.vertexOffset + indices[base + 1u]].pos_uvX.xyz;
                let v2 = vertices[inst.vertexOffset + indices[base + 2u]].pos_uvX.xyz;
                if (intersectTriangle(origin, dir, v0, v1, v2, 1e-4, maxDist).hit) { return true; }
            }
        }
        idx += 1u;
    }
    return false;
}

fn traceAnyHitShadow(worldOrigin : vec3<f32>, worldDir : vec3<f32>, maxDist : f32) -> bool {
    if (frame.sceneCounts.y == 0u || maxDist <= 2e-4) { return false; }
    let invDir = safeInvDir(worldDir);
    let end = treeEnd(0u);
    var idx = 0u;
    while (idx < end) {
        let node = bvhNodes[idx];
        let hitBox = intersectAabb(worldOrigin, invDir, node.aabbMin, node.aabbMax, maxDist) < maxDist;
        if (!hitBox) {
            idx = select(node.leftOrFirst, idx + 1u, node.triCount > 0u);
            continue;
        }
        if (node.triCount > 0u) {
            let inst = instances[node.leftOrFirst];
            let origin = (inst.worldToObject * vec4<f32>(worldOrigin, 1.0)).xyz;
            let dir = (inst.worldToObject * vec4<f32>(worldDir, 0.0)).xyz;
            if (traverseBlasAnyHit(inst, origin, dir, maxDist)) { return true; }
        }
        idx += 1u;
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
    let localPos = v0.pos_uvX.xyz * w + v1.pos_uvX.xyz * hit.u + v2.pos_uvX.xyz * hit.v;
    let worldPos = (inst.objectToWorld * vec4<f32>(localPos, 1.0)).xyz;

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
    let localShadeN = v0.norm_uvY.xyz * w + v1.norm_uvY.xyz * hit.u + v2.norm_uvY.xyz * hit.v;
    var shadeN = safeNormalize(normalMat * localShadeN);

    let uv = vec2<f32>(
        v0.pos_uvX.w * w + v1.pos_uvX.w * hit.u + v2.pos_uvX.w * hit.v,
        v0.norm_uvY.w * w + v1.norm_uvY.w * hit.u + v2.norm_uvY.w * hit.v
    );

    let mat = materials[inst.materialId];
    var albedo = mat.baseColorFactor.rgb;
    if (mat.texHandles.x != TEXTURE_HANDLE_NONE) {
        let texColor = sampleSceneTexture(mat.texHandles.x, uv, 1.0).rgb;
        albedo = albedo * srgbToLinear(texColor);
    }

    var metallic = mat.emissiveFactor_metallic.w;
    var roughness = mat.roughness_ior_alphaCut_flags.x;
    if (mat.texHandles.y != TEXTURE_HANDLE_NONE) {
        let mr = sampleSceneTexture(mat.texHandles.y, uv, 1.0);
        roughness = roughness * mr.g;
        metallic = metallic * mr.b;
    }
    roughness = clamp(roughness, 0.04, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);

    var emissive = mat.emissiveFactor_metallic.xyz;
    if (mat.texHandles.w != TEXTURE_HANDLE_NONE) {
        let emTex = sampleSceneTexture(mat.texHandles.w, uv, 1.0).rgb;
        emissive = emissive * srgbToLinear(emTex);
    }

    if (mat.texHandles.z != TEXTURE_HANDLE_NONE) {
        let localTan = v0.tangent.xyz * w + v1.tangent.xyz * hit.u + v2.tangent.xyz * hit.v;
        let T = safeNormalize((inst.objectToWorld * vec4<f32>(localTan, 0.0)).xyz);
        let orthoT = safeNormalize(T - shadeN * dot(shadeN, T));
        let B = cross(shadeN, orthoT) * v0.tangent.w;
        let mapN = sampleSceneTexture(mat.texHandles.z, uv, 1.0).xyz * 2.0 - 1.0;
        shadeN = safeNormalize(orthoT * mapN.x + B * mapN.y + shadeN * mapN.z);
    }

    // Orient normals toward incoming ray for double-sided shading stability
    if (dot(geoN, rayDir) > 0.0) {
        geoN = -geoN;
    }
    if (dot(shadeN, geoN) < 0.0) {
        shadeN = -shadeN;
    }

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
