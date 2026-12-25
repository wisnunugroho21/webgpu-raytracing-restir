// ============================================================================
// Ray-AABB Slab Test & Pre-Packed Möller-Trumbore Ray-Triangle Intersection
// ============================================================================

// Branchless Kay-Kajiya slab ray-AABB test returning entry distance `tNear` on hit,
// or `1e30` on miss so near/far child ordering reduces to a single float comparison.
fn intersectAabb(
    rayOrigin : vec3<f32>,
    invDir : vec3<f32>,
    bMin : vec3<f32>,
    bMax : vec3<f32>,
    tMax : f32
) -> f32 {
    let t0 = (bMin - rayOrigin) * invDir;
    let t1 = (bMax - rayOrigin) * invDir;
    let tSmall = min(t0, t1);
    let tBig = max(t0, t1);
    let tNear = max(max(tSmall.x, tSmall.y), max(tSmall.z, 0.0));
    let tFar = min(min(tBig.x, tBig.y), min(tBig.z, tMax));
    return select(1e30, tNear, tFar >= tNear);
}

struct TriHit {
    t : f32,
    u : f32,
    v : f32,
    hit : bool,
};

// Möller-Trumbore ray-triangle intersection using precomputed edges `(v0, e1, e2)`
// loaded from `triAccelTex`, avoiding 6 scattered buffer reads & 6 edge subtractions.
fn intersectTrianglePrepacked(
    rayOrigin : vec3<f32>,
    rayDir : vec3<f32>,
    v0 : vec3<f32>,
    e1 : vec3<f32>,
    e2 : vec3<f32>,
    tMin : f32,
    tMax : f32
) -> TriHit {
    var out : TriHit;
    out.hit = false;
    out.t = tMax;
    out.u = 0.0;
    out.v = 0.0;

    let pvec = cross(rayDir, e2);
    let det = dot(e1, pvec);
    if (abs(det) < 1e-8) {
        return out;
    }

    let invDet = 1.0 / det;
    let tvec = rayOrigin - v0;
    let u = dot(tvec, pvec) * invDet;
    if (u < 0.0 || u > 1.0) {
        return out;
    }

    let qvec = cross(tvec, e1);
    let v = dot(rayDir, qvec) * invDet;
    if (v < 0.0 || u + v > 1.0) {
        return out;
    }

    let t = dot(e2, qvec) * invDet;
    if (t < tMin || t >= tMax) {
        return out;
    }

    out.t = t;
    out.u = u;
    out.v = v;
    out.hit = true;
    return out;
}

// Fast boolean early-exit Möller-Trumbore test for shadow visibility rays.
fn intersectTriangleAnyHitPrepacked(
    rayOrigin : vec3<f32>,
    rayDir : vec3<f32>,
    v0 : vec3<f32>,
    e1 : vec3<f32>,
    e2 : vec3<f32>,
    tMin : f32,
    tMax : f32
) -> bool {
    let pvec = cross(rayDir, e2);
    let det = dot(e1, pvec);
    if (abs(det) < 1e-8) {
        return false;
    }
    let invDet = 1.0 / det;
    let tvec = rayOrigin - v0;
    let u = dot(tvec, pvec) * invDet;
    if (u < 0.0 || u > 1.0) {
        return false;
    }
    let qvec = cross(tvec, e1);
    let v = dot(rayDir, qvec) * invDet;
    if (v < 0.0 || u + v > 1.0) {
        return false;
    }
    let t = dot(e2, qvec) * invDet;
    return t >= tMin && t < tMax;
}
