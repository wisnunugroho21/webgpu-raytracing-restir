// ============================================================================
// ReSTIR PT Reconnectability Classifier & Geometry Jacobian
// ============================================================================

#include "../common/math.wgsl"

// An edge (x_{i-1} -> x_i) is eligible for Vertex Reconnection iff both endpoints
// are sufficiently rough (avoiding near-delta GGX spikes) and separated by at least
// `minDistance` (avoiding inverse-square Jacobian singularities in tight corners).
fn isReconnectableEdge(
    prevRoughness : f32,
    currRoughness : f32,
    segmentDist : f32,
    minRoughness : f32,
    minDistance : f32
) -> bool {
    return prevRoughness >= minRoughness &&
           currRoughness >= minRoughness &&
           segmentDist >= minDistance;
}

// Reconnection geometry Jacobian |d omega_{k-1}^p / d omega_{k-1}^q| shifting solid-angle
// density from predecessor x_{k-1}^q to x_{k-1}^p while keeping x_k fixed in world space.
// Note: Under mixed PSS prefix + Solid-Angle reconnection parameterization, the prefix
// Random Replay Jacobian is identically 1, so this ratio is the complete shift Jacobian!
fn computeReconnectionJacobian(
    targetPrePos : vec3<f32>,
    sourcePrePos : vec3<f32>,
    rcPos : vec3<f32>,
    rcNormal : vec3<f32>,
    jacobianClamp : f32,
    allowDoubleSidedLight : bool
) -> f32 {
    let toTarget = targetPrePos - rcPos;
    let toSource = sourcePrePos - rcPos;
    let distSqTarget = dot(toTarget, toTarget);
    let distSqSource = dot(toSource, toSource);

    if (distSqTarget < 1e-5 || distSqSource < 1e-5) {
        return 0.0;
    }

    // Distant directional sun virtual light points have unit solid-angle Jacobian
    if (distSqSource > 1e8 && distSqTarget > 1e8) {
        return 1.0;
    }

    let dirTarget = toTarget * inverseSqrt(distSqTarget);
    let dirSource = toSource * inverseSqrt(distSqSource);

    var cosTarget = dot(rcNormal, dirTarget);
    var cosSource = dot(rcNormal, dirSource);
    if (allowDoubleSidedLight) {
        cosTarget = abs(cosTarget);
        cosSource = abs(cosSource);
    }

    if (cosTarget <= 1e-3 || cosSource <= 1e-3) {
        return 0.0;
    }

    let jacobian = (cosTarget * distSqSource) / max(cosSource * distSqTarget, 1e-6);
    if (!(jacobian == jacobian) || jacobian <= 1e-4) {
        return 0.0;
    }
    let cMax = max(jacobianClamp, 1.0);
    return clamp(jacobian, 1.0 / cMax, cMax);
}
