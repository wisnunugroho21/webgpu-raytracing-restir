// ============================================================================
// Generalized RIS (GRIS) Streaming Update & Defensive Pairwise MIS Helpers
// ============================================================================

#include "./pt_types.wgsl"
#include "../common/rng.wgsl"

// Streams a candidate PathReservoir into `dst` via Weighted Reservoir Sampling (WRS).
// When the candidate wins, copies its path topology, reconnection state, shifted F,
// and updated targetPdf into `dst`.
fn updatePathReservoir(
    dst : ptr<function, PathReservoir>,
    cand : PathReservoir,
    risWeight : f32,
    newPathF : vec3<f32>,
    newTargetPdf : f32,
    newPrePos : vec3<f32>,
    newAge : u32,
    rng : ptr<function, u32>
) -> bool {
    let safeW = max(0.0, sanitizeScalar(risWeight));
    (*dst).weightSum += safeW;
    if (safeW > 0.0 && randF32(rng) * (*dst).weightSum < safeW) {
        let sum = (*dst).weightSum;
        let count = getPtM(*dst);
        *dst = cand;
        (*dst).weightSum = sum;
        (*dst).rcPreVertexPos = newPrePos;
        (*dst).pathF = newPathF;
        (*dst).targetPdf = newTargetPdf;
        (*dst).M_and_flags = packPtFlags(
            count,
            getPtRcBounce(cand),
            getPtPathLen(cand),
            getPtRcType(cand),
            newAge
        );
        return true;
    }
    return false;
}

// Finalizes a GRIS reservoir's running weightSum into unbiased contribution weight:
//   W = weightSum / targetPdf
// Note: In GRIS with MIS weights summing to 1 across candidates (or M-normalized
// canonical + pairwise MIS), `weightSum` already incorporates the MIS normalization.
fn finalizeGrisWeight(r : ptr<function, PathReservoir>) {
    if ((*r).targetPdf > 0.0) {
        (*r).weightSum = sanitizeScalar((*r).weightSum / (*r).targetPdf);
    } else {
        (*r).weightSum = 0.0;
    }
}

// Generalized balance MIS in the source measure (paper Eq. 36).
// The other target is pulled back by the actual shift determinant.
fn grisBalanceMisWeight(
    sourceConfidence : f32,
    sourceTargetPdf : f32,
    otherConfidence : f32,
    otherShiftedPdf : f32,
    shiftJacobian : f32
) -> f32 {
    let num = sourceConfidence * sourceTargetPdf;
    let denom = num + otherConfidence * otherShiftedPdf * shiftJacobian;
    if (denom <= 0.0) {
        return 0.0;
    }
    return clamp(num / denom, 0.0, 1.0);
}
