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
        (*dst).rcVertexPos = cand.rcVertexPos;
        (*dst).packedRcNormal = cand.packedRcNormal;
        (*dst).rcPreVertexPos = newPrePos;
        (*dst).initSeed = cand.initSeed;
        (*dst).packedPathF = packRgb9e5(newPathF);
        (*dst).packedRcIrradiance = cand.packedRcIrradiance;
        (*dst).packedRcWi = cand.packedRcWi;
        (*dst).packedRcMat = cand.packedRcMat;
        (*dst).targetPdf = newTargetPdf;
        (*dst).rcRoughness = cand.rcRoughness;
        (*dst).M_and_flags = packPtFlagsEx(
            getPtM(*dst),
            getPtRcBounce(cand),
            getPtPathLen(cand),
            getPtRcType(cand),
            newAge,
            isPtPrimarySpecular(cand)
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
    if ((*r).targetPdf > 1e-6) {
        (*r).weightSum = clamp(sanitizeScalar((*r).weightSum / (*r).targetPdf), 0.0, 25.0);
    } else {
        (*r).weightSum = 0.0;
    }
}

// Generalized Balance Heuristic MIS weight for temporal 2-sample reuse (curr vs. prev):
//   m_q = (c_q * p_hat_q_at_p * |J_{q->p}|) / (c_q * p_hat_q_at_p * |J_{q->p}| + c_p * p_hat_q)
// Wait: in GRIS (Lin et al., Eq. 18), for candidate from domain q evaluated at p:
//   m_q(x_q) = (c_q * p_q_in_q) / (c_q * p_q_in_q + c_p * p_p_at_shifted * |J_{q->p}|)
//   Wait — let's use exact GRIS Generalized Balance Heuristic (Eq. 18):
//   Denominator sums c_j * p_hat_j(T_{q->j}(x_q)) * |J_{q->j}| over j in {q, p}:
//     - For j = q: c_q * p_hat_q(x_q) * 1
//     - For j = p: c_p * p_hat_p(T_{q->p}(x_q)) * |J_{q->p}|
//   For sample drawn from q: numerator is c_q * p_hat_q(x_q) -> Wait:
//   In GRIS, w_q = m_q(x_q) * p_hat_p(T_{q->p}(x_q)) * |J_{q->p}| * W_q,
//   where m_q(x_q) + m_p(T_{q->p}(x_q)) = 1 for corresponding paths x_p = T_{q->p}(x_q)!
//   Checking unbiasedness:
//     E_q[m_q(x_q) * p_hat_p(x_p) * |J_{q->p}| * W_q] + E_p[m_p(x_p) * p_hat_p(x_p) * W_p]
//     = integral (m_q(x_q) + m_p(x_p)) * f_p(x_p) dx_p = integral f_p(x_p) dx_p!
//   With generalized balance heuristic:
//     m_q(x_q) = (c_q * p_hat_q(x_q)) / (c_q * p_hat_q(x_q) + c_p * p_hat_p(x_p) * |J_{q->p}|)
//     m_p(x_p) = (c_p * p_hat_p(x_p)) / (c_p * p_hat_p(x_p) + c_q * p_hat_q(T_{p->q}(x_p)) * |J_{p->q}|)
//   Check sum at x_p = T_{q->p}(x_q) where |J_{p->q}| = 1 / |J_{q->p}|:
//     m_p(x_p) = (c_p * p_hat_p(x_p) * |J_{q->p}|) / (c_p * p_hat_p(x_p) * |J_{q->p}| + c_q * p_hat_q(x_q))
//     => m_q(x_q) + m_p(x_p) === 1.0 EXACTLY!!
fn grisBalanceMisWeight(
    sourceConfidence : f32,
    sourceTargetPdf : f32,
    otherConfidence : f32,
    otherShiftedPdf : f32,
    shiftJacobian : f32
) -> f32 {
    let num = sourceConfidence * sourceTargetPdf;
    let denom = num + otherConfidence * otherShiftedPdf * shiftJacobian;
    if (denom <= 1e-8) {
        return 0.0;
    }
    return clamp(num / denom, 0.0, 1.0);
}
