import { describe, expect, it } from 'vitest';

function isReconnectableEdge(
  prevRoughness: number,
  currRoughness: number,
  segmentDist: number,
  minRoughness: number,
  minDist: number
): boolean {
  return (
    prevRoughness >= minRoughness &&
    currRoughness >= minRoughness &&
    segmentDist >= minDist
  );
}

function computeReconnectionJacobianCpu(
  targetPre: readonly [number, number, number],
  sourcePre: readonly [number, number, number],
  rcPos: readonly [number, number, number],
  rcNorm: readonly [number, number, number]
): number {
  const tVec = [
    targetPre[0] - rcPos[0],
    targetPre[1] - rcPos[1],
    targetPre[2] - rcPos[2],
  ] as const;
  const sVec = [
    sourcePre[0] - rcPos[0],
    sourcePre[1] - rcPos[1],
    sourcePre[2] - rcPos[2],
  ] as const;
  const dSqT = tVec[0] ** 2 + tVec[1] ** 2 + tVec[2] ** 2;
  const dSqS = sVec[0] ** 2 + sVec[1] ** 2 + sVec[2] ** 2;
  const cosT =
    (tVec[0] * rcNorm[0] + tVec[1] * rcNorm[1] + tVec[2] * rcNorm[2]) / Math.sqrt(dSqT);
  const cosS =
    (sVec[0] * rcNorm[0] + sVec[1] * rcNorm[1] + sVec[2] * rcNorm[2]) / Math.sqrt(dSqS);
  if (cosT <= 0 || cosS <= 0) return 0;
  return (cosT * dSqS) / (cosS * dSqT);
}

function grisBalanceMisWeight(
  sourceConf: number,
  sourcePdf: number,
  otherConf: number,
  otherShiftedPdf: number,
  jacobian: number
): number {
  const num = sourceConf * sourcePdf;
  const denom = num + otherConf * otherShiftedPdf * jacobian;
  return denom <= 1e-8 ? 0 : num / denom;
}

describe('ReSTIR PT Hybrid Shift Invertibility & Generalized Pairwise MIS', () => {
  it('enforces reconnectability thresholds for glossy vs. diffuse edges', () => {
    const minRough = 0.2;
    const minDist = 0.08;

    // Diffuse floor -> diffuse wall (far): reconnectable (k = 2 fast path)
    expect(isReconnectableEdge(0.88, 0.9, 1.2, minRough, minDist)).toBe(true);
    // Gold sphere (0.16) -> diffuse wall (0.9): NOT reconnectable (requires Random Replay)
    expect(isReconnectableEdge(0.16, 0.9, 1.2, minRough, minDist)).toBe(false);
    // Tight corner (0.04m < 0.08m): NOT reconnectable (guards Jacobian singularities)
    expect(isReconnectableEdge(0.88, 0.9, 0.04, minRough, minDist)).toBe(false);
  });

  it('satisfies exact GRIS Balance MIS partition of unity m_q(x_q) + m_p(T(x_q)) === 1.0', () => {
    const preP: readonly [number, number, number] = [-0.45, 0.12, 0.65];
    const preQ: readonly [number, number, number] = [0.35, 0.28, 0.22];
    const rcPos: readonly [number, number, number] = [0.05, 1.75, -0.4];
    const rcNorm: readonly [number, number, number] = [0.0, -1.0, 0.0];

    const jQtoP = computeReconnectionJacobianCpu(preP, preQ, rcPos, rcNorm);
    const jPtoQ = computeReconnectionJacobianCpu(preQ, preP, rcPos, rcNorm);
    expect(jQtoP * jPtoQ).toBeCloseTo(1.0, 6);

    const cP = 12;
    const cQ = 20;
    const pdfP = 1.85;
    const pdfQ = 2.4;

    const mQ = grisBalanceMisWeight(cQ, pdfQ, cP, pdfP, jQtoP);
    const mP = grisBalanceMisWeight(cP, pdfP, cQ, pdfQ, jPtoQ);
    expect(mQ + mP).toBeCloseTo(1.0, 6);
  });

  it('reserves a canonical share and partitions the remainder across pairs', () => {
    const K = 3;
    const invK = 1 / K;
    const canonicalShare = 1 / (K + 1);
    const cP = 15;
    const cQ = 20;
    const pdfP = 0.95;
    const pdfQ = 1.4;
    const jQtoP = 1.62;
    const jPtoQ = 1 / jQtoP;

    const mQ = canonicalShare * grisBalanceMisWeight(cQ, pdfQ, cP * invK, pdfP, jQtoP);
    const mPi = canonicalShare * grisBalanceMisWeight(cP * invK, pdfP, cQ, pdfQ, jPtoQ);
    expect(canonicalShare + K * (mQ + mPi)).toBeCloseTo(1, 6);
    const equalCenterWeight = canonicalShare + K * canonicalShare * grisBalanceMisWeight(invK, 1, 1, 1, 1);
    expect(equalCenterWeight).toBeCloseTo(7 / 16, 6);
  });
});
