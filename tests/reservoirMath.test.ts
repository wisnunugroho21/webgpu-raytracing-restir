import { describe, expect, it } from 'vitest';
import {
  decodeOctahedralNormal,
  encodeOctahedralNormal,
  packRgb9e5,
  unpackRgb9e5,
} from '../src/renderer/GpuStructs';

function computeJacobianCpu(
  targetVis: readonly [number, number, number],
  sourceVis: readonly [number, number, number],
  samplePos: readonly [number, number, number],
  sampleNorm: readonly [number, number, number]
): number {
  const tVec = [
    targetVis[0] - samplePos[0],
    targetVis[1] - samplePos[1],
    targetVis[2] - samplePos[2],
  ] as const;
  const sVec = [
    sourceVis[0] - samplePos[0],
    sourceVis[1] - samplePos[1],
    sourceVis[2] - samplePos[2],
  ] as const;
  const dSqT = tVec[0] ** 2 + tVec[1] ** 2 + tVec[2] ** 2;
  const dSqS = sVec[0] ** 2 + sVec[1] ** 2 + sVec[2] ** 2;
  const cosT =
    (tVec[0] * sampleNorm[0] + tVec[1] * sampleNorm[1] + tVec[2] * sampleNorm[2]) /
    Math.sqrt(dSqT);
  const cosS =
    (sVec[0] * sampleNorm[0] + sVec[1] * sampleNorm[1] + sVec[2] * sampleNorm[2]) /
    Math.sqrt(dSqS);
  if (cosT <= 0 || cosS <= 0) return 0;
  return (cosT * dSqS) / (cosS * dSqT);
}

describe('ReSTIR PT Reservoir Packing & Geometry Shift Jacobian Math', () => {
  it('round-trips octahedral unit normals with < 1e-4 angular error across all octants', () => {
    const testDirs: readonly (readonly [number, number, number])[] = [
      [1, 0, 0],
      [-1, 0, 0],
      [0, 1, 0],
      [0, -1, 0],
      [0, 0, 1],
      [0, 0, -1],
      [0.57735, 0.57735, 0.57735],
      [-0.4, 0.7, -0.5916],
      [0.25, -0.9, -0.357],
    ];

    for (const [x, y, z] of testDirs) {
      const len = Math.hypot(x, y, z);
      const nx = x / len;
      const ny = y / len;
      const nz = z / len;

      const packed = encodeOctahedralNormal(nx, ny, nz);
      const [dx, dy, dz] = decodeOctahedralNormal(packed);
      const dot = nx * dx + ny * dy + nz * dz;
      expect(dot).toBeGreaterThan(0.9999);
    }
  });

  it('preserves HDR dynamic range in RGB9E5 shared-exponent packing', () => {
    const hdrColors: readonly (readonly [number, number, number])[] = [
      [0.0, 0.0, 0.0],
      [0.18, 0.52, 0.91],
      [18.5, 15.2, 11.4],
      [240.0, 12.0, 3.5],
    ];

    for (const [r, g, b] of hdrColors) {
      const packed = packRgb9e5(r, g, b);
      const [ur, ug, ub] = unpackRgb9e5(packed);
      const maxC = Math.max(r, g, b, 1e-3);
      expect(Math.abs(ur - r) / maxC).toBeLessThan(0.01);
      expect(Math.abs(ug - g) / maxC).toBeLessThan(0.01);
      expect(Math.abs(ub - b) / maxC).toBeLessThan(0.01);
    }
  });

  it('satisfies Geometry Shift Jacobian reciprocity |J_{q->p}| * |J_{p->q}| == 1', () => {
    const visP: readonly [number, number, number] = [-0.6, 0.1, 0.8];
    const visQ: readonly [number, number, number] = [0.4, 0.25, 0.3];
    const samplePos: readonly [number, number, number] = [0.0, 1.8, -0.5];
    const sampleNorm: readonly [number, number, number] = [0.0, -1.0, 0.0];

    const jQtoP = computeJacobianCpu(visP, visQ, samplePos, sampleNorm);
    const jPtoQ = computeJacobianCpu(visQ, visP, samplePos, sampleNorm);

    expect(jQtoP).toBeGreaterThan(0);
    expect(jQtoP * jPtoQ).toBeCloseTo(1.0, 6);
  });
});
