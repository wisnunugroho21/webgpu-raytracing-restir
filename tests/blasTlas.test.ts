import { describe, expect, it } from 'vitest';
import { mat4, vec3 } from 'wgpu-matrix';
import { buildBlas, relocateBlasNodes } from '../src/accel/BlasBuilder';
import { transformAabb } from '../src/accel/BvhTypes';
import { buildTlas } from '../src/accel/TlasBuilder';
import {
  BVH_NODE_WORDS,
  PACKED_VERTEX_FLOATS,
} from '../src/renderer/GpuStructs';

function intersectAabbCpu(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
  tMax: number
): number {
  const ix = 1 / (Math.abs(dx) < 1e-8 ? 1e-8 : dx);
  const iy = 1 / (Math.abs(dy) < 1e-8 ? 1e-8 : dy);
  const iz = 1 / (Math.abs(dz) < 1e-8 ? 1e-8 : dz);

  const tx1 = (minX - ox) * ix;
  const tx2 = (maxX - ox) * ix;
  const ty1 = (minY - oy) * iy;
  const ty2 = (maxY - oy) * iy;
  const tz1 = (minZ - oz) * iz;
  const tz2 = (maxZ - oz) * iz;

  const tNear = Math.max(Math.min(tx1, tx2), Math.min(ty1, ty2), Math.min(tz1, tz2), 0);
  const tFar = Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2), Math.max(tz1, tz2), tMax);
  return tFar >= tNear ? tNear : 1e30;
}

function intersectTriCpu(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  v0x: number,
  v0y: number,
  v0z: number,
  v1x: number,
  v1y: number,
  v1z: number,
  v2x: number,
  v2y: number,
  v2z: number,
  tMax: number
): number {
  const e1x = v1x - v0x;
  const e1y = v1y - v0y;
  const e1z = v1z - v0z;
  const e2x = v2x - v0x;
  const e2y = v2y - v0y;
  const e2z = v2z - v0z;

  const px = dy * e2z - dz * e2y;
  const py = dz * e2x - dx * e2z;
  const pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (Math.abs(det) < 1e-8) return 1e30;

  const invDet = 1 / det;
  const tx = ox - v0x;
  const ty = oy - v0y;
  const tz = oz - v0z;
  const u = (tx * px + ty * py + tz * pz) * invDet;
  if (u < 0 || u > 1) return 1e30;

  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;
  const v = (dx * qx + dy * qy + dz * qz) * invDet;
  if (v < 0 || u + v > 1) return 1e30;

  const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
  return t > 1e-4 && t < tMax ? t : 1e30;
}

function makeCubePacked(): { verts: Float32Array; indices: Uint32Array } {
  const raw = [
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
  ];
  const verts = new Float32Array(raw.length * PACKED_VERTEX_FLOATS);
  raw.forEach((p, i) => {
    verts[i * PACKED_VERTEX_FLOATS] = p[0]!;
    verts[i * PACKED_VERTEX_FLOATS + 1] = p[1]!;
    verts[i * PACKED_VERTEX_FLOATS + 2] = p[2]!;
  });
  const indices = new Uint32Array([
    0, 1, 2, 0, 2, 3,
    5, 4, 7, 5, 7, 6,
    4, 0, 3, 4, 3, 7,
    1, 5, 6, 1, 6, 2,
    3, 2, 6, 3, 6, 7,
    4, 5, 1, 4, 1, 0,
  ]);
  return { verts, indices };
}

describe('Two-Level BVH (SAH BLAS + Instanced TLAS)', () => {
  it('matches brute-force triangle intersection across transformed multi-instance scenes', () => {
    const cube = makeCubePacked();
    const blas = buildBlas(cube.verts, cube.indices);
    const blasRootOffset = 100;
    const relocatedBlas = relocateBlasNodes(blas.nodesBuffer, blas.nodeCount, blasRootOffset);

    const transforms = [
      mat4.translation([-1.5, 0.0, -2.0]) as Float32Array,
      mat4.multiply(
        mat4.translation([1.4, 0.5, -1.8]),
        mat4.rotationY(0.7)
      ) as Float32Array,
      mat4.multiply(
        mat4.translation([0.0, -0.8, -3.5]),
        mat4.scaling([1.8, 0.4, 1.2])
      ) as Float32Array,
      mat4.translation([0.2, 1.2, -2.6]) as Float32Array,
    ];
    const invTransforms = transforms.map((m) => mat4.inverse(m) as Float32Array);

    const tlas = buildTlas(
      transforms.map((m, slot) => ({
        instanceSlot: slot,
        worldBounds: transformAabb(blas.localBounds, m),
      }))
    );

    const tlasF32 = new Float32Array(tlas.nodesBuffer);
    const tlasU32 = new Uint32Array(tlas.nodesBuffer);
    const blasF32 = new Float32Array(relocatedBlas);
    const blasU32 = new Uint32Array(relocatedBlas);

    const traceTwoLevel = (ox: number, oy: number, oz: number, dx: number, dy: number, dz: number) => {
      let bestT = 1e30;
      const tStack = [0];
      while (tStack.length > 0) {
        const idx = tStack.pop()!;
        const b = idx * BVH_NODE_WORDS;
        const hitDist = intersectAabbCpu(
          ox, oy, oz, dx, dy, dz,
          tlasF32[b]!, tlasF32[b + 1]!, tlasF32[b + 2]!,
          tlasF32[b + 4]!, tlasF32[b + 5]!, tlasF32[b + 6]!,
          bestT
        );
        if (hitDist >= bestT) continue;

        const triCount = tlasU32[b + 7]!;
        if (triCount > 0) {
          const slot = tlasU32[b + 3]!;
          const inv = invTransforms[slot]!;
          const lo = vec3.transformMat4([ox, oy, oz], inv);
          const ld = [
            inv[0]! * dx + inv[4]! * dy + inv[8]! * dz,
            inv[1]! * dx + inv[5]! * dy + inv[9]! * dz,
            inv[2]! * dx + inv[6]! * dy + inv[10]! * dz,
          ];
          const bStack = [blasRootOffset];
          while (bStack.length > 0) {
            const gIdx = bStack.pop()!;
            const lIdx = gIdx - blasRootOffset;
            const nb = lIdx * BVH_NODE_WORDS;
            const dAabb = intersectAabbCpu(
              lo[0]!, lo[1]!, lo[2]!, ld[0]!, ld[1]!, ld[2]!,
              blasF32[nb]!, blasF32[nb + 1]!, blasF32[nb + 2]!,
              blasF32[nb + 4]!, blasF32[nb + 5]!, blasF32[nb + 6]!,
              bestT
            );
            if (dAabb >= bestT) continue;

            const tc = blasU32[nb + 7]!;
            if (tc > 0) {
              const firstTri = blasU32[nb + 3]!;
              for (let t = 0; t < tc; t++) {
                const i0 = blas.reorderedIndices[(firstTri + t) * 3]! * PACKED_VERTEX_FLOATS;
                const i1 = blas.reorderedIndices[(firstTri + t) * 3 + 1]! * PACKED_VERTEX_FLOATS;
                const i2 = blas.reorderedIndices[(firstTri + t) * 3 + 2]! * PACKED_VERTEX_FLOATS;
                const th = intersectTriCpu(
                  lo[0]!, lo[1]!, lo[2]!, ld[0]!, ld[1]!, ld[2]!,
                  cube.verts[i0]!, cube.verts[i0 + 1]!, cube.verts[i0 + 2]!,
                  cube.verts[i1]!, cube.verts[i1 + 1]!, cube.verts[i1 + 2]!,
                  cube.verts[i2]!, cube.verts[i2 + 1]!, cube.verts[i2 + 2]!,
                  bestT
                );
                if (th < bestT) bestT = th;
              }
            } else {
              const left = blasU32[nb + 3]!;
              bStack.push(left, left + 1);
            }
          }
        } else {
          const left = tlasU32[b + 3]!;
          tStack.push(left, left + 1);
        }
      }
      return bestT;
    };

    const traceBruteForce = (ox: number, oy: number, oz: number, dx: number, dy: number, dz: number) => {
      let bestT = 1e30;
      for (let s = 0; s < transforms.length; s++) {
        const inv = invTransforms[s]!;
        const lo = vec3.transformMat4([ox, oy, oz], inv);
        const ld = [
          inv[0]! * dx + inv[4]! * dy + inv[8]! * dz,
          inv[1]! * dx + inv[5]! * dy + inv[9]! * dz,
          inv[2]! * dx + inv[6]! * dy + inv[10]! * dz,
        ];
        const triCount = cube.indices.length / 3;
        for (let t = 0; t < triCount; t++) {
          const i0 = cube.indices[t * 3]! * PACKED_VERTEX_FLOATS;
          const i1 = cube.indices[t * 3 + 1]! * PACKED_VERTEX_FLOATS;
          const i2 = cube.indices[t * 3 + 2]! * PACKED_VERTEX_FLOATS;
          const th = intersectTriCpu(
            lo[0]!, lo[1]!, lo[2]!, ld[0]!, ld[1]!, ld[2]!,
            cube.verts[i0]!, cube.verts[i0 + 1]!, cube.verts[i0 + 2]!,
            cube.verts[i1]!, cube.verts[i1 + 1]!, cube.verts[i1 + 2]!,
            cube.verts[i2]!, cube.verts[i2 + 1]!, cube.verts[i2 + 2]!,
            bestT
          );
          if (th < bestT) bestT = th;
        }
      }
      return bestT;
    };

    // Deterministic seeded PRNG for 400 camera rays aimed at the 4 instances
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0x100000000;
    };

    let hitCount = 0;
    for (let r = 0; r < 400; r++) {
      const dx = (rand() - 0.5) * 2.2;
      const dy = (rand() - 0.5) * 2.0;
      const dz = -1.5;
      const len = Math.hypot(dx, dy, dz);
      const bvhT = traceTwoLevel(0, 0, 1.0, dx / len, dy / len, dz / len);
      const bruteT = traceBruteForce(0, 0, 1.0, dx / len, dy / len, dz / len);

      if (bruteT < 1e20) {
        hitCount += 1;
        expect(Math.abs(bvhT - bruteT)).toBeLessThan(1e-4);
      } else {
        expect(bvhT).toBeGreaterThan(1e20);
      }
    }

    expect(hitCount).toBeGreaterThan(50);
  });
});
