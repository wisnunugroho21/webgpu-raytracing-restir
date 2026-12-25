import { describe, expect, it } from 'vitest';
import { mat4, vec3 } from 'wgpu-matrix';
import { buildBlas, relocateBlasNodes } from '../src/accel/BlasBuilder';
import { transformAabb } from '../src/accel/BvhTypes';
import { buildTlas } from '../src/accel/TlasBuilder';
import { packTrianglesForAccel } from '../src/core/TriangleAccelAtlas';
import {
  BVH_CHILD_EMPTY,
  BVH_NODE_WORDS,
  PACKED_VERTEX_FLOATS,
} from '../src/renderer/GpuStructs';

const TLAS_LEAF_TAG = 0x80000000;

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

function intersectTriPrepackedCpu(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  v0x: number,
  v0y: number,
  v0z: number,
  e1x: number,
  e1y: number,
  e1z: number,
  e2x: number,
  e2y: number,
  e2z: number,
  tMax: number
): number {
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

describe('Two-Level 64-Byte Dual-Child BVH2 (Unified Single-Stack Traversal)', () => {
  it('matches brute-force triangle intersection across transformed multi-instance scenes', () => {
    const cube = makeCubePacked();
    const blas = buildBlas(cube.verts, cube.indices);
    const blasRootOffset = 100;
    const relocatedBlas = relocateBlasNodes(blas.nodesBuffer, blas.nodeCount, blasRootOffset);
    const prepacked = packTrianglesForAccel(cube.verts, blas.reorderedIndices);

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

    // Mirrors exact single-loop unified-stack algorithm from src/shaders/bvh/traverse.wgsl
    const traceUnified = (ox: number, oy: number, oz: number, dx: number, dy: number, dz: number) => {
      let bestT = 1e30;
      let rx = ox, ry = oy, rz = oz;
      let rdx = dx, rdy = dy, rdz = dz;
      const stack = new Uint32Array(24);
      let sp = 0;
      let nodeIdx = 0;
      let inBlas = false;
      let blasFloor = 0;

      const testLeaf = (firstTri: number, count: number) => {
        for (let t = 0; t < count; t++) {
          const base = (firstTri + t) * 12;
          const th = intersectTriPrepackedCpu(
            rx, ry, rz, rdx, rdy, rdz,
            prepacked[base]!, prepacked[base + 1]!, prepacked[base + 2]!,
            prepacked[base + 4]!, prepacked[base + 5]!, prepacked[base + 6]!,
            prepacked[base + 8]!, prepacked[base + 9]!, prepacked[base + 10]!,
            bestT
          );
          if (th < bestT) bestT = th;
        }
      };

      const enterBlas = (slot: number) => {
        const inv = invTransforms[slot]!;
        const lo = vec3.transformMat4([ox, oy, oz], inv);
        rx = lo[0]!; ry = lo[1]!; rz = lo[2]!;
        rdx = inv[0]! * dx + inv[4]! * dy + inv[8]! * dz;
        rdy = inv[1]! * dx + inv[5]! * dy + inv[9]! * dz;
        rdz = inv[2]! * dx + inv[6]! * dy + inv[10]! * dz;
        inBlas = true;
        blasFloor = sp;
        nodeIdx = blasRootOffset;
      };

      while (true) {
        const f32 = inBlas ? blasF32 : tlasF32;
        const u32 = inBlas ? blasU32 : tlasU32;
        const localIdx = inBlas ? nodeIdx - blasRootOffset : nodeIdx;
        const b = localIdx * BVH_NODE_WORDS;

        const c0Idx = u32[b + 3]!;
        const c0Count = u32[b + 7]!;
        const c1Idx = u32[b + 11]!;
        const c1Count = u32[b + 15]!;

        const t0 = c0Count === BVH_CHILD_EMPTY ? 1e30 : intersectAabbCpu(
          rx, ry, rz, rdx, rdy, rdz,
          f32[b]!, f32[b + 1]!, f32[b + 2]!, f32[b + 4]!, f32[b + 5]!, f32[b + 6]!, bestT
        );
        const t1 = c1Count === BVH_CHILD_EMPTY ? 1e30 : intersectAabbCpu(
          rx, ry, rz, rdx, rdy, rdz,
          f32[b + 8]!, f32[b + 9]!, f32[b + 10]!, f32[b + 12]!, f32[b + 13]!, f32[b + 14]!, bestT
        );

        const hit0 = t0 < bestT;
        const hit1 = t1 < bestT;
        let needPop = false;

        if (!inBlas) {
          if (hit0 && hit1) {
            const c0Closer = t0 <= t1;
            const nearIdx = c0Closer ? c0Idx : c1Idx;
            const nearCount = c0Closer ? c0Count : c1Count;
            const farIdx = c0Closer ? c1Idx : c0Idx;
            const farCount = c0Closer ? c1Count : c0Count;
            stack[sp++] = farCount > 0 ? (farIdx | TLAS_LEAF_TAG) >>> 0 : farIdx;
            if (nearCount > 0) enterBlas(nearIdx);
            else nodeIdx = nearIdx;
          } else if (hit0 || hit1) {
            const hIdx = hit0 ? c0Idx : c1Idx;
            const hCount = hit0 ? c0Count : c1Count;
            if (hCount > 0) enterBlas(hIdx);
            else nodeIdx = hIdx;
          } else {
            needPop = true;
          }
        } else {
          const isLeaf0 = hit0 && c0Count > 0;
          const isLeaf1 = hit1 && c1Count > 0;
          const isInt0 = hit0 && c0Count === 0;
          const isInt1 = hit1 && c1Count === 0;

          if (isLeaf0 && isLeaf1) {
            if (t0 <= t1) {
              testLeaf(c0Idx, c0Count);
              if (t1 < bestT) testLeaf(c1Idx, c1Count);
            } else {
              testLeaf(c1Idx, c1Count);
              if (t0 < bestT) testLeaf(c0Idx, c0Count);
            }
            needPop = true;
          } else if (isLeaf0) {
            testLeaf(c0Idx, c0Count);
            if (isInt1 && t1 < bestT) nodeIdx = c1Idx;
            else needPop = true;
          } else if (isLeaf1) {
            testLeaf(c1Idx, c1Count);
            if (isInt0 && t0 < bestT) nodeIdx = c0Idx;
            else needPop = true;
          } else if (isInt0 && isInt1) {
            stack[sp++] = t0 <= t1 ? c1Idx : c0Idx;
            nodeIdx = t0 <= t1 ? c0Idx : c1Idx;
          } else if (isInt0) {
            nodeIdx = c0Idx;
          } else if (isInt1) {
            nodeIdx = c1Idx;
          } else {
            needPop = true;
          }
        }

        if (needPop) {
          if (sp === 0) break;
          if (inBlas && sp === blasFloor) {
            inBlas = false;
            rx = ox; ry = oy; rz = oz;
            rdx = dx; rdy = dy; rdz = dz;
          }
          const popped = stack[--sp]!;
          if (!inBlas && (popped & TLAS_LEAF_TAG) !== 0) {
            enterBlas(popped & 0x7fffffff);
          } else {
            nodeIdx = popped;
          }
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
          const th = intersectTriPrepackedCpu(
            lo[0]!, lo[1]!, lo[2]!, ld[0]!, ld[1]!, ld[2]!,
            cube.verts[i0]!, cube.verts[i0 + 1]!, cube.verts[i0 + 2]!,
            cube.verts[i1]! - cube.verts[i0]!, cube.verts[i1 + 1]! - cube.verts[i0 + 1]!, cube.verts[i1 + 2]! - cube.verts[i0 + 2]!,
            cube.verts[i2]! - cube.verts[i0]!, cube.verts[i2 + 1]! - cube.verts[i0 + 1]!, cube.verts[i2 + 2]! - cube.verts[i0 + 2]!,
            bestT
          );
          if (th < bestT) bestT = th;
        }
      }
      return bestT;
    };

    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0x100000000;
    };

    let hitCount = 0;
    for (let r = 0; r < 500; r++) {
      const dx = (rand() - 0.5) * 2.2;
      const dy = (rand() - 0.5) * 2.0;
      const dz = -1.5;
      const len = Math.hypot(dx, dy, dz);
      const bvhT = traceUnified(0, 0, 1.0, dx / len, dy / len, dz / len);
      const bruteT = traceBruteForce(0, 0, 1.0, dx / len, dy / len, dz / len);

      if (bruteT < 1e20) {
        hitCount += 1;
        expect(Math.abs(bvhT - bruteT)).toBeLessThan(1e-4);
      } else {
        expect(bvhT).toBeGreaterThan(1e20);
      }
    }

    expect(hitCount).toBeGreaterThan(60);
  });

  it('handles degenerate single-triangle BLAS and single-instance TLAS cleanly', () => {
    const verts = new Float32Array(3 * PACKED_VERTEX_FLOATS);
    verts[0] = -1; verts[1] = 0; verts[2] = 0;
    verts[PACKED_VERTEX_FLOATS] = 1; verts[PACKED_VERTEX_FLOATS + 1] = 0; verts[PACKED_VERTEX_FLOATS + 2] = 0;
    verts[2 * PACKED_VERTEX_FLOATS] = 0; verts[2 * PACKED_VERTEX_FLOATS + 1] = 1; verts[2 * PACKED_VERTEX_FLOATS + 2] = 0;

    const blas = buildBlas(verts, new Uint32Array([0, 1, 2]));
    expect(blas.nodeCount).toBe(1);
    const u32 = new Uint32Array(blas.nodesBuffer);
    expect(u32[7]).toBe(1);
    expect(u32[15]).toBe(BVH_CHILD_EMPTY);

    const tlas = buildTlas([{ instanceSlot: 7, worldBounds: blas.localBounds }]);
    expect(tlas.nodeCount).toBe(1);
    const tu32 = new Uint32Array(tlas.nodesBuffer);
    expect(tu32[3]).toBe(7);
    expect(tu32[7]).toBe(1);
    expect(tu32[15]).toBe(BVH_CHILD_EMPTY);
  });
});
