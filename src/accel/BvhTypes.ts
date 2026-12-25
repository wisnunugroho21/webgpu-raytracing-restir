import { BVH_NODE_WORDS } from '../renderer/GpuStructs';

/**
 * Immutable 3D Axis-Aligned Bounding Box (AABB) used during SAH BLAS
 * construction and per-frame instanced TLAS updates.
 */
export interface Aabb {
  readonly minX: number;
  readonly minY: number;
  readonly minZ: number;
  readonly maxX: number;
  readonly maxY: number;
  readonly maxZ: number;
}

/**
 * Creates an inverted-infinity sentinel AABB suitable as a fold/reduction identity.
 */
export function createEmptyAabb(): Aabb {
  return {
    minX: Infinity,
    minY: Infinity,
    minZ: Infinity,
    maxX: -Infinity,
    maxY: -Infinity,
    maxZ: -Infinity,
  };
}

/**
 * Computes the total exterior surface area of an AABB (`2 * (xy + yz + zx)`),
 * used by the Surface Area Heuristic (SAH) to estimate ray-box hit probability.
 */
export function aabbSurfaceArea(box: Aabb): number {
  const ex = Math.max(0, box.maxX - box.minX);
  const ey = Math.max(0, box.maxY - box.minY);
  const ez = Math.max(0, box.maxZ - box.minZ);
  return 2.0 * (ex * ey + ey * ez + ez * ex);
}

/**
 * Transforms an axis-aligned local bounding box by a column-major 4x4 matrix
 * by projecting all 8 corners and taking their tight world-space extrema.
 * Applies a small epsilon padding so coplanar quads/walls never have zero thickness.
 *
 * @param local - Mesh-local AABB from BLAS root node.
 * @param mat4 - Column-major 4x4 `objectToWorld` transform matrix.
 * @returns Tight enclosing world-space AABB for TLAS insertion.
 */
export function transformAabb(local: Aabb, mat4: Float32Array): Aabb {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  const xs = [local.minX, local.maxX] as const;
  const ys = [local.minY, local.maxY] as const;
  const zs = [local.minZ, local.maxZ] as const;

  const m0 = mat4[0] ?? 1;
  const m1 = mat4[1] ?? 0;
  const m2 = mat4[2] ?? 0;
  const m4 = mat4[4] ?? 0;
  const m5 = mat4[5] ?? 1;
  const m6 = mat4[6] ?? 0;
  const m8 = mat4[8] ?? 0;
  const m9 = mat4[9] ?? 0;
  const m10 = mat4[10] ?? 1;
  const m12 = mat4[12] ?? 0;
  const m13 = mat4[13] ?? 0;
  const m14 = mat4[14] ?? 0;

  for (let ix = 0; ix < 2; ix++) {
    const x = xs[ix] ?? 0;
    for (let iy = 0; iy < 2; iy++) {
      const y = ys[iy] ?? 0;
      for (let iz = 0; iz < 2; iz++) {
        const z = zs[iz] ?? 0;
        const wx = m0 * x + m4 * y + m8 * z + m12;
        const wy = m1 * x + m5 * y + m9 * z + m13;
        const wz = m2 * x + m6 * y + m10 * z + m14;
        if (wx < minX) minX = wx;
        if (wy < minY) minY = wy;
        if (wz < minZ) minZ = wz;
        if (wx > maxX) maxX = wx;
        if (wy > maxY) maxY = wy;
        if (wz > maxZ) maxZ = wz;
      }
    }
  }

  // Slight epsilon inflation guards axis-aligned flat planes (e.g. quads/walls)
  const EPS = 1e-4;
  return {
    minX: minX - EPS,
    minY: minY - EPS,
    minZ: minZ - EPS,
    maxX: maxX + EPS,
    maxY: maxY + EPS,
    maxZ: maxZ + EPS,
  };
}

/**
 * Linearize the sibling-indexed builder tree in depth-first order.
 * Interior nodes point at the first node after their entire subtree.
 * Leaves retain their triangle range (or instance ID) and advance by one.
 * The root's escape index is the end of the tree, so traversal needs no stack.
 */
export function linearizeBvhNodes(buffer: ArrayBuffer, nodeCount: number): ArrayBuffer {
  const wordsPerNode = BVH_NODE_WORDS;
  const source = new Uint32Array(buffer);
  const output = new Uint32Array(nodeCount * wordsPerNode);
  let next = 0;
  const visit = (index: number): void => {
    const src = index * wordsPerNode;
    const dst = next++ * wordsPerNode;
    output.set(source.subarray(src, src + wordsPerNode), dst);
    if (source[src + 7] === 0) {
      const left = source[src + 3]!;
      visit(left);
      visit(left + 1);
      output[dst + 3] = next;
    }
  };
  visit(0);
  return output.buffer;
}
