import {
  BVH_NODE_STRIDE_BYTES,
  BVH_NODE_WORDS,
  PACKED_VERTEX_FLOATS,
} from '../renderer/GpuStructs';
import { linearizeBvhNodes, type Aabb } from './BvhTypes';

/** Number of histogram bins evaluated per axis during binned SAH split search. */
const SAH_BIN_COUNT = 16;
/** Stop subdividing once a leaf holds at most this many triangles. */
const MAX_LEAF_TRIANGLES = 4;
/** Relative SAH traversal vs. ray-triangle intersection cost weights. */
const TRAVERSAL_COST = 1.0;
const INTERSECTION_COST = 1.5;

/**
 * Output of CPU/Worker Bottom-Level Acceleration Structure construction.
 */
export interface BlasBuildResult {
  /** Packed 32-byte BvhNode array (local indices; add blasRootOffset when uploading). */
  readonly nodesBuffer: ArrayBuffer;
  readonly nodeCount: number;
  /** Reordered triangle indices so BVH leaf nodes reference contiguous index spans. */
  readonly reorderedIndices: Uint32Array;
  readonly localBounds: Aabb;
}

/**
 * Builds a 16-bin Surface Area Heuristic (SAH) Bottom-Level Acceleration Structure
 * (BLAS) over a single mesh's triangles. Reorders triangle indices so each leaf
 * references a contiguous index slice, maximizing cache locality during WGSL traversal.
 *
 * Deliberately uses flat typed-array mutations internally for zero-GC build speed.
 *
 * @param packedVertices - 48-byte-strided `PackedVertex` float buffer.
 * @param indices - Raw triangle index buffer (3 indices per triangle).
 * @returns Relocatable 32-byte `BvhNode` array, reordered indices, and local AABB.
 */
export function buildBlas(
  packedVertices: Float32Array,
  indices: Uint32Array
): BlasBuildResult {
  const triCount = Math.floor(indices.length / 3);
  if (triCount === 0) {
    const emptyNodes = new ArrayBuffer(BVH_NODE_STRIDE_BYTES);
    return {
      nodesBuffer: emptyNodes,
      nodeCount: 1,
      reorderedIndices: new Uint32Array(0),
      localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 0, maxY: 0, maxZ: 0 },
    };
  }

  // Precompute per-triangle AABBs and centroids for O(N) SAH binning
  const triMinX = new Float32Array(triCount);
  const triMinY = new Float32Array(triCount);
  const triMinZ = new Float32Array(triCount);
  const triMaxX = new Float32Array(triCount);
  const triMaxY = new Float32Array(triCount);
  const triMaxZ = new Float32Array(triCount);
  const triCentX = new Float32Array(triCount);
  const triCentY = new Float32Array(triCount);
  const triCentZ = new Float32Array(triCount);
  const triOrder = new Uint32Array(triCount);

  for (let t = 0; t < triCount; t++) {
    triOrder[t] = t;
    const i0 = (indices[t * 3] ?? 0) * PACKED_VERTEX_FLOATS;
    const i1 = (indices[t * 3 + 1] ?? 0) * PACKED_VERTEX_FLOATS;
    const i2 = (indices[t * 3 + 2] ?? 0) * PACKED_VERTEX_FLOATS;

    const x0 = packedVertices[i0] ?? 0;
    const y0 = packedVertices[i0 + 1] ?? 0;
    const z0 = packedVertices[i0 + 2] ?? 0;
    const x1 = packedVertices[i1] ?? 0;
    const y1 = packedVertices[i1 + 1] ?? 0;
    const z1 = packedVertices[i1 + 2] ?? 0;
    const x2 = packedVertices[i2] ?? 0;
    const y2 = packedVertices[i2 + 1] ?? 0;
    const z2 = packedVertices[i2 + 2] ?? 0;

    const mnX = Math.min(x0, x1, x2);
    const mnY = Math.min(y0, y1, y2);
    const mnZ = Math.min(z0, z1, z2);
    const mxX = Math.max(x0, x1, x2);
    const mxY = Math.max(y0, y1, y2);
    const mxZ = Math.max(z0, z1, z2);

    triMinX[t] = mnX;
    triMinY[t] = mnY;
    triMinZ[t] = mnZ;
    triMaxX[t] = mxX;
    triMaxY[t] = mxY;
    triMaxZ[t] = mxZ;

    triCentX[t] = (mnX + mxX) * 0.5;
    triCentY[t] = (mnY + mxY) * 0.5;
    triCentZ[t] = (mnZ + mxZ) * 0.5;
  }

  const maxNodes = Math.max(2, triCount * 2);
  const rawBuffer = new ArrayBuffer(maxNodes * BVH_NODE_STRIDE_BYTES);
  const nodeF32 = new Float32Array(rawBuffer);
  const nodeU32 = new Uint32Array(rawBuffer);
  let nodesUsed = 1; // Root node at index 0

  // Scratch bin arrays reused across recursive subdivisions
  const binCount = new Int32Array(SAH_BIN_COUNT);
  const binMinX = new Float32Array(SAH_BIN_COUNT);
  const binMinY = new Float32Array(SAH_BIN_COUNT);
  const binMinZ = new Float32Array(SAH_BIN_COUNT);
  const binMaxX = new Float32Array(SAH_BIN_COUNT);
  const binMaxY = new Float32Array(SAH_BIN_COUNT);
  const binMaxZ = new Float32Array(SAH_BIN_COUNT);
  const leftArea = new Float32Array(SAH_BIN_COUNT - 1);
  const leftCount = new Int32Array(SAH_BIN_COUNT - 1);
  const rightArea = new Float32Array(SAH_BIN_COUNT - 1);
  const rightCount = new Int32Array(SAH_BIN_COUNT - 1);

  const computeNodeBounds = (nodeIdx: number, first: number, count: number): number => {
    let mnX = Infinity;
    let mnY = Infinity;
    let mnZ = Infinity;
    let mxX = -Infinity;
    let mxY = -Infinity;
    let mxZ = -Infinity;

    for (let i = 0; i < count; i++) {
      const t = triOrder[first + i] ?? 0;
      const tMnX = triMinX[t] ?? 0;
      const tMnY = triMinY[t] ?? 0;
      const tMnZ = triMinZ[t] ?? 0;
      const tMxX = triMaxX[t] ?? 0;
      const tMxY = triMaxY[t] ?? 0;
      const tMxZ = triMaxZ[t] ?? 0;
      if (tMnX < mnX) mnX = tMnX;
      if (tMnY < mnY) mnY = tMnY;
      if (tMnZ < mnZ) mnZ = tMnZ;
      if (tMxX > mxX) mxX = tMxX;
      if (tMxY > mxY) mxY = tMxY;
      if (tMxZ > mxZ) mxZ = tMxZ;
    }

    const base = nodeIdx * BVH_NODE_WORDS;
    const EPS = 1e-5;
    nodeF32[base] = mnX - EPS;
    nodeF32[base + 1] = mnY - EPS;
    nodeF32[base + 2] = mnZ - EPS;
    nodeU32[base + 3] = first;
    nodeF32[base + 4] = mxX + EPS;
    nodeF32[base + 5] = mxY + EPS;
    nodeF32[base + 6] = mxZ + EPS;
    nodeU32[base + 7] = count;

    const ex = Math.max(0, mxX - mnX);
    const ey = Math.max(0, mxY - mnY);
    const ez = Math.max(0, mxZ - mnZ);
    return 2.0 * (ex * ey + ey * ez + ez * ex);
  };

  // Recursive top-down SAH partitioner; right child is always stored at leftChildIdx + 1
  const subdivide = (nodeIdx: number, first: number, count: number, parentArea: number): void => {
    if (count <= MAX_LEAF_TRIANGLES) {
      return;
    }

    let cMinX = Infinity;
    let cMinY = Infinity;
    let cMinZ = Infinity;
    let cMaxX = -Infinity;
    let cMaxY = -Infinity;
    let cMaxZ = -Infinity;

    for (let i = 0; i < count; i++) {
      const t = triOrder[first + i] ?? 0;
      const cx = triCentX[t] ?? 0;
      const cy = triCentY[t] ?? 0;
      const cz = triCentZ[t] ?? 0;
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    let bestAxis = -1;
    let bestSplitPos = 0;
    let bestCost = count * INTERSECTION_COST;

    for (let axis = 0; axis < 3; axis++) {
      const boundsMin = axis === 0 ? cMinX : axis === 1 ? cMinY : cMinZ;
      const boundsMax = axis === 0 ? cMaxX : axis === 1 ? cMaxY : cMaxZ;
      const extent = boundsMax - boundsMin;
      if (extent < 1e-6) {
        continue;
      }

      binCount.fill(0);
      binMinX.fill(Infinity);
      binMinY.fill(Infinity);
      binMinZ.fill(Infinity);
      binMaxX.fill(-Infinity);
      binMaxY.fill(-Infinity);
      binMaxZ.fill(-Infinity);

      const scale = SAH_BIN_COUNT / extent;
      const centroids = axis === 0 ? triCentX : axis === 1 ? triCentY : triCentZ;

      for (let i = 0; i < count; i++) {
        const t = triOrder[first + i] ?? 0;
        const binIdx = Math.min(
          SAH_BIN_COUNT - 1,
          Math.max(0, Math.floor(((centroids[t] ?? 0) - boundsMin) * scale))
        );
        binCount[binIdx] = (binCount[binIdx] ?? 0) + 1;

        const tMnX = triMinX[t] ?? 0;
        const tMnY = triMinY[t] ?? 0;
        const tMnZ = triMinZ[t] ?? 0;
        const tMxX = triMaxX[t] ?? 0;
        const tMxY = triMaxY[t] ?? 0;
        const tMxZ = triMaxZ[t] ?? 0;

        if (tMnX < (binMinX[binIdx] ?? Infinity)) binMinX[binIdx] = tMnX;
        if (tMnY < (binMinY[binIdx] ?? Infinity)) binMinY[binIdx] = tMnY;
        if (tMnZ < (binMinZ[binIdx] ?? Infinity)) binMinZ[binIdx] = tMnZ;
        if (tMxX > (binMaxX[binIdx] ?? -Infinity)) binMaxX[binIdx] = tMxX;
        if (tMxY > (binMaxY[binIdx] ?? -Infinity)) binMaxY[binIdx] = tMxY;
        if (tMxZ > (binMaxZ[binIdx] ?? -Infinity)) binMaxZ[binIdx] = tMxZ;
      }

      // Sweep left-to-right
      let lMnX = Infinity;
      let lMnY = Infinity;
      let lMnZ = Infinity;
      let lMxX = -Infinity;
      let lMxY = -Infinity;
      let lMxZ = -Infinity;
      let lSum = 0;

      for (let b = 0; b < SAH_BIN_COUNT - 1; b++) {
        const bc = binCount[b] ?? 0;
        if (bc > 0) {
          lSum += bc;
          lMnX = Math.min(lMnX, binMinX[b] ?? Infinity);
          lMnY = Math.min(lMnY, binMinY[b] ?? Infinity);
          lMnZ = Math.min(lMnZ, binMinZ[b] ?? Infinity);
          lMxX = Math.max(lMxX, binMaxX[b] ?? -Infinity);
          lMxY = Math.max(lMxY, binMaxY[b] ?? -Infinity);
          lMxZ = Math.max(lMxZ, binMaxZ[b] ?? -Infinity);
        }
        leftCount[b] = lSum;
        if (lSum > 0) {
          const ex = Math.max(0, lMxX - lMnX);
          const ey = Math.max(0, lMxY - lMnY);
          const ez = Math.max(0, lMxZ - lMnZ);
          leftArea[b] = 2.0 * (ex * ey + ey * ez + ez * ex);
        } else {
          leftArea[b] = 0;
        }
      }

      // Sweep right-to-left
      let rMnX = Infinity;
      let rMnY = Infinity;
      let rMnZ = Infinity;
      let rMxX = -Infinity;
      let rMxY = -Infinity;
      let rMxZ = -Infinity;
      let rSum = 0;

      for (let b = SAH_BIN_COUNT - 1; b >= 1; b--) {
        const bc = binCount[b] ?? 0;
        if (bc > 0) {
          rSum += bc;
          rMnX = Math.min(rMnX, binMinX[b] ?? Infinity);
          rMnY = Math.min(rMnY, binMinY[b] ?? Infinity);
          rMnZ = Math.min(rMnZ, binMinZ[b] ?? Infinity);
          rMxX = Math.max(rMxX, binMaxX[b] ?? -Infinity);
          rMxY = Math.max(rMxY, binMaxY[b] ?? -Infinity);
          rMxZ = Math.max(rMxZ, binMaxZ[b] ?? -Infinity);
        }
        const splitIdx = b - 1;
        rightCount[splitIdx] = rSum;
        if (rSum > 0) {
          const ex = Math.max(0, rMxX - rMnX);
          const ey = Math.max(0, rMxY - rMnY);
          const ez = Math.max(0, rMxZ - rMnZ);
          rightArea[splitIdx] = 2.0 * (ex * ey + ey * ez + ez * ex);
        } else {
          rightArea[splitIdx] = 0;
        }
      }

      const invParentArea = parentArea > 1e-8 ? 1.0 / parentArea : 1.0;
      const binWidth = extent / SAH_BIN_COUNT;
      for (let s = 0; s < SAH_BIN_COUNT - 1; s++) {
        const lc = leftCount[s] ?? 0;
        const rc = rightCount[s] ?? 0;
        if (lc === 0 || rc === 0) {
          continue;
        }
        const cost =
          TRAVERSAL_COST +
          INTERSECTION_COST *
            ((lc * (leftArea[s] ?? 0) + rc * (rightArea[s] ?? 0)) * invParentArea);
        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestSplitPos = boundsMin + (s + 1) * binWidth;
        }
      }
    }

    if (bestAxis === -1) {
      // Fallback median split when leaf exceeds max reasonable count
      if (count <= MAX_LEAF_TRIANGLES * 2) {
        return;
      }
      const ex = cMaxX - cMinX;
      const ey = cMaxY - cMinY;
      const ez = cMaxZ - cMinZ;
      bestAxis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
      const bMin = bestAxis === 0 ? cMinX : bestAxis === 1 ? cMinY : cMinZ;
      const bMax = bestAxis === 0 ? cMaxX : bestAxis === 1 ? cMaxY : cMaxZ;
      bestSplitPos = (bMin + bMax) * 0.5;
    }

    const centroids = bestAxis === 0 ? triCentX : bestAxis === 1 ? triCentY : triCentZ;
    let i = first;
    let j = first + count - 1;
    while (i <= j) {
      const tri = triOrder[i] ?? 0;
      if ((centroids[tri] ?? 0) < bestSplitPos) {
        i++;
      } else {
        const swap = triOrder[j] ?? 0;
        triOrder[i] = swap;
        triOrder[j] = tri;
        j--;
      }
    }

    let leftTriCount = i - first;
    if (leftTriCount === 0 || leftTriCount === count) {
      leftTriCount = Math.floor(count / 2);
    }

    const leftChildIdx = nodesUsed;
    const rightChildIdx = nodesUsed + 1;
    nodesUsed += 2;

    // Mark current node as interior (triCount = 0, leftOrFirst = leftChildIdx)
    const base = nodeIdx * BVH_NODE_WORDS;
    nodeU32[base + 3] = leftChildIdx;
    nodeU32[base + 7] = 0;

    const lArea = computeNodeBounds(leftChildIdx, first, leftTriCount);
    const rArea = computeNodeBounds(
      rightChildIdx,
      first + leftTriCount,
      count - leftTriCount
    );

    subdivide(leftChildIdx, first, leftTriCount, lArea);
    subdivide(rightChildIdx, first + leftTriCount, count - leftTriCount, rArea);
  };

  const rootArea = computeNodeBounds(0, 0, triCount);
  subdivide(0, 0, triCount, rootArea);

  const reorderedIndices = new Uint32Array(triCount * 3);
  for (let i = 0; i < triCount; i++) {
    const origTri = triOrder[i] ?? 0;
    reorderedIndices[i * 3] = indices[origTri * 3] ?? 0;
    reorderedIndices[i * 3 + 1] = indices[origTri * 3 + 1] ?? 0;
    reorderedIndices[i * 3 + 2] = indices[origTri * 3 + 2] ?? 0;
  }

  const localBounds: Aabb = {
    minX: nodeF32[0] ?? 0,
    minY: nodeF32[1] ?? 0,
    minZ: nodeF32[2] ?? 0,
    maxX: nodeF32[4] ?? 0,
    maxY: nodeF32[5] ?? 0,
    maxZ: nodeF32[6] ?? 0,
  };

  return {
    nodesBuffer: linearizeBvhNodes(rawBuffer, nodesUsed),
    nodeCount: nodesUsed,
    reorderedIndices,
    localBounds,
  };
}

/**
 * Offsets all interior node escape pointers in a local BLAS buffer by `blasRootOffset`
 * so the BLAS can live at any sub-allocated slice inside the unified Global BvhNodeBuffer
 * without requiring per-node offset additions during WGSL ray traversal.
 *
 * @param localNodesBuffer - Local-indexed BLAS buffer from `buildBlas()`.
 * @param nodeCount - Number of 32-byte nodes in the BLAS.
 * @param blasRootOffset - Element offset allocated in `SceneManager.bvhArena`.
 * @returns New relocated `ArrayBuffer` ready for GPU upload.
 */
export function relocateBlasNodes(
  localNodesBuffer: ArrayBuffer,
  nodeCount: number,
  blasRootOffset: number
): ArrayBuffer {
  const relocated = localNodesBuffer.slice(0);
  const u32 = new Uint32Array(relocated);

  for (let i = 0; i < nodeCount; i++) {
    const base = i * BVH_NODE_WORDS;
    const triCount = u32[base + 7] ?? 0;
    if (triCount === 0) {
      // Interior node: shift escape index into global BvhNodeBuffer space
      u32[base + 3] = ((u32[base + 3] ?? 0) + blasRootOffset) >>> 0;
    }
  }

  return relocated;
}
