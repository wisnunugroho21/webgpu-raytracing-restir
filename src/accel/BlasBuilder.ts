import {
  BVH_CHILD_EMPTY,
  BVH_NODE_STRIDE_BYTES,
  BVH_NODE_WORDS,
  PACKED_VERTEX_FLOATS,
} from '../renderer/GpuStructs';
import type { Aabb } from './BvhTypes';

/** Number of histogram bins evaluated per axis during binned SAH split search. */
const SAH_BIN_COUNT = 32;
/** Nodes with at most this many triangles use exact sorted-centroid SAH sweep. */
const EXACT_SAH_THRESHOLD = 16;
/** Stop subdividing once a leaf holds at most this many triangles. */
const MAX_LEAF_TRIANGLES = 2;
/** Relative SAH traversal vs. ray-triangle intersection cost weights. */
const TRAVERSAL_COST = 1.0;
const INTERSECTION_COST = 1.4;

/**
 * Output of CPU/Worker Bottom-Level Acceleration Structure construction.
 */
export interface BlasBuildResult {
  /** Packed 64-byte Aila-Laine Dual-Child `BvhNode` array (local child indices). */
  readonly nodesBuffer: ArrayBuffer;
  readonly nodeCount: number;
  /** Reordered triangle indices so BVH leaves reference contiguous index & TriAccel spans. */
  readonly reorderedIndices: Uint32Array;
  readonly localBounds: Aabb;
}

interface ChildSlot {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  indexOrFirst: number;
  /** 0 = interior node index, > 0 = inline leaf triCount, BVH_CHILD_EMPTY = empty */
  count: number;
}

/**
 * Builds a 32-bin SAH (with exact sorted-centroid SAH for small nodes `<= 16`)
 * Bottom-Level Acceleration Structure packed directly into 64-byte Aila-Laine
 * Dual-Child `BvhNode` records. Leaves are stored inline inside their parent's
 * child slots so GPU traversal fetches both child AABBs in one 64-byte load and
 * executes zero leaf-node memory fetches.
 *
 * Deliberately uses flat typed-array mutations internally for zero-GC build speed.
 *
 * @param packedVertices - 48-byte-strided `PackedVertex` float buffer.
 * @param indices - Raw mesh triangle index buffer (`triCount * 3` indices).
 * @returns Relocatable 64-byte `BvhNode` buffer, leaf-ordered indices, and local AABB.
 */
export function buildBlas(
  packedVertices: Float32Array,
  indices: Uint32Array
): BlasBuildResult {
  const triCount = Math.floor(indices.length / 3);
  if (triCount === 0) {
    const emptyNodes = new ArrayBuffer(BVH_NODE_STRIDE_BYTES);
    const u32 = new Uint32Array(emptyNodes);
    u32[7] = BVH_CHILD_EMPTY;
    u32[15] = BVH_CHILD_EMPTY;
    return {
      nodesBuffer: emptyNodes,
      nodeCount: 1,
      reorderedIndices: new Uint32Array(0),
      localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 0, maxY: 0, maxZ: 0 },
    };
  }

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

  // Max interior nodes in a binary tree with N triangles is N (<= triCount + 1)
  const maxNodes = Math.max(2, triCount + 1);
  const rawBuffer = new ArrayBuffer(maxNodes * BVH_NODE_STRIDE_BYTES);
  const nodeF32 = new Float32Array(rawBuffer);
  const nodeU32 = new Uint32Array(rawBuffer);
  let nodesUsed = 0;

  // Scratch bin arrays for 32-bin SAH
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

  // Scratch arrays for exact sorted-centroid SAH on small spans (<= 16 triangles)
  const exactIds = new Uint32Array(EXACT_SAH_THRESHOLD);
  const exactRightArea = new Float32Array(EXACT_SAH_THRESHOLD);

  const EPS = 1e-5;

  const computeSpanBounds = (
    first: number,
    count: number
  ): { minX: number; minY: number; minZ: number; maxX: number; maxY: number; maxZ: number; area: number } => {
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

    const ex = Math.max(0, mxX - mnX);
    const ey = Math.max(0, mxY - mnY);
    const ez = Math.max(0, mxZ - mnZ);
    return {
      minX: mnX - EPS,
      minY: mnY - EPS,
      minZ: mnZ - EPS,
      maxX: mxX + EPS,
      maxY: mxY + EPS,
      maxZ: mxZ + EPS,
      area: 2.0 * (ex * ey + ey * ez + ez * ex),
    };
  };

  const writePairNode = (nodeIdx: number, c0: ChildSlot, c1: ChildSlot): void => {
    const base = nodeIdx * BVH_NODE_WORDS;
    nodeF32[base] = c0.minX;
    nodeF32[base + 1] = c0.minY;
    nodeF32[base + 2] = c0.minZ;
    nodeU32[base + 3] = c0.indexOrFirst >>> 0;

    nodeF32[base + 4] = c0.maxX;
    nodeF32[base + 5] = c0.maxY;
    nodeF32[base + 6] = c0.maxZ;
    nodeU32[base + 7] = c0.count >>> 0;

    nodeF32[base + 8] = c1.minX;
    nodeF32[base + 9] = c1.minY;
    nodeF32[base + 10] = c1.minZ;
    nodeU32[base + 11] = c1.indexOrFirst >>> 0;

    nodeF32[base + 12] = c1.maxX;
    nodeF32[base + 13] = c1.maxY;
    nodeF32[base + 14] = c1.maxZ;
    nodeU32[base + 15] = c1.count >>> 0;
  };

  const findPartition = (first: number, count: number, parentArea: number): number => {
    if (count <= MAX_LEAF_TRIANGLES) {
      return 0;
    }

    const invParentArea = parentArea > 1e-8 ? 1.0 / parentArea : 1.0;

    // Exact sorted-centroid SAH sweep for small spans (provably optimal splits!)
    if (count <= EXACT_SAH_THRESHOLD) {
      let bestCost = count * INTERSECTION_COST;
      let bestAxis = -1;
      let bestLeftCount = 0;

      for (let axis = 0; axis < 3; axis++) {
        const centroids = axis === 0 ? triCentX : axis === 1 ? triCentY : triCentZ;
        for (let i = 0; i < count; i++) {
          exactIds[i] = triOrder[first + i] ?? 0;
        }
        // Insertion sort on <= 16 elements (zero allocation)
        for (let i = 1; i < count; i++) {
          const key = exactIds[i]!;
          const keyC = centroids[key] ?? 0;
          let j = i - 1;
          while (j >= 0 && (centroids[exactIds[j]!] ?? 0) > keyC) {
            exactIds[j + 1] = exactIds[j]!;
            j--;
          }
          exactIds[j + 1] = key;
        }

        // Right-to-left suffix AABB areas
        let rMnX = Infinity;
        let rMnY = Infinity;
        let rMnZ = Infinity;
        let rMxX = -Infinity;
        let rMxY = -Infinity;
        let rMxZ = -Infinity;
        for (let i = count - 1; i >= 1; i--) {
          const t = exactIds[i]!;
          if ((triMinX[t] ?? 0) < rMnX) rMnX = triMinX[t] ?? 0;
          if ((triMinY[t] ?? 0) < rMnY) rMnY = triMinY[t] ?? 0;
          if ((triMinZ[t] ?? 0) < rMnZ) rMnZ = triMinZ[t] ?? 0;
          if ((triMaxX[t] ?? 0) > rMxX) rMxX = triMaxX[t] ?? 0;
          if ((triMaxY[t] ?? 0) > rMxY) rMxY = triMaxY[t] ?? 0;
          if ((triMaxZ[t] ?? 0) > rMxZ) rMxZ = triMaxZ[t] ?? 0;
          const ex = Math.max(0, rMxX - rMnX);
          const ey = Math.max(0, rMxY - rMnY);
          const ez = Math.max(0, rMxZ - rMnZ);
          exactRightArea[i] = 2.0 * (ex * ey + ey * ez + ez * ex);
        }

        // Left-to-right prefix sweep
        let lMnX = Infinity;
        let lMnY = Infinity;
        let lMnZ = Infinity;
        let lMxX = -Infinity;
        let lMxY = -Infinity;
        let lMxZ = -Infinity;
        for (let i = 0; i < count - 1; i++) {
          const t = exactIds[i]!;
          if ((triMinX[t] ?? 0) < lMnX) lMnX = triMinX[t] ?? 0;
          if ((triMinY[t] ?? 0) < lMnY) lMnY = triMinY[t] ?? 0;
          if ((triMinZ[t] ?? 0) < lMnZ) lMnZ = triMinZ[t] ?? 0;
          if ((triMaxX[t] ?? 0) > lMxX) lMxX = triMaxX[t] ?? 0;
          if ((triMaxY[t] ?? 0) > lMxY) lMxY = triMaxY[t] ?? 0;
          if ((triMaxZ[t] ?? 0) > lMxZ) lMxZ = triMaxZ[t] ?? 0;
          const ex = Math.max(0, lMxX - lMnX);
          const ey = Math.max(0, lMxY - lMnY);
          const ez = Math.max(0, lMxZ - lMnZ);
          const lArea = 2.0 * (ex * ey + ey * ez + ez * ex);

          const lc = i + 1;
          const rc = count - lc;
          const cost =
            TRAVERSAL_COST +
            INTERSECTION_COST * ((lc * lArea + rc * (exactRightArea[lc] ?? 0)) * invParentArea);
          if (cost < bestCost) {
            bestCost = cost;
            bestAxis = axis;
            bestLeftCount = lc;
          }
        }
      }

      if (bestAxis === -1) {
        if (count <= 4) {
          return 0;
        }
        bestAxis = 0;
        bestLeftCount = Math.floor(count / 2);
      }

      // Materialize winning axis sort back into triOrder[first..first+count)
      const centroids = bestAxis === 0 ? triCentX : bestAxis === 1 ? triCentY : triCentZ;
      for (let i = 1; i < count; i++) {
        const key = triOrder[first + i]!;
        const keyC = centroids[key] ?? 0;
        let j = i - 1;
        while (j >= 0 && (centroids[triOrder[first + j]!] ?? 0) > keyC) {
          triOrder[first + j + 1] = triOrder[first + j]!;
          j--;
        }
        triOrder[first + j + 1] = key;
      }
      return bestLeftCount;
    }

    // 32-bin SAH sweep for larger spans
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
    return leftTriCount;
  };

  /**
   * Builds a subtree for `[first, first + count)` and returns its parent `ChildSlot`.
   * Interior subtrees allocate a 64B `BvhPairNode`; leaves inline directly into the slot.
   */
  const buildSubtree = (first: number, count: number, depth: number): ChildSlot => {
    const bounds = computeSpanBounds(first, count);
    // Depth guard keeps worst-case stack <= 22 even on pathological degenerate meshes
    const leftCountRes = depth >= 20 ? 0 : findPartition(first, count, bounds.area);

    if (leftCountRes <= 0 || leftCountRes >= count || nodesUsed >= maxNodes) {
      return {
        minX: bounds.minX,
        minY: bounds.minY,
        minZ: bounds.minZ,
        maxX: bounds.maxX,
        maxY: bounds.maxY,
        maxZ: bounds.maxZ,
        indexOrFirst: first,
        count,
      };
    }

    const myNodeIdx = nodesUsed++;
    const c0 = buildSubtree(first, leftCountRes, depth + 1);
    const c1 = buildSubtree(first + leftCountRes, count - leftCountRes, depth + 1);
    writePairNode(myNodeIdx, c0, c1);

    return {
      minX: bounds.minX,
      minY: bounds.minY,
      minZ: bounds.minZ,
      maxX: bounds.maxX,
      maxY: bounds.maxY,
      maxZ: bounds.maxZ,
      indexOrFirst: myNodeIdx,
      count: 0,
    };
  };

  const rootSlot = buildSubtree(0, triCount, 0);
  if (rootSlot.count > 0) {
    // Degenerate single-leaf mesh: wrap in 1 root pair node with empty c1 slot
    nodesUsed = 1;
    writePairNode(0, rootSlot, {
      minX: 0,
      minY: 0,
      minZ: 0,
      maxX: 0,
      maxY: 0,
      maxZ: 0,
      indexOrFirst: 0,
      count: BVH_CHILD_EMPTY,
    });
  }

  const reorderedIndices = new Uint32Array(triCount * 3);
  for (let i = 0; i < triCount; i++) {
    const origTri = triOrder[i] ?? 0;
    reorderedIndices[i * 3] = indices[origTri * 3] ?? 0;
    reorderedIndices[i * 3 + 1] = indices[origTri * 3 + 1] ?? 0;
    reorderedIndices[i * 3 + 2] = indices[origTri * 3 + 2] ?? 0;
  }

  const localBounds: Aabb = {
    minX: rootSlot.minX,
    minY: rootSlot.minY,
    minZ: rootSlot.minZ,
    maxX: rootSlot.maxX,
    maxY: rootSlot.maxY,
    maxZ: rootSlot.maxZ,
  };

  return {
    nodesBuffer: rawBuffer.slice(0, nodesUsed * BVH_NODE_STRIDE_BYTES),
    nodeCount: nodesUsed,
    reorderedIndices,
    localBounds,
  };
}

/**
 * Offsets all interior child pointers in a local 64-byte `BvhPairNode` BLAS buffer
 * by `blasRootOffset` so the BLAS lives seamlessly inside the global `bvhArena`.
 *
 * @param localNodesBuffer - Local-indexed BLAS buffer from `buildBlas()`.
 * @param nodeCount - Number of 64-byte dual-child nodes in the BLAS.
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
    if ((u32[base + 7] ?? 0) === 0) {
      u32[base + 3] = ((u32[base + 3] ?? 0) + blasRootOffset) >>> 0;
    }
    if ((u32[base + 15] ?? 0) === 0) {
      u32[base + 11] = ((u32[base + 11] ?? 0) + blasRootOffset) >>> 0;
    }
  }

  return relocated;
}
