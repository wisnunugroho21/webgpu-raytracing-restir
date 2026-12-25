import {
  BVH_NODE_STRIDE_BYTES,
  BVH_NODE_WORDS,
  MAX_TLAS_NODES,
} from '../renderer/GpuStructs';
import { linearizeBvhNodes, type Aabb } from './BvhTypes';

/**
 * World-space bounding input for a single active primitive instance placed in the TLAS.
 */
export interface TlasInstanceInput {
  readonly instanceSlot: number;
  readonly worldBounds: Aabb;
}

/**
 * Output of per-frame Top-Level Acceleration Structure construction.
 */
export interface TlasBuildResult {
  readonly nodesBuffer: ArrayBuffer;
  readonly nodeCount: number;
  /** Reordered instance slot indices referenced by TLAS leaf nodes. */
  readonly leafInstanceOrder: Uint32Array;
}

/**
 * Builds a fast Top-Level Acceleration Structure (TLAS) over active scene
 * instance AABBs using midpoint centroid partitioning along the longest axis.
 * Each leaf stores exactly 1 instance (`triCount = 1`, `leftOrFirst = instanceSlot`)
 * so WGSL TLAS traversal indexes `instances[node.leftOrFirst]` directly without
 * an extra indirection buffer.
 *
 * @param instances - Active visible primitive instances and their world AABBs.
 * @returns Packed 32-byte TLAS node buffer ready to write into `[0..MAX_TLAS_NODES)`.
 */
export function buildTlas(instances: readonly TlasInstanceInput[]): TlasBuildResult {
  const count = instances.length;
  if (count === 0) {
    const emptyBuf = new ArrayBuffer(BVH_NODE_STRIDE_BYTES);
    const f32 = new Float32Array(emptyBuf);
    f32[0] = 0;
    f32[1] = 0;
    f32[2] = 0;
    f32[4] = 0;
    f32[5] = 0;
    f32[6] = 0;
    return {
      nodesBuffer: emptyBuf,
      nodeCount: 1,
      leafInstanceOrder: new Uint32Array(0),
    };
  }

  if (2 * count - 1 > MAX_TLAS_NODES) throw new Error("Scene exceeds the TLAS instance capacity");
  const maxNodes = Math.min(MAX_TLAS_NODES, Math.max(2, count * 2));
  const rawBuffer = new ArrayBuffer(maxNodes * BVH_NODE_STRIDE_BYTES);
  const nodeF32 = new Float32Array(rawBuffer);
  const nodeU32 = new Uint32Array(rawBuffer);
  let nodesUsed = 1;

  const order = new Uint32Array(count);
  const centX = new Float32Array(count);
  const centY = new Float32Array(count);
  const centZ = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    order[i] = i;
    const b = instances[i]!.worldBounds;
    centX[i] = (b.minX + b.maxX) * 0.5;
    centY[i] = (b.minY + b.maxY) * 0.5;
    centZ[i] = (b.minZ + b.maxZ) * 0.5;
  }

  const writeNodeBounds = (nodeIdx: number, first: number, span: number): void => {
    let mnX = Infinity;
    let mnY = Infinity;
    let mnZ = Infinity;
    let mxX = -Infinity;
    let mxY = -Infinity;
    let mxZ = -Infinity;

    for (let i = 0; i < span; i++) {
      const idx = order[first + i] ?? 0;
      const b = instances[idx]!.worldBounds;
      if (b.minX < mnX) mnX = b.minX;
      if (b.minY < mnY) mnY = b.minY;
      if (b.minZ < mnZ) mnZ = b.minZ;
      if (b.maxX > mxX) mxX = b.maxX;
      if (b.maxY > mxY) mxY = b.maxY;
      if (b.maxZ > mxZ) mxZ = b.maxZ;
    }

    const base = nodeIdx * BVH_NODE_WORDS;
    nodeF32[base] = mnX;
    nodeF32[base + 1] = mnY;
    nodeF32[base + 2] = mnZ;
    nodeF32[base + 4] = mxX;
    nodeF32[base + 5] = mxY;
    nodeF32[base + 6] = mxZ;

    if (span === 1) {
      const idx = order[first] ?? 0;
      nodeU32[base + 3] = instances[idx]!.instanceSlot >>> 0;
      nodeU32[base + 7] = 1;
    } else {
      nodeU32[base + 3] = 0;
      nodeU32[base + 7] = span;
    }
  };

  const subdivide = (nodeIdx: number, first: number, span: number): void => {
    if (span <= 1 || nodesUsed + 2 > maxNodes) {
      return;
    }

    let cMinX = Infinity;
    let cMinY = Infinity;
    let cMinZ = Infinity;
    let cMaxX = -Infinity;
    let cMaxY = -Infinity;
    let cMaxZ = -Infinity;

    for (let i = 0; i < span; i++) {
      const idx = order[first + i] ?? 0;
      const cx = centX[idx] ?? 0;
      const cy = centY[idx] ?? 0;
      const cz = centZ[idx] ?? 0;
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    const ex = cMaxX - cMinX;
    const ey = cMaxY - cMinY;
    const ez = cMaxZ - cMinZ;
    const axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
    const centroids = axis === 0 ? centX : axis === 1 ? centY : centZ;
    const splitPos =
      axis === 0
        ? (cMinX + cMaxX) * 0.5
        : axis === 1
          ? (cMinY + cMaxY) * 0.5
          : (cMinZ + cMaxZ) * 0.5;

    let i = first;
    let j = first + span - 1;
    while (i <= j) {
      const idx = order[i] ?? 0;
      if ((centroids[idx] ?? 0) < splitPos) {
        i++;
      } else {
        const swap = order[j] ?? 0;
        order[i] = swap;
        order[j] = idx;
        j--;
      }
    }

    let leftSpan = i - first;
    if (leftSpan === 0 || leftSpan === span) {
      leftSpan = Math.floor(span / 2);
    }

    const leftChild = nodesUsed;
    const rightChild = nodesUsed + 1;
    nodesUsed += 2;

    const base = nodeIdx * BVH_NODE_WORDS;
    nodeU32[base + 3] = leftChild;
    nodeU32[base + 7] = 0;

    writeNodeBounds(leftChild, first, leftSpan);
    writeNodeBounds(rightChild, first + leftSpan, span - leftSpan);

    subdivide(leftChild, first, leftSpan);
    subdivide(rightChild, first + leftSpan, span - leftSpan);
  };

  writeNodeBounds(0, 0, count);
  subdivide(0, 0, count);

  const leafInstanceOrder = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    leafInstanceOrder[i] = instances[order[i] ?? 0]!.instanceSlot;
  }

  return {
    nodesBuffer: linearizeBvhNodes(rawBuffer, nodesUsed),
    nodeCount: nodesUsed,
    leafInstanceOrder,
  };
}
