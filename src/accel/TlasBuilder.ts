import {
  BVH_CHILD_EMPTY,
  BVH_NODE_STRIDE_BYTES,
  BVH_NODE_WORDS,
  MAX_TLAS_NODES,
} from '../renderer/GpuStructs';
import type { Aabb } from './BvhTypes';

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
  /** Reordered instance slot indices referenced by TLAS inline leaves. */
  readonly leafInstanceOrder: Uint32Array;
}

interface TlasChildSlot {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  indexOrSlot: number;
  /** 0 = interior TLAS node, 1 = inline instance leaf, BVH_CHILD_EMPTY = empty */
  count: number;
}

/**
 * Builds a 64-byte Aila-Laine Dual-Child Top-Level Acceleration Structure (TLAS)
 * over active scene instance AABBs. Each leaf instance is inlined directly into
 * its parent's child slot (`count = 1`, `indexOrSlot = instanceSlot`), cutting
 * TLAS node fetches in half and matching `BlasBuilder`'s unified `BvhNode` format.
 *
 * @param instances - Visible scene primitive instances and their world-space AABBs.
 * @returns Packed 64-byte TLAS node buffer ready to write into `[0..MAX_TLAS_NODES)`.
 */
export function buildTlas(instances: readonly TlasInstanceInput[]): TlasBuildResult {
  const count = instances.length;
  if (count === 0) {
    const emptyBuf = new ArrayBuffer(BVH_NODE_STRIDE_BYTES);
    const u32 = new Uint32Array(emptyBuf);
    u32[7] = BVH_CHILD_EMPTY;
    u32[15] = BVH_CHILD_EMPTY;
    return {
      nodesBuffer: emptyBuf,
      nodeCount: 1,
      leafInstanceOrder: new Uint32Array(0),
    };
  }

  const maxNodes = Math.min(MAX_TLAS_NODES, Math.max(2, count + 1));
  const rawBuffer = new ArrayBuffer(maxNodes * BVH_NODE_STRIDE_BYTES);
  const nodeF32 = new Float32Array(rawBuffer);
  const nodeU32 = new Uint32Array(rawBuffer);
  let nodesUsed = 0;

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

  const writePairNode = (nodeIdx: number, c0: TlasChildSlot, c1: TlasChildSlot): void => {
    const base = nodeIdx * BVH_NODE_WORDS;
    nodeF32[base] = c0.minX;
    nodeF32[base + 1] = c0.minY;
    nodeF32[base + 2] = c0.minZ;
    nodeU32[base + 3] = c0.indexOrSlot >>> 0;

    nodeF32[base + 4] = c0.maxX;
    nodeF32[base + 5] = c0.maxY;
    nodeF32[base + 6] = c0.maxZ;
    nodeU32[base + 7] = c0.count >>> 0;

    nodeF32[base + 8] = c1.minX;
    nodeF32[base + 9] = c1.minY;
    nodeF32[base + 10] = c1.minZ;
    nodeU32[base + 11] = c1.indexOrSlot >>> 0;

    nodeF32[base + 12] = c1.maxX;
    nodeF32[base + 13] = c1.maxY;
    nodeF32[base + 14] = c1.maxZ;
    nodeU32[base + 15] = c1.count >>> 0;
  };

  const buildSubtree = (first: number, span: number): TlasChildSlot => {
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

    if (span <= 1 || nodesUsed >= maxNodes) {
      const idx = order[first] ?? 0;
      return {
        minX: mnX,
        minY: mnY,
        minZ: mnZ,
        maxX: mxX,
        maxY: mxY,
        maxZ: mxZ,
        indexOrSlot: instances[idx]!.instanceSlot >>> 0,
        count: 1,
      };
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

    const myNodeIdx = nodesUsed++;
    const c0 = buildSubtree(first, leftSpan);
    const c1 = buildSubtree(first + leftSpan, span - leftSpan);
    writePairNode(myNodeIdx, c0, c1);

    return {
      minX: mnX,
      minY: mnY,
      minZ: mnZ,
      maxX: mxX,
      maxY: mxY,
      maxZ: mxZ,
      indexOrSlot: myNodeIdx,
      count: 0,
    };
  };

  const rootSlot = buildSubtree(0, count);
  if (rootSlot.count > 0) {
    nodesUsed = 1;
    writePairNode(0, rootSlot, {
      minX: 0,
      minY: 0,
      minZ: 0,
      maxX: 0,
      maxY: 0,
      maxZ: 0,
      indexOrSlot: 0,
      count: BVH_CHILD_EMPTY,
    });
  }

  const leafInstanceOrder = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    leafInstanceOrder[i] = instances[order[i] ?? 0]!.instanceSlot;
  }

  return {
    nodesBuffer: rawBuffer.slice(0, nodesUsed * BVH_NODE_STRIDE_BYTES),
    nodeCount: nodesUsed,
    leafInstanceOrder,
  };
}
