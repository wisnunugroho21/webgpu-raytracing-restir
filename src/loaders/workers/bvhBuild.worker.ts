/**
 * Standalone Web Worker for off-main-thread SAH BLAS construction.
 * Returns `nodesBuffer` and `reorderedIndices` as zero-copy `Transferable` buffers.
 */
import { buildBlas } from '../../accel/BlasBuilder';
import type { Aabb } from '../../accel/BvhTypes';

export interface BvhWorkerRequest {
  readonly id: number;
  readonly packedVertices: Float32Array;
  readonly indices: Uint32Array;
}

export interface BvhWorkerResponse {
  readonly id: number;
  readonly nodesBuffer: ArrayBuffer;
  readonly nodeCount: number;
  readonly reorderedIndices: Uint32Array;
  readonly localBounds: Aabb;
}

self.onmessage = (event: MessageEvent<BvhWorkerRequest>) => {
  const { id, packedVertices, indices } = event.data;
  const result = buildBlas(packedVertices, indices);
  const response: BvhWorkerResponse = {
    id,
    nodesBuffer: result.nodesBuffer,
    nodeCount: result.nodeCount,
    reorderedIndices: result.reorderedIndices,
    localBounds: result.localBounds,
  };
  self.postMessage(response, [
    response.nodesBuffer,
    response.reorderedIndices.buffer,
  ]);
};
