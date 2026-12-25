import { PACKED_VERTEX_FLOATS } from '../renderer/GpuStructs';

/** Number of pre-packed triangles stored per row of the 2D rgba32float atlas. */
export const TRI_ACCEL_TRIS_PER_ROW = 1024;
/** Each triangle occupies 3 contiguous rgba32float texels: (v0, flat), (e1, 0), (e2, 0). */
export const TRI_ACCEL_TEXELS_PER_TRI = 3;
export const TRI_ACCEL_TEX_WIDTH = TRI_ACCEL_TRIS_PER_ROW * TRI_ACCEL_TEXELS_PER_TRI; // 3072
const INITIAL_ATLAS_ROWS = 64; // 65,536 triangles initially (~3 MB VRAM)

export interface TriAccelSlice {
  readonly offsetTriangles: number;
  readonly triCount: number;
}

interface FreeTriRange {
  offset: number;
  count: number;
}

/**
 * Packs a mesh's BLAS-reordered triangles into contiguous 3-texel (`12 floats`)
 * `(v0.xyz, isFlatShaded, e1.xyz, 0, e2.xyz, 0)` records so WGSL BVH leaf
 * traversal avoids scattered `indices[]` + `vertices[]` fetches and skips
 * redundant `shadowTerminatorFix` math on flat-shaded faces.
 *
 * @param packedVertices - 48-byte-strided `PackedVertex` float buffer.
 * @param reorderedIndices - Triangle index buffer ordered by `buildBlas()` leaves.
 * @returns Flat `Float32Array` of `triCount * 12` floats ready for `allocateAndUpload()`.
 */
export function packTrianglesForAccel(
  packedVertices: Float32Array,
  reorderedIndices: Uint32Array
): Float32Array {
  const triCount = Math.floor(reorderedIndices.length / 3);
  const out = new Float32Array(triCount * 12);

  for (let t = 0; t < triCount; t++) {
    const base0 = (reorderedIndices[t * 3] ?? 0) * PACKED_VERTEX_FLOATS;
    const base1 = (reorderedIndices[t * 3 + 1] ?? 0) * PACKED_VERTEX_FLOATS;
    const base2 = (reorderedIndices[t * 3 + 2] ?? 0) * PACKED_VERTEX_FLOATS;

    const v0x = packedVertices[base0] ?? 0;
    const v0y = packedVertices[base0 + 1] ?? 0;
    const v0z = packedVertices[base0 + 2] ?? 0;

    const v1x = packedVertices[base1] ?? 0;
    const v1y = packedVertices[base1 + 1] ?? 0;
    const v1z = packedVertices[base1 + 2] ?? 0;

    const v2x = packedVertices[base2] ?? 0;
    const v2y = packedVertices[base2 + 1] ?? 0;
    const v2z = packedVertices[base2 + 2] ?? 0;

    const n0x = packedVertices[base0 + 4] ?? 0;
    const n0y = packedVertices[base0 + 5] ?? 1;
    const n0z = packedVertices[base0 + 6] ?? 0;

    const n1x = packedVertices[base1 + 4] ?? 0;
    const n1y = packedVertices[base1 + 5] ?? 1;
    const n1z = packedVertices[base1 + 6] ?? 0;

    const n2x = packedVertices[base2 + 4] ?? 0;
    const n2y = packedVertices[base2 + 5] ?? 1;
    const n2z = packedVertices[base2 + 6] ?? 0;

    // Flat triangles have identical vertex normals; flag them so `evaluateHitSurface`
    // can skip 3 redundant objectToWorld matrix multiplies for shadow-terminator smoothing.
    const d01 = n0x * n1x + n0y * n1y + n0z * n1z;
    const d02 = n0x * n2x + n0y * n2y + n0z * n2z;
    const isFlatShaded = d01 > 0.9998 && d02 > 0.9998 ? 1.0 : 0.0;

    const dst = t * 12;
    out[dst] = v0x;
    out[dst + 1] = v0y;
    out[dst + 2] = v0z;
    out[dst + 3] = isFlatShaded;

    out[dst + 4] = v1x - v0x;
    out[dst + 5] = v1y - v0y;
    out[dst + 6] = v1z - v0z;
    out[dst + 7] = 0.0;

    out[dst + 8] = v2x - v0x;
    out[dst + 9] = v2y - v0y;
    out[dst + 10] = v2z - v0z;
    out[dst + 11] = 0.0;
  }

  return out;
}

/**
 * Growable 2D `rgba32float` texture atlas storing pre-packed `(v0, e1, e2)`
 * intersection triangles in BLAS leaf order. Bound at `@group(1) @binding(11)`
 * so ray-triangle intersection benefits from dedicated L1 texture caching while
 * consuming zero extra storage buffer bindings (preserving the <= 8 baseline limit).
 */
export class TriangleAccelAtlas {
  private readonly device: GPUDevice;
  private texture: GPUTexture;
  private textureView: GPUTextureView;
  private capacityRows = INITIAL_ATLAS_ROWS;
  private usedHighWater = 0;
  private version = 1;
  private freeList: FreeTriRange[] = [];

  constructor(device: GPUDevice) {
    this.device = device;
    this.texture = this.createTexture(this.capacityRows);
    this.textureView = this.texture.createView();
  }

  public get view(): GPUTextureView {
    return this.textureView;
  }

  public get textureVersion(): number {
    return this.version;
  }

  public get allocatedBytes(): number {
    return this.capacityRows * TRI_ACCEL_TEX_WIDTH * 16;
  }

  /**
   * Allocates a contiguous triangle range in the atlas (reusing freed holes when
   * possible), grows the backing `rgba32float` texture if needed, and uploads
   * the pre-packed `(v0, e1, e2)` texels row-by-row.
   *
   * @param packedTris - Flat float buffer produced by `packTrianglesForAccel()`.
   * @param triCount - Number of triangles to store.
   * @returns Allocated slice whose `offsetTriangles` is written to `InstanceDescriptor.triAccelOffset`.
   */
  public allocateAndUpload(packedTris: Float32Array, triCount: number): TriAccelSlice {
    if (triCount <= 0) {
      return { offsetTriangles: 0, triCount: 0 };
    }

    const offsetTriangles = this.allocateRange(triCount);
    this.ensureCapacity(offsetTriangles + triCount);
    this.uploadSpan(offsetTriangles, triCount, packedTris);
    return { offsetTriangles, triCount };
  }

  /**
   * Returns a previously allocated triangle range to the coalescing free list so
   * unloading dynamic `.glb` models does not leak atlas rows.
   */
  public free(slice: TriAccelSlice): void {
    if (slice.triCount <= 0) {
      return;
    }
    this.freeList.push({ offset: slice.offsetTriangles, count: slice.triCount });
    this.freeList.sort((a, b) => a.offset - b.offset);

    // Coalesce adjacent freed spans to prevent fragmentation across repeated imports
    const merged: FreeTriRange[] = [];
    for (const r of this.freeList) {
      const prev = merged[merged.length - 1];
      if (prev && prev.offset + prev.count === r.offset) {
        prev.count += r.count;
      } else {
        merged.push({ ...r });
      }
    }
    this.freeList = merged;
  }

  /** Releases the backing GPU texture during engine teardown. */
  public destroy(): void {
    this.texture.destroy();
  }

  private allocateRange(count: number): number {
    for (let i = 0; i < this.freeList.length; i++) {
      const entry = this.freeList[i]!;
      if (entry.count >= count) {
        const offset = entry.offset;
        if (entry.count === count) {
          this.freeList.splice(i, 1);
        } else {
          entry.offset += count;
          entry.count -= count;
        }
        return offset;
      }
    }
    const offset = this.usedHighWater;
    this.usedHighWater += count;
    return offset;
  }

  // Doubles atlas row capacity on the GPU via `copyTextureToTexture` and bumps `version`
  // so `SceneManager.gpuResourceVersionKey` triggers a `@group(1)` bind-group rebuild.
  private ensureCapacity(requiredTris: number): void {
    const requiredRows = Math.ceil(requiredTris / TRI_ACCEL_TRIS_PER_ROW);
    if (requiredRows <= this.capacityRows) {
      return;
    }

    const oldRows = this.capacityRows;
    while (this.capacityRows < requiredRows) {
      this.capacityRows *= 2;
    }

    const nextTex = this.createTexture(this.capacityRows);
    const encoder = this.device.createCommandEncoder({
      label: `TriAccelAtlas-Grow-${oldRows}-to-${this.capacityRows}`,
    });
    encoder.copyTextureToTexture(
      { texture: this.texture },
      { texture: nextTex },
      { width: TRI_ACCEL_TEX_WIDTH, height: oldRows, depthOrArrayLayers: 1 }
    );
    this.device.queue.submit([encoder.finish()]);

    this.texture.destroy();
    this.texture = nextTex;
    this.textureView = nextTex.createView();
    this.version += 1;
  }

  private uploadSpan(offsetTris: number, triCount: number, packedTris: Float32Array): void {
    let remaining = triCount;
    let srcTri = 0;
    let dstTri = offsetTris;

    while (remaining > 0) {
      const row = Math.floor(dstTri / TRI_ACCEL_TRIS_PER_ROW);
      const colTri = dstTri % TRI_ACCEL_TRIS_PER_ROW;
      const chunkTris = Math.min(remaining, TRI_ACCEL_TRIS_PER_ROW - colTri);

      const byteOffset = packedTris.byteOffset + srcTri * 12 * 4;
      const chunkByteLength = chunkTris * 12 * 4;
      const chunkView = new Uint8Array(
        packedTris.buffer as ArrayBuffer,
        byteOffset,
        chunkByteLength
      );

      this.device.queue.writeTexture(
        {
          texture: this.texture,
          origin: { x: colTri * TRI_ACCEL_TEXELS_PER_TRI, y: row, z: 0 },
        },
        chunkView,
        {
          bytesPerRow: chunkTris * TRI_ACCEL_TEXELS_PER_TRI * 16,
          rowsPerImage: 1,
        },
        {
          width: chunkTris * TRI_ACCEL_TEXELS_PER_TRI,
          height: 1,
          depthOrArrayLayers: 1,
        }
      );

      remaining -= chunkTris;
      srcTri += chunkTris;
      dstTri += chunkTris;
    }
  }

  private createTexture(rows: number): GPUTexture {
    return this.device.createTexture({
      label: `TriangleAccelAtlas-${TRI_ACCEL_TEX_WIDTH}x${rows}`,
      size: { width: TRI_ACCEL_TEX_WIDTH, height: rows, depthOrArrayLayers: 1 },
      format: 'rgba32float',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.COPY_SRC,
    });
  }
}
