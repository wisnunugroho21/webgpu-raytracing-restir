import { describe, expect, it } from 'vitest';
import { packTrianglesForAccel } from '../src/core/TriangleAccelAtlas';
import { PACKED_VERTEX_FLOATS } from '../src/renderer/GpuStructs';

describe('TriangleAccelAtlas Pre-Packed (v0, e1, e2, isFlatShaded) Layout', () => {
  it('precomputes exact edges and accurately classifies flat vs smooth-shaded triangles', () => {
    // 6 vertices: 0..2 form a flat triangle (identical +Y normals),
    //             3..5 form a smooth curved triangle (diverging normals)
    const verts = new Float32Array(6 * PACKED_VERTEX_FLOATS);

    const setVert = (
      idx: number,
      p: readonly [number, number, number],
      n: readonly [number, number, number]
    ) => {
      const b = idx * PACKED_VERTEX_FLOATS;
      verts[b] = p[0]; verts[b + 1] = p[1]; verts[b + 2] = p[2]; verts[b + 3] = 0;
      verts[b + 4] = n[0]; verts[b + 5] = n[1]; verts[b + 6] = n[2]; verts[b + 7] = 0;
    };

    setVert(0, [1, 2, 3], [0, 1, 0]);
    setVert(1, [4, 2, 3], [0, 1, 0]);
    setVert(2, [1, 2, 7], [0, 1, 0]);

    setVert(3, [0, 0, 0], [0, 1, 0]);
    setVert(4, [1, 0, 0], [0.2, 0.9797959, 0]);
    setVert(5, [0, 0, 1], [0, 0.9797959, 0.2]);

    const indices = new Uint32Array([0, 1, 2, 3, 4, 5]);
    const packed = packTrianglesForAccel(verts, indices);

    expect(packed.length).toBe(24);

    // Triangle 0: flat-shaded
    expect(packed[0]).toBeCloseTo(1);
    expect(packed[1]).toBeCloseTo(2);
    expect(packed[2]).toBeCloseTo(3);
    expect(packed[3]).toBe(1.0); // isFlatShaded === true
    expect(packed[4]).toBeCloseTo(3); // e1 = v1 - v0
    expect(packed[5]).toBeCloseTo(0);
    expect(packed[6]).toBeCloseTo(0);
    expect(packed[8]).toBeCloseTo(0); // e2 = v2 - v0
    expect(packed[9]).toBeCloseTo(0);
    expect(packed[10]).toBeCloseTo(4);

    // Triangle 1: smooth-shaded
    expect(packed[12]).toBeCloseTo(0);
    expect(packed[15]).toBe(0.0); // isFlatShaded === false
    expect(packed[16]).toBeCloseTo(1);
    expect(packed[22]).toBeCloseTo(1);
  });
});
