import { mat4, vec3 } from 'wgpu-matrix';
import type { Aabb } from '../accel/BvhTypes';
import type { WorldEmissiveTriangle } from './LightManager';

/**
 * Immutable Translation / Rotation (Euler degrees) / Scale descriptor edited by the UI.
 */
export interface TransformTRS {
  readonly position: readonly [number, number, number];
  readonly rotationDeg: readonly [number, number, number];
  readonly scale: readonly [number, number, number];
}

/**
 * Composes a column-major `objectToWorld` matrix using `T * Ry * Rx * Rz * S` order.
 *
 * @param trs - Translation, Euler rotation (degrees), and non-uniform scale.
 * @returns Column-major 4x4 transformation matrix.
 */
export function composeTrsMatrix(trs: TransformTRS): Float32Array {
  const m = mat4.identity() as Float32Array;
  mat4.translate(m, trs.position, m);
  mat4.rotateY(m, (trs.rotationDeg[1] * Math.PI) / 180, m);
  mat4.rotateX(m, (trs.rotationDeg[0] * Math.PI) / 180, m);
  mat4.rotateZ(m, (trs.rotationDeg[2] * Math.PI) / 180, m);
  mat4.scale(m, trs.scale, m);
  return m;
}

/**
 * Returns true if two 4x4 column-major transform matrices match within `1e-6`.
 */
export function matricesEqual(a: Float32Array, b: Float32Array): boolean {
  for (let i = 0; i < 16; i++) {
    if (Math.abs((a[i] ?? 0) - (b[i] ?? 0)) > 1e-6) {
      return false;
    }
  }
  return true;
}

/**
 * Computes an automatic scale factor so arbitrarily scaled third-party glTF/GLB
 * assets (e.g., millimeter CAD models or 100-unit architectural props) fit neatly
 * into the ~2.4m Cornell room without clipping through walls.
 *
 * @param bounds - Model local-space AABB, or `null` if unavailable.
 * @returns Uniform scale multiplier (`1.0` for room-sized assets).
 */
export function computeNormalizedModelScale(bounds: Aabb | null): number {
  if (!bounds) {
    return 1.0;
  }
  const extent = Math.max(
    bounds.maxX - bounds.minX,
    bounds.maxY - bounds.minY,
    bounds.maxZ - bounds.minZ
  );
  if (extent < 1e-4) {
    return 1.0;
  }
  if (extent > 2.4 || extent < 0.25) {
    return 1.1 / extent;
  }
  return 1.0;
}

/**
 * Transforms an emissive primitive's local triangles into world space and computes
 * world-space surface area so scaled emissive instances receive accurate NEE weights.
 */
export function collectEmissiveWorldTriangles(
  positions: Float32Array,
  indices: Uint32Array,
  worldMat: Float32Array,
  emissiveRad: readonly [number, number, number],
  out: WorldEmissiveTriangle[]
): void {
  const triCount = Math.floor(indices.length / 3);
  const p0 = new Float32Array(3);
  const p1 = new Float32Array(3);
  const p2 = new Float32Array(3);

  for (let t = 0; t < triCount; t++) {
    const i0 = (indices[t * 3] ?? 0) * 3;
    const i1 = (indices[t * 3 + 1] ?? 0) * 3;
    const i2 = (indices[t * 3 + 2] ?? 0) * 3;

    p0[0] = positions[i0] ?? 0;
    p0[1] = positions[i0 + 1] ?? 0;
    p0[2] = positions[i0 + 2] ?? 0;
    p1[0] = positions[i1] ?? 0;
    p1[1] = positions[i1 + 1] ?? 0;
    p1[2] = positions[i1 + 2] ?? 0;
    p2[0] = positions[i2] ?? 0;
    p2[1] = positions[i2 + 1] ?? 0;
    p2[2] = positions[i2 + 2] ?? 0;

    const w0 = vec3.transformMat4(p0, worldMat);
    const w1 = vec3.transformMat4(p1, worldMat);
    const w2 = vec3.transformMat4(p2, worldMat);

    const e1x = (w1[0] ?? 0) - (w0[0] ?? 0);
    const e1y = (w1[1] ?? 0) - (w0[1] ?? 0);
    const e1z = (w1[2] ?? 0) - (w0[2] ?? 0);
    const e2x = (w2[0] ?? 0) - (w0[0] ?? 0);
    const e2y = (w2[1] ?? 0) - (w0[1] ?? 0);
    const e2z = (w2[2] ?? 0) - (w0[2] ?? 0);

    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    const area = 0.5 * Math.hypot(cx, cy, cz);
    if (area <= 1e-8) {
      continue;
    }

    out.push({
      v0x: w0[0] ?? 0,
      v0y: w0[1] ?? 0,
      v0z: w0[2] ?? 0,
      e1x,
      e1y,
      e1z,
      e2x,
      e2y,
      e2z,
      area,
      radR: emissiveRad[0],
      radG: emissiveRad[1],
      radB: emissiveRad[2],
    });
  }
}
