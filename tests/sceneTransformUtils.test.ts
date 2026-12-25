import { describe, expect, it } from 'vitest';
import {
  floatToHalf,
  generateProceduralSkyRgba,
} from '../src/loaders/RadianceHdrParser';
import {
  composeTrsMatrix,
  computeNormalizedModelScale,
  matricesEqual,
} from '../src/scene/SceneTransformUtils';

describe('SceneTransformUtils & RadianceHdrParser Helpers', () => {
  it('composes TRS matrices and compares equality cleanly', () => {
    const m1 = composeTrsMatrix({
      position: [1, 2, 3],
      rotationDeg: [0, 90, 0],
      scale: [2, 2, 2],
    });
    const m2 = composeTrsMatrix({
      position: [1, 2, 3],
      rotationDeg: [0, 90, 0],
      scale: [2, 2, 2],
    });
    const m3 = composeTrsMatrix({
      position: [1, 2, 3.1],
      rotationDeg: [0, 90, 0],
      scale: [2, 2, 2],
    });

    expect(matricesEqual(m1, m2)).toBe(true);
    expect(matricesEqual(m1, m3)).toBe(false);
    expect(m1[12]).toBeCloseTo(1);
    expect(m1[13]).toBeCloseTo(2);
    expect(m1[14]).toBeCloseTo(3);
  });

  it('auto-normalizes extreme model bounds while keeping room-sized assets at 1.0', () => {
    expect(
      computeNormalizedModelScale({
        minX: -0.5, minY: 0, minZ: -0.5,
        maxX: 0.5, maxY: 1.0, maxZ: 0.5,
      })
    ).toBe(1.0);

    expect(
      computeNormalizedModelScale({
        minX: 0, minY: 0, minZ: 0,
        maxX: 110, maxY: 50, maxZ: 50,
      })
    ).toBeCloseTo(0.01, 5);
  });

  it('encodes finite float16 values safely without overflow to Inf/NaN', () => {
    expect(floatToHalf(0.0)).toBe(0x0000);
    expect(floatToHalf(1.0)).toBe(0x3c00);
    expect(floatToHalf(1e9)).toBe(0x7bff); // Clamped max finite half

    const sky = generateProceduralSkyRgba(16, 8);
    expect(sky.length).toBe(16 * 8 * 4);
    for (let i = 0; i < sky.length; i++) {
      expect(Number.isFinite(sky[i]!)).toBe(true);
      expect(sky[i]!).toBeGreaterThanOrEqual(0);
    }
  });
});
