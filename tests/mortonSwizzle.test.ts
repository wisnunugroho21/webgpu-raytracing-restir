import { describe, expect, it } from 'vitest';

function mortonTile8x4Cpu(localIdx: number): readonly [number, number] {
  const quad = localIdx >>> 4;
  const sub = localIdx & 15;
  const x = ((sub & 1) | ((sub & 4) >>> 1)) + (quad << 2);
  const y = ((sub & 2) >>> 1) | ((sub & 8) >>> 2);
  return [x, y];
}

function pow64FastCpu(x: number): number {
  const x2 = x * x;
  const x4 = x2 * x2;
  const x8 = x4 * x4;
  const x16 = x8 * x8;
  const x32 = x16 * x16;
  return x32 * x32;
}

describe('2D Morton (8, 4, 1) Subgroup Swizzle & Fast Math Helpers', () => {
  it('forms an exact bijection onto [0..7] x [0..3] with compact 4x4 SIMD16 sub-tiles', () => {
    const visited = new Set<string>();

    for (let i = 0; i < 32; i++) {
      const [x, y] = mortonTile8x4Cpu(i);
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(8);
      expect(y).toBeGreaterThanOrEqual(0);
      expect(y).toBeLessThan(4);

      if (i < 16) {
        expect(x).toBeLessThan(4);
      } else {
        expect(x).toBeGreaterThanOrEqual(4);
      }
      visited.add(`${x},${y}`);
    }

    expect(visited.size).toBe(32);
  });

  it('matches Math.pow(x, 64) within single-precision floating-point tolerance', () => {
    for (const x of [0.0, 0.5, 0.85, 0.95, 0.99, 1.0]) {
      expect(pow64FastCpu(x)).toBeCloseTo(Math.pow(x, 64), 6);
    }
  });
});
