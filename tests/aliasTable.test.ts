import { describe, expect, it } from 'vitest';
import { buildAliasTable, sampleAliasTable } from '../src/accel/AliasTable';

describe('Vose Alias Table (O(1) Emissive Light Importance Sampling)', () => {
  it('normalizes PMF to 1.0 and empirically matches non-uniform light weights', () => {
    const weights = new Float32Array([1, 5, 2, 12, 0.5, 4.5]);
    const table = buildAliasTable(weights);

    const pmfSum = table.pmf.reduce((acc, p) => acc + p, 0);
    expect(pmfSum).toBeCloseTo(1.0, 5);
    expect(table.totalWeight).toBeCloseTo(25.0, 5);

    const sampleCount = 60_000;
    const counts = new Uint32Array(weights.length);

    let seed = 424242;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0x100000000;
    };

    for (let i = 0; i < sampleCount; i++) {
      const idx = sampleAliasTable(table, rand(), rand());
      counts[idx] = (counts[idx] ?? 0) + 1;
    }

    for (let i = 0; i < weights.length; i++) {
      const empirical = (counts[i] ?? 0) / sampleCount;
      const expected = table.pmf[i] ?? 0;
      expect(Math.abs(empirical - expected)).toBeLessThan(0.01);
    }
  });

  it('handles zero-weight edge cases cleanly without NaN', () => {
    const table = buildAliasTable([0, 0, 0]);
    expect(table.pmf[0]).toBeCloseTo(1 / 3, 5);
    expect(sampleAliasTable(table, 0.5, 0.5)).toBeGreaterThanOrEqual(0);
  });
});
