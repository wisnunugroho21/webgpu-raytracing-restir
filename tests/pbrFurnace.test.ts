import { describe, expect, it } from 'vitest';

/**
 * CPU mirror of the height-correlated Smith GGX Turquin (2019) Multi-Scattering
 * energy compensation implemented in `src/shaders/common/pbr.wgsl`.
 */
function multiScatterGgxScale(f0: number, roughness: number, NdotV: number): number {
  const nv = Math.min(1.0, Math.max(0.02, NdotV));
  const r = Math.min(1.0, Math.max(0.0, roughness));
  const a = r * r;
  const a2 = a * a;
  const s = Math.sqrt(nv);

  const emsOverEss = Math.max(
    0.0,
    (r * 1.54959 + a * -3.72048 + a2 * 2.22221) +
      s * (r * -4.54181 + a * 13.93043 + a2 * -9.17351) +
      nv * (r * 3.11647 + a * -10.84799 + a2 * 9.72164)
  );
  return 1.0 + f0 * Math.min(emsOverEss, 2.5);
}

function smithG1(NdotX: number, alpha: number): number {
  const a2 = alpha * alpha;
  return (2.0 * NdotX) / (NdotX + Math.sqrt(a2 + (1.0 - a2) * NdotX * NdotX));
}

function smithG2(NdotV: number, NdotL: number, alpha: number): number {
  const a2 = alpha * alpha;
  const lambdaV = NdotL * Math.sqrt(NdotV * NdotV * (1.0 - a2) + a2);
  const lambdaL = NdotV * Math.sqrt(NdotL * NdotL * (1.0 - a2) + a2);
  return (2.0 * NdotL * NdotV) / Math.max(lambdaV + lambdaL, 1e-7);
}

function sampleVndfHalfVector(
  Vx: number,
  Vy: number,
  Vz: number,
  alpha: number,
  u1: number,
  u2: number
): readonly [number, number, number] {
  const sx = alpha * Vx;
  const sy = alpha * Vy;
  const sz = Vz;
  const sLen = Math.hypot(sx, sy, sz);
  const vhx = sx / sLen;
  const vhy = sy / sLen;
  const vhz = sz / sLen;

  const lensq = vhx * vhx + vhy * vhy;
  const t1x = lensq > 1e-7 ? -vhy / Math.sqrt(lensq) : 1.0;
  const t1y = lensq > 1e-7 ? vhx / Math.sqrt(lensq) : 0.0;
  const t1z = 0.0;

  const t2x = vhy * t1z - vhz * t1y;
  const t2y = vhz * t1x - vhx * t1z;
  const t2z = vhx * t1y - vhy * t1x;

  const r = Math.sqrt(Math.max(0, u1));
  const phi = 2.0 * Math.PI * u2;
  const p1 = r * Math.cos(phi);
  let p2 = r * Math.sin(phi);
  const s = 0.5 * (1.0 + vhz);
  p2 = (1.0 - s) * Math.sqrt(Math.max(0, 1.0 - p1 * p1)) + s * p2;

  const nhScale = Math.sqrt(Math.max(0, 1.0 - p1 * p1 - p2 * p2));
  const nhx = p1 * t1x + p2 * t2x + nhScale * vhx;
  const nhy = p1 * t1y + p2 * t2y + nhScale * vhy;
  const nhz = p1 * t1z + p2 * t2z + nhScale * vhz;

  const hx = alpha * nhx;
  const hy = alpha * nhy;
  const hz = Math.max(1e-5, nhz);
  const hLen = Math.hypot(hx, hy, hz);
  return [hx / hLen, hy / hLen, hz / hLen];
}

function lcg(state: { s: number }): number {
  state.s = (Math.imul(state.s, 1664525) + 1013904223) >>> 0;
  return (state.s + 0.5) / 4294967296;
}

function runWhiteFurnace(roughness: number, NdotV: number, samples: number): {
  singleScatter: number;
  multiScatter: number;
} {
  const alpha = roughness * roughness;
  const Vz = NdotV;
  const Vx = Math.sqrt(Math.max(0, 1.0 - Vz * Vz));
  const Vy = 0.0;
  const g1v = smithG1(NdotV, alpha);

  const rng = { s: 0x13579bdf ^ Math.floor(roughness * 10000) ^ Math.floor(NdotV * 997) };
  const msScale = multiScatterGgxScale(1.0, roughness, NdotV);

  let ssSum = 0;
  let msSum = 0;

  for (let i = 0; i < samples; i++) {
    const u1 = lcg(rng);
    const u2 = lcg(rng);
    const [hx, hy, hz] = sampleVndfHalfVector(Vx, Vy, Vz, alpha, u1, u2);
    const VdotH = Vx * hx + Vy * hy + Vz * hz;
    const Lz = 2.0 * VdotH * hz - Vz;
    if (Lz <= 0) {
      continue;
    }

    // With VNDF importance sampling (F0 = 1 => F = 1), exact Monte Carlo weight is G2 / G1(V).
    const weight = smithG2(NdotV, Lz, alpha) / g1v;
    ssSum += weight;
    msSum += weight * msScale;
  }

  return {
    singleScatter: ssSum / samples,
    multiScatter: msSum / samples,
  };
}

describe('Multi-Scattering GGX White Furnace Energy Conservation', () => {
  it('restores lost rough-conductor energy back within 5% of unity across roughness and angle', () => {
    const roughnessValues = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0];
    const angles = [0.2, 0.5, 0.75, 0.95];

    for (const NdotV of angles) {
      for (const r of roughnessValues) {
        const result = runWhiteFurnace(r, NdotV, 6000);

        // Single-scattering loses substantial energy on rough conductors at non-grazing angles
        if (r >= 0.7 && NdotV >= 0.5) {
          expect(result.singleScatter).toBeLessThan(0.75);
        }

        // Turquin multi-scattering compensation restores furnace albedo within ~5% of 1.0
        expect(result.multiScatter).toBeGreaterThan(0.94);
        expect(result.multiScatter).toBeLessThan(1.06);
      }
    }
  });

  it('produces finite energy compensation >= 1.0 with zero excess on smooth mirrors', () => {
    expect(multiScatterGgxScale(1.0, 0.0, 0.7)).toBeCloseTo(1.0, 5);
    for (const r of [0.05, 0.25, 0.5, 0.75, 1.0]) {
      const s = multiScatterGgxScale(1.0, r, 0.5);
      expect(Number.isFinite(s)).toBe(true);
      expect(s).toBeGreaterThanOrEqual(1.0);
      expect(s).toBeLessThan(3.5);
    }
  });
});
