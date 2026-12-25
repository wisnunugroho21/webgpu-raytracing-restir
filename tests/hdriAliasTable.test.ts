import { describe, expect, it } from 'vitest';
import { buildHdriAliasData } from '../src/scene/LightManager';

describe('2D Equirectangular HDRI Alias Table', () => {
  it('builds finite positive solid-angle PDFs integrating to 1.0 over the sphere', () => {
    const width = 64;
    const height = 32;
    const rgba = new Float32Array(width * height * 4);

    // Populate dim ambient sky plus a bright directional sun patch near equator
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const isSun = x >= 18 && x <= 21 && y >= 10 && y <= 13;
        const val = isSun ? 40.0 : 0.2;
        rgba[idx] = val;
        rgba[idx + 1] = val * 0.95;
        rgba[idx + 2] = val * 0.85;
        rgba[idx + 3] = 1.0;
      }
    }

    const aliasData = buildHdriAliasData(rgba, width, height);
    expect(aliasData.width).toBe(width);
    expect(aliasData.height).toBe(height);
    expect(aliasData.totalPower).toBeGreaterThan(0);

    const baseArea = (2.0 * Math.PI * Math.PI) / (width * height);
    let integral = 0;
    let sunPdf = 0;
    let skyPdf = 0;

    for (let y = 0; y < height; y++) {
      const theta = ((y + 0.5) / height) * Math.PI;
      const dOmega = baseArea * Math.max(1e-4, Math.sin(theta));
      for (let x = 0; x < width; x++) {
        const out = (y * width + x) * 4;
        const prob = aliasData.rgba32f[out]!;
        const pdfSolidAngle = aliasData.rgba32f[out + 2]!;
        expect(Number.isFinite(prob)).toBe(true);
        expect(prob).toBeGreaterThanOrEqual(0);
        expect(prob).toBeLessThanOrEqual(1.0001);
        expect(Number.isFinite(pdfSolidAngle)).toBe(true);
        expect(pdfSolidAngle).toBeGreaterThan(0);

        integral += pdfSolidAngle * dOmega;
        if (x === 19 && y === 11) {
          sunPdf = pdfSolidAngle;
        }
        if (x === 0 && y === 15) {
          skyPdf = pdfSolidAngle;
        }
      }
    }

    // Integral of solid-angle PDF over the unit sphere must equal 1.0
    expect(integral).toBeCloseTo(1.0, 4);
    // Sun patch (radiance 40) must have ~200x higher sampling PDF than dim sky (radiance 0.2)
    expect(sunPdf / skyPdf).toBeGreaterThan(150);
  });

  it('reproduces total spherical HDRI luminance via O(1) alias table Monte Carlo sampling', () => {
    const width = 32;
    const height = 16;
    const texelCount = width * height;
    const rgba = new Float32Array(texelCount * 4);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const l = 0.5 + (x === 10 && y === 6 ? 25.0 : 0.0);
        rgba[idx] = l;
        rgba[idx + 1] = l;
        rgba[idx + 2] = l;
        rgba[idx + 3] = 1.0;
      }
    }

    const aliasData = buildHdriAliasData(rgba, width, height);
    const u32 = new Uint32Array(
      aliasData.rgba32f.buffer,
      aliasData.rgba32f.byteOffset,
      aliasData.rgba32f.length
    );

    // Deterministic LCG sampling mirrors WGSL `sampleHdriLight`
    let state = 0x2468ace1;
    const nextRand = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return (state + 0.5) / 4294967296;
    };

    const samples = 20000;
    let estimate = 0;
    for (let i = 0; i < samples; i++) {
      const col = Math.min(texelCount - 1, Math.floor(nextRand() * texelCount));
      const prob = aliasData.rgba32f[col * 4]!;
      const alias = u32[col * 4 + 1]!;
      const chosen = nextRand() < prob ? col : alias;

      const lum = rgba[chosen * 4]!;
      const pdf = aliasData.rgba32f[chosen * 4 + 2]!;
      estimate += lum / pdf;
    }

    const mcPower = estimate / samples;
    expect(mcPower).toBeCloseTo(aliasData.totalPower, 1);
  });
});
