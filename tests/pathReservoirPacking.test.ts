import { describe, expect, it } from 'vitest';
import {
  PATH_RESERVOIR_STRIDE_BYTES,
  RC_TYPE_INVALID,
  RC_TYPE_NEE_LIGHT,
  RC_TYPE_PURE_REPLAY,
  RC_TYPE_SURFACE,
  STRUCT_FIELD_OFFSETS,
  packMaterialSnapshot,
  packPathFlags,
  unpackMaterialSnapshot,
  unpackPathFlags,
} from '../src/renderer/GpuStructs';

describe('ReSTIR PT 64-Byte PathReservoir Packing', () => {
  it('enforces exact 64-byte std430 alignment for PathReservoir fields', () => {
    expect(PATH_RESERVOIR_STRIDE_BYTES).toBe(64);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.rcVertexPos).toBe(0);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.packedRcNormal).toBe(12);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.rcPreVertexPos).toBe(16);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.initSeed).toBe(28);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.packedPathF).toBe(32);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.weightSum).toBe(48);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.rcRoughness).toBe(56);
    expect(STRUCT_FIELD_OFFSETS.PathReservoir.M_and_flags).toBe(60);
  });

  it('round-trips M, rcBounce, pathLen, rcType, age, and isPrimarySpecular bitfields cleanly', () => {
    const cases = [
      { M: 1, rcBounce: 2, pathLen: 3, rcType: RC_TYPE_SURFACE, age: 0, isPrimarySpecular: false },
      { M: 20, rcBounce: 3, pathLen: 4, rcType: RC_TYPE_NEE_LIGHT, age: 42, isPrimarySpecular: true },
      { M: 4095, rcBounce: 7, pathLen: 6, rcType: RC_TYPE_PURE_REPLAY, age: 511, isPrimarySpecular: true },
      { M: 0, rcBounce: 0, pathLen: 0, rcType: RC_TYPE_INVALID, age: 0, isPrimarySpecular: false },
    ];

    for (const input of cases) {
      const packed = packPathFlags(input);
      expect(unpackPathFlags(packed)).toEqual(input);
    }
  });

  it('round-trips linear albedo + metallic material snapshots within 8-bit unorm tolerance', () => {
    const samples: readonly (readonly [number, number, number, number])[] = [
      [0.72, 0.08, 0.07, 0.0],
      [0.96, 0.78, 0.38, 0.95],
      [0.0, 1.0, 0.5, 1.0],
    ];

    for (const [r, g, b, m] of samples) {
      const packed = packMaterialSnapshot(r, g, b, m);
      const [ur, ug, ub, um] = unpackMaterialSnapshot(packed);
      expect(Math.abs(ur - r)).toBeLessThan(1 / 254);
      expect(Math.abs(ug - g)).toBeLessThan(1 / 254);
      expect(Math.abs(ub - b)).toBeLessThan(1 / 254);
      expect(Math.abs(um - m)).toBeLessThan(1 / 254);
    }
  });
});
