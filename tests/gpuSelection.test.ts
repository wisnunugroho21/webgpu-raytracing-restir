import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildAdapterRequestOptions,
  discoverAvailableGpus,
  formatAdapterDisplayName,
} from '../src/core/GpuContext';

describe('WebGPU Adapter Selection & Discovery', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('maps each GPU adapter preference to the exact WebGPU requestAdapter options', () => {
    expect(buildAdapterRequestOptions('high-performance')).toEqual({
      powerPreference: 'high-performance',
      forceFallbackAdapter: false,
    });
    expect(buildAdapterRequestOptions('low-power')).toEqual({
      powerPreference: 'low-power',
      forceFallbackAdapter: false,
    });
    expect(buildAdapterRequestOptions('fallback')).toEqual({
      forceFallbackAdapter: true,
    });
    expect(buildAdapterRequestOptions('default')).toEqual({});
  });

  it('formats adapter display names gracefully with full, partial, or redacted info', () => {
    expect(
      formatAdapterDisplayName(
        { description: 'NVIDIA GeForce RTX 4080', vendor: 'nvidia', architecture: 'ada' },
        'high-performance'
      )
    ).toBe('NVIDIA GeForce RTX 4080 (High Performance)');

    expect(
      formatAdapterDisplayName(
        { description: '', vendor: 'intel', architecture: 'xe-lpg' },
        'low-power'
      )
    ).toBe('intel xe-lpg (Low Power)');

    expect(
      formatAdapterDisplayName(
        { description: '', vendor: '', architecture: '', device: '' },
        'fallback'
      )
    ).toBe('Software Fallback (CPU)');
  });

  it('discovers available discrete, integrated, default, and unavailable fallback adapters', async () => {
    const requestAdapter = vi.fn(async (opts?: GPURequestAdapterOptions) => {
      if (opts?.forceFallbackAdapter) {
        return null;
      }
      if (opts?.powerPreference === 'low-power') {
        return {
          info: {
            vendor: 'intel',
            architecture: 'gen-12lp',
            device: 'iris-xe',
            description: 'Intel Iris Xe Graphics',
            isFallbackAdapter: false,
          },
        };
      }
      return {
        info: {
          vendor: 'nvidia',
          architecture: 'ada-lovelace',
          device: 'rtx-4070',
          description: 'NVIDIA GeForce RTX 4070',
          isFallbackAdapter: false,
        },
      };
    });

    vi.stubGlobal('navigator', { gpu: { requestAdapter } });

    const gpus = await discoverAvailableGpus();
    expect(gpus).toHaveLength(4);

    const highPerf = gpus.find((g) => g.preference === 'high-performance');
    const lowPower = gpus.find((g) => g.preference === 'low-power');
    const fallback = gpus.find((g) => g.preference === 'fallback');

    expect(highPerf?.available).toBe(true);
    expect(highPerf?.label).toBe('NVIDIA GeForce RTX 4070 (High Performance)');
    expect(lowPower?.available).toBe(true);
    expect(lowPower?.label).toBe('Intel Iris Xe Graphics (Low Power)');
    expect(fallback?.available).toBe(false);
    expect(fallback?.label).toContain('Unavailable');
  });
});
