/**
 * User-selectable WebGPU adapter preference mapped to `GPURequestAdapterOptions`.
 * Standard WebGPU restricts raw hardware enumeration for privacy, so adapter
 * selection is expressed via power preference or software fallback profiles.
 */
export type GpuAdapterPreference =
  | 'high-performance'
  | 'low-power'
  | 'fallback'
  | 'default';

/**
 * Human-readable metadata for a discovered WebGPU adapter profile.
 */
export interface GpuAdapterOption {
  readonly preference: GpuAdapterPreference;
  readonly label: string;
  readonly vendor: string;
  readonly architecture: string;
  readonly device: string;
  readonly description: string;
  readonly isFallbackAdapter: boolean;
  readonly available: boolean;
}

/**
 * Negotiated WebGPU feature flags and hardware buffer/texture limits
 * discovered during device initialization.
 */
export interface GpuCapabilities {
  readonly hasTimestampQuery: boolean;
  readonly hasTextureCompressionBc: boolean;
  readonly hasFloat32Filterable: boolean;
  readonly hasShaderF16: boolean;
  readonly maxStorageBufferBindingSize: number;
  readonly maxBufferSize: number;
  readonly maxTextureArrayLayers: number;
  readonly maxStorageBuffersPerShaderStage: number;
}

/**
 * Configuration passed when bootstrapping the WebGPU adapter and logical device.
 */
export interface GpuContextOptions {
  readonly canvas: HTMLCanvasElement;
  readonly adapterPreference?: GpuAdapterPreference;
  readonly onError?: (message: string) => void;
  readonly onDeviceLost?: (reason: string) => void;
}

const PREFERENCE_LABELS: Record<GpuAdapterPreference, string> = {
  'high-performance': 'High-Performance (Discrete GPU)',
  'low-power': 'Low-Power (Integrated GPU)',
  fallback: 'Software Fallback (CPU)',
  default: 'Browser Default GPU',
};

/**
 * Translates a UI GPU preference into standard WebGPU `GPURequestAdapterOptions`.
 *
 * @param preference - Selected adapter profile.
 * @returns Options object passed directly to `navigator.gpu.requestAdapter()`.
 */
export function buildAdapterRequestOptions(
  preference: GpuAdapterPreference
): GPURequestAdapterOptions {
  switch (preference) {
    case 'high-performance':
      return { powerPreference: 'high-performance', forceFallbackAdapter: false };
    case 'low-power':
      return { powerPreference: 'low-power', forceFallbackAdapter: false };
    case 'fallback':
      return { forceFallbackAdapter: true };
    case 'default':
      return {};
  }
}

/**
 * Formats a concise, human-readable GPU name from `GPUAdapterInfo`, degrading
 * cleanly when browsers redact hardware strings for anti-fingerprinting privacy.
 */
export function formatAdapterDisplayName(
  info: Partial<GPUAdapterInfo> | undefined,
  preference: GpuAdapterPreference
): string {
  const description = info?.description?.trim() ?? '';
  const vendor = info?.vendor?.trim() ?? '';
  const architecture = info?.architecture?.trim() ?? '';
  const device = info?.device?.trim() ?? '';

  const baseName =
    description ||
    [vendor, architecture || device].filter(Boolean).join(' ') ||
    vendor ||
    '';

  const profileTag =
    preference === 'high-performance'
      ? 'High Performance'
      : preference === 'low-power'
        ? 'Low Power'
        : preference === 'fallback'
          ? 'Software Fallback'
          : 'Default';

  if (baseName) {
    return `${baseName} (${profileTag})`;
  }
  return PREFERENCE_LABELS[preference];
}

function readAdapterOption(
  adapter: GPUAdapter,
  preference: GpuAdapterPreference
): GpuAdapterOption {
  const info = adapter.info;
  return {
    preference,
    label: formatAdapterDisplayName(info, preference),
    vendor: info?.vendor ?? '',
    architecture: info?.architecture ?? '',
    device: info?.device ?? '',
    description: info?.description ?? '',
    isFallbackAdapter: Boolean(info?.isFallbackAdapter),
    available: true,
  };
}

/**
 * Probes all standard WebGPU adapter profiles (`high-performance`, `low-power`,
 * `default`, and `fallback`) in parallel and returns selectable GPU options
 * enriched with detected `GPUAdapterInfo` metadata.
 */
export async function discoverAvailableGpus(): Promise<readonly GpuAdapterOption[]> {
  const profiles: readonly GpuAdapterPreference[] = [
    'high-performance',
    'low-power',
    'default',
    'fallback',
  ];

  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return profiles.map((preference) => ({
      preference,
      label: PREFERENCE_LABELS[preference],
      vendor: '',
      architecture: '',
      device: '',
      description: '',
      isFallbackAdapter: preference === 'fallback',
      available: false,
    }));
  }

  const results = await Promise.all(
    profiles.map(async (preference): Promise<GpuAdapterOption> => {
      try {
        const adapter = await navigator.gpu.requestAdapter(
          buildAdapterRequestOptions(preference)
        );
        if (!adapter) {
          return {
            preference,
            label: `${PREFERENCE_LABELS[preference]} (Unavailable)`,
            vendor: '',
            architecture: '',
            device: '',
            description: '',
            isFallbackAdapter: preference === 'fallback',
            available: false,
          };
        }
        return readAdapterOption(adapter, preference);
      } catch {
        return {
          preference,
          label: `${PREFERENCE_LABELS[preference]} (Unavailable)`,
          vendor: '',
          architecture: '',
          device: '',
          description: '',
          isFallbackAdapter: preference === 'fallback',
          available: false,
        };
      }
    })
  );

  return results;
}

/**
 * Optional features requested opportunistically when the hardware adapter supports them;
 * the renderer degrades gracefully (e.g., disables timestamp readbacks) if absent.
 */
const REQUESTED_OPTIONAL_FEATURES: readonly GPUFeatureName[] = [
  'timestamp-query',
  'texture-compression-bc',
  'float32-filterable',
  'shader-f16',
];

/**
 * Owns the WebGPU adapter, logical device, and swapchain canvas context.
 * Centralizes capability negotiation, elevated storage limits for multi-glTF
 * mega-buffers, and device-loss/validation error forwarding.
 */
export class GpuContext {
  public readonly adapter: GPUAdapter;
  public readonly adapterInfo: GpuAdapterOption;
  public readonly device: GPUDevice;
  public readonly context: GPUCanvasContext;
  public readonly presentationFormat: GPUTextureFormat;
  public readonly capabilities: GpuCapabilities;

  private constructor(
    adapter: GPUAdapter,
    adapterInfo: GpuAdapterOption,
    device: GPUDevice,
    context: GPUCanvasContext,
    presentationFormat: GPUTextureFormat,
    capabilities: GpuCapabilities
  ) {
    this.adapter = adapter;
    this.adapterInfo = adapterInfo;
    this.device = device;
    this.context = context;
    this.presentationFormat = presentationFormat;
    this.capabilities = capabilities;
  }

  /**
   * Initializes the WebGPU adapter, logical device with elevated storage limits,
   * and configures the presentation canvas context.
   *
   * @param options - Target canvas element and optional error/device-loss handlers.
   * @returns Ready-to-use `GpuContext` instance.
   * @throws {Error} If WebGPU is unavailable or adapter/context acquisition fails.
   */
  public static async create(options: GpuContextOptions): Promise<GpuContext> {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error(
        'WebGPU is not supported in this browser. Please use a WebGPU-enabled Chromium, Edge, or Firefox Nightly build.'
      );
    }

    const preference = options.adapterPreference ?? 'high-performance';
    const adapter = await navigator.gpu.requestAdapter(
      buildAdapterRequestOptions(preference)
    );

    if (!adapter) {
      throw new Error(
        `Failed to acquire a WebGPU adapter for profile "${PREFERENCE_LABELS[preference]}".`
      );
    }

    const adapterInfo = readAdapterOption(adapter, preference);

    const requiredFeatures: GPUFeatureName[] = [];
    for (const feature of REQUESTED_OPTIONAL_FEATURES) {
      if (adapter.features.has(feature)) {
        requiredFeatures.push(feature);
      }
    }

    // Clamp requested limits against adapter ceilings so device creation never rejects on smaller GPUs
    const adapterLimits = adapter.limits;
    const requiredLimits: Record<string, number> = {
      maxStorageBufferBindingSize: Math.min(
        adapterLimits.maxStorageBufferBindingSize,
        1024 * 1024 * 1024
      ),
      maxBufferSize: Math.min(adapterLimits.maxBufferSize, 1024 * 1024 * 1024),
      maxTextureArrayLayers: Math.min(adapterLimits.maxTextureArrayLayers, 256),
      maxStorageBuffersPerShaderStage: Math.min(
        adapterLimits.maxStorageBuffersPerShaderStage,
        10
      ),
      maxComputeWorkgroupStorageSize: Math.min(
        adapterLimits.maxComputeWorkgroupStorageSize,
        32768
      ),
      maxComputeInvocationsPerWorkgroup: Math.min(
        adapterLimits.maxComputeInvocationsPerWorkgroup,
        256
      ),
    };

    const device = await adapter.requestDevice({
      label: 'ReSTIR-PT-Device',
      requiredFeatures,
      requiredLimits,
    });

    device.addEventListener('uncapturederror', (event) => {
      const errorMessage = event.error?.message ?? 'Unknown WebGPU uncaptured error';
      console.error('[WebGPU Uncaptured Error]', errorMessage);
      options.onError?.(errorMessage);
    });

    void device.lost.then((info) => {
      const reason = `WebGPU device lost (${info.reason}): ${info.message}`;
      console.error('[WebGPU Device Lost]', reason);
      options.onDeviceLost?.(reason);
    });

    const context = options.canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Failed to acquire WebGPU canvas context.');
    }

    const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
      device,
      format: presentationFormat,
      alphaMode: 'opaque',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const capabilities: GpuCapabilities = {
      hasTimestampQuery: device.features.has('timestamp-query'),
      hasTextureCompressionBc: device.features.has('texture-compression-bc'),
      hasFloat32Filterable: device.features.has('float32-filterable'),
      hasShaderF16: device.features.has('shader-f16'),
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxBufferSize: device.limits.maxBufferSize,
      maxTextureArrayLayers: device.limits.maxTextureArrayLayers,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
    };

    return new GpuContext(
      adapter,
      adapterInfo,
      device,
      context,
      presentationFormat,
      capabilities
    );
  }

  /**
   * Unconfigures the swapchain context before destroying the logical WebGPU
   * device so a newly selected GPU can cleanly take over the same `<canvas>`.
   */
  public destroy(): void {
    this.context.unconfigure();
    this.device.destroy();
  }
}
