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
  readonly onError?: (message: string) => void;
  readonly onDeviceLost?: (reason: string) => void;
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
  public readonly device: GPUDevice;
  public readonly context: GPUCanvasContext;
  public readonly presentationFormat: GPUTextureFormat;
  public readonly capabilities: GpuCapabilities;

  private constructor(
    adapter: GPUAdapter,
    device: GPUDevice,
    context: GPUCanvasContext,
    presentationFormat: GPUTextureFormat,
    capabilities: GpuCapabilities
  ) {
    this.adapter = adapter;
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

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });

    if (!adapter) {
      throw new Error('Failed to acquire a high-performance WebGPU adapter.');
    }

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
      label: 'ReSTIR-GI-Device',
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

    return new GpuContext(adapter, device, context, presentationFormat, capabilities);
  }

  /**
   * Releases the logical WebGPU device and all GPU resources associated with it.
   */
  public destroy(): void {
    this.device.destroy();
  }
}
