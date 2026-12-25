/**
 * Hash-cached ShaderModule, RenderPipeline, and ComputePipeline factory
 * with automatic WGSL compilation diagnostics and validation error scopes.
 */
export class PipelineCache {
  private readonly device: GPUDevice;
  private readonly shaderModules = new Map<string, GPUShaderModule>();
  private readonly computePipelines = new Map<string, GPUComputePipeline>();
  private readonly renderPipelines = new Map<string, GPURenderPipeline>();

  constructor(device: GPUDevice) {
    this.device = device;
  }

  /**
   * Compiles and caches a `GPUShaderModule`, asynchronously logging any WGSL
   * compiler diagnostics (errors/warnings with line & column numbers).
   *
   * @param label - Human-readable pass/shader identifier for GPU debuggers.
   * @param code - Flattened WGSL source code.
   */
  public getOrCreateShaderModule(label: string, code: string): GPUShaderModule {
    const cacheKey = `${label}:${code.length}:${hashString(code)}`;
    const existing = this.shaderModules.get(cacheKey);
    if (existing) {
      return existing;
    }

    const module = this.device.createShaderModule({ label, code });
    void module.getCompilationInfo().then((info) => {
      for (const message of info.messages) {
        const prefix = `[WGSL ${message.type.toUpperCase()}] ${label}:${message.lineNum}:${message.linePos}`;
        if (message.type === 'error') {
          console.error(`${prefix} — ${message.message}`);
        } else if (message.type === 'warning') {
          console.warn(`${prefix} — ${message.message}`);
        }
      }
    });

    this.shaderModules.set(cacheKey, module);
    return module;
  }

  /**
   * Compiles a shader module specialized with `half`/`half2`/`half3`/`half4` type
   * aliases mapped to hardware `f16` when the adapter supports `shader-f16`, or
   * transparently falling back to `f32` otherwise.
   */
  public getOrCreateHalfSpecializedShaderModule(
    label: string,
    code: string
  ): GPUShaderModule {
    const useF16 = this.device.features.has('shader-f16');
    const header = useF16
      ? 'enable f16;\nalias half = f16;\nalias half2 = vec2<f16>;\nalias half3 = vec3<f16>;\nalias half4 = vec4<f16>;\n'
      : 'alias half = f32;\nalias half2 = vec2<f32>;\nalias half3 = vec3<f32>;\nalias half4 = vec4<f32>;\n';
    return this.getOrCreateShaderModule(
      `${label}${useF16 ? '-f16' : '-f32'}`,
      header + code
    );
  }

  /**
   * Asynchronously compiles a compute pipeline inside a WebGPU validation error
   * scope so bind-group or WGSL entry-point mismatches throw actionable errors.
   */
  public async getOrCreateComputePipeline(
    cacheKey: string,
    descriptor: GPUComputePipelineDescriptor
  ): Promise<GPUComputePipeline> {
    const existing = this.computePipelines.get(cacheKey);
    if (existing) {
      return existing;
    }

    this.device.pushErrorScope('validation');
    const pipeline = await this.device.createComputePipelineAsync(descriptor);
    const error = await this.device.popErrorScope();
    if (error) {
      throw new Error(
        `Compute pipeline validation failed (${descriptor.label ?? cacheKey}): ${error.message}`
      );
    }

    this.computePipelines.set(cacheKey, pipeline);
    return pipeline;
  }

  /**
   * Asynchronously compiles a render pipeline inside a WebGPU validation error
   * scope and caches it by `cacheKey`.
   */
  public async getOrCreateRenderPipeline(
    cacheKey: string,
    descriptor: GPURenderPipelineDescriptor
  ): Promise<GPURenderPipeline> {
    const existing = this.renderPipelines.get(cacheKey);
    if (existing) {
      return existing;
    }

    this.device.pushErrorScope('validation');
    const pipeline = await this.device.createRenderPipelineAsync(descriptor);
    const error = await this.device.popErrorScope();
    if (error) {
      throw new Error(
        `Render pipeline validation failed (${descriptor.label ?? cacheKey}): ${error.message}`
      );
    }

    this.renderPipelines.set(cacheKey, pipeline);
    return pipeline;
  }

  /**
   * Clears cached shader modules and pipeline references during renderer teardown.
   */
  public clear(): void {
    this.shaderModules.clear();
    this.computePipelines.clear();
    this.renderPipelines.clear();
  }
}

/**
 * 32-bit FNV-1a hash used to distinguish shader source revisions in cache keys.
 */
function hashString(input: string): number {
  let hash = 2166136261;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}
