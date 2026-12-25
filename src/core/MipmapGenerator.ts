// Fullscreen-triangle vertex shader using vertex-index bit tricks (0..2 -> oversized
// clip-space triangle covering [-1, 1]^2) so zero vertex buffers are needed for mip blits.
const MIPMAP_BLIT_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var linearSamp : sampler;

struct VsOut {
    @builtin(position) pos : vec4<f32>,
    @location(0) uv : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out : VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_main(in : VsOut) -> @location(0) vec4<f32> {
    return textureSample(srcTex, linearSamp, in.uv);
}
`;

/**
 * Generates complete GPU mipmap chains for individual array layers of
 * `rgba8unorm` `texture_2d_array` pools using hardware bilinear render blits.
 */
export class MipmapGenerator {
  private readonly device: GPUDevice;
  private readonly pipeline: GPURenderPipeline;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;

  constructor(device: GPUDevice) {
    this.device = device;
    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'Layout-MipmapBlit',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
      ],
    });

    const module = device.createShaderModule({
      label: 'Shader-MipmapBlit',
      code: MIPMAP_BLIT_WGSL,
    });

    this.pipeline = device.createRenderPipeline({
      label: 'Pipeline-MipmapBlit',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.bindGroupLayout],
      }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba8unorm' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.sampler = device.createSampler({
      label: 'Sampler-MipmapLinear',
      minFilter: 'linear',
      magFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
  }

  /**
   * Downsamples mip `0` down to `mipLevelCount - 1` for one specific layer of a
   * `2d-array` texture in a single command submission.
   *
   * @param texture - Target `rgba8unorm` `2d-array` texture created with `RENDER_ATTACHMENT`.
   * @param layer - Zero-based array layer whose mip chain should be generated.
   * @param mipLevelCount - Total number of mip levels allocated on `texture`.
   */
  public generateForArrayLayer(
    texture: GPUTexture,
    layer: number,
    mipLevelCount: number
  ): void {
    if (mipLevelCount <= 1) {
      return;
    }

    const encoder = this.device.createCommandEncoder({
      label: `GenerateMips-L${layer}`,
    });

    for (let mip = 1; mip < mipLevelCount; mip++) {
      const srcView = texture.createView({
        dimension: '2d',
        baseMipLevel: mip - 1,
        mipLevelCount: 1,
        baseArrayLayer: layer,
        arrayLayerCount: 1,
      });
      const dstView = texture.createView({
        dimension: '2d',
        baseMipLevel: mip,
        mipLevelCount: 1,
        baseArrayLayer: layer,
        arrayLayerCount: 1,
      });

      const bindGroup = this.device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: srcView },
          { binding: 1, resource: this.sampler },
        ],
      });

      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: dstView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3, 1, 0, 0);
      pass.end();
    }

    this.device.queue.submit([encoder.finish()]);
  }
}
