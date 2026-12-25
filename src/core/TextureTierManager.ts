import { MipmapGenerator } from './MipmapGenerator';

/** Sentinel value packed into `MaterialGPU.texHandles` when a texture slot is unbound. */
export const TEXTURE_TIER_NONE = 0xffffffff;
/** Square texture resolutions for the 3 `texture_2d_array<f32>` binding pools. */
export const TEXTURE_TIER_SIZES = [512, 1024, 2048] as const;

/**
 * Logical handle referencing a single layer inside one of the 3 resolution tiers.
 */
export interface TextureTierHandle {
  readonly tier: number;
  readonly layer: number;
}

interface TierPool {
  readonly resolution: number;
  readonly mipLevelCount: number;
  readonly maxLayers: number;
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  readonly freeLayers: number[];
  usedLayers: number;
}

/**
 * Manages 3 resolution-tiered `texture_2d_array<f32>` pools (512, 1024, 2048)
 * with full GPU mipmap chains so dozens of loaded glTF/GLB models can be sampled
 * with 16x hardware anisotropic filtering in G-Buffer and ray-cone LODs in compute.
 */
export class TextureTierManager {
  private readonly device: GPUDevice;
  private readonly mipGenerator: MipmapGenerator;
  private readonly pools: readonly TierPool[];

  constructor(device: GPUDevice, maxArrayLayers: number) {
    this.device = device;
    this.mipGenerator = new MipmapGenerator(device);
    const cappedLayers = Math.max(8, Math.min(maxArrayLayers, 128));
    // Tier 2 (2048x2048) uses fewer layers to stay within browser VRAM budgets
    const layerCounts = [
      Math.min(cappedLayers, 96),
      Math.min(cappedLayers, 64),
      Math.min(cappedLayers, 32),
    ] as const;

    this.pools = TEXTURE_TIER_SIZES.map((resolution, tierIndex) => {
      const maxLayers = layerCounts[tierIndex] ?? 32;
      const mipLevelCount = Math.floor(Math.log2(resolution)) + 1;
      const texture = device.createTexture({
        label: `SceneTextureTier${tierIndex}_${resolution}x${resolution}x${maxLayers}`,
        size: { width: resolution, height: resolution, depthOrArrayLayers: maxLayers },
        mipLevelCount,
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.RENDER_ATTACHMENT,
      });

      const view = texture.createView({
        dimension: '2d-array',
        baseMipLevel: 0,
        mipLevelCount,
        baseArrayLayer: 0,
        arrayLayerCount: maxLayers,
      });

      const freeLayers: number[] = [];
      // Reserve layer 0 as neutral white fallback; allocate from 1..(maxLayers-1)
      for (let layer = maxLayers - 1; layer >= 1; layer--) {
        freeLayers.push(layer);
      }

      const pool: TierPool = {
        resolution,
        mipLevelCount,
        maxLayers,
        texture,
        view,
        freeLayers,
        usedLayers: 1,
      };
      this.initializeFallbackLayer(pool);
      return pool;
    });
  }

  /**
   * Returns the `2d-array` texture view for a resolution tier to bind into `@group(1)`.
   *
   * @param tierIndex - `0` (512px), `1` (1024px), or `2` (2048px).
   */
  public getTierView(tierIndex: 0 | 1 | 2): GPUTextureView {
    const pool = this.pools[tierIndex];
    if (!pool) {
      throw new Error(`Invalid texture tier index: ${tierIndex}`);
    }
    return pool.view;
  }

  /**
   * Estimates total reserved VRAM across all 3 texture array pools for telemetry display.
   */
  public getTotalVramBytes(): number {
    // Full mipmap chain adds ~33% VRAM overhead over base mip 0
    return Math.round(
      this.pools.reduce(
        (sum, pool) => sum + pool.resolution * pool.resolution * 4 * pool.maxLayers * 1.333,
        0
      )
    );
  }

  public getUsedLayerCounts(): readonly number[] {
    return this.pools.map((pool) => pool.usedLayers);
  }

  /**
   * Picks the best resolution tier for an incoming RGBA image, resamples it
   * into that tier's exact dimensions, and uploads it into a free array layer.
   *
   * @param rgbaData - Tightly packed RGBA8 pixel bytes.
   * @param width - Source image width in pixels.
   * @param height - Source image height in pixels.
   * @returns Handle packed into `MaterialGPU.texHandles` (falls back to white layer 0 if full).
   */
  public uploadRgbaTexture(
    rgbaData: Uint8Array,
    width: number,
    height: number
  ): TextureTierHandle {
    const maxDim = Math.max(width, height);
    let preferredTier = 0;
    if (maxDim > 1024) {
      preferredTier = 2;
    } else if (maxDim > 512) {
      preferredTier = 1;
    }

    const tierIndex = this.findAvailableTier(preferredTier);
    if (tierIndex === -1) {
      console.warn('TextureTierManager: all texture tiers exhausted; falling back to layer 0.');
      return { tier: 0, layer: 0 };
    }

    const pool = this.pools[tierIndex];
    if (!pool) {
      return { tier: 0, layer: 0 };
    }

    const layer = pool.freeLayers.pop();
    if (layer === undefined) {
      return { tier: 0, layer: 0 };
    }
    pool.usedLayers += 1;

    const resampled =
      width === pool.resolution && height === pool.resolution
        ? rgbaData
        : resampleRgbaBilinear(rgbaData, width, height, pool.resolution, pool.resolution);

    this.device.queue.writeTexture(
      {
        texture: pool.texture,
        mipLevel: 0,
        origin: { x: 0, y: 0, z: layer },
      },
      resampled.buffer,
      {
        offset: resampled.byteOffset,
        bytesPerRow: pool.resolution * 4,
        rowsPerImage: pool.resolution,
      },
      { width: pool.resolution, height: pool.resolution, depthOrArrayLayers: 1 }
    );

    this.mipGenerator.generateForArrayLayer(pool.texture, layer, pool.mipLevelCount);
    return { tier: tierIndex, layer };
  }

  /**
   * Releases a texture handle back to its tier pool when a glTF model is unloaded.
   * Layer 0 is permanently reserved as the neutral white fallback and is never freed.
   */
  public freeTexture(handle: TextureTierHandle): void {
    if (handle.tier === TEXTURE_TIER_NONE || handle.layer === 0) {
      return;
    }
    const pool = this.pools[handle.tier];
    if (!pool) {
      return;
    }
    if (!pool.freeLayers.includes(handle.layer)) {
      pool.freeLayers.push(handle.layer);
      pool.usedLayers = Math.max(1, pool.usedLayers - 1);
    }
  }

  public destroy(): void {
    for (const pool of this.pools) {
      pool.texture.destroy();
    }
  }

  private findAvailableTier(preferredTier: number): number {
    // Try preferred tier, then step down, then step up
    const searchOrder = [
      preferredTier,
      Math.max(0, preferredTier - 1),
      Math.min(2, preferredTier + 1),
      0,
      1,
      2,
    ];
    for (const tier of searchOrder) {
      const pool = this.pools[tier];
      if (pool && pool.freeLayers.length > 0) {
        return tier;
      }
    }
    return -1;
  }

  private initializeFallbackLayer(pool: TierPool): void {
    const pixelCount = pool.resolution * pool.resolution;
    const whitePixels = new Uint8Array(pixelCount * 4);
    whitePixels.fill(255);

    this.device.queue.writeTexture(
      { texture: pool.texture, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
      whitePixels,
      { bytesPerRow: pool.resolution * 4, rowsPerImage: pool.resolution },
      { width: pool.resolution, height: pool.resolution, depthOrArrayLayers: 1 }
    );
    this.mipGenerator.generateForArrayLayer(pool.texture, 0, pool.mipLevelCount);
  }
}

/**
 * Bilinear RGBA8 resampling for aligning arbitrary glTF texture dimensions
 * into a fixed resolution tier without requiring DOM Canvas elements.
 *
 * @param src - Source RGBA8 pixel buffer.
 * @param srcWidth - Source width in pixels.
 * @param srcHeight - Source height in pixels.
 * @param dstWidth - Destination tier width in pixels.
 * @param dstHeight - Destination tier height in pixels.
 * @returns Newly allocated resampled RGBA8 pixel buffer.
 */
export function resampleRgbaBilinear(
  src: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  dstWidth: number,
  dstHeight: number
): Uint8Array {
  // Deliberately mutating output Uint8Array for fast bulk pixel resampling
  const dst = new Uint8Array(dstWidth * dstHeight * 4);
  const scaleX = srcWidth / dstWidth;
  const scaleY = srcHeight / dstHeight;

  for (let y = 0; y < dstHeight; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.min(srcHeight - 1, Math.floor(fy)));
    const y1 = Math.max(0, Math.min(srcHeight - 1, y0 + 1));
    const ty = Math.max(0, Math.min(1, fy - y0));

    for (let x = 0; x < dstWidth; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = Math.max(0, Math.min(srcWidth - 1, Math.floor(fx)));
      const x1 = Math.max(0, Math.min(srcWidth - 1, x0 + 1));
      const tx = Math.max(0, Math.min(1, fx - x0));

      const i00 = (y0 * srcWidth + x0) * 4;
      const i10 = (y0 * srcWidth + x1) * 4;
      const i01 = (y1 * srcWidth + x0) * 4;
      const i11 = (y1 * srcWidth + x1) * 4;
      const out = (y * dstWidth + x) * 4;

      for (let c = 0; c < 4; c++) {
        const c00 = src[i00 + c] ?? 0;
        const c10 = src[i10 + c] ?? 0;
        const c01 = src[i01 + c] ?? 0;
        const c11 = src[i11 + c] ?? 0;
        const top = c00 + (c10 - c00) * tx;
        const bottom = c01 + (c11 - c01) * tx;
        dst[out + c] = Math.round(top + (bottom - top) * ty);
      }
    }
  }

  return dst;
}
