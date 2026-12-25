import { buildAliasTable } from '../accel/AliasTable';
import {
  buildHdriAliasData,
  float32RgbaToFloat16Rgba,
  generateProceduralSkyRgba,
  parseRadianceHdr,
  type HdriAliasTextureData,
} from '../loaders/RadianceHdrParser';
import {
  EMISSIVE_TRI_STRIDE_BYTES,
  EMISSIVE_TRI_WORDS,
} from '../renderer/GpuStructs';

export { buildHdriAliasData, type HdriAliasTextureData };

/**
 * World-space emissive triangle extracted from an active scene instance.
 * Weighted by `area * luminance(radiance)` to build Vose's Alias Table for NEE.
 */
export interface WorldEmissiveTriangle {
  readonly v0x: number;
  readonly v0y: number;
  readonly v0z: number;
  readonly e1x: number;
  readonly e1y: number;
  readonly e1z: number;
  readonly e2x: number;
  readonly e2y: number;
  readonly e2z: number;
  readonly area: number;
  readonly radR: number;
  readonly radG: number;
  readonly radB: number;
}

const INITIAL_EMISSIVE_CAPACITY = 256;
const DEFAULT_HDRI_WIDTH = 256;
const DEFAULT_HDRI_HEIGHT = 128;

/**
 * Manages GPU lighting resources: the world-space Emissive Triangle Alias Table
 * buffer (O(1) NEE sampling in WGSL) and the HDRI environment map paired with
 * its 2D `rgba32float` HDRI Alias Table texture.
 */
export class LightManager {
  private readonly device: GPUDevice;
  private emissiveBuffer: GPUBuffer;
  private emissiveCapacity = INITIAL_EMISSIVE_CAPACITY;
  private emissiveCount = 0;
  private emissivePower = 0;
  private emissiveVersion = 1;

  private hdriTexture: GPUTexture;
  private hdriView: GPUTextureView;
  private hdriAliasTexture: GPUTexture;
  private hdriAliasView: GPUTextureView;
  private hdriWidth = DEFAULT_HDRI_WIDTH;
  private hdriHeight = DEFAULT_HDRI_HEIGHT;
  private hdriPower = 0;
  private hdriVersion = 1;

  constructor(device: GPUDevice) {
    this.device = device;
    this.emissiveBuffer = this.createEmissiveBuffer(this.emissiveCapacity);
    const initialRgba = generateProceduralSkyRgba(
      DEFAULT_HDRI_WIDTH,
      DEFAULT_HDRI_HEIGHT
    );
    const created = this.uploadHdriPair(
      initialRgba,
      DEFAULT_HDRI_WIDTH,
      DEFAULT_HDRI_HEIGHT,
      'ProceduralSky'
    );
    this.hdriTexture = created.envTex;
    this.hdriView = created.envTex.createView();
    this.hdriAliasTexture = created.aliasTex;
    this.hdriAliasView = created.aliasTex.createView();
    this.hdriPower = created.totalPower;
  }

  public get emissiveTrianglesBuffer(): GPUBuffer {
    return this.emissiveBuffer;
  }

  public get emissiveTriangleCount(): number {
    return this.emissiveCount;
  }

  public get totalEmissivePower(): number {
    return this.emissivePower;
  }

  public get emissiveBufferVersion(): number {
    return this.emissiveVersion;
  }

  public get environmentView(): GPUTextureView {
    return this.hdriView;
  }

  public get environmentAliasView(): GPUTextureView {
    return this.hdriAliasView;
  }

  public get hdriDimensions(): readonly [number, number] {
    return [this.hdriWidth, this.hdriHeight];
  }

  public get totalHdriPower(): number {
    return this.hdriPower;
  }

  public get environmentVersion(): number {
    return this.hdriVersion;
  }

  /**
   * Rebuilds Vose's Alias Table over all active emissive triangles in world space
   * weighted by `area * luminance(radiance)` and uploads directly to the GPU.
   */
  public uploadEmissiveTriangles(triangles: readonly WorldEmissiveTriangle[]): boolean {
    const count = triangles.length;
    this.emissiveCount = count;

    let recreated = false;
    const requiredSlots = Math.max(1, count);
    if (requiredSlots > this.emissiveCapacity) {
      while (this.emissiveCapacity < requiredSlots) {
        this.emissiveCapacity *= 2;
      }
      this.emissiveBuffer.destroy();
      this.emissiveBuffer = this.createEmissiveBuffer(this.emissiveCapacity);
      this.emissiveVersion += 1;
      recreated = true;
    }

    if (count === 0) {
      this.emissivePower = 0;
      const zeroBuf = new ArrayBuffer(EMISSIVE_TRI_STRIDE_BYTES);
      this.device.queue.writeBuffer(this.emissiveBuffer, 0, zeroBuf);
      return recreated;
    }

    const weights = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const tri = triangles[i]!;
      const lum = 0.2126 * tri.radR + 0.7152 * tri.radG + 0.0722 * tri.radB;
      weights[i] = Math.max(1e-6, tri.area * lum);
    }

    const aliasTable = buildAliasTable(weights);
    this.emissivePower = aliasTable.totalWeight;
    const staging = new ArrayBuffer(count * EMISSIVE_TRI_STRIDE_BYTES);
    const f32 = new Float32Array(staging);
    const u32 = new Uint32Array(staging);

    for (let i = 0; i < count; i++) {
      const tri = triangles[i]!;
      const base = i * EMISSIVE_TRI_WORDS;

      f32[base] = tri.v0x;
      f32[base + 1] = tri.v0y;
      f32[base + 2] = tri.v0z;
      f32[base + 3] = tri.area;

      f32[base + 4] = tri.e1x;
      f32[base + 5] = tri.e1y;
      f32[base + 6] = tri.e1z;
      f32[base + 7] = aliasTable.pmf[i] ?? 0;

      f32[base + 8] = tri.e2x;
      f32[base + 9] = tri.e2y;
      f32[base + 10] = tri.e2z;
      u32[base + 11] = (aliasTable.alias[i] ?? i) >>> 0;

      f32[base + 12] = tri.radR;
      f32[base + 13] = tri.radG;
      f32[base + 14] = tri.radB;
      f32[base + 15] = aliasTable.prob[i] ?? 1.0;
    }

    this.device.queue.writeBuffer(this.emissiveBuffer, 0, staging);
    return recreated;
  }

  /**
   * Loads a Radiance `.hdr` RGBE equirectangular file onto the GPU and rebuilds
   * the paired 2D HDRI Alias Table texture for O(1) NEE importance sampling.
   */
  public loadRadianceHdr(buffer: ArrayBuffer): void {
    const parsed = parseRadianceHdr(new Uint8Array(buffer));
    const created = this.uploadHdriPair(
      parsed.rgba,
      parsed.width,
      parsed.height,
      'CustomHDRI'
    );

    this.hdriTexture.destroy();
    this.hdriAliasTexture.destroy();
    this.hdriTexture = created.envTex;
    this.hdriView = created.envTex.createView();
    this.hdriAliasTexture = created.aliasTex;
    this.hdriAliasView = created.aliasTex.createView();
    this.hdriWidth = parsed.width;
    this.hdriHeight = parsed.height;
    this.hdriPower = created.totalPower;
    this.hdriVersion += 1;
  }

  public destroy(): void {
    this.emissiveBuffer.destroy();
    this.hdriTexture.destroy();
    this.hdriAliasTexture.destroy();
  }

  private createEmissiveBuffer(capacity: number): GPUBuffer {
    return this.device.createBuffer({
      label: `GlobalEmissiveAliasBuffer[${capacity}]`,
      size: capacity * EMISSIVE_TRI_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  private uploadHdriPair(
    rgba: Float32Array,
    width: number,
    height: number,
    labelPrefix: string
  ): { envTex: GPUTexture; aliasTex: GPUTexture; totalPower: number } {
    const envTex = this.device.createTexture({
      label: `${labelPrefix}-Env-${width}x${height}`,
      size: { width, height },
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const halfData = float32RgbaToFloat16Rgba(rgba);
    this.device.queue.writeTexture(
      { texture: envTex },
      halfData.buffer as ArrayBuffer,
      { bytesPerRow: width * 8, rowsPerImage: height },
      { width, height }
    );

    const aliasData = buildHdriAliasData(rgba, width, height);
    const aliasTex = this.device.createTexture({
      label: `${labelPrefix}-Alias-${width}x${height}`,
      size: { width, height },
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: aliasTex },
      aliasData.rgba32f.buffer as ArrayBuffer,
      { bytesPerRow: width * 16, rowsPerImage: height },
      { width, height }
    );

    return { envTex, aliasTex, totalPower: aliasData.totalPower };
  }
}
