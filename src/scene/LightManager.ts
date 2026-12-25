import { buildAliasTable } from '../accel/AliasTable';
import {
  EMISSIVE_TRI_STRIDE_BYTES,
  EMISSIVE_TRI_WORDS,
} from '../renderer/GpuStructs';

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
const HDRI_WIDTH = 256;
const HDRI_HEIGHT = 128;

export interface HdriAliasTextureData {
  readonly width: number;
  readonly height: number;
  /** Packed rgba32float: (prob, bitcast<f32>(aliasFlatIdx), pdfSolidAngle, 0) */
  readonly rgba32f: Float32Array;
  readonly totalPower: number;
}

/**
 * Builds a sin(theta)-weighted 2D equirectangular HDRI Vose Alias Table packed
 * into an `rgba32float` texture buffer so compute shaders get O(1) HDRI NEE
 * sampling and O(1) solid-angle PDF lookups using zero extra storage buffers.
 */
export function buildHdriAliasData(
  rgba: Float32Array,
  width: number,
  height: number
): HdriAliasTextureData {
  const texelCount = width * height;
  const weights = new Float32Array(texelCount);
  const deltaOmegas = new Float32Array(height);
  const baseArea = (2.0 * Math.PI * Math.PI) / (width * height);

  for (let y = 0; y < height; y++) {
    const theta = ((y + 0.5) / height) * Math.PI;
    const sinTheta = Math.max(1e-4, Math.sin(theta));
    deltaOmegas[y] = baseArea * sinTheta;

    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const r = Math.max(0, rgba[idx * 4] ?? 0);
      const g = Math.max(0, rgba[idx * 4 + 1] ?? 0);
      const b = Math.max(0, rgba[idx * 4 + 2] ?? 0);
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      weights[idx] = Math.max(1e-7, lum * deltaOmegas[y]!);
    }
  }

  const aliasTable = buildAliasTable(weights);
  const rawBuffer = new ArrayBuffer(texelCount * 16);
  const f32 = new Float32Array(rawBuffer);
  const u32 = new Uint32Array(rawBuffer);

  for (let y = 0; y < height; y++) {
    const dOmega = deltaOmegas[y] ?? 1e-4;
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const out = idx * 4;
      f32[out] = aliasTable.prob[idx] ?? 1.0;
      u32[out + 1] = (aliasTable.alias[idx] ?? idx) >>> 0;
      f32[out + 2] = (aliasTable.pmf[idx] ?? 0) / dOmega;
      f32[out + 3] = 0;
    }
  }

  return {
    width,
    height,
    rgba32f: f32,
    totalPower: aliasTable.totalWeight,
  };
}

/**
 * Manages the world-space Emissive Triangle Alias Table buffer (O(1) sampling
 * in WGSL) and the HDRI environment map + 2D HDRI Alias Table texture.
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
  private hdriWidth = HDRI_WIDTH;
  private hdriHeight = HDRI_HEIGHT;
  private hdriPower = 0;
  private hdriVersion = 1;

  constructor(device: GPUDevice) {
    this.device = device;
    this.emissiveBuffer = this.createEmissiveBuffer(this.emissiveCapacity);
    const initialRgba = generateProceduralSkyRgba(HDRI_WIDTH, HDRI_HEIGHT);
    const created = this.uploadHdriPair(initialRgba, HDRI_WIDTH, HDRI_HEIGHT, 'ProceduralSky');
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
   * Loads an uncompressed/RLE Radiance `.hdr` RGBE equirectangular file into the GPU
   * and rebuilds the paired 2D HDRI Alias Table texture for O(1) NEE importance sampling.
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
      halfData.buffer,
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
      aliasData.rgba32f.buffer,
      { bytesPerRow: width * 16, rowsPerImage: height },
      { width, height }
    );

    return { envTex, aliasTex, totalPower: aliasData.totalPower };
  }
}

/**
 * Generates a physically pleasant procedural studio/sky HDRI so metallic and
 * open-air glTF models have realistic reflections and directional sky shadows out of the box.
 */
function generateProceduralSkyRgba(width: number, height: number): Float32Array {
  const rgba = new Float32Array(width * height * 4);
  const sunDirX = 0.45;
  const sunDirY = 0.72;
  const sunDirZ = 0.52;
  const sunLen = Math.hypot(sunDirX, sunDirY, sunDirZ);
  const sx = sunDirX / sunLen;
  const sy = sunDirY / sunLen;
  const sz = sunDirZ / sunLen;

  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    const theta = v * Math.PI;
    const sinTheta = Math.sin(theta);
    const cosTheta = Math.cos(theta);

    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width;
      const phi = u * Math.PI * 2.0;
      const dx = sinTheta * Math.cos(phi);
      const dy = cosTheta;
      const dz = sinTheta * Math.sin(phi);

      let r: number;
      let g: number;
      let b: number;

      if (dy >= 0) {
        const horizonT = Math.pow(1.0 - dy, 3.0);
        r = 0.14 + horizonT * 0.52;
        g = 0.28 + horizonT * 0.44;
        b = 0.62 + horizonT * 0.28;
        const sunDot = Math.max(0, dx * sx + dy * sy + dz * sz);
        const sunGlow = Math.pow(sunDot, 24.0) * 1.8 + Math.pow(sunDot, 256.0) * 18.0;
        r += sunGlow * 1.05;
        g += sunGlow * 0.96;
        b += sunGlow * 0.84;
      } else {
        const groundT = Math.min(1, -dy * 2.0);
        r = 0.16 * (1 - groundT) + 0.04 * groundT;
        g = 0.15 * (1 - groundT) + 0.04 * groundT;
        b = 0.14 * (1 - groundT) + 0.045 * groundT;
      }

      const idx = (y * width + x) * 4;
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 1.0;
    }
  }

  return rgba;
}

/**
 * Converts an RGBA float32 image into IEEE-754 float16 bit patterns for
 * `rgba16float` WebGPU texture uploads (always filterable in baseline WebGPU).
 */
function float32RgbaToFloat16Rgba(src: Float32Array): Uint16Array {
  const dst = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    dst[i] = floatToHalf(src[i] ?? 0);
  }
  return dst;
}

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

/**
 * Converts a single IEEE-754 binary32 float to binary16 (clamping overflow to max finite half
 * so bright sun disks never turn into `Inf`/`NaN` inside HDRI sampling).
 */
function floatToHalf(val: number): number {
  f32View[0] = val;
  const x = u32View[0] ?? 0;
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 112;
  const mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((m + 0x00001000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7bff;
  }
  return sign | (exp << 10) | ((mant + 0x00001000) >>> 13);
}

/**
 * Minimal Radiance RGBE `.hdr` parser supporting both new-style RLE and flat scanlines.
 */
function parseRadianceHdr(bytes: Uint8Array): {
  width: number;
  height: number;
  rgba: Float32Array;
} {
  let offset = 0;
  const readLine = (): string => {
    let line = '';
    while (offset < bytes.length) {
      const ch = bytes[offset++] ?? 0;
      if (ch === 10) break;
      if (ch !== 13) line += String.fromCharCode(ch);
    }
    return line;
  };

  while (offset < bytes.length) {
    const line = readLine();
    if (line.trim() === '') break;
  }
  const dimLine = readLine();
  const match = /-Y\s+(\d+)\s+\+X\s+(\d+)/.exec(dimLine);
  if (!match) {
    throw new Error(`Unsupported .hdr resolution header: "${dimLine}"`);
  }
  const height = Number(match[1]);
  const width = Number(match[2]);
  const rgba = new Float32Array(width * height * 4);
  const scanline = new Uint8Array(width * 4);

  for (let y = 0; y < height; y++) {
    const b0 = bytes[offset] ?? 0;
    const b1 = bytes[offset + 1] ?? 0;
    const b2 = bytes[offset + 2] ?? 0;
    const b3 = bytes[offset + 3] ?? 0;

    if (b0 === 2 && b1 === 2 && ((b2 << 8) | b3) === width) {
      offset += 4;
      for (let c = 0; c < 4; c++) {
        let x = 0;
        while (x < width) {
          const code = bytes[offset++] ?? 0;
          if (code > 128) {
            const run = code - 128;
            const val = bytes[offset++] ?? 0;
            for (let k = 0; k < run && x < width; k++) {
              scanline[x * 4 + c] = val;
              x++;
            }
          } else {
            for (let k = 0; k < code && x < width; k++) {
              scanline[x * 4 + c] = bytes[offset++] ?? 0;
              x++;
            }
          }
        }
      }
    } else {
      for (let i = 0; i < width * 4; i++) {
        scanline[i] = bytes[offset++] ?? 0;
      }
    }

    for (let x = 0; x < width; x++) {
      const e = scanline[x * 4 + 3] ?? 0;
      const out = (y * width + x) * 4;
      if (e > 0) {
        const scale = Math.pow(2, e - 128 - 8);
        rgba[out] = ((scanline[x * 4] ?? 0) + 0.5) * scale;
        rgba[out + 1] = ((scanline[x * 4 + 1] ?? 0) + 0.5) * scale;
        rgba[out + 2] = ((scanline[x * 4 + 2] ?? 0) + 0.5) * scale;
      }
      rgba[out + 3] = 1.0;
    }
  }

  return { width, height, rgba };
}
