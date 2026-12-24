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

/**
 * Manages the world-space Emissive Triangle Alias Table buffer (O(1) sampling
 * in WGSL) and the HDRI environment map texture (procedural studio/sky dome by
 * default, or custom Radiance `.hdr` upload).
 */
export class LightManager {
  private readonly device: GPUDevice;
  private emissiveBuffer: GPUBuffer;
  private emissiveCapacity = INITIAL_EMISSIVE_CAPACITY;
  private emissiveCount = 0;
  private emissiveVersion = 1;

  private hdriTexture: GPUTexture;
  private hdriView: GPUTextureView;
  private hdriVersion = 1;

  constructor(device: GPUDevice) {
    this.device = device;
    this.emissiveBuffer = this.createEmissiveBuffer(this.emissiveCapacity);
    this.hdriTexture = this.createProceduralSkyHdri();
    this.hdriView = this.hdriTexture.createView();
  }

  public get emissiveTrianglesBuffer(): GPUBuffer {
    return this.emissiveBuffer;
  }

  public get emissiveTriangleCount(): number {
    return this.emissiveCount;
  }

  public get emissiveBufferVersion(): number {
    return this.emissiveVersion;
  }

  public get environmentView(): GPUTextureView {
    return this.hdriView;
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
   * Loads an uncompressed/RLE Radiance `.hdr` RGBE equirectangular file into the GPU.
   */
  public loadRadianceHdr(buffer: ArrayBuffer): void {
    const parsed = parseRadianceHdr(new Uint8Array(buffer));
    const newTex = this.device.createTexture({
      label: `HDRI-Env-${parsed.width}x${parsed.height}`,
      size: { width: parsed.width, height: parsed.height },
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    const halfData = float32RgbaToFloat16Rgba(parsed.rgba);
    this.device.queue.writeTexture(
      { texture: newTex },
      halfData.buffer,
      { bytesPerRow: parsed.width * 8, rowsPerImage: parsed.height },
      { width: parsed.width, height: parsed.height }
    );

    this.hdriTexture.destroy();
    this.hdriTexture = newTex;
    this.hdriView = newTex.createView();
    this.hdriVersion += 1;
  }

  public destroy(): void {
    this.emissiveBuffer.destroy();
    this.hdriTexture.destroy();
  }

  private createEmissiveBuffer(capacity: number): GPUBuffer {
    return this.device.createBuffer({
      label: `GlobalEmissiveAliasBuffer[${capacity}]`,
      size: capacity * EMISSIVE_TRI_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Generates a physically pleasant procedural studio/sky HDRI so metallic and
   * open-air glTF models have realistic reflections out of the box.
   */
  private createProceduralSkyHdri(): GPUTexture {
    const rgba = new Float32Array(HDRI_WIDTH * HDRI_HEIGHT * 4);
    const sunDirX = 0.45;
    const sunDirY = 0.72;
    const sunDirZ = 0.52;
    const sunLen = Math.hypot(sunDirX, sunDirY, sunDirZ);
    const sx = sunDirX / sunLen;
    const sy = sunDirY / sunLen;
    const sz = sunDirZ / sunLen;

    for (let y = 0; y < HDRI_HEIGHT; y++) {
      const v = (y + 0.5) / HDRI_HEIGHT;
      const theta = v * Math.PI;
      const sinTheta = Math.sin(theta);
      const cosTheta = Math.cos(theta);

      for (let x = 0; x < HDRI_WIDTH; x++) {
        const u = (x + 0.5) / HDRI_WIDTH;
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

        const idx = (y * HDRI_WIDTH + x) * 4;
        rgba[idx] = r;
        rgba[idx + 1] = g;
        rgba[idx + 2] = b;
        rgba[idx + 3] = 1.0;
      }
    }

    const tex = this.device.createTexture({
      label: 'ProceduralSky-HDRI',
      size: { width: HDRI_WIDTH, height: HDRI_HEIGHT },
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    const halfData = float32RgbaToFloat16Rgba(rgba);
    this.device.queue.writeTexture(
      { texture: tex },
      halfData.buffer,
      { bytesPerRow: HDRI_WIDTH * 8, rowsPerImage: HDRI_HEIGHT },
      { width: HDRI_WIDTH, height: HDRI_HEIGHT }
    );

    return tex;
  }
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
