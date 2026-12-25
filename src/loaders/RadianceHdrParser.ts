import { buildAliasTable } from '../accel/AliasTable';

export interface DecodedHdrImage {
  readonly width: number;
  readonly height: number;
  readonly rgba: Float32Array;
}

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
 *
 * @param rgba - Linear HDR RGBA float32 equirectangular pixel data.
 * @param width - Environment map width in texels.
 * @param height - Environment map height in texels.
 * @returns Packed `rgba32float` alias buffer and integrated spherical luminance power.
 */
export function buildHdriAliasData(
  rgba: Float32Array,
  width: number,
  height: number
): HdriAliasTextureData {
  const texelCount = width * height;
  const weights = new Float32Array(texelCount);
  const deltaOmegas = new Float32Array(height);
  // Solid angle of a lat-long texel: dOmega = dPhi * dTheta * sin(theta) = (2*pi/W)*(pi/H)*sin(theta)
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
 * Generates a physically plausible procedural studio/sky HDRI so metallic and
 * open-air glTF models exhibit realistic reflections and directional sky light immediately.
 */
export function generateProceduralSkyRgba(width: number, height: number): Float32Array {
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

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/**
 * Converts a single IEEE-754 binary32 float to binary16, clamping overflow to
 * max finite half (`0x7bff`) so bright sun disks never become `Inf`/`NaN`.
 *
 * @param val - Linear float32 value to encode.
 * @returns Unsigned 16-bit IEEE-754 half-precision bit pattern.
 */
export function floatToHalf(val: number): number {
  f32Scratch[0] = val;
  const x = u32Scratch[0] ?? 0;
  const sign = (x >>> 16) & 0x8000;
  // Re-bias exponent from binary32 (bias 127) to binary16 (bias 15): 127 - 15 = 112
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
 * Converts an RGBA float32 image into IEEE-754 float16 bit patterns for
 * `rgba16float` WebGPU texture uploads (always filterable in baseline WebGPU).
 */
export function float32RgbaToFloat16Rgba(src: Float32Array): Uint16Array {
  const dst = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    dst[i] = floatToHalf(src[i] ?? 0);
  }
  return dst;
}

/**
 * Parses an uncompressed or new-style RLE Radiance RGBE `.hdr` equirectangular image.
 *
 * @param bytes - Raw bytes of a `.hdr` file.
 * @returns Decoded linear HDR RGBA float32 buffer with dimensions.
 * @throws {Error} When the resolution header line (`-Y <h> +X <w>`) is missing or unsupported.
 */
export function parseRadianceHdr(bytes: Uint8Array): DecodedHdrImage {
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

    // New-style adaptive RLE scanlines begin with magic bytes (2, 2) + big-endian width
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
