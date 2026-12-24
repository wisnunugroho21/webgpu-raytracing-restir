/**
 * Decoded raw RGBA8 image buffer ready for resampling into a `TextureTierManager` layer.
 */
export interface DecodedRgbaImage {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array;
}

/**
 * Decodes compressed PNG/JPEG/WebP binary buffers extracted from glTF/GLB files
 * into raw RGBA8 pixels using `createImageBitmap` (`colorSpaceConversion: 'none'`
 * so sRGB/linear conversion is controlled explicitly in WGSL shaders).
 *
 * @param bytes - Encoded image file bytes from a glTF texture resource.
 * @param mimeType - Image MIME type (e.g., `'image/png'`, `'image/jpeg'`).
 * @returns Decoded dimensions and tightly packed RGBA8 byte array.
 */
export async function decodeImageBytesToRgba(
  bytes: Uint8Array,
  mimeType: string
): Promise<DecodedRgbaImage> {
  const safeBytes = new Uint8Array(bytes.byteLength);
  safeBytes.set(bytes);
  const blob = new Blob([safeBytes], { type: mimeType || 'image/png' });
  const bitmap = await createImageBitmap(blob, {
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
  });

  try {
    const width = bitmap.width;
    const height = bitmap.height;

    if (typeof OffscreenCanvas !== 'undefined') {
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) {
        throw new Error('Failed to obtain 2D OffscreenCanvas context for texture decoding.');
      }
      ctx.drawImage(bitmap, 0, 0);
      const imageData = ctx.getImageData(0, 0, width, height);
      return {
        width,
        height,
        data: new Uint8Array(imageData.data.buffer),
      };
    }

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Failed to obtain 2D Canvas context for texture decoding.');
    }
    ctx.drawImage(bitmap, 0, 0);
    const imageData = ctx.getImageData(0, 0, width, height);
    return {
      width,
      height,
      data: new Uint8Array(imageData.data.buffer),
    };
  } finally {
    bitmap.close();
  }
}
