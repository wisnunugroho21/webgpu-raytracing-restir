import type { Aabb } from '../accel/BvhTypes';
import { decodeImageBytesToRgba, type DecodedRgbaImage } from './TextureTranscoder';
import type {
  GltfParseWorkerRequest,
  GltfParseWorkerResponse,
  ParsedMaterialData,
  ParsedMeshPrimitive,
} from './workers/gltfParse.worker';

/**
 * Fully parsed, worker-built glTF/GLB model asset ready to upload into
 * `SceneManager`'s GPU BufferArenas and TextureTierManager.
 */
export interface LoadedModelPackage {
  readonly id: string;
  readonly name: string;
  readonly primitives: readonly ParsedMeshPrimitive[];
  readonly materials: readonly ParsedMaterialData[];
  readonly decodedTextures: readonly (DecodedRgbaImage | null)[];
  readonly modelBounds: Aabb;
}

/**
 * Coordinates parallel off-main-thread `.glb` / `.gltf` parsing & BLAS construction
 * via a Web Worker, supporting both URL fetches and multi-file drag-and-drop batches.
 */
export class GltfLoaderService {
  private readonly worker: Worker;
  private nextRequestId = 1;
  private readonly pending = new Map<
    number,
    {
      resolve: (res: GltfParseWorkerResponse) => void;
      reject: (err: Error) => void;
    }
  >();

  constructor() {
    this.worker = new Worker(
      new URL('./workers/gltfParse.worker.ts', import.meta.url),
      { type: 'module' }
    );
    this.worker.onmessage = (event: MessageEvent<GltfParseWorkerResponse>) => {
      const response = event.data;
      const entry = this.pending.get(response.id);
      if (!entry) {
        return;
      }
      this.pending.delete(response.id);
      if (response.error) {
        entry.reject(new Error(`glTF parse error (${response.name}): ${response.error}`));
      } else {
        entry.resolve(response);
      }
    };
    this.worker.onerror = (event) => {
      const err = new Error(`glTF worker error: ${event.message}`);
      for (const entry of this.pending.values()) {
        entry.reject(err);
      }
      this.pending.clear();
    };
  }

  /**
   * Loads a `.glb` or `.gltf` model from a remote or local `/models/...` URL.
   */
  public async loadFromUrl(url: string): Promise<LoadedModelPackage> {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Failed to fetch model "${url}": HTTP ${response.status}`);
    }

    const fileName = url.split('/').pop() ?? 'model.glb';
    const isGlb = fileName.toLowerCase().endsWith('.glb');
    const primaryBytes = await response.arrayBuffer();
    const externalResources: Record<string, ArrayBuffer> = {};

    if (!isGlb) {
      const baseUrl = url.substring(0, url.lastIndexOf('/') + 1);
      const jsonText = new TextDecoder().decode(primaryBytes);
      const gltfJson = JSON.parse(jsonText) as {
        buffers?: { uri?: string }[];
        images?: { uri?: string }[];
      };

      const uris = new Set<string>();
      for (const b of gltfJson.buffers ?? []) {
        if (b.uri && !b.uri.startsWith('data:')) {
          uris.add(b.uri);
        }
      }
      for (const img of gltfJson.images ?? []) {
        if (img.uri && !img.uri.startsWith('data:')) {
          uris.add(img.uri);
        }
      }

      await Promise.all(
        Array.from(uris).map(async (uri) => {
          const res = await fetch(`${baseUrl}${uri}`);
          if (res.ok) {
            externalResources[uri] = await res.arrayBuffer();
          }
        })
      );
    }

    return this.dispatchParse(fileName, isGlb, primaryBytes, externalResources);
  }

  /**
   * Loads one or more `.glb` / `.gltf` files from a drag-and-drop or file picker
   * `FileList`. Automatically pairs `.gltf` files with sibling `.bin`/texture files.
   */
  public async loadFromFiles(files: readonly File[]): Promise<readonly LoadedModelPackage[]> {
    const glbFiles = files.filter((f) => f.name.toLowerCase().endsWith('.glb'));
    const gltfFiles = files.filter((f) => f.name.toLowerCase().endsWith('.gltf'));
    const companionFiles = files.filter(
      (f) => !f.name.toLowerCase().endsWith('.glb') && !f.name.toLowerCase().endsWith('.gltf')
    );

    const companionBuffers = new Map<string, ArrayBuffer>();
    await Promise.all(
      companionFiles.map(async (file) => {
        const buf = await file.arrayBuffer();
        companionBuffers.set(file.name, buf);
        const relPath = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
        if (relPath) {
          companionBuffers.set(relPath, buf);
        }
      })
    );

    const tasks: Promise<LoadedModelPackage>[] = [];

    for (const glb of glbFiles) {
      tasks.push(
        glb.arrayBuffer().then((buf) => this.dispatchParse(glb.name, true, buf, {}))
      );
    }

    for (const gltf of gltfFiles) {
      tasks.push(
        gltf.arrayBuffer().then((buf) => {
          const external: Record<string, ArrayBuffer> = {};
          for (const [key, resBuf] of companionBuffers.entries()) {
            external[key] = resBuf.slice(0);
          }
          return this.dispatchParse(gltf.name, false, buf, external);
        })
      );
    }

    return Promise.all(tasks);
  }

  /**
   * Terminates the background parse worker and clears pending promises on teardown.
   */
  public destroy(): void {
    this.worker.terminate();
    this.pending.clear();
  }

  /**
   * Sends binary payloads to `gltfParse.worker.ts` via zero-copy Transferables,
   * then decodes extracted image blobs to RGBA8 on receipt.
   */
  private async dispatchParse(
    fileName: string,
    isGlb: boolean,
    primaryBytes: ArrayBuffer,
    externalResources: Record<string, ArrayBuffer>
  ): Promise<LoadedModelPackage> {
    const id = this.nextRequestId++;
    const transferables: Transferable[] = [primaryBytes];
    for (const buf of Object.values(externalResources)) {
      transferables.push(buf);
    }

    const request: GltfParseWorkerRequest = {
      id,
      fileName,
      isGlb,
      primaryBytes,
      externalResources,
    };

    const workerResponse = await new Promise<GltfParseWorkerResponse>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage(request, transferables);
    });

    const decodedTextures = await Promise.all(
      workerResponse.textures.map(async (tex) => {
        if (tex.bytes.byteLength === 0) {
          return null;
        }
        try {
          return await decodeImageBytesToRgba(tex.bytes, tex.mimeType);
        } catch (err) {
          console.warn(`Texture decode skipped (${tex.mimeType}):`, err);
          return null;
        }
      })
    );

    return {
      id: `model_${id}_${Date.now()}`,
      name: workerResponse.name,
      primitives: workerResponse.primitives,
      materials: workerResponse.materials,
      decodedTextures,
      modelBounds: workerResponse.modelBounds,
    };
  }
}
