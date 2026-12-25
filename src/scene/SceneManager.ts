import { mat4, vec3 } from 'wgpu-matrix';
import { relocateBlasNodes } from '../accel/BlasBuilder';
import { transformAabb, type Aabb } from '../accel/BvhTypes';
import { buildTlas, type TlasInstanceInput } from '../accel/TlasBuilder';
import { BufferArena, type ArenaSlice } from '../core/BufferArena';
import {
  TextureTierManager,
  type TextureTierHandle,
} from '../core/TextureTierManager';
import {
  TriangleAccelAtlas,
  packTrianglesForAccel,
  type TriAccelSlice,
} from '../core/TriangleAccelAtlas';
import type { LoadedModelPackage } from '../loaders/GltfLoaderService';
import {
  BLAS_NODE_BASE_OFFSET,
  BVH_NODE_STRIDE_BYTES,
  INSTANCE_DESC_STRIDE_BYTES,
  MAX_TLAS_NODES,
  PACKED_VERTEX_FLOATS,
  PACKED_VERTEX_STRIDE_BYTES,
  writeInstanceDescriptor,
} from '../renderer/GpuStructs';
import { LightManager, type WorldEmissiveTriangle } from './LightManager';
import { MaterialRegistry } from './MaterialRegistry';

/**
 * Immutable Translation / Rotation (Euler degrees) / Scale descriptor edited by the UI.
 */
export interface TransformTRS {
  readonly position: readonly [number, number, number];
  readonly rotationDeg: readonly [number, number, number];
  readonly scale: readonly [number, number, number];
}

interface UploadedPrimitive {
  readonly name: string;
  readonly vertexSlice: ArenaSlice;
  readonly indexSlice: ArenaSlice;
  readonly blasSlice: ArenaSlice;
  readonly triAccelSlice: TriAccelSlice;
  readonly materialId: number;
  readonly vertexCount: number;
  readonly triCount: number;
  readonly localBounds: Aabb;
  // Retained on CPU ONLY if material is emissive so world-space Alias Table can rebuild on transform
  readonly emissiveLocalPositions: Float32Array | null;
  readonly emissiveLocalIndices: Uint32Array | null;
}

interface RegisteredModel {
  readonly id: string;
  readonly name: string;
  readonly primitives: readonly UploadedPrimitive[];
  readonly materialIds: readonly number[];
  readonly textureHandles: readonly TextureTierHandle[];
  readonly modelBounds: Aabb;
}

export interface SceneModelSummary {
  readonly id: string;
  readonly name: string;
  readonly primitiveCount: number;
  readonly triangleCount: number;
}

export interface SceneInstanceSummary {
  readonly id: string;
  readonly name: string;
  readonly modelId: string;
  readonly modelName: string;
  readonly visible: boolean;
  readonly transform: TransformTRS;
  readonly triangleCount: number;
}

interface ActiveModelInstance {
  readonly id: string;
  readonly name: string;
  readonly modelId: string;
  readonly visible: boolean;
  readonly transform: TransformTRS;
  readonly objectToWorld: Float32Array;
  readonly worldToObject: Float32Array;
  readonly prevObjectToWorld: Float32Array;
}

/**
 * Per-primitive indirect draw slice consumed by `GBufferPass` during hardware rasterization.
 */
export interface DrawBatchInfo {
  readonly instanceSlot: number;
  readonly vertexOffset: number;
  readonly indexOffset: number;
  readonly indexCount: number;
}

/**
 * High-level geometry and VRAM counters forwarded to the Vue ProfilerPanel.
 */
export interface SceneGpuStats {
  readonly modelCount: number;
  readonly instanceCount: number;
  readonly totalTriangles: number;
  readonly emissiveTriangles: number;
  readonly geometryVramBytes: number;
  readonly textureVramBytes: number;
}

const INITIAL_INSTANCE_CAPACITY = 256;

/**
 * Owns all loaded glTF/GLB model assets, instanced scene nodes, unified GPU
 * BufferArenas (vertices, indices, TLAS+BLAS), TextureTierManager, and LightManager.
 * Exposes immutable summaries for Vue/Pinia while keeping GPU uploads zero-GC.
 */
export class SceneManager {
  public readonly vertexArena: BufferArena;
  public readonly indexArena: BufferArena;
  /** Unified BvhNode buffer: [0..MAX_TLAS_NODES) is TLAS; [MAX_TLAS_NODES..) is BLASes. */
  public readonly bvhArena: BufferArena;
  public readonly triAccelAtlas: TriangleAccelAtlas;
  public readonly textureTiers: TextureTierManager;
  public readonly materials: MaterialRegistry;
  public readonly lights: LightManager;

  private readonly device: GPUDevice;
  private instanceBuffer: GPUBuffer;
  private instanceCapacity = INITIAL_INSTANCE_CAPACITY;
  private instanceBufferVersion = 1;

  private readonly models = new Map<string, RegisteredModel>();
  private instances: readonly ActiveModelInstance[] = [];
  private drawBatches: readonly DrawBatchInfo[] = [];

  private sceneDirty = true;
  private sceneMovedThisFrame = false;
  private nextInstanceUid = 1;

  constructor(device: GPUDevice, maxTextureArrayLayers: number) {
    this.device = device;

    this.vertexArena = new BufferArena(device, {
      label: 'GlobalVertexArena',
      strideBytes: PACKED_VERTEX_STRIDE_BYTES,
      initialCapacityElements: 65536,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
    });

    this.indexArena = new BufferArena(device, {
      label: 'GlobalIndexArena',
      strideBytes: Uint32Array.BYTES_PER_ELEMENT,
      initialCapacityElements: 196608,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDEX,
    });

    this.bvhArena = new BufferArena(device, {
      label: 'GlobalBvhNodeArena',
      strideBytes: BVH_NODE_STRIDE_BYTES,
      initialCapacityElements: BLAS_NODE_BASE_OFFSET + 65536,
      usage: GPUBufferUsage.STORAGE,
    });
    // Reserve [0 .. MAX_TLAS_NODES) permanently for TLAS nodes
    this.bvhArena.allocate(MAX_TLAS_NODES);

    this.triAccelAtlas = new TriangleAccelAtlas(device);
    this.textureTiers = new TextureTierManager(device, maxTextureArrayLayers);
    this.materials = new MaterialRegistry(device);
    this.lights = new LightManager(device);
    this.instanceBuffer = this.createInstanceBuffer(this.instanceCapacity);
  }

  public get instancesGpuBuffer(): GPUBuffer {
    return this.instanceBuffer;
  }

  public get activeDrawBatches(): readonly DrawBatchInfo[] {
    return this.drawBatches;
  }

  public get activePrimitiveInstanceCount(): number {
    return this.drawBatches.length;
  }

  /**
   * Monotonic signature of backing GPUBuffer/GPUTextureView identities so the
   * renderer knows exactly when `@group(1)` needs to be rebuilt.
   */
  public get gpuResourceVersionKey(): string {
    return [
      this.vertexArena.bufferVersion,
      this.indexArena.bufferVersion,
      this.bvhArena.bufferVersion,
      this.instanceBufferVersion,
      this.materials.bufferVersion,
      this.lights.emissiveBufferVersion,
      this.lights.environmentVersion,
      this.triAccelAtlas.textureVersion,
    ].join(':');
  }

  /**
   * Registers a parsed `.glb` / `.gltf` (or procedural) model into GPU arenas.
   * Multiple instances of the same model share its vertices, indices, and BLAS.
   */
  public registerModel(pkg: LoadedModelPackage): SceneModelSummary {
    const existing = this.models.get(pkg.id);
    if (existing) {
      return this.summarizeModel(existing);
    }

    const uploadedTexHandles: TextureTierHandle[] = [];
    const localTexLookup: (TextureTierHandle | null)[] = pkg.decodedTextures.map(
      (decoded) => {
        if (!decoded) {
          return null;
        }
        const handle = this.textureTiers.uploadRgbaTexture(
          decoded.data,
          decoded.width,
          decoded.height
        );
        uploadedTexHandles.push(handle);
        return handle;
      }
    );

    const materialIds: number[] = pkg.materials.map((mat) =>
      this.materials.allocate({
        baseColorFactor: mat.baseColorFactor,
        emissiveFactor: mat.emissiveFactor,
        metallicFactor: mat.metallicFactor,
        roughnessFactor: mat.roughnessFactor,
        ior: mat.ior,
        alphaCutoff: mat.alphaCutoff,
        flags: mat.flags,
        baseColorTex:
          mat.baseColorTexIndex >= 0
            ? (localTexLookup[mat.baseColorTexIndex] ?? null)
            : null,
        metallicRoughnessTex:
          mat.metallicRoughnessTexIndex >= 0
            ? (localTexLookup[mat.metallicRoughnessTexIndex] ?? null)
            : null,
        normalTex:
          mat.normalTexIndex >= 0 ? (localTexLookup[mat.normalTexIndex] ?? null) : null,
        emissiveTex:
          mat.emissiveTexIndex >= 0 ? (localTexLookup[mat.emissiveTexIndex] ?? null) : null,
      })
    );

    const uploadedPrimitives: UploadedPrimitive[] = pkg.primitives.map((prim) => {
      const vertexSlice = this.vertexArena.allocate(prim.vertexCount);
      this.vertexArena.write(vertexSlice, prim.packedVertices);

      const indexSlice = this.indexArena.allocate(prim.reorderedIndices.length);
      this.indexArena.write(indexSlice, prim.reorderedIndices);

      const blasSlice = this.bvhArena.allocate(prim.blasNodeCount);
      const relocatedBlas = relocateBlasNodes(
        prim.blasNodesBuffer,
        prim.blasNodeCount,
        blasSlice.offsetElements
      );
      this.bvhArena.write(blasSlice, new Uint8Array(relocatedBlas));

      const packedTris = packTrianglesForAccel(prim.packedVertices, prim.reorderedIndices);
      const triAccelSlice = this.triAccelAtlas.allocateAndUpload(packedTris, prim.triCount);

      const matId = materialIds[prim.materialIndex] ?? 0;
      const matData = this.materials.getMaterial(matId);
      const isEmissive =
        matData !== null &&
        (matData.emissiveFactor[0] > 1e-4 ||
          matData.emissiveFactor[1] > 1e-4 ||
          matData.emissiveFactor[2] > 1e-4);

      let emissiveLocalPositions: Float32Array | null = null;
      let emissiveLocalIndices: Uint32Array | null = null;
      if (isEmissive) {
        emissiveLocalPositions = new Float32Array(prim.vertexCount * 3);
        for (let v = 0; v < prim.vertexCount; v++) {
          emissiveLocalPositions[v * 3] = prim.packedVertices[v * PACKED_VERTEX_FLOATS] ?? 0;
          emissiveLocalPositions[v * 3 + 1] =
            prim.packedVertices[v * PACKED_VERTEX_FLOATS + 1] ?? 0;
          emissiveLocalPositions[v * 3 + 2] =
            prim.packedVertices[v * PACKED_VERTEX_FLOATS + 2] ?? 0;
        }
        emissiveLocalIndices = new Uint32Array(prim.reorderedIndices);
      }

      return {
        name: prim.name,
        vertexSlice,
        indexSlice,
        blasSlice,
        triAccelSlice,
        materialId: matId,
        vertexCount: prim.vertexCount,
        triCount: prim.triCount,
        localBounds: prim.localBounds,
        emissiveLocalPositions,
        emissiveLocalIndices,
      };
    });

    const registered: RegisteredModel = {
      id: pkg.id,
      name: pkg.name,
      primitives: uploadedPrimitives,
      materialIds,
      textureHandles: uploadedTexHandles,
      modelBounds: pkg.modelBounds,
    };
    this.models.set(registered.id, registered);
    return this.summarizeModel(registered);
  }

  /**
   * Instantiates an already-registered model with a TRS transform (O(1), zero BLAS rebuild).
   */
  public instantiateModel(
    modelId: string,
    transform: TransformTRS,
    customName?: string
  ): SceneInstanceSummary {
    const model = this.models.get(modelId);
    if (!model) {
      throw new Error(`Cannot instantiate unknown modelId "${modelId}".`);
    }

    const uid = this.nextInstanceUid++;
    const objectToWorld = composeTrsMatrix(transform);
    const worldToObject = mat4.inverse(objectToWorld) as Float32Array;
    const prevObjectToWorld = mat4.clone(objectToWorld) as Float32Array;

    const instance: ActiveModelInstance = {
      id: `inst_${uid}`,
      name: customName ?? `${model.name}_${uid}`,
      modelId: model.id,
      visible: true,
      transform,
      objectToWorld,
      worldToObject,
      prevObjectToWorld,
    };

    this.instances = [...this.instances, instance];
    this.sceneDirty = true;
    this.sceneMovedThisFrame = true;
    return this.summarizeInstance(instance, model);
  }

  /**
   * Duplicates an existing model instance with an optional position offset.
   */
  public duplicateInstance(instanceId: string): SceneInstanceSummary | null {
    const source = this.instances.find((inst) => inst.id === instanceId);
    if (!source) {
      return null;
    }
    const nextTransform: TransformTRS = {
      position: [
        source.transform.position[0] + 0.55,
        source.transform.position[1],
        source.transform.position[2],
      ],
      rotationDeg: [...source.transform.rotationDeg],
      scale: [...source.transform.scale],
    };
    return this.instantiateModel(source.modelId, nextTransform, `${source.name}_Copy`);
  }

  /**
   * Updates an instance's transform immutably and marks TLAS for rebuild.
   */
  public updateInstanceTransform(instanceId: string, transform: TransformTRS): void {
    this.instances = this.instances.map((inst) => {
      if (inst.id !== instanceId) {
        return inst;
      }
      const nextWorld = composeTrsMatrix(transform);
      const nextInv = mat4.inverse(nextWorld) as Float32Array;
      return {
        ...inst,
        transform,
        objectToWorld: nextWorld,
        worldToObject: nextInv,
      };
    });
    this.sceneDirty = true;
    this.sceneMovedThisFrame = true;
  }

  public toggleInstanceVisibility(instanceId: string): void {
    this.instances = this.instances.map((inst) =>
      inst.id === instanceId ? { ...inst, visible: !inst.visible } : inst
    );
    this.sceneDirty = true;
    this.sceneMovedThisFrame = true;
  }

  /**
   * Removes an instance; if no other instances reference its model and it is not
   * a built-in preset, automatically frees its GPU arena slices and textures.
   */
  public removeInstance(instanceId: string): void {
    const target = this.instances.find((inst) => inst.id === instanceId);
    if (!target) {
      return;
    }

    this.instances = this.instances.filter((inst) => inst.id !== instanceId);
    const stillReferenced = this.instances.some((inst) => inst.modelId === target.modelId);
    if (!stillReferenced && !target.modelId.startsWith('builtin_')) {
      this.unloadModel(target.modelId);
    }

    this.sceneDirty = true;
    this.sceneMovedThisFrame = true;
  }

  public clearAllInstances(): void {
    const dynamicModelIds = Array.from(this.models.keys()).filter(
      (id) => !id.startsWith('builtin_')
    );
    this.instances = [];
    for (const id of dynamicModelIds) {
      this.unloadModel(id);
    }
    this.sceneDirty = true;
    this.sceneMovedThisFrame = true;
  }

  /**
   * Synchronizes dirty materials, TLAS, InstanceDescriptors, and Emissive Alias
   * Table to GPU before executing frame passes. Returns true if geometry/transforms changed.
   */
  public syncFrameToGpu(): boolean {
    this.materials.syncToGpu();
    const moved = this.sceneMovedThisFrame;
    this.sceneMovedThisFrame = false;

    if (!this.sceneDirty) {
      return moved;
    }

    const tlasInputs: TlasInstanceInput[] = [];
    const batches: DrawBatchInfo[] = [];
    const emissiveTris: WorldEmissiveTriangle[] = [];
    const flattenedDescriptors: {
      inst: ActiveModelInstance;
      prim: UploadedPrimitive;
      slot: number;
    }[] = [];

    let slot = 0;
    for (const inst of this.instances) {
      if (!inst.visible) {
        continue;
      }
      const model = this.models.get(inst.modelId);
      if (!model) {
        continue;
      }

      for (const prim of model.primitives) {
        const worldBounds = transformAabb(prim.localBounds, inst.objectToWorld);
        tlasInputs.push({ instanceSlot: slot, worldBounds });
        batches.push({
          instanceSlot: slot,
          vertexOffset: prim.vertexSlice.offsetElements,
          indexOffset: prim.indexSlice.offsetElements,
          indexCount: prim.triCount * 3,
        });
        flattenedDescriptors.push({ inst, prim, slot });

        if (prim.emissiveLocalPositions && prim.emissiveLocalIndices) {
          const mat = this.materials.getMaterial(prim.materialId);
          if (mat) {
            collectEmissiveWorldTriangles(
              prim.emissiveLocalPositions,
              prim.emissiveLocalIndices,
              inst.objectToWorld,
              mat.emissiveFactor,
              emissiveTris
            );
          }
        }
        slot += 1;
      }
    }

    const requiredSlots = Math.max(1, flattenedDescriptors.length);
    if (requiredSlots > this.instanceCapacity) {
      while (this.instanceCapacity < requiredSlots) {
        this.instanceCapacity *= 2;
      }
      this.instanceBuffer.destroy();
      this.instanceBuffer = this.createInstanceBuffer(this.instanceCapacity);
      this.instanceBufferVersion += 1;
    }

    const staging = new ArrayBuffer(requiredSlots * INSTANCE_DESC_STRIDE_BYTES);
    for (const entry of flattenedDescriptors) {
      writeInstanceDescriptor(staging, entry.slot, {
        objectToWorld: entry.inst.objectToWorld,
        worldToObject: entry.inst.worldToObject,
        prevObjectToWorld: entry.inst.prevObjectToWorld,
        vertexOffset: entry.prim.vertexSlice.offsetElements,
        indexOffset: entry.prim.indexSlice.offsetElements,
        blasRootOffset: entry.prim.blasSlice.offsetElements,
        materialId: entry.prim.materialId,
        triCount: entry.prim.triCount,
        instanceId: entry.slot,
        flags: 1,
        triAccelOffset: entry.prim.triAccelSlice.offsetTriangles,
      });
    }
    this.device.queue.writeBuffer(this.instanceBuffer, 0, staging);

    // Rebuild TLAS and write into [0..MAX_TLAS_NODES) header of unified BvhNodeBuffer
    const tlas = buildTlas(tlasInputs);
    this.device.queue.writeBuffer(this.bvhArena.gpuBuffer, 0, tlas.nodesBuffer);

    // Rebuild Emissive Triangle Alias Table
    this.lights.uploadEmissiveTriangles(emissiveTris);

    this.drawBatches = batches;
    this.sceneDirty = false;
    return true;
  }

  /**
   * Advances each active instance's `prevObjectToWorld` after the frame renders so
   * next frame's G-Buffer velocity accurately reflects per-frame instance motion.
   */
  public commitPreviousTransforms(): void {
    let changed = false;
    this.instances = this.instances.map((inst) => {
      if (matricesEqual(inst.prevObjectToWorld, inst.objectToWorld)) {
        return inst;
      }
      changed = true;
      return {
        ...inst,
        prevObjectToWorld: mat4.clone(inst.objectToWorld) as Float32Array,
      };
    });
    if (changed) {
      this.sceneDirty = true;
    }
  }

  public getModelSummaries(): readonly SceneModelSummary[] {
    return Array.from(this.models.values()).map((m) => this.summarizeModel(m));
  }

  public getInstanceSummaries(): readonly SceneInstanceSummary[] {
    return this.instances
      .map((inst) => {
        const model = this.models.get(inst.modelId);
        return model ? this.summarizeInstance(inst, model) : null;
      })
      .filter((item): item is SceneInstanceSummary => item !== null);
  }

  public getStats(): SceneGpuStats {
    let totalTriangles = 0;
    for (const inst of this.instances) {
      if (!inst.visible) continue;
      const model = this.models.get(inst.modelId);
      if (!model) continue;
      for (const p of model.primitives) {
        totalTriangles += p.triCount;
      }
    }
    return {
      modelCount: this.models.size,
      instanceCount: this.instances.length,
      totalTriangles,
      emissiveTriangles: this.lights.emissiveTriangleCount,
      geometryVramBytes:
        this.vertexArena.allocatedBytes +
        this.indexArena.allocatedBytes +
        this.bvhArena.allocatedBytes,
      textureVramBytes:
        this.textureTiers.getTotalVramBytes() + this.triAccelAtlas.allocatedBytes,
    };
  }

  public getModelBounds(modelId: string): Aabb | null {
    return this.models.get(modelId)?.modelBounds ?? null;
  }

  public destroy(): void {
    this.vertexArena.destroy();
    this.indexArena.destroy();
    this.bvhArena.destroy();
    this.triAccelAtlas.destroy();
    this.textureTiers.destroy();
    this.materials.destroy();
    this.lights.destroy();
    this.instanceBuffer.destroy();
  }

  private unloadModel(modelId: string): void {
    const model = this.models.get(modelId);
    if (!model) {
      return;
    }
    for (const prim of model.primitives) {
      this.vertexArena.free(prim.vertexSlice);
      this.indexArena.free(prim.indexSlice);
      this.bvhArena.free(prim.blasSlice);
      this.triAccelAtlas.free(prim.triAccelSlice);
    }
    for (const matId of model.materialIds) {
      this.materials.free(matId);
    }
    for (const texHandle of model.textureHandles) {
      this.textureTiers.freeTexture(texHandle);
    }
    this.models.delete(modelId);
  }

  private summarizeModel(model: RegisteredModel): SceneModelSummary {
    const triangleCount = model.primitives.reduce((sum, p) => sum + p.triCount, 0);
    return {
      id: model.id,
      name: model.name,
      primitiveCount: model.primitives.length,
      triangleCount,
    };
  }

  private summarizeInstance(
    inst: ActiveModelInstance,
    model: RegisteredModel
  ): SceneInstanceSummary {
    const triangleCount = model.primitives.reduce((sum, p) => sum + p.triCount, 0);
    return {
      id: inst.id,
      name: inst.name,
      modelId: inst.modelId,
      modelName: model.name,
      visible: inst.visible,
      transform: inst.transform,
      triangleCount,
    };
  }

  private createInstanceBuffer(capacity: number): GPUBuffer {
    return this.device.createBuffer({
      label: `GlobalInstanceBuffer[${capacity}]`,
      size: capacity * INSTANCE_DESC_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }
}

/**
 * Composes a column-major `objectToWorld` matrix using `T * Ry * Rx * Rz * S` order.
 */
export function composeTrsMatrix(trs: TransformTRS): Float32Array {
  const m = mat4.identity() as Float32Array;
  mat4.translate(m, trs.position, m);
  mat4.rotateY(m, (trs.rotationDeg[1] * Math.PI) / 180, m);
  mat4.rotateX(m, (trs.rotationDeg[0] * Math.PI) / 180, m);
  mat4.rotateZ(m, (trs.rotationDeg[2] * Math.PI) / 180, m);
  mat4.scale(m, trs.scale, m);
  return m;
}

function matricesEqual(a: Float32Array, b: Float32Array): boolean {
  for (let i = 0; i < 16; i++) {
    if (Math.abs((a[i] ?? 0) - (b[i] ?? 0)) > 1e-6) {
      return false;
    }
  }
  return true;
}

/**
 * Transforms an emissive primitive's local triangles into world space and computes
 * world-space surface area so scaled emissive instances receive accurate NEE weights.
 */
function collectEmissiveWorldTriangles(
  positions: Float32Array,
  indices: Uint32Array,
  worldMat: Float32Array,
  emissiveRad: readonly [number, number, number],
  out: WorldEmissiveTriangle[]
): void {
  const triCount = Math.floor(indices.length / 3);
  const p0 = new Float32Array(3);
  const p1 = new Float32Array(3);
  const p2 = new Float32Array(3);

  for (let t = 0; t < triCount; t++) {
    const i0 = (indices[t * 3] ?? 0) * 3;
    const i1 = (indices[t * 3 + 1] ?? 0) * 3;
    const i2 = (indices[t * 3 + 2] ?? 0) * 3;

    p0[0] = positions[i0] ?? 0;
    p0[1] = positions[i0 + 1] ?? 0;
    p0[2] = positions[i0 + 2] ?? 0;
    p1[0] = positions[i1] ?? 0;
    p1[1] = positions[i1 + 1] ?? 0;
    p1[2] = positions[i1 + 2] ?? 0;
    p2[0] = positions[i2] ?? 0;
    p2[1] = positions[i2 + 1] ?? 0;
    p2[2] = positions[i2 + 2] ?? 0;

    const w0 = vec3.transformMat4(p0, worldMat);
    const w1 = vec3.transformMat4(p1, worldMat);
    const w2 = vec3.transformMat4(p2, worldMat);

    const e1x = (w1[0] ?? 0) - (w0[0] ?? 0);
    const e1y = (w1[1] ?? 0) - (w0[1] ?? 0);
    const e1z = (w1[2] ?? 0) - (w0[2] ?? 0);
    const e2x = (w2[0] ?? 0) - (w0[0] ?? 0);
    const e2y = (w2[1] ?? 0) - (w0[1] ?? 0);
    const e2z = (w2[2] ?? 0) - (w0[2] ?? 0);

    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    const area = 0.5 * Math.hypot(cx, cy, cz);
    if (area <= 1e-8) {
      continue;
    }

    out.push({
      v0x: w0[0] ?? 0,
      v0y: w0[1] ?? 0,
      v0z: w0[2] ?? 0,
      e1x,
      e1y,
      e1z,
      e2x,
      e2y,
      e2z,
      area,
      radR: emissiveRad[0],
      radG: emissiveRad[1],
      radB: emissiveRad[2],
    });
  }
}
