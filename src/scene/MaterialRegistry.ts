import {
  MATERIAL_GPU_STRIDE_BYTES,
  writeMaterialGpu,
  type MaterialGpuInput,
} from '../renderer/GpuStructs';

const INITIAL_MATERIAL_CAPACITY = 256;

/**
 * Manages global MaterialGPU table entries across all loaded glTF/GLB models
 * with free-slot recycling and automatic GPU storage buffer resizing.
 */
export class MaterialRegistry {
  private readonly device: GPUDevice;
  private materials: (MaterialGpuInput | null)[] = [];
  private freeSlots: number[] = [];
  private gpuBuffer: GPUBuffer;
  private capacity = INITIAL_MATERIAL_CAPACITY;
  private dirty = true;
  private version = 1;

  constructor(device: GPUDevice) {
    this.device = device;
    this.gpuBuffer = this.createBuffer(this.capacity);
    // Slot 0: default neutral diffuse material
    this.allocate({
      baseColorFactor: [0.8, 0.8, 0.8, 1.0],
      emissiveFactor: [0, 0, 0],
      metallicFactor: 0.0,
      roughnessFactor: 0.6,
      ior: 1.5,
      alphaCutoff: 0.5,
      flags: 0,
      baseColorTex: null,
      metallicRoughnessTex: null,
      normalTex: null,
      emissiveTex: null,
    });
  }

  public get buffer(): GPUBuffer {
    return this.gpuBuffer;
  }

  public get bufferVersion(): number {
    return this.version;
  }

  public getMaterial(materialId: number): MaterialGpuInput | null {
    return this.materials[materialId] ?? null;
  }

  /**
   * Allocates a new or recycled 64-byte `MaterialGPU` slot and marks the table dirty.
   *
   * @param mat - PBR metallic-roughness parameters and tier-packed texture handles.
   * @returns Global `materialId` stored inside `InstanceDescriptor`.
   */
  public allocate(mat: MaterialGpuInput): number {
    const recycled = this.freeSlots.pop();
    let slot: number;
    if (recycled !== undefined) {
      slot = recycled;
      this.materials[slot] = mat;
    } else {
      slot = this.materials.length;
      this.materials.push(mat);
    }
    this.dirty = true;
    return slot;
  }

  /**
   * Returns a material slot to the free list when a dynamic model is unloaded.
   * Slot 0 is reserved as the engine's default fallback material and is never freed.
   */
  public free(materialId: number): void {
    if (materialId <= 0 || materialId >= this.materials.length) {
      return;
    }
    if (this.materials[materialId] !== null) {
      this.materials[materialId] = null;
      this.freeSlots.push(materialId);
      this.dirty = true;
    }
  }

  /**
   * Uploads dirty material changes to the GPU storage buffer, doubling capacity
   * if needed. Returns `true` when the `GPUBuffer` handle changed so `@group(1)` rebuilds.
   */
  public syncToGpu(): boolean {
    if (!this.dirty) {
      return false;
    }

    const needed = Math.max(1, this.materials.length);
    let bufferRecreated = false;
    if (needed > this.capacity) {
      while (this.capacity < needed) {
        this.capacity *= 2;
      }
      this.gpuBuffer.destroy();
      this.gpuBuffer = this.createBuffer(this.capacity);
      this.version += 1;
      bufferRecreated = true;
    }

    const staging = new ArrayBuffer(needed * MATERIAL_GPU_STRIDE_BYTES);
    for (let i = 0; i < needed; i++) {
      const mat = this.materials[i] ?? this.materials[0]!;
      writeMaterialGpu(staging, i, mat);
    }

    this.device.queue.writeBuffer(this.gpuBuffer, 0, staging);
    this.dirty = false;
    return bufferRecreated;
  }

  public destroy(): void {
    this.gpuBuffer.destroy();
  }

  private createBuffer(capacity: number): GPUBuffer {
    return this.device.createBuffer({
      label: `GlobalMaterialBuffer[${capacity}]`,
      size: capacity * MATERIAL_GPU_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }
}
