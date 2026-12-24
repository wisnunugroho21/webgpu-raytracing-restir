/**
 * Immutable descriptor for a contiguous sub-allocation inside a `BufferArena`.
 * Element offsets are written into `InstanceDescriptor` so WGSL shaders can
 * index directly into global vertex, index, and BVH mega-buffers.
 */
export interface ArenaSlice {
  readonly offsetElements: number;
  readonly countElements: number;
  readonly byteOffset: number;
  readonly byteSize: number;
}

interface FreeBlock {
  offsetElements: number;
  countElements: number;
}

/**
 * Configuration for creating a typed, element-strided `BufferArena`.
 */
export interface BufferArenaOptions {
  readonly label: string;
  readonly strideBytes: number;
  readonly initialCapacityElements: number;
  readonly usage: GPUBufferUsageFlags;
}

/**
 * Free-list sub-allocator over a single growable GPUBuffer.
 * Allows multiple dynamically loaded glTF/GLB models to share one unified
 * storage/vertex/index buffer without exceeding WebGPU binding limits.
 */
export class BufferArena {
  public readonly label: string;
  public readonly strideBytes: number;
  private readonly device: GPUDevice;
  private readonly usage: GPUBufferUsageFlags;

  private buffer: GPUBuffer;
  private capacityElements: number;
  private usedElements = 0;
  private version = 1;
  // Deliberately mutable internal free-list for O(N) coalescing without GC pressure
  private freeBlocks: FreeBlock[] = [];

  constructor(device: GPUDevice, options: BufferArenaOptions) {
    this.device = device;
    this.label = options.label;
    this.strideBytes = options.strideBytes;
    this.capacityElements = Math.max(16, options.initialCapacityElements);
    this.usage =
      options.usage |
      GPUBufferUsage.COPY_DST |
      GPUBufferUsage.COPY_SRC;

    this.buffer = this.createBackingBuffer(this.capacityElements);
    this.freeBlocks = [{ offsetElements: 0, countElements: this.capacityElements }];
  }

  public get gpuBuffer(): GPUBuffer {
    return this.buffer;
  }

  public get bufferVersion(): number {
    return this.version;
  }

  public get totalCapacityElements(): number {
    return this.capacityElements;
  }

  public get allocatedElements(): number {
    return this.usedElements;
  }

  public get allocatedBytes(): number {
    return this.usedElements * this.strideBytes;
  }

  public get capacityBytes(): number {
    return this.capacityElements * this.strideBytes;
  }

  /**
   * Reserves a contiguous slice of `countElements` items, growing the underlying
   * GPU buffer via `copyBufferToBuffer` if no free block can satisfy the request.
   *
   * @param countElements - Number of fixed-stride elements to allocate.
   * @returns Immutable `ArenaSlice` describing both element and byte ranges.
   */
  public allocate(countElements: number): ArenaSlice {
    if (countElements <= 0) {
      throw new Error(`BufferArena(${this.label}): allocation count must be > 0`);
    }

    let blockIndex = this.findFirstFitBlock(countElements);
    if (blockIndex === -1) {
      this.growToFit(countElements);
      blockIndex = this.findFirstFitBlock(countElements);
    }

    const block = this.freeBlocks[blockIndex];
    if (!block) {
      throw new Error(`BufferArena(${this.label}): failed to allocate ${countElements} elements`);
    }

    const offsetElements = block.offsetElements;
    if (block.countElements === countElements) {
      this.freeBlocks.splice(blockIndex, 1);
    } else {
      block.offsetElements += countElements;
      block.countElements -= countElements;
    }

    this.usedElements += countElements;
    return {
      offsetElements,
      countElements,
      byteOffset: offsetElements * this.strideBytes,
      byteSize: countElements * this.strideBytes,
    };
  }

  /**
   * Uploads typed-array data into a previously allocated slice.
   *
   * @param slice - Target slice previously returned by `allocate()`.
   * @param data - CPU typed array whose byte length must not exceed `slice.byteSize`.
   */
  public write(slice: ArenaSlice, data: ArrayBufferView): void {
    if (data.byteLength > slice.byteSize) {
      throw new Error(
        `BufferArena(${this.label}): write overflow (${data.byteLength}B > ${slice.byteSize}B)`
      );
    }
    this.device.queue.writeBuffer(
      this.buffer,
      slice.byteOffset,
      data.buffer,
      data.byteOffset,
      data.byteLength
    );
  }

  /**
   * Releases a slice back to the free list and coalesces adjacent free blocks
   * to prevent fragmentation across repeated runtime model loads/unloads.
   *
   * @param slice - Slice to reclaim.
   */
  public free(slice: ArenaSlice): void {
    if (slice.countElements <= 0) {
      return;
    }

    this.usedElements = Math.max(0, this.usedElements - slice.countElements);
    this.freeBlocks.push({
      offsetElements: slice.offsetElements,
      countElements: slice.countElements,
    });
    this.coalesceFreeBlocks();
  }

  /**
   * Destroys the backing `GPUBuffer` and resets internal bookkeeping.
   */
  public destroy(): void {
    this.buffer.destroy();
    this.freeBlocks = [];
    this.usedElements = 0;
  }

  private findFirstFitBlock(countElements: number): number {
    for (let i = 0; i < this.freeBlocks.length; i++) {
      const block = this.freeBlocks[i];
      if (block && block.countElements >= countElements) {
        return i;
      }
    }
    return -1;
  }

  /**
   * Allocates a larger backing `GPUBuffer`, copies live data on the GPU timeline,
   * destroys the previous buffer, and bumps `version` so `@group(1)` rebuilds.
   */
  private growToFit(neededElements: number): void {
    const oldCapacity = this.capacityElements;
    let newCapacity = Math.max(oldCapacity * 2, oldCapacity + neededElements);
    // Align capacity to 16 elements for clean memory sizing
    newCapacity = Math.ceil(newCapacity / 16) * 16;

    const oldBuffer = this.buffer;
    const newBuffer = this.createBackingBuffer(newCapacity);

    const encoder = this.device.createCommandEncoder({
      label: `${this.label}-GrowCopy`,
    });
    encoder.copyBufferToBuffer(
      oldBuffer,
      0,
      newBuffer,
      0,
      oldCapacity * this.strideBytes
    );
    this.device.queue.submit([encoder.finish()]);
    oldBuffer.destroy();

    this.buffer = newBuffer;
    this.capacityElements = newCapacity;
    this.version += 1;

    this.freeBlocks.push({
      offsetElements: oldCapacity,
      countElements: newCapacity - oldCapacity,
    });
    this.coalesceFreeBlocks();
  }

  private coalesceFreeBlocks(): void {
    if (this.freeBlocks.length <= 1) {
      return;
    }
    this.freeBlocks.sort((a, b) => a.offsetElements - b.offsetElements);

    const merged: FreeBlock[] = [];
    for (const block of this.freeBlocks) {
      const previous = merged[merged.length - 1];
      if (previous && previous.offsetElements + previous.countElements === block.offsetElements) {
        previous.countElements += block.countElements;
      } else {
        merged.push({ ...block });
      }
    }
    this.freeBlocks = merged;
  }

  private createBackingBuffer(capacityElements: number): GPUBuffer {
    return this.device.createBuffer({
      label: `${this.label}[${capacityElements}]`,
      size: capacityElements * this.strideBytes,
      usage: this.usage,
    });
  }
}
