/**
 * Per-pass GPU execution duration decoded from hardware timestamp queries.
 */
export interface PassTimingSample {
  readonly name: string;
  readonly durationMs: number;
}

/** Upper bound on profiled render/compute passes per frame (2 timestamps each). */
const MAX_PROFILE_PASSES = 16;
/** Triple-buffered readback ring avoids stalling while waiting for in-flight GPU frames. */
const RING_BUFFER_SLOTS = 3;

interface ReadbackSlot {
  readonly buffer: GPUBuffer;
  pendingPasses: readonly string[];
  state: 'idle' | 'submitted' | 'mapping';
}

/**
 * Ring-buffered GPU timestamp profiler using WebGPU `timestamp-query`.
 * Never stalls requestAnimationFrame: completed slots are read back
 * asynchronously while subsequent frames record into the next ring slot.
 */
export class GpuProfiler {
  private readonly enabled: boolean;
  private readonly querySet: GPUQuerySet | null;
  private readonly resolveBuffer: GPUBuffer | null;
  private readonly readbackSlots: readonly ReadbackSlot[];

  private currentSlotIndex = 0;
  private recordedPasses: string[] = [];
  private latestTimings: readonly PassTimingSample[] = [];
  private smoothedTotalMs = 0;

  constructor(device: GPUDevice, hasTimestampQuery: boolean) {
    this.enabled = hasTimestampQuery;

    if (!this.enabled) {
      this.querySet = null;
      this.resolveBuffer = null;
      this.readbackSlots = [];
      return;
    }

    const queryCount = MAX_PROFILE_PASSES * 2;
    const byteSize = queryCount * BigUint64Array.BYTES_PER_ELEMENT;

    this.querySet = device.createQuerySet({
      label: 'FrameProfiler-QuerySet',
      type: 'timestamp',
      count: queryCount,
    });

    this.resolveBuffer = device.createBuffer({
      label: 'FrameProfiler-ResolveBuffer',
      size: byteSize,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });

    const slots: ReadbackSlot[] = [];
    for (let i = 0; i < RING_BUFFER_SLOTS; i++) {
      slots.push({
        buffer: device.createBuffer({
          label: `FrameProfiler-Readback-${i}`,
          size: byteSize,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
        pendingPasses: [],
        state: 'idle',
      });
    }
    this.readbackSlots = slots;
  }

  public get isSupported(): boolean {
    return this.enabled;
  }

  public get passTimings(): readonly PassTimingSample[] {
    return this.latestTimings;
  }

  public get totalGpuMs(): number {
    return this.smoothedTotalMs;
  }

  /**
   * Resets per-frame pass recording before passes begin encoding timestamp writes.
   */
  public beginFrame(): void {
    this.recordedPasses = [];
  }

  /**
   * Allocates a begin/end timestamp pair for a render or compute pass descriptor.
   * Returns `undefined` when `timestamp-query` is unsupported or the active ring
   * slot is still mapped, ensuring profiling never blocks rendering.
   *
   * @param passName - Display name shown in the UI profiler breakdown.
   */
  public getPassTimestampWrites(
    passName: string
  ): GPUComputePassTimestampWrites | GPURenderPassTimestampWrites | undefined {
    if (!this.enabled || !this.querySet) {
      return undefined;
    }
    const slot = this.readbackSlots[this.currentSlotIndex];
    if (!slot || slot.state !== 'idle') {
      return undefined;
    }
    const passIndex = this.recordedPasses.length;
    if (passIndex >= MAX_PROFILE_PASSES) {
      return undefined;
    }

    this.recordedPasses.push(passName);
    return {
      querySet: this.querySet,
      beginningOfPassWriteIndex: passIndex * 2,
      endOfPassWriteIndex: passIndex * 2 + 1,
    };
  }

  /**
   * Resolves timestamps recorded in this frame into the active ring slot's
   * `MAP_READ` staging buffer before submitting the command buffer.
   */
  public resolveFrame(encoder: GPUCommandEncoder): void {
    if (!this.enabled || !this.querySet || !this.resolveBuffer) {
      return;
    }
    if (this.recordedPasses.length === 0) {
      return;
    }
    const slot = this.readbackSlots[this.currentSlotIndex];
    if (!slot || slot.state !== 'idle') {
      return;
    }

    const queryCount = this.recordedPasses.length * 2;
    const byteLength = queryCount * BigUint64Array.BYTES_PER_ELEMENT;

    encoder.resolveQuerySet(this.querySet, 0, queryCount, this.resolveBuffer, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer, 0, slot.buffer, 0, byteLength);
    slot.pendingPasses = [...this.recordedPasses];
    slot.state = 'submitted';
  }

  /**
   * Triggers asynchronous `mapAsync` readback after `device.queue.submit()`
   * without stalling the render loop, converting nanosecond deltas to milliseconds
   * with exponential smoothing on total GPU time.
   */
  public pollReadbacks(): void {
    if (!this.enabled) {
      return;
    }

    const activeSlot = this.readbackSlots[this.currentSlotIndex];
    if (activeSlot && activeSlot.state === 'submitted') {
      activeSlot.state = 'mapping';
      const passes = activeSlot.pendingPasses;
      void activeSlot.buffer
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          const mappedRange = activeSlot.buffer.getMappedRange();
          const timestamps = new BigUint64Array(mappedRange);
          const samples: PassTimingSample[] = [];
          let totalMs = 0;

          for (let i = 0; i < passes.length; i++) {
            const startNs = timestamps[i * 2] ?? 0n;
            const endNs = timestamps[i * 2 + 1] ?? startNs;
            const durationMs =
              endNs >= startNs ? Number(endNs - startNs) / 1_000_000 : 0;
            samples.push({ name: passes[i] ?? `Pass ${i}`, durationMs });
            totalMs += durationMs;
          }

          activeSlot.buffer.unmap();
          activeSlot.state = 'idle';
          this.latestTimings = samples;
          this.smoothedTotalMs =
            this.smoothedTotalMs === 0
              ? totalMs
              : this.smoothedTotalMs * 0.85 + totalMs * 0.15;
        })
        .catch(() => {
          activeSlot.state = 'idle';
        });
    }

    this.currentSlotIndex = (this.currentSlotIndex + 1) % RING_BUFFER_SLOTS;
  }

  /**
   * Releases the GPUQuerySet and all ring-buffered staging buffers.
   */
  public destroy(): void {
    this.querySet?.destroy();
    this.resolveBuffer?.destroy();
    for (const slot of this.readbackSlots) {
      slot.buffer.destroy();
    }
  }
}
