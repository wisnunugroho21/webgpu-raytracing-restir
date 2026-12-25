import type { RenderPassNode } from '../../core/FrameGraph';

/**
 * Provides frequency-tiered shared bind groups (`@group(0)` Frame, `@group(1)` Scene,
 * and ping-pong G-Buffer) to all FrameGraph passes without coupling passes to
 * `PathTracerRenderer` or `GBufferPass`.
 */
export interface BindGroupProvider {
  getFrameBindGroup(): GPUBindGroup;
  getSceneBindGroup(): GPUBindGroup;
  getGBufferBindGroup(pingPong: 0 | 1): GPUBindGroup;
}

/**
 * Dynamic spatial-reuse tuning knobs queried from the renderer each frame.
 */
export interface SpatialReuseConfigProvider {
  getSpatialPassCount(): 1 | 2;
  getSpatialRadiusPx(): number;
  getSpatialTapCount(): number;
}

/**
 * Optional lifecycle hook for FrameGraph passes that own internal GPU buffers
 * (e.g., per-iteration uniform buffers) requiring explicit teardown.
 */
export interface DisposableRenderPassNode extends RenderPassNode {
  destroy(): void;
}

/** Type guard identifying passes that expose a `destroy()` cleanup method. */
export function isDisposablePass(
  pass: RenderPassNode
): pass is DisposableRenderPassNode {
  return typeof (pass as Partial<DisposableRenderPassNode>).destroy === 'function';
}
