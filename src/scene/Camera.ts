import { mat4, vec3 } from 'wgpu-matrix';

/**
 * Serializable camera pose used to preserve the user's viewpoint across live GPU switches.
 */
export interface CameraState {
  readonly target: readonly [number, number, number];
  readonly yaw: number;
  readonly pitch: number;
  readonly distance: number;
}

/**
 * Immutable per-frame camera matrices uploaded into `FrameUniforms`.
 * Keeping unjittered current and previous `ViewProj` matrices separate from the
 * jittered primary projection guarantees zero sub-pixel jitter bleed into motion vectors.
 */
export interface CameraSnapshot {
  readonly viewProj: Float32Array;
  readonly invViewProj: Float32Array;
  readonly unjitteredViewProj: Float32Array;
  readonly prevViewProj: Float32Array;
  readonly invPrevViewProj: Float32Array;
  readonly position: Float32Array;
  readonly prevPosition: Float32Array;
  readonly forward: Float32Array;
  readonly near: number;
  readonly far: number;
  readonly movedThisFrame: boolean;
}

/** Period of the Halton(2, 3) sub-pixel anti-aliasing jitter sequence. */
const HALTON_SEQUENCE_LENGTH = 16;

/**
 * Evaluates the 1D radical-inverse Halton low-discrepancy sequence in `base`.
 */
function halton(index: number, base: number): number {
  let result = 0;
  let f = 1 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

/**
 * Interactive Orbit + Pan + Zoom + WASD Camera using WebGPU 0..1 clip-space depth.
 * Tracks unjittered current and previous ViewProj matrices for accurate motion vectors.
 */
export class Camera {
  public target = vec3.create(0, 1.0, 0);
  public yaw = 0;
  public pitch = 0.08;
  public distance = 4.6;
  public fovY = (45 * Math.PI) / 180;
  public near = 0.05;
  public far = 200.0;

  private aspect = 16 / 9;
  private prevUnjitteredViewProj = mat4.identity() as Float32Array;
  private prevCameraPosition = vec3.create(0, 1.0, 4.4) as Float32Array;
  private hasPrevMatrix = false;
  private dirty = true;

  public setAspect(width: number, height: number): void {
    const nextAspect = Math.max(0.1, width / Math.max(1, height));
    if (Math.abs(nextAspect - this.aspect) > 1e-5) {
      this.aspect = nextAspect;
      this.dirty = true;
    }
  }

  /** Rotates the orbit camera around `target` while clamping pitch away from gimbal poles. */
  public orbit(deltaX: number, deltaY: number): void {
    const SENSITIVITY = 0.0055;
    this.yaw -= deltaX * SENSITIVITY;
    this.pitch = Math.max(
      -Math.PI * 0.48,
      Math.min(Math.PI * 0.48, this.pitch + deltaY * SENSITIVITY)
    );
    this.dirty = true;
  }

  /** Translates `target` parallel to the camera's image plane, scaled by orbit distance. */
  public pan(deltaX: number, deltaY: number): void {
    const scale = this.distance * 0.0014;
    const forward = this.getForwardVector();
    const worldUp = vec3.create(0, 1, 0);
    const right = vec3.normalize(vec3.cross(forward, worldUp));
    const up = vec3.normalize(vec3.cross(right, forward));

    vec3.addScaled(this.target, right, -deltaX * scale, this.target);
    vec3.addScaled(this.target, up, deltaY * scale, this.target);
    this.dirty = true;
  }

  /** Exponentially adjusts orbit radius so zooming feels uniform near and far. */
  public zoom(deltaWheel: number): void {
    const factor = Math.exp(deltaWheel * 0.0012);
    this.distance = Math.max(0.25, Math.min(80.0, this.distance * factor));
    this.dirty = true;
  }

  /** Moves the camera focus point in local camera basis (WASD / QE navigation). */
  public moveLocal(forwardAmt: number, rightAmt: number, upAmt: number): void {
    const forward = this.getForwardVector();
    const worldUp = vec3.create(0, 1, 0);
    const right = vec3.normalize(vec3.cross(forward, worldUp));
    const speed = Math.max(0.03, this.distance * 0.015);

    vec3.addScaled(this.target, forward, forwardAmt * speed, this.target);
    vec3.addScaled(this.target, right, rightAmt * speed, this.target);
    vec3.addScaled(this.target, worldUp, upAmt * speed, this.target);
    this.dirty = true;
  }

  public resetToCornellView(): void {
    this.target = vec3.create(0, 1.0, 0);
    this.yaw = 0;
    this.pitch = 0.06;
    this.distance = 4.4;
    this.dirty = true;
  }

  /** Captures the current orbit pose so it can be restored after a live GPU switch. */
  public getState(): CameraState {
    return {
      target: [this.target[0] ?? 0, this.target[1] ?? 1, this.target[2] ?? 0],
      yaw: this.yaw,
      pitch: this.pitch,
      distance: this.distance,
    };
  }

  /** Restores a previously captured camera pose and resets motion history cleanly. */
  public restoreState(state: CameraState): void {
    this.target = vec3.create(state.target[0], state.target[1], state.target[2]);
    this.yaw = state.yaw;
    this.pitch = state.pitch;
    this.distance = state.distance;
    this.hasPrevMatrix = false;
    this.dirty = true;
  }

  public frameBounds(
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number
  ): void {
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const radius = Math.max(
      0.2,
      Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5
    );
    this.target = vec3.create(cx, cy, cz);
    this.distance = Math.max(0.8, radius / Math.sin(this.fovY * 0.5) * 1.15);
    this.dirty = true;
  }

  public getPosition(): Float32Array {
    const cosPitch = Math.cos(this.pitch);
    const sinPitch = Math.sin(this.pitch);
    const sinYaw = Math.sin(this.yaw);
    const cosYaw = Math.cos(this.yaw);

    return vec3.create(
      (this.target[0] ?? 0) + this.distance * cosPitch * sinYaw,
      (this.target[1] ?? 0) + this.distance * sinPitch,
      (this.target[2] ?? 0) + this.distance * cosPitch * cosYaw
    ) as Float32Array;
  }

  public getForwardVector(): Float32Array {
    const pos = this.getPosition();
    return vec3.normalize(vec3.subtract(this.target, pos)) as Float32Array;
  }

  /**
   * Computes current-frame jittered/unjittered ViewProj matrices, saves history
   * for the next frame's motion vectors, and reports whether the camera moved
   * (used to reset Progressive Reference Path Tracing accumulation).
   */
  public buildFrameSnapshot(
    width: number,
    height: number,
    frameIndex: number,
    enableSubpixelJitter: boolean
  ): CameraSnapshot {
    this.setAspect(width, height);
    const position = this.getPosition();
    const forward = this.getForwardVector();
    const view = mat4.lookAt(position, this.target, [0, 1, 0]);
    const proj = mat4.perspective(this.fovY, this.aspect, this.near, this.far);
    const unjitteredViewProj = mat4.multiply(proj, view) as Float32Array;

    const jitteredProj = mat4.clone(proj) as Float32Array;
    if (enableSubpixelJitter && width > 0 && height > 0) {
      const sampleIdx = (frameIndex % HALTON_SEQUENCE_LENGTH) + 1;
      const jx = (halton(sampleIdx, 2) - 0.5) * (2.0 / width);
      const jy = (halton(sampleIdx, 3) - 0.5) * (2.0 / height);
      jitteredProj[8] = (jitteredProj[8] ?? 0) + jx;
      jitteredProj[9] = (jitteredProj[9] ?? 0) + jy;
    }

    const viewProj = mat4.multiply(jitteredProj, view) as Float32Array;
    const invViewProj = mat4.inverse(viewProj) as Float32Array;

    const prevViewProj = this.hasPrevMatrix
      ? (mat4.clone(this.prevUnjitteredViewProj) as Float32Array)
      : (mat4.clone(unjitteredViewProj) as Float32Array);
    const invPrevViewProj = mat4.inverse(prevViewProj) as Float32Array;
    const prevPosition = this.hasPrevMatrix
      ? new Float32Array(this.prevCameraPosition)
      : new Float32Array(position);

    const movedThisFrame = this.dirty;
    this.prevUnjitteredViewProj = mat4.clone(unjitteredViewProj) as Float32Array;
    this.prevCameraPosition = new Float32Array(position);
    this.hasPrevMatrix = true;
    this.dirty = false;

    return {
      viewProj,
      invViewProj,
      unjitteredViewProj,
      prevViewProj,
      invPrevViewProj,
      position,
      prevPosition,
      forward,
      near: this.near,
      far: this.far,
      movedThisFrame,
    };
  }
}
