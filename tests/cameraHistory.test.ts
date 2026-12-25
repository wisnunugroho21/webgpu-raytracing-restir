import { describe, expect, it } from 'vitest';
import { Camera } from '../src/scene/Camera';

describe('Raster camera history', () => {
  it('retains the actual prior jittered projection and inverse', () => {
    const camera = new Camera();
    const first = camera.buildFrameSnapshot(128, 128, 0, true);
    expect(first.hasPreviousProjection).toBe(false);
    expect(first.viewProj).not.toEqual(first.unjitteredViewProj);
    const second = camera.buildFrameSnapshot(128, 128, 1, true);
    expect(second.hasPreviousProjection).toBe(true);
    expect(second.prevViewProj).toEqual(first.viewProj);
    expect(second.invPrevViewProj).toEqual(first.invViewProj);
    expect(second.prevViewProj).not.toEqual(second.viewProj);
  });
});
