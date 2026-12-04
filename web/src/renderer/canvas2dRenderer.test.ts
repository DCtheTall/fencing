import { describe, expect, it } from "vitest";
import { ArenaCamera } from "./camera";
import {
  computeBladeSegmentAffine2D,
  computeGuardHandleAffine2D,
  extractFencerRigs,
  projectPoint3D,
} from "./canvas2dRenderer";

describe("Canvas2DRenderer 2D rig & affine math", () => {
  it("extracts 13 body segments, guard, N blade segments, and extra guard for 4- and 10-segment rigs", () => {
    for (const segs of [4, 10]) {
      const perFencer = 16 + segs;
      const totalBones = perFencer * 2 + 2; // includes extra guard bones (Épée/Sabre)
      const buf = new Float32Array(totalBones * 8);
      for (let i = 0; i < totalBones; i++) {
        buf[i * 8 + 0] = i * 0.1;
        buf[i * 8 + 1] = 1.0;
        buf[i * 8 + 2] = 0.0;
        buf[i * 8 + 3] = 0.05;
        buf[i * 8 + 4] = i * 0.1 + 0.2;
        buf[i * 8 + 5] = 1.1;
        buf[i * 8 + 6] = 0.0;
        buf[i * 8 + 7] = i < perFencer ? 0.0 : 10.0;
      }

      const rigs = extractFencerRigs(buf, totalBones, segs);
      expect(rigs).not.toBeNull();
      const [p1, p2] = rigs!;
      expect(p1.team).toBe(0);
      expect(p1.facing).toBe(1);
      expect(p2.team).toBe(1);
      expect(p2.facing).toBe(-1);
      expect(p1.bladeSegments.length).toBe(segs);
      expect(p2.bladeSegments.length).toBe(segs);
      expect(p1.extraGuard).not.toBeNull();
      expect(p2.extraGuard).not.toBeNull();
      expect(p1.body.mask.ax).toBeCloseTo(0.2, 5);
      expect(p1.body.sword_forearm.ax).toBeCloseTo(1.2, 5);
    }
  });

  it("computes foreshortened 2D affine transforms for guard/handle and elastic blade segments", () => {
    const cam = new ArenaCamera();
    cam.setMode("side");
    const vp = cam.computeViewProj(16 / 9);

    const g0 = projectPoint3D(vp, -1.0, 1.15, 0.0, 1280, 720);
    const gInPlane = projectPoint3D(vp, -0.8, 1.25, 0.0, 1280, 720);
    const gOutOfPlane = projectPoint3D(vp, -0.92, 1.15, 0.35, 1280, 720);
    expect(g0.visible && gInPlane.visible && gOutOfPlane.visible).toBe(true);

    const inPlane = computeGuardHandleAffine2D(g0, gInPlane, { x: 0.2, y: 0.1, z: 0.0 }, 160, 1);
    const outPlane = computeGuardHandleAffine2D(g0, gOutOfPlane, { x: 0.08, y: 0.0, z: 0.35 }, 160, 1);
    expect(inPlane.foreshorten).toBeCloseTo(1.0, 4);
    expect(outPlane.foreshorten).toBeLessThan(0.6);
    expect(outPlane.foreshorten).toBeGreaterThanOrEqual(0.38);

    const seg = computeBladeSegmentAffine2D(g0, gInPlane, 0.008, 160);
    expect(seg.lengthPx).toBeGreaterThan(10);
    expect(seg.halfWidthPx).toBeGreaterThan(1.0);
    expect(Number.isFinite(seg.affine.a) && Number.isFinite(seg.affine.d)).toBe(true);
  });
});
