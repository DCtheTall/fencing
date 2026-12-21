export type CameraMode = "side" | "orbit" | "front34" | "shoulder" | "firstPerson";

export class ArenaCamera {
  public mode: CameraMode = "side";
  public orbitYaw = 0.0; // radians around Y (0 = looking from +Z toward -Z)
  public orbitPitch = 0.24;
  public orbitDistance = 4.6;
  public targetX = -2.0;
  public targetY = 1.05;
  public targetZ = 0.0;
  private fpEye: [number, number, number] = [-1.84, 1.56, 0.0];
  private fpTarget: [number, number, number] = [2.0, 1.28, 0.0];
  private fpTargetStage1: [number, number, number] = [2.0, 1.28, 0.0];
  private fpTargetStage2: [number, number, number] = [2.0, 1.28, 0.0];
  private fpInitialized = false;

  private dragging = false;
  private lastX = 0;
  private lastY = 0;

  public attachPointerControls(canvas: HTMLCanvasElement): () => void {
    const onDown = (e: PointerEvent) => {
      if (this.mode !== "orbit" || e.button !== 0) return;
      this.dragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    };

    const onMove = (e: PointerEvent) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.orbitYaw -= dx * 0.008;
      this.orbitPitch = Math.max(-0.15, Math.min(1.25, this.orbitPitch + dy * 0.006));
    };

    const onUp = (e: PointerEvent) => {
      if (!this.dragging) return;
      this.dragging = false;
      if (canvas.hasPointerCapture(e.pointerId)) {
        canvas.releasePointerCapture(e.pointerId);
      }
    };

    const onWheel = (e: WheelEvent) => {
      if (this.mode !== "orbit") return;
      e.preventDefault();
      this.orbitDistance = Math.max(1.8, Math.min(12.0, this.orbitDistance + e.deltaY * 0.004));
    };

    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointercancel", onUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });

    return () => {
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onUp);
      canvas.removeEventListener("wheel", onWheel);
    };
  }

  public setMode(mode: CameraMode): void {
    this.mode = mode;
    if (mode === "side") {
      this.orbitYaw = 0.0;
      this.orbitPitch = 0.18;
      this.orbitDistance = 4.6;
      this.targetY = 1.05;
    } else if (mode === "front34") {
      this.orbitYaw = 0.72;
      this.orbitPitch = 0.24;
      this.orbitDistance = 3.6;
      this.targetY = 1.05;
    } else if (mode === "shoulder") {
      this.orbitYaw = -1.35;
      this.orbitPitch = 0.14;
      this.orbitDistance = 2.05;
      this.targetY = 1.28;
    } else if (mode === "firstPerson") {
      this.orbitYaw = -Math.PI * 0.5;
      this.orbitPitch = 0.0;
      this.orbitDistance = 0.1;
      this.targetY = 1.45;
      this.fpInitialized = false;
    } else {
      this.orbitYaw = 0.42;
      this.orbitPitch = 0.28;
      this.orbitDistance = 3.8;
      this.targetY = 1.05;
    }
  }

  public track(focusX: number): void {
    this.targetX += (focusX - this.targetX) * 0.12;
  }

  /**
   * Positions the first-person camera just forward of P1's mask visor looking gently toward the
   * midpoint between both fencers' blade fortes. Uses a 3-stage cascaded exponential low-pass
   * filter (mathematically guaranteed 0% overshoot / zero oscillation, C^2 smooth jerk) so
   * sudden accelerations and infighting never cause wobble or jitter.
   */
  public updateFirstPerson(
    eye: [number, number, number],
    target: [number, number, number],
    dtSec: number = 1 / 60,
    slowReturn: boolean = false,
    snapNow: boolean = false,
  ): void {
    const dt = Math.min(0.05, Math.max(1 / 240, dtSec));
    const eyeDx = eye[0] - this.fpEye[0];
    const eyeDy = eye[1] - this.fpEye[1];
    const eyeDz = eye[2] - this.fpEye[2];
    const eyeJump = Math.hypot(eyeDx, eyeDy, eyeDz);

    // Snap both eye and gaze cleanly on initial mode entry OR instant en-garde teleport after a touch
    // so the head snaps into en-garde view on the exact same frame as the reposition (zero disorientation).
    if (!this.fpInitialized || snapNow || eyeJump > 0.8) {
      this.fpEye = [eye[0], eye[1], eye[2]];
      this.fpTarget = [target[0], target[1], target[2]];
      this.fpTargetStage1 = [target[0], target[1], target[2]];
      this.fpTargetStage2 = [target[0], target[1], target[2]];
      this.fpInitialized = true;
      return;
    }

    // Lock eye position directly to P1's visor (already spring-smoothed by sim-core's head_y_spring)
    // so advancing/lunging/flèching never causes the camera to lag backward into P1's head/collar.
    this.fpEye[0] = eye[0];
    this.fpEye[1] = eye[1];
    this.fpEye[2] = eye[2];

    // 3-stage cascaded 1st-order low-pass filter: C^2 smooth (bounded jerk) with strictly monotonic
    // step response (0% overshoot, zero oscillation/wobble). Uses a gentler turn rate when returning
    // to en-garde after a touch.
    const k1 = slowReturn ? 1.5 : 3.4;
    const k2 = slowReturn ? 1.5 : 3.4;
    const k3 = slowReturn ? 1.8 : 4.2;
    const a1 = 1.0 - Math.exp(-k1 * dt);
    const a2 = 1.0 - Math.exp(-k2 * dt);
    const a3 = 1.0 - Math.exp(-k3 * dt);

    for (let i = 0; i < 3; i++) {
      this.fpTargetStage1[i] += (target[i] - this.fpTargetStage1[i]) * a1;
      this.fpTargetStage2[i] += (this.fpTargetStage1[i] - this.fpTargetStage2[i]) * a2;
      this.fpTarget[i] += (this.fpTargetStage2[i] - this.fpTarget[i]) * a3;
    }
  }

  public getEyePos(): [number, number, number] {
    if (this.mode === "firstPerson") {
      return [this.fpEye[0], this.fpEye[1], this.fpEye[2]];
    }
    const yaw = this.orbitYaw;
    const pitch = this.orbitPitch;
    const dist = this.orbitDistance;
    const cp = Math.cos(pitch);
    return [
      this.targetX + Math.sin(yaw) * cp * dist,
      this.targetY + Math.sin(pitch) * dist,
      this.targetZ + Math.cos(yaw) * cp * dist,
    ];
  }

  public computeViewProj(aspect: number): Float32Array {
    if (this.mode === "firstPerson") {
      const view = lookAt(this.fpEye, this.fpTarget, [0, 1, 0]);
      const proj = perspectiveWebGPU((64 * Math.PI) / 180, aspect, 0.06, 60.0);
      return mulMat4(proj, view);
    }
    const eye = this.getEyePos();
    const view = lookAt(eye, [this.targetX, this.targetY, this.targetZ], [0, 1, 0]);
    const proj = perspectiveWebGPU((42 * Math.PI) / 180, aspect, 0.02, 60.0);
    return mulMat4(proj, view);
  }
}

function lookAt(eye: [number, number, number], target: [number, number, number], up: [number, number, number]): Float32Array {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  const zLen = Math.hypot(zx, zy, zz) || 1;
  zx /= zLen;
  zy /= zLen;
  zz /= zLen;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xLen = Math.hypot(xx, xy, xz) || 1;
  xx /= xLen;
  xy /= xLen;
  xz /= xLen;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

/** Right-handed perspective matrix mapping NDC z to WebGPU's [0, 1] range. */
function perspectiveWebGPU(fovy: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / Math.max(aspect, 0.01);
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
  return out;
}

function mulMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}
