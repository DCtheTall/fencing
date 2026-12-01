export const FOOTWORK = {
  IDLE: 0,
  ADVANCE: 1,
  RETREAT: 2,
  LUNGE: 3,
  RECOVER: 4,
  FLECHE: 5,
} as const;

export const ARM = {
  NEUTRAL: 0,
  EXTEND: 1,
  RETRACT: 2,
} as const;

export const GUARD_LINE = {
  QUARTE: 0,
  SIXTE: 1,
  SEPTIME: 2,
  OCTAVE: 3,
} as const;

export interface FencerInput {
  footwork: number;
  arm: number;
  line: number;
  wristPitch: number;
  wristYaw: number;
}

export class SandboxInputController {
  private keys = new Set<string>();
  public activeLine: number = GUARD_LINE.SIXTE;
  private queuedFootwork: number | null = null;
  private forcedArm: number | null = null;
  public onReset?: () => void;
  public onLineChange?: (line: number) => void;

  public attach(): () => void {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) {
        return;
      }
      if (["Space", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.code)) {
        e.preventDefault();
      }
      this.keys.add(e.code);

      const prevLine = this.activeLine;
      if (e.code === "Digit1") this.activeLine = GUARD_LINE.QUARTE;
      else if (e.code === "Digit2") this.activeLine = GUARD_LINE.SIXTE;
      else if (e.code === "Digit3") this.activeLine = GUARD_LINE.SEPTIME;
      else if (e.code === "Digit4") this.activeLine = GUARD_LINE.OCTAVE;
      else if (e.code === "Tab") {
        e.preventDefault();
        this.activeLine = (this.activeLine + 1) % 4;
      } else if (e.code === "KeyR" && !e.repeat) {
        this.onReset?.();
      }

      if (this.activeLine !== prevLine) {
        this.onLineChange?.(this.activeLine);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      this.keys.delete(e.code);
    };

    const onBlur = () => {
      this.keys.clear();
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }

  public triggerFootworkOnce(cmd: number): void {
    this.queuedFootwork = cmd;
  }

  public setForcedArm(arm: number | null): void {
    this.forcedArm = arm;
  }

  public sample(): FencerInput {
    let footwork: number = FOOTWORK.IDLE;

    if (this.queuedFootwork !== null) {
      footwork = this.queuedFootwork;
      this.queuedFootwork = null;
    } else if (this.keys.has("ShiftLeft") || this.keys.has("ShiftRight")) {
      footwork = FOOTWORK.FLECHE;
    } else if (this.keys.has("Space")) {
      footwork = FOOTWORK.LUNGE;
    } else if (this.keys.has("KeyS") || this.keys.has("ArrowDown")) {
      footwork = FOOTWORK.RECOVER;
    } else {
      const adv = this.keys.has("KeyD") || this.keys.has("ArrowRight");
      const ret = this.keys.has("KeyA") || this.keys.has("ArrowLeft");
      if (adv && !ret) footwork = FOOTWORK.ADVANCE;
      else if (ret && !adv) footwork = FOOTWORK.RETREAT;
    }

    let arm: number = this.forcedArm ?? ARM.NEUTRAL;
    if (this.keys.has("KeyE") || this.keys.has("KeyW") || this.keys.has("ArrowUp")) {
      arm = ARM.EXTEND;
    } else if (this.keys.has("KeyQ")) {
      arm = ARM.RETRACT;
    }

    return {
      footwork,
      arm,
      line: this.activeLine,
      wristPitch: 0,
      wristYaw: 0,
    };
  }
}
