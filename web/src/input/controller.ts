import {
  GamepadInputDriver,
  type AimCurveMode,
  type ControllerOrientation,
  type GamepadLiveState,
  type HapticEvent,
  type WeaponMode,
} from "./gamepad";
import {
  ARM,
  FOOTWORK,
  GUARD_LINE,
  STANCE,
  STANCE_DEPTH,
  type FencerInput,
} from "./types";

export { ARM, FOOTWORK, GUARD_LINE, STANCE, STANCE_DEPTH, type FencerInput };

const GUARD_LINE_CYCLE: readonly number[] = [
  GUARD_LINE.PRIME,
  GUARD_LINE.SECONDE,
  GUARD_LINE.TIERCE,
  GUARD_LINE.QUARTE,
  GUARD_LINE.QUINTE,
  GUARD_LINE.SIXTE,
  GUARD_LINE.SEPTIME,
  GUARD_LINE.OCTAVE,
];

/** Ordered from lowest crouch to most upright so Up/Down shift cleanly through tiers. */
const STANCE_ORDER: readonly number[] = [
  STANCE_DEPTH.DUCK,
  STANCE_DEPTH.DEEP,
  STANCE_DEPTH.STANDARD,
  STANCE_DEPTH.HIGH,
];

export class SandboxInputController {
  private keys = new Set<string>();
  public activeLine: number = GUARD_LINE.SIXTE;
  public activeStance: number = STANCE_DEPTH.STANDARD;
  private queuedFootwork: number | null = null;
  private forcedArm: number | null = null;

  // Mouse-torque wrist state (normalized [-1, 1])
  public wristPitch = 0.0;
  public wristYaw = 0.0;
  public mouseSensitivity = 0.0045;
  public pointerLocked = false;
  private mouseExtend = false;
  private mouseRetract = false;
  private gpParryOffsetPitch = 0.0;
  private gpParryOffsetYaw = 0.0;
  private prevGpPitch = 0.0;
  private prevGpYaw = 0.0;
  private mouseMovedThisTick = false;

  // Optional scripted flick / wild-swing demo counters (ticks remaining)
  private flickDemoTicks = 0;
  private wildSwingTicks = 0;

  public onReset?: () => void;
  public onLineChange?: (line: number) => void;
  public onStanceChange?: (stance: number) => void;
  public onPointerLockChange?: (locked: boolean) => void;
  public onAutoParryTrigger?: () => void;
  public onAutoParryCancel?: () => void;

  public readonly gamepad = new GamepadInputDriver();
  public activeSource: "kbm" | "gamepad" = "kbm";

  constructor() {
    this.gamepad.onReset = () => this.onReset?.();
    this.gamepad.onStanceChange = (stance) => {
      this.activeStance = stance;
      this.onStanceChange?.(stance);
    };
    this.gamepad.onAutoParryTrigger = () => this.onAutoParryTrigger?.();
    this.gamepad.onAutoParryCancel = () => this.onAutoParryCancel?.();
  }

  public setWeaponMode(weapon: WeaponMode): void {
    this.gamepad.setWeaponMode(weapon);
    this.activeLine = weapon === "sabre" ? GUARD_LINE.TIERCE : GUARD_LINE.SIXTE;
  }

  public setHandedness(leftHanded: boolean): void {
    this.gamepad.leftHanded = leftHanded;
  }

  public setControllerOrientation(orientation: ControllerOrientation): void {
    this.gamepad.orientation = orientation;
  }

  public setFirstPersonMoveAxis(enabled: boolean): void {
    this.gamepad.firstPersonMoveAxis = enabled;
  }

  public setHapticsEnabled(enabled: boolean): void {
    this.gamepad.hapticsEnabled = enabled;
  }

  public setParryAssistEnabled(enabled: boolean): void {
    this.gamepad.parryAssistEnabled = enabled;
  }

  public setCurveMode(mode: AimCurveMode): void {
    this.gamepad.curveMode = mode;
  }

  public triggerHaptic(event: HapticEvent): void {
    this.gamepad.triggerHaptic(event);
  }

  public pollGamepadLobby(): GamepadLiveState {
    this.gamepad.poll(true);
    return this.gamepad.getLiveState();
  }

  public getGamepadState(): GamepadLiveState {
    return this.gamepad.getLiveState();
  }

  public attach(canvas: HTMLCanvasElement, shouldAllowPointerLock: () => boolean): () => void {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) {
        return;
      }
      if (["Space", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.code)) {
        e.preventDefault();
      }
      this.keys.add(e.code);

      const prevLine = this.activeLine;
      const prevStance = this.activeStance;
      if (e.code === "Digit1") this.activeLine = GUARD_LINE.PRIME;
      else if (e.code === "Digit2") this.activeLine = GUARD_LINE.SECONDE;
      else if (e.code === "Digit3") this.activeLine = GUARD_LINE.TIERCE;
      else if (e.code === "Digit4") this.activeLine = GUARD_LINE.QUARTE;
      else if (e.code === "Digit5") this.activeLine = GUARD_LINE.QUINTE;
      else if (e.code === "Digit6") this.activeLine = GUARD_LINE.SIXTE;
      else if (e.code === "Digit7") this.activeLine = GUARD_LINE.SEPTIME;
      else if (e.code === "Digit8") this.activeLine = GUARD_LINE.OCTAVE;
      else if ((e.code === "ArrowUp" || e.code === "KeyW") && !e.repeat) {
        const idx = STANCE_ORDER.indexOf(this.activeStance);
        if (idx >= 0 && idx < STANCE_ORDER.length - 1) {
          this.activeStance = STANCE_ORDER[idx + 1];
        }
      } else if ((e.code === "ArrowDown" || e.code === "KeyS") && !e.repeat) {
        const idx = STANCE_ORDER.indexOf(this.activeStance);
        if (idx > 0) {
          this.activeStance = STANCE_ORDER[idx - 1];
        }
      } else if (e.code === "Tab") {
        e.preventDefault();
        const idx = GUARD_LINE_CYCLE.indexOf(this.activeLine);
        this.activeLine = GUARD_LINE_CYCLE[(idx + 1) % GUARD_LINE_CYCLE.length];
      } else if (e.code === "KeyE" && !e.repeat) {
        this.onAutoParryTrigger?.();
      } else if (e.code === "KeyC" && !e.repeat) {
        this.centerWrist();
      } else if (e.code === "KeyR" && !e.repeat) {
        this.centerWrist();
        this.onReset?.();
      }

      if (this.activeLine !== prevLine) {
        this.onAutoParryCancel?.();
        this.onLineChange?.(this.activeLine);
      }
      if (this.activeStance !== prevStance) {
        this.onStanceChange?.(this.activeStance);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      this.keys.delete(e.code);
    };

    const onBlur = () => {
      this.keys.clear();
      this.mouseExtend = false;
      this.mouseRetract = false;
    };

    const onCanvasClick = () => {
      if (shouldAllowPointerLock() && document.pointerLockElement !== canvas) {
        canvas.requestPointerLock?.();
      }
    };

    const onPointerLock = () => {
      this.pointerLocked = document.pointerLockElement === canvas;
      if (!this.pointerLocked) {
        this.mouseExtend = false;
        this.mouseRetract = false;
      }
      this.onPointerLockChange?.(this.pointerLocked);
    };

    const onMouseMove = (e: MouseEvent) => {
      if (!this.pointerLocked) return;
      this.wristYaw = clamp(this.wristYaw + e.movementX * this.mouseSensitivity, -1.0, 1.0);
      this.wristPitch = clamp(this.wristPitch - e.movementY * this.mouseSensitivity, -1.0, 1.0);
      if (Math.abs(e.movementX) > 0 || Math.abs(e.movementY) > 0) {
        this.mouseMovedThisTick = true;
      }
    };

    const onMouseDown = (e: MouseEvent) => {
      if (!this.pointerLocked) return;
      if (e.button === 0) this.mouseExtend = true;
      else if (e.button === 2) this.mouseRetract = true;
    };

    const onMouseUp = (e: MouseEvent) => {
      if (e.button === 0) this.mouseExtend = false;
      else if (e.button === 2) this.mouseRetract = false;
    };

    const onContextMenu = (e: MouseEvent) => {
      if (this.pointerLocked) e.preventDefault();
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    canvas.addEventListener("click", onCanvasClick);
    document.addEventListener("pointerlockchange", onPointerLock);
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mousedown", onMouseDown);
    window.addEventListener("mouseup", onMouseUp);
    canvas.addEventListener("contextmenu", onContextMenu);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
      canvas.removeEventListener("click", onCanvasClick);
      document.removeEventListener("pointerlockchange", onPointerLock);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("mouseup", onMouseUp);
      canvas.removeEventListener("contextmenu", onContextMenu);
    };
  }

  public centerWrist(): void {
    this.wristPitch = 0.0;
    this.wristYaw = 0.0;
    this.gpParryOffsetPitch = 0.0;
    this.gpParryOffsetYaw = 0.0;
  }

  public clearParryOffset(): void {
    this.gpParryOffsetPitch = 0.0;
    this.gpParryOffsetYaw = 0.0;
  }

  /**
   * Absorbs physical blade deflection from any parry, beat, bind, or blade contact into the human aim
   * state so holding the mouse or stick still leaves the point where the parry knocked it (no spring-back remise).
   */
  public syncPhysicalBladeDeflection(
    actualPitch: number,
    actualYaw: number,
    bladeLost: number,
    inContactWindow: boolean,
  ): void {
    const movedMouse = this.mouseMovedThisTick;
    this.mouseMovedThisTick = false;
    const err = Math.hypot(actualPitch - this.wristPitch, actualYaw - this.wristYaw);
    const deflected = inContactWindow || bladeLost > 0.01 || (!movedMouse && err > 0.14);
    if (!deflected) return;
    // Strong immediate follow on blade contact/parry; softer follow if blade is held off-line while mouse is still
    const alpha = inContactWindow || bladeLost > 0.01
      ? clamp(Math.max(0.75, bladeLost * 1.4), 0.75, 0.92)
      : 0.35;
    if (this.activeSource === "gamepad" && this.gamepad.getLiveState().connected) {
      const targetOffP = clamp(actualPitch - this.prevGpPitch, -1.2, 1.2);
      const targetOffY = clamp(actualYaw - this.prevGpYaw, -1.2, 1.2);
      this.gpParryOffsetPitch += (targetOffP - this.gpParryOffsetPitch) * alpha;
      this.gpParryOffsetYaw += (targetOffY - this.gpParryOffsetYaw) * alpha;
    } else if (!movedMouse || inContactWindow || bladeLost > 0.01) {
      const effAlpha = movedMouse ? alpha * 0.45 : alpha;
      this.wristPitch = clamp(this.wristPitch + (actualPitch - this.wristPitch) * effAlpha, -1.0, 1.0);
      this.wristYaw = clamp(this.wristYaw + (actualYaw - this.wristYaw) * effAlpha, -1.0, 1.0);
    }
  }

  public triggerFlickDemo(): void {
    this.flickDemoTicks = 28;
    this.wildSwingTicks = 0;
  }

  public triggerWildSwingDemo(): void {
    this.wildSwingTicks = 60;
    this.flickDemoTicks = 0;
  }

  public triggerFootworkOnce(cmd: number): void {
    this.queuedFootwork = cmd;
  }

  public setForcedArm(arm: number | null): void {
    this.forcedArm = arm;
  }

  public sample(): FencerInput {
    const prevLine = this.activeLine;
    const prevStance = this.activeStance;
    const { input: gpInput, hasActivity: gpActive } = this.gamepad.poll(false);

    let footwork: number = FOOTWORK.IDLE;

    if (this.queuedFootwork !== null) {
      footwork = this.queuedFootwork;
      this.queuedFootwork = null;
    } else if (this.keys.has("ShiftLeft") || this.keys.has("ShiftRight")) {
      const ret = this.keys.has("KeyA") || this.keys.has("ArrowLeft");
      footwork = ret ? FOOTWORK.LEAP : FOOTWORK.FLECHE;
    } else if (this.keys.has("KeyQ")) {
      footwork = FOOTWORK.LEAP;
    } else if (this.keys.has("Space")) {
      footwork = FOOTWORK.LUNGE;
    } else {
      const adv = this.keys.has("KeyD") || this.keys.has("ArrowRight");
      const ret = this.keys.has("KeyA") || this.keys.has("ArrowLeft");
      if (adv && !ret) footwork = FOOTWORK.ADVANCE;
      else if (ret && !adv) footwork = FOOTWORK.RETREAT;
    }

    let arm: number = this.forcedArm ?? ARM.NEUTRAL;
    if (this.mouseExtend) {
      arm = ARM.EXTEND;
    } else if (this.mouseRetract) {
      arm = ARM.RETRACT;
    }

    const kbmActive =
      footwork !== FOOTWORK.IDLE ||
      this.mouseExtend ||
      this.mouseRetract ||
      this.pointerLocked ||
      this.keys.size > 0;

    if (gpActive) {
      this.activeSource = "gamepad";
    } else if (kbmActive) {
      this.activeSource = "kbm";
    }

    if (this.activeSource === "gamepad" && this.gamepad.getLiveState().connected) {
      if (gpInput.line !== prevLine) {
        this.activeLine = gpInput.line;
        this.onLineChange?.(this.activeLine);
      }
      if (gpInput.stance !== prevStance) {
        this.activeStance = gpInput.stance;
        this.onStanceChange?.(this.activeStance);
      }
      // Bleed gamepad parry deflection offset only when the player actively moves the stick (plus very slow relaxation)
      const stickMove = Math.hypot(gpInput.wristPitch - this.prevGpPitch, gpInput.wristYaw - this.prevGpYaw);
      this.prevGpPitch = gpInput.wristPitch;
      this.prevGpYaw = gpInput.wristYaw;
      if (Math.abs(this.gpParryOffsetPitch) > 1e-4 || Math.abs(this.gpParryOffsetYaw) > 1e-4) {
        const bleed = clamp(stickMove * 2.2 + 0.004, 0, 0.5);
        this.gpParryOffsetPitch *= 1.0 - bleed;
        this.gpParryOffsetYaw *= 1.0 - bleed;
      }
      const effPitch = clamp(gpInput.wristPitch + this.gpParryOffsetPitch, -1.0, 1.0);
      const effYaw = clamp(gpInput.wristYaw + this.gpParryOffsetYaw, -1.0, 1.0);
      this.wristPitch = effPitch;
      this.wristYaw = effYaw;
      return { ...gpInput, wristPitch: effPitch, wristYaw: effYaw };
    }

    // Keep gamepad synced with KBM line/stance changes
    this.gamepad.setLine(this.activeLine);
    this.gamepad.setStance(this.activeStance);

    let pitch = this.wristPitch;
    let yaw = this.wristYaw;

    // Scripted flick demo: raise tip sharply then snap downward to inspect whip curvature
    if (this.flickDemoTicks > 0) {
      arm = ARM.EXTEND;
      pitch = this.flickDemoTicks > 16 ? 0.9 : -0.9;
      yaw = 0.0;
      this.flickDemoTicks -= 1;
    } else if (this.wildSwingTicks > 0) {
      // Wild flailing demo: rapid full-range swings to inspect CoM destabilization & recovery
      arm = ARM.EXTEND;
      const sign = Math.floor(this.wildSwingTicks / 6) % 2 === 0 ? 1 : -1;
      pitch = sign * 0.95;
      yaw = sign * 0.95;
      this.wildSwingTicks -= 1;
    }

    return {
      footwork,
      arm,
      line: this.activeLine,
      wristPitch: pitch,
      wristYaw: yaw,
      stance: this.activeStance,
    };
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
