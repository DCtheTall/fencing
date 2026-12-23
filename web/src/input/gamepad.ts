/**
 * Competitive W3C Gamepad API Driver for live human-vs-bot fencing.
 *
 * Implements the finalized Option A zero-thumb-lift layout with:
 * - Direct absolute blade-stick aim/torque + dual-zone precision/flick curve
 * - Full left-handed controller mirroring tied to fencer handedness
 * - Weapon-smart 8-line guard cluster + quick-parry bumper tap / alt-line hold shift
 * - Crisp digital micro-step / v7 gather-brake pulses on D-Pad Left/Right (LH: X/B)
 * - v7 Balestra & Reprise compatibility on the Lunge bumper
 * - Toggleable dual-rumble haptic feedback
 */

import { ARM, FOOTWORK, GUARD_LINE, STANCE, type FencerInput } from "./types";

export type WeaponMode = "epee" | "foil" | "sabre";
export type AimCurveMode = "balanced" | "precision";
export type ControllerOrientation = "standard" | "mirrored" | "auto";
export type HapticEvent = "clash" | "parry" | "touch" | "plant" | "onTarget";
export type GuardSlot = "top" | "inside" | "outside" | "bottom";

export interface GamepadLiveState {
  connected: boolean;
  name: string;
  active: boolean;
  mirrored: boolean;
  curveMode: AimCurveMode;
  hapticsEnabled: boolean;
  angleLocked: boolean;
  moveX: number;
  wristYaw: number;
  wristPitch: number;
  extendActive: boolean;
  retractActive: boolean;
  lungeActive: boolean;
  parryShiftActive: boolean;
  flecheActive: boolean;
  leapActive: boolean;
  microStepDir: -1 | 0 | 1;
  activeLine: number;
  activeStance: number;
}

const MOVE_DEADZONE = 0.18;
const AIM_DEADZONE = 0.10;
const TRIGGER_THRESHOLD = 0.25;
const FLECHE_FORWARD_THRESHOLD = 0.65;
const LEAP_BACK_THRESHOLD = 0.55;
const QUICK_PARRY_MAX_MS = 180;
const DUCK_HOLD_MS = 250;
const MICRO_STEP_PULSE_TICKS = 3; // ~50 ms at 60 Hz -> hold_t < 0.35 (v7 agile/gather gear)

const STANCE_ORDER: readonly number[] = [
  STANCE.DUCK,
  STANCE.DEEP,
  STANCE.STANDARD,
  STANCE.HIGH,
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Dual-zone radial response curve for direct absolute blade-stick aim & wrist torque.
 * - Inner zone (`u <= knee`): cubic precision blend for fine hand/foot sniping.
 * - Outer zone (`u > knee`): steep ramp to `1.0` for maximum PD wrist torque, binds, and 2-frame flicks.
 */
export function applyRadialCurve(
  rawX: number,
  rawY: number,
  mode: AimCurveMode,
): { yaw: number; pitch: number } {
  const r = Math.hypot(rawX, rawY);
  if (r <= AIM_DEADZONE) {
    return { yaw: 0, pitch: 0 };
  }
  const u = clamp((r - AIM_DEADZONE) / (1.0 - AIM_DEADZONE), 0, 1);
  const knee = mode === "precision" ? 0.70 : 0.55;
  let mag: number;
  if (u <= knee) {
    const t = u / knee;
    const kneeOut = mode === "precision" ? 0.42 : 0.48;
    mag = kneeOut * (0.40 * t + 0.60 * t * t * t);
  } else {
    const kneeOut = mode === "precision" ? 0.42 : 0.48;
    const t = (u - knee) / (1.0 - knee);
    mag = kneeOut + (1.0 - kneeOut) * (t * (0.65 + 0.35 * t));
  }
  const scale = mag / r;
  return {
    yaw: clamp(rawX * scale, -1, 1),
    // Stick up is negative Y in Gamepad API -> positive wristPitch (tip up)
    pitch: clamp(-rawY * scale, -1, 1),
  };
}

/** Weapon-smart 8-line FIE guard resolver for the 4 spatial slots + Shift modifier. */
export function resolveGuardLine(
  slot: GuardSlot,
  weapon: WeaponMode,
  shifted: boolean,
): number {
  if (weapon === "sabre") {
    if (!shifted) {
      switch (slot) {
        case "top": return GUARD_LINE.QUINTE;
        case "inside": return GUARD_LINE.QUARTE;
        case "outside": return GUARD_LINE.TIERCE;
        case "bottom": return GUARD_LINE.SECONDE;
      }
    }
    switch (slot) {
      case "top": return GUARD_LINE.SIXTE;
      case "inside": return GUARD_LINE.PRIME;
      case "outside": return GUARD_LINE.OCTAVE;
      case "bottom": return GUARD_LINE.SEPTIME;
    }
  }
  // Épée & Foil
  if (!shifted) {
    switch (slot) {
      case "top": return GUARD_LINE.SIXTE;
      case "inside": return GUARD_LINE.QUARTE;
      case "outside": return GUARD_LINE.OCTAVE;
      case "bottom": return GUARD_LINE.SEPTIME;
    }
  }
  switch (slot) {
    case "top": return GUARD_LINE.QUINTE;
    case "inside": return GUARD_LINE.PRIME;
    case "outside": return GUARD_LINE.TIERCE;
    case "bottom": return GUARD_LINE.SECONDE;
  }
}

function btnPressed(gp: Gamepad, idx: number): boolean {
  const b = gp.buttons[idx];
  return b ? b.pressed || b.value > 0.5 : false;
}

function btnValue(gp: Gamepad, idx: number): number {
  const b = gp.buttons[idx];
  return b ? b.value : 0;
}

export class GamepadInputDriver {
  public weaponMode: WeaponMode = "epee";
  public leftHanded = false;
  public orientation: ControllerOrientation = "standard";
  public firstPersonMoveAxis = false;
  public hapticsEnabled = true;
  public parryAssistEnabled = true;
  public curveMode: AimCurveMode = "balanced";

  public onReset?: () => void;
  public onStartBout?: () => void;
  public onStanceChange?: (stance: number) => void;
  public onCurveChange?: (mode: AimCurveMode) => void;
  public onAutoParryTrigger?: () => void;
  public onAutoParryCancel?: () => void;

  private activePadIndex: number | null = null;
  private activePadName = "";
  private activeLine: number = GUARD_LINE.SIXTE;
  private activeStance: number = STANCE.STANDARD;

  // Edge / timing state
  private prevShift = false;
  private shiftDownAt = 0;
  private shiftUsedWithLine = false;

  private prevStanceUp = false;
  private prevStanceDown = false;
  private stanceDownAt = 0;
  private stanceDownDucked = false;

  private prevMicroRight = false;
  private prevMicroLeft = false;
  private microPulseTicks = 0;
  private microPulseDir: -1 | 0 | 1 = 0;

  private prevStart = false;
  private prevSelect = false;
  private prevAngleLockBtn = false;
  private angleLocked = false;
  private lockedYaw = 0;
  private lockedPitch = 0;

  private lastHapticAt = 0;
  private lastLiveState: GamepadLiveState;

  constructor() {
    this.lastLiveState = this.makeIdleState();
    window.addEventListener("gamepadconnected", this.handleConnected);
    window.addEventListener("gamepaddisconnected", this.handleDisconnected);
  }

  private makeIdleState(): GamepadLiveState {
    return {
      connected: false,
      name: "",
      active: false,
      mirrored: this.isMirrored(),
      curveMode: this.curveMode,
      hapticsEnabled: this.hapticsEnabled,
      angleLocked: this.angleLocked,
      moveX: 0,
      wristYaw: 0,
      wristPitch: 0,
      extendActive: false,
      retractActive: false,
      lungeActive: false,
      parryShiftActive: false,
      flecheActive: false,
      leapActive: false,
      microStepDir: 0,
      activeLine: this.activeLine,
      activeStance: this.activeStance,
    };
  }

  public isMirrored(): boolean {
    if (this.orientation === "mirrored") return true;
    if (this.orientation === "auto") return this.leftHanded;
    return false;
  }

  public setWeaponMode(weapon: WeaponMode): void {
    this.weaponMode = weapon;
    this.activeLine = weapon === "sabre" ? GUARD_LINE.TIERCE : GUARD_LINE.SIXTE;
  }

  public setLine(line: number): void {
    this.activeLine = line;
  }

  public setStance(stance: number): void {
    this.activeStance = stance;
  }

  public getLiveState(): GamepadLiveState {
    return this.lastLiveState;
  }

  private handleConnected = (e: GamepadEvent): void => {
    this.activePadIndex = e.gamepad.index;
    this.activePadName = this.cleanPadName(e.gamepad.id);
  };

  private handleDisconnected = (e: GamepadEvent): void => {
    if (this.activePadIndex === e.gamepad.index) {
      this.activePadIndex = null;
      this.activePadName = "";
    }
  };

  private cleanPadName(id: string): string {
    const trimmed = id.replace(/\s*\([^)]*Vendor:[^)]*\)/gi, "").trim();
    return trimmed.length > 36 ? `${trimmed.slice(0, 35)}…` : trimmed || "Standard Gamepad";
  }

  private getActiveGamepad(): Gamepad | null {
    if (typeof navigator === "undefined" || typeof navigator.getGamepads !== "function") {
      return null;
    }
    const pads = navigator.getGamepads();
    if (this.activePadIndex !== null && pads[this.activePadIndex]) {
      return pads[this.activePadIndex];
    }
    for (let i = 0; i < pads.length; i++) {
      const p = pads[i];
      if (p && p.connected) {
        this.activePadIndex = p.index;
        this.activePadName = this.cleanPadName(p.id);
        return p;
      }
    }
    return null;
  }

  /**
   * Polls the connected gamepad at 60 Hz.
   * Returns `{ input, hasActivity }` where `hasActivity` is true whenever any stick/button is pressed
   * so the parent controller can seamlessly auto-switch between gamepad and keyboard/mouse.
   */
  public poll(inLobby: boolean = false): { input: FencerInput; hasActivity: boolean } {
    const gp = this.getActiveGamepad();
    const mirrored = this.isMirrored();
    if (!gp) {
      this.lastLiveState = this.makeIdleState();
      return {
        input: {
          footwork: FOOTWORK.IDLE,
          arm: ARM.NEUTRAL,
          line: this.activeLine,
          wristPitch: 0,
          wristYaw: 0,
          stance: this.activeStance,
        },
        hasActivity: false,
      };
    }

    const now = performance.now();
    const axes = gp.axes;

    // 1. Sticks (mirrored symmetrically when mirrored; Up/Down for Advance/Retreat in 1st-person, Left/Right in 3P)
    const rawMoveX = this.firstPersonMoveAxis
      ? -(mirrored ? (axes[3] ?? 0) : (axes[1] ?? 0))
      : mirrored
        ? (axes[2] ?? 0)
        : (axes[0] ?? 0);
    const rawAimX = mirrored ? (axes[0] ?? 0) : (axes[2] ?? 0);
    const rawAimY = mirrored ? (axes[1] ?? 0) : (axes[3] ?? 0);

    const moveX = Math.abs(rawMoveX) > MOVE_DEADZONE ? rawMoveX : 0;
    const rawCurve = applyRadialCurve(rawAimX, rawAimY, this.curveMode);
    // Align yaw with fencer handedness so pushing stick right always moves tip screen-right (down-piste view)
    const orientedYaw = this.leftHanded ? -rawCurve.yaw : rawCurve.yaw;

    // Blade-stick click = optional Hold-Angle Lock
    const angleLockBtn = btnPressed(gp, mirrored ? 10 : 11);
    if (angleLockBtn && !this.prevAngleLockBtn) {
      if (this.angleLocked) {
        this.angleLocked = false;
      } else if (Math.hypot(orientedYaw, rawCurve.pitch) > 0.08) {
        this.angleLocked = true;
        this.lockedYaw = orientedYaw;
        this.lockedPitch = rawCurve.pitch;
      }
    }
    this.prevAngleLockBtn = angleLockBtn;

    let wristYaw = orientedYaw;
    let wristPitch = rawCurve.pitch;
    if (this.angleLocked) {
      // Strong fresh stick deflection breaks angle lock automatically
      if (Math.hypot(orientedYaw, rawCurve.pitch) > 0.65) {
        this.angleLocked = false;
      } else {
        wristYaw = this.lockedYaw;
        wristPitch = this.lockedPitch;
      }
    }

    // 2. Shoulders & Triggers (Option A, mirrored for LH)
    const extendVal = btnValue(gp, mirrored ? 6 : 7);
    const retractVal = btnValue(gp, mirrored ? 7 : 6);
    const lungeBtn = btnPressed(gp, mirrored ? 4 : 5);
    const shiftBtn = btnPressed(gp, mirrored ? 5 : 4);
    const moveClickBtn = btnPressed(gp, mirrored ? 11 : 10);

    const extendActive = extendVal > TRIGGER_THRESHOLD;
    const retractActive = retractVal > TRIGGER_THRESHOLD;

    // 3. Guard Line Cluster (RH: Face Y/X/B/A; LH: D-Pad Up/Right/Left/Down)
    const lineTop = btnPressed(gp, mirrored ? 12 : 3);
    const lineInside = btnPressed(gp, mirrored ? 15 : 2);
    const lineOutside = btnPressed(gp, mirrored ? 14 : 1);
    const lineBottom = btnPressed(gp, mirrored ? 13 : 0);

    let pressedSlot: GuardSlot | null = null;
    if (lineTop) pressedSlot = "top";
    else if (lineInside) pressedSlot = "inside";
    else if (lineOutside) pressedSlot = "outside";
    else if (lineBottom) pressedSlot = "bottom";

    // Shift bumper: Hold + Line Button = alt lines 5-8;
    // Tap = Line-Locked Auto-Parry (when parryAssistEnabled), or Quick Parry toggle when off
    if (shiftBtn && !this.prevShift) {
      this.shiftDownAt = now;
      this.shiftUsedWithLine = false;
      if (this.parryAssistEnabled && !inLobby) {
        this.onAutoParryTrigger?.();
      }
    }
    if (pressedSlot !== null) {
      if (shiftBtn) this.shiftUsedWithLine = true;
      this.onAutoParryCancel?.();
      this.activeLine = resolveGuardLine(pressedSlot, this.weaponMode, shiftBtn);
    }
    if (!shiftBtn && this.prevShift) {
      const heldMs = now - this.shiftDownAt;
      if (!this.parryAssistEnabled && !this.shiftUsedWithLine && heldMs <= QUICK_PARRY_MAX_MS) {
        // Zero-thumb-lift Quick Parry toggle between primary high-line pair
        if (this.weaponMode === "sabre") {
          this.activeLine =
            this.activeLine === GUARD_LINE.QUINTE ? GUARD_LINE.TIERCE : GUARD_LINE.QUINTE;
        } else {
          this.activeLine =
            this.activeLine === GUARD_LINE.QUARTE ? GUARD_LINE.SIXTE : GUARD_LINE.QUARTE;
        }
      }
    }
    this.prevShift = shiftBtn;

    // 4. Stance Depth (RH: D-Pad Up/Down; LH: Face Y/A)
    const stanceUpBtn = btnPressed(gp, mirrored ? 3 : 12);
    const stanceDownBtn = btnPressed(gp, mirrored ? 0 : 13);

    if (stanceUpBtn && !this.prevStanceUp) {
      this.stepStance(1);
    }
    if (stanceDownBtn && !this.prevStanceDown) {
      this.stanceDownAt = now;
      this.stanceDownDucked = false;
      this.stepStance(-1);
    } else if (stanceDownBtn && !this.stanceDownDucked && now - this.stanceDownAt >= DUCK_HOLD_MS) {
      this.stanceDownDucked = true;
      if (this.activeStance !== STANCE.DUCK) {
        this.activeStance = STANCE.DUCK;
        this.onStanceChange?.(this.activeStance);
      }
    }
    this.prevStanceUp = stanceUpBtn;
    this.prevStanceDown = stanceDownBtn;

    // 5. Crisp Digital Micro-Step / v7 Gather-Brake (RH: D-Pad Right/Left; LH: Face B/X)
    const microRightBtn = btnPressed(gp, mirrored ? 1 : 15);
    const microLeftBtn = btnPressed(gp, mirrored ? 2 : 14);
    if (microRightBtn && !this.prevMicroRight) {
      this.microPulseDir = 1;
      this.microPulseTicks = MICRO_STEP_PULSE_TICKS;
    } else if (microLeftBtn && !this.prevMicroLeft) {
      this.microPulseDir = -1;
      this.microPulseTicks = MICRO_STEP_PULSE_TICKS;
    }
    this.prevMicroRight = microRightBtn;
    this.prevMicroLeft = microLeftBtn;

    let activeMicroDir: -1 | 0 | 1 = 0;
    if (this.microPulseTicks > 0) {
      activeMicroDir = this.microPulseDir;
      this.microPulseTicks--;
      if (this.microPulseTicks === 0) {
        this.microPulseDir = 0;
      }
    }

    // 6. Start / Select Utilities
    const startBtn = btnPressed(gp, 9);
    const selectBtn = btnPressed(gp, 8);
    if (startBtn && !this.prevStart) {
      if (inLobby) {
        this.onStartBout?.();
      } else {
        this.onReset?.();
      }
    }
    if (selectBtn && !this.prevSelect) {
      this.curveMode = this.curveMode === "balanced" ? "precision" : "balanced";
      this.onCurveChange?.(this.curveMode);
    }
    this.prevStart = startBtn;
    this.prevSelect = selectBtn;

    // 7. Footwork & Arm resolution
    const flecheActive =
      moveX > FLECHE_FORWARD_THRESHOLD &&
      ((lungeBtn && extendActive) || moveClickBtn);
    const leapActive =
      !flecheActive &&
      ((moveX < -LEAP_BACK_THRESHOLD && lungeBtn) ||
        (moveClickBtn && moveX <= FLECHE_FORWARD_THRESHOLD));

    let footwork: number = FOOTWORK.IDLE;
    if (flecheActive) {
      footwork = FOOTWORK.FLECHE;
    } else if (leapActive) {
      footwork = FOOTWORK.LEAP;
    } else if (lungeBtn) {
      footwork = FOOTWORK.LUNGE;
    } else if (activeMicroDir !== 0) {
      footwork = activeMicroDir > 0 ? FOOTWORK.ADVANCE : FOOTWORK.RETREAT;
    } else if (moveX > MOVE_DEADZONE) {
      footwork = FOOTWORK.ADVANCE;
    } else if (moveX < -MOVE_DEADZONE) {
      footwork = FOOTWORK.RETREAT;
    }

    let arm: number = ARM.NEUTRAL;
    if (extendActive) {
      arm = ARM.EXTEND;
    } else if (retractActive) {
      arm = ARM.RETRACT;
    }

    const hasActivity =
      moveX !== 0 ||
      Math.hypot(rawAimX, rawAimY) > AIM_DEADZONE ||
      extendActive ||
      retractActive ||
      lungeBtn ||
      shiftBtn ||
      pressedSlot !== null ||
      stanceUpBtn ||
      stanceDownBtn ||
      microRightBtn ||
      microLeftBtn ||
      startBtn ||
      selectBtn ||
      angleLockBtn ||
      moveClickBtn;

    this.lastLiveState = {
      connected: true,
      name: this.activePadName,
      active: hasActivity,
      mirrored,
      curveMode: this.curveMode,
      hapticsEnabled: this.hapticsEnabled,
      angleLocked: this.angleLocked,
      moveX,
      wristYaw,
      wristPitch,
      extendActive,
      retractActive,
      lungeActive: lungeBtn && !leapActive && !flecheActive,
      parryShiftActive: shiftBtn,
      flecheActive,
      leapActive,
      microStepDir: activeMicroDir,
      activeLine: this.activeLine,
      activeStance: this.activeStance,
    };

    return {
      input: {
        footwork,
        arm,
        line: this.activeLine,
        wristPitch,
        wristYaw,
        stance: this.activeStance,
      },
      hasActivity,
    };
  }

  private stepStance(delta: 1 | -1): void {
    const idx = STANCE_ORDER.indexOf(this.activeStance);
    const cur = idx >= 0 ? idx : 2;
    const next = clamp(cur + delta, 0, STANCE_ORDER.length - 1);
    if (next !== cur) {
      this.activeStance = STANCE_ORDER[next];
      this.onStanceChange?.(this.activeStance);
    }
  }

  /** Fires a short dual-rumble haptic pulse when enabled and supported by the browser/controller. */
  public triggerHaptic(event: HapticEvent): void {
    if (!this.hapticsEnabled) return;
    const now = performance.now();
    if (now - this.lastHapticAt < 45 && event !== "touch") return;

    const gp = this.getActiveGamepad();
    const actuator = (gp as (Gamepad & {
      vibrationActuator?: {
        playEffect?: (
          type: string,
          params: { duration: number; strongMagnitude: number; weakMagnitude: number },
        ) => Promise<string>;
      };
    }) | null)?.vibrationActuator;

    if (!actuator?.playEffect) return;
    this.lastHapticAt = now;

    let params: { duration: number; strongMagnitude: number; weakMagnitude: number };
    switch (event) {
      case "clash":
        params = { duration: 35, strongMagnitude: 0.15, weakMagnitude: 0.55 };
        break;
      case "parry":
        params = { duration: 60, strongMagnitude: 0.45, weakMagnitude: 0.35 };
        break;
      case "plant":
        params = { duration: 50, strongMagnitude: 0.35, weakMagnitude: 0.15 };
        break;
      case "touch":
        params = { duration: 140, strongMagnitude: 0.80, weakMagnitude: 0.55 };
        break;
      case "onTarget":
        params = { duration: 48, strongMagnitude: 0.24, weakMagnitude: 0.55 };
        break;
    }

    try {
      void actuator.playEffect("dual-rumble", params);
    } catch {
      // Gracefully ignore unsupported vibration backends
    }
  }

  public dispose(): void {
    window.removeEventListener("gamepadconnected", this.handleConnected);
    window.removeEventListener("gamepaddisconnected", this.handleDisconnected);
  }
}
