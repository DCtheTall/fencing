/**
 * Optional Player-Only Assist Handicaps (applied exclusively to human P1, never to bots):
 *
 * 1. Subtle Snap-to-Target on Extension (`aimAssistEnabled`):
 *    When P1 holds `ARM.EXTEND`, gently pulls `(wristPitch, wristYaw)` toward the nearest
 *    valid opponent anatomical target within a ~19° cone, fading out during rapid stick flicks.
 *
 * 2. Line-Locked Geometric Auto-Parry (`parryAssistEnabled`):
 *    Triggered by tapping `LB` (gamepad, mirrored `RB`) or `E` (keyboard). Opens a short
 *    460 ms blade-intercept window that keeps P1's current `GuardLine` strictly locked and
 *    steers `(wristPitch, wristYaw)` to meet and deflect P2's incoming blade, handing control
 *    back immediately on blade contact or when the player extends for a riposte.
 */

import { ARM, GUARD_LINE, type FencerInput } from "./types";
import type { HudSnapshot, WeaponMode } from "../ui/formSandbox";

type Vec3 = [number, number, number];

const STORAGE_KEY = "fencing_player_assists_v1";

const WEAPON_ROM: Record<WeaponMode, { up: number; down: number; yaw: number }> = {
  epee: { up: 0.85, down: 0.56, yaw: 0.85 },
  foil: { up: 1.00, down: 0.62, yaw: 1.00 },
  sabre: { up: 1.45, down: 0.78, yaw: 1.30 },
};

const AIM_CONE_RAD = 0.34; // ~19.5 deg capture cone
const AIM_MAX_BLEND = 0.42; // subtle magnetic pull (never hard-locks)
const FLICK_SPEED_LO = 0.14;
const FLICK_SPEED_HI = 0.32;

const AUTO_PARRY_WINDOW_SECS = 0.46;
const AUTO_PARRY_WHIFF_COOLDOWN_SECS = 0.25;

export interface PlayerAssistSettings {
  aimAssist: boolean;
  parryAssist: boolean;
}

export function loadAssistSettings(): PlayerAssistSettings {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const p = JSON.parse(raw) as Partial<PlayerAssistSettings>;
      return {
        aimAssist: typeof p.aimAssist === "boolean" ? p.aimAssist : true,
        parryAssist: typeof p.parryAssist === "boolean" ? p.parryAssist : true,
      };
    }
  } catch {
    // Ignore storage errors
  }
  return { aimAssist: true, parryAssist: true };
}

export function saveAssistSettings(s: PlayerAssistSettings): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(s));
  } catch {
    // Ignore storage errors
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function readBoneStart(bones: Float32Array, idx: number): Vec3 {
  const o = idx * 8;
  return [bones[o], bones[o + 1], bones[o + 2]];
}

function readBoneEnd(bones: Float32Array, idx: number): Vec3 {
  const o = idx * 8;
  return [bones[o + 4], bones[o + 5], bones[o + 6]];
}

/** Converts a world target point `target` seen from P1's guard `guardPos` into normalized `(pitch, yaw)` in `[-1, 1]`. */
function worldTargetToWristNorm(
  guardPos: Vec3,
  target: Vec3,
  handedness: number,
  weapon: WeaponMode,
): { pitch: number; yaw: number; pitchRad: number; yawRad: number } {
  const rom = WEAPON_ROM[weapon];
  const dx = Math.max(0.12, target[0] - guardPos[0]);
  const dy = target[1] - guardPos[1];
  const dz = (target[2] - guardPos[2]) * handedness;
  const horiz = Math.hypot(dx, dz);
  const pitchRad = Math.atan2(dy, horiz);
  const yawRad = Math.atan2(dz, dx);
  const pitch = clamp(pitchRad >= 0 ? pitchRad / rom.up : pitchRad / rom.down, -1, 1);
  const yaw = clamp(yawRad / rom.yaw, -1, 1);
  return { pitch, yaw, pitchRad, yawRad };
}

/** Reads P1's actual physical blade orientation (guard -> tip) in normalized `[-1, 1]` wrist coordinates. */
export function readP1ActualBladeNorm(
  bones: Float32Array,
  boneCount: number,
  bladeSegments: number,
  weapon: WeaponMode,
  p1LeftHanded: boolean,
): { pitch: number; yaw: number } | null {
  const minBonesPerFencer = 14 + bladeSegments;
  if (boneCount < minBonesPerFencer || bones.length < minBonesPerFencer * 8) {
    return null;
  }
  const p1Guard = readBoneStart(bones, 13);
  const p1Tip = readBoneEnd(bones, 14 + bladeSegments - 1);
  const handedness = p1LeftHanded ? -1.0 : 1.0;
  const norm = worldTargetToWristNorm(p1Guard, p1Tip, handedness, weapon);
  return { pitch: norm.pitch, yaw: norm.yaw };
}

/** Converts normalized `(pitch, yaw)` in `[-1, 1]` to radians for angular distance comparisons. */
function wristNormToRad(pitch: number, yaw: number, weapon: WeaponMode): { pitchRad: number; yawRad: number } {
  const rom = WEAPON_ROM[weapon];
  return {
    pitchRad: pitch >= 0 ? pitch * rom.up : pitch * rom.down,
    yawRad: yaw * rom.yaw,
  };
}

export class PlayerAssistProcessor {
  public settings: PlayerAssistSettings;

  private prevRawPitch = 0;
  private prevRawYaw = 0;
  private parryRemainingSecs = 0;
  private parryCooldownSecs = 0;
  private parryContactConnected = false;
  private postParryNoAssistSecs = 0;

  constructor(initial?: PlayerAssistSettings) {
    this.settings = initial ?? loadAssistSettings();
  }

  public setAimAssist(enabled: boolean): void {
    this.settings.aimAssist = enabled;
    saveAssistSettings(this.settings);
  }

  public setParryAssist(enabled: boolean): void {
    this.settings.parryAssist = enabled;
    if (!enabled) {
      this.cancelAutoParry();
    }
    saveAssistSettings(this.settings);
  }

  public isAutoParryActive(): boolean {
    return this.settings.parryAssist && this.parryRemainingSecs > 0;
  }

  /** Starts a short line-locked auto-parry window on `LB` tap (or keyboard `E`). */
  public triggerAutoParry(): boolean {
    if (!this.settings.parryAssist) return false;
    if (this.parryCooldownSecs > 0 && this.parryRemainingSecs <= 0) return false;
    this.parryRemainingSecs = AUTO_PARRY_WINDOW_SECS;
    this.parryContactConnected = false;
    return true;
  }

  /** Immediately cancels the active auto-parry window (e.g. player holds LB + face button for alt line). */
  public cancelAutoParry(): void {
    this.parryRemainingSecs = 0;
    this.parryContactConnected = false;
  }

  public reset(): void {
    this.parryRemainingSecs = 0;
    this.parryCooldownSecs = 0;
    this.parryContactConnected = false;
    this.postParryNoAssistSecs = 0;
    this.prevRawPitch = 0;
    this.prevRawYaw = 0;
  }

  /** Suppresses Aim Assist briefly after P1's blade is parried/beaten so it never rubber-bands back onto target. */
  public onP1BladeDeflected(bladeLost: number): void {
    if (bladeLost > 0.04) {
      this.postParryNoAssistSecs = Math.max(this.postParryNoAssistSecs, 0.35);
    }
  }

  /** Notify after each tick so auto-parry hands control back to the human the instant blade contact connects. */
  public onPostTick(snap: HudSnapshot): boolean {
    if (this.parryRemainingSecs <= 0) return false;
    const events =
      snap.tickEvents && snap.tickEvents.length > 0
        ? snap.tickEvents
        : snap.tickEvent
          ? [snap.tickEvent]
          : [];
    const parried = events.some(
      (e) =>
        e.kind === "Blade Contact" ||
        e.kind === "Blade Beat" ||
        e.kind === "Guard Block",
    );
    if (parried) {
      this.parryContactConnected = true;
      this.parryRemainingSecs = 0;
      this.parryCooldownSecs = 0; // Clean parry -> zero cooldown, instant riposte!
      return true;
    }
    return false;
  }

  /**
   * Applies enabled player-only assists to P1's raw `FencerInput` using the live WASM bone buffer.
   * Never modifies P1's `footwork`, `stance`, or `line`.
   */
  public apply(
    raw: FencerInput,
    bones: Float32Array,
    boneCount: number,
    bladeSegments: number,
    weapon: WeaponMode,
    p1LeftHanded: boolean,
    dt: number = 1 / 60,
  ): FencerInput {
    const stickSpeed = Math.hypot(raw.wristPitch - this.prevRawPitch, raw.wristYaw - this.prevRawYaw);
    this.prevRawPitch = raw.wristPitch;
    this.prevRawYaw = raw.wristYaw;

    if (this.parryCooldownSecs > 0) {
      this.parryCooldownSecs = Math.max(0, this.parryCooldownSecs - dt);
    }
    if (this.postParryNoAssistSecs > 0) {
      this.postParryNoAssistSecs = Math.max(0, this.postParryNoAssistSecs - dt);
    }

    const minBonesPerFencer = 14 + bladeSegments;
    if (boneCount < minBonesPerFencer * 2 || bones.length < boneCount * 8) {
      return raw;
    }

    const p1Base = 0;
    // Locate P2's exact starting bone index via team-2 style offset (>= 10.0), matching model3dRenderer.ts
    // (`fencer.rs` emits 16 + bladeSegments bones per fencer including 2 CoM/BoS debug bones).
    let p2Base = 16 + bladeSegments;
    for (let i = minBonesPerFencer; i < boneCount; i++) {
      if (bones[i * 8 + 7] >= 9.5) {
        p2Base = i;
        break;
      }
    }
    if (p2Base + minBonesPerFencer > boneCount) {
      return raw;
    }
    const handedness = p1LeftHanded ? -1.0 : 1.0;
    // Bone 13 start (and Bone 14 start) is exact `blade.nodes[0]` (bell guard / forte root)
    const p1Guard = readBoneStart(bones, p1Base + 13);

    // 1. Line-Locked Geometric Auto-Parry (active window triggered by LB tap / E)
    if (this.settings.parryAssist && this.parryRemainingSecs > 0) {
      // Immediate human handoff if the player pulls Extend (riposte!)
      if (raw.arm === ARM.EXTEND) {
        this.parryRemainingSecs = 0;
      } else {
        this.parryRemainingSecs = Math.max(0, this.parryRemainingSecs - dt);
        if (this.parryRemainingSecs === 0 && !this.parryContactConnected) {
          this.parryCooldownSecs = AUTO_PARRY_WHIFF_COOLDOWN_SECS;
        }

        // Find the best intercept point along P2's incoming blade (mid-foible, ~55-70% along P2's blade)
        const p2Guard = readBoneStart(bones, p2Base + 13);
        const p2Tip = readBoneEnd(bones, p2Base + 14 + bladeSegments - 1);
        const targetPlaneX = p1Guard[0] + 0.42;
        let bestIntercept = lerpVec3(p2Guard, p2Tip, 0.62);
        let bestScore = Infinity;
        for (let s = 0; s < bladeSegments; s++) {
          const segEnd = readBoneEnd(bones, p2Base + 14 + s);
          const u = (s + 1) / bladeSegments;
          if (u < 0.25) continue; // Avoid chasing P2's bell guard; meet mid-blade / foible
          const distToPlane = Math.abs(segEnd[0] - targetPlaneX);
          if (distToPlane < bestScore) {
            bestScore = distToPlane;
            bestIntercept = segEnd;
          }
        }

        const aim = worldTargetToWristNorm(p1Guard, bestIntercept, handedness, weapon);
        // Subtle line-appropriate lateral opposition sweep so the blade deflects outward on contact
        let yawBias = 0;
        let pitchBias = 0;
        switch (raw.line) {
          case GUARD_LINE.QUARTE:
          case GUARD_LINE.SEPTIME:
          case GUARD_LINE.PRIME:
            yawBias = -0.14; // Close inside line
            break;
          case GUARD_LINE.SIXTE:
          case GUARD_LINE.OCTAVE:
          case GUARD_LINE.TIERCE:
          case GUARD_LINE.SECONDE:
            yawBias = 0.14; // Close outside line
            break;
          case GUARD_LINE.QUINTE:
            pitchBias = 0.12; // Lift slightly against head cut
            break;
        }

        return {
          ...raw,
          // Strictly preserve P1's chosen guard line, footwork, and stance!
          arm: ARM.NEUTRAL,
          wristPitch: clamp(aim.pitch + pitchBias, -1, 1),
          wristYaw: clamp(aim.yaw + yawBias, -1, 1),
        };
      }
    }

    // 2. Subtle Snap-to-Target Aim Assist on Arm Extension (suppressed right after P1's blade is parried/beaten)
    if (this.settings.aimAssist && raw.arm === ARM.EXTEND && this.postParryNoAssistSecs <= 0) {
      // Fade assist smoothly to 0 during rapid stick flicks / disengages
      const flickFade =
        stickSpeed <= FLICK_SPEED_LO
          ? 1.0
          : stickSpeed >= FLICK_SPEED_HI
            ? 0.0
            : 1.0 - (stickSpeed - FLICK_SPEED_LO) / (FLICK_SPEED_HI - FLICK_SPEED_LO);

      if (flickFade > 0.01) {
        const p2Pelvis = readBoneStart(bones, p2Base + 0);
        const p2Chest = readBoneEnd(bones, p2Base + 0);
        const p2Neck = readBoneEnd(bones, p2Base + 1);
        const p2HeadTop = readBoneEnd(bones, p2Base + 2);
        const p2FrontAnkle = readBoneEnd(bones, p2Base + 4);
        const p2SwordElbow = readBoneEnd(bones, p2Base + 11);
        const p2SwordWrist = readBoneEnd(bones, p2Base + 12);

        const p2MidTorso = lerpVec3(p2Pelvis, p2Chest, 0.52);
        const p2UpperChest = lerpVec3(p2Pelvis, p2Chest, 0.80);
        const p2LowerFlank = lerpVec3(p2Pelvis, p2Chest, 0.28);
        const p2Mask = lerpVec3(p2Neck, p2HeadTop, 0.50);

        const targets: Vec3[] =
          weapon === "foil"
            ? [p2UpperChest, p2MidTorso, p2LowerFlank]
            : weapon === "sabre"
              ? [p2Mask, p2UpperChest, p2MidTorso, p2SwordElbow, p2SwordWrist]
              : [p2UpperChest, p2MidTorso, p2Mask, p2SwordWrist, p2FrontAnkle];

        const curRad = wristNormToRad(raw.wristPitch, raw.wristYaw, weapon);
        let bestAim: { pitch: number; yaw: number } | null = null;
        let bestErr = AIM_CONE_RAD;

        for (const tgt of targets) {
          // Only snap to targets actually in front of P1's guard
          if (tgt[0] - p1Guard[0] < 0.15) continue;
          const cand = worldTargetToWristNorm(p1Guard, tgt, handedness, weapon);
          const err = Math.hypot(cand.pitchRad - curRad.pitchRad, cand.yawRad - curRad.yawRad);
          if (err < bestErr) {
            bestErr = err;
            bestAim = { pitch: cand.pitch, yaw: cand.yaw };
          }
        }

        if (bestAim !== null) {
          const proximity = 1.0 - bestErr / AIM_CONE_RAD;
          const blend = AIM_MAX_BLEND * Math.pow(proximity, 0.65) * flickFade;
          return {
            ...raw,
            wristPitch: clamp(raw.wristPitch + (bestAim.pitch - raw.wristPitch) * blend, -1, 1),
            wristYaw: clamp(raw.wristYaw + (bestAim.yaw - raw.wristYaw) * blend, -1, 1),
          };
        }
      }
    }

    return raw;
  }
}
