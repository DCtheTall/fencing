import type { FencerInput } from "../input/types";
import type { HudSnapshot, SparringOpponent, WeaponMode } from "../ui/formSandbox";

export type DrillCategory = "footwork" | "defensive" | "offensive";
export type DrillStage = 0 | 1 | 2 | 3 | 4;
/**
 * `"any"` = player's choice of Épée, Foil, or Sabre.
 * `"point"` = player's choice of Épée or Foil.
 * Specific `WeaponMode` = locked to that weapon.
 */
export type DrillWeaponScope = WeaponMode | "point" | "any";

export function getSupportedWeapons(scope: DrillWeaponScope): readonly WeaponMode[] {
  if (scope === "any") return ["epee", "foil", "sabre"];
  if (scope === "point") return ["epee", "foil"];
  return [scope];
}

export function drillSupportsWeapon(scope: DrillWeaponScope, weapon: WeaponMode): boolean {
  return getSupportedWeapons(scope).includes(weapon);
}

export function resolveDrillWeapon(scope: DrillWeaponScope, preferred: WeaponMode): WeaponMode {
  const supported = getSupportedWeapons(scope);
  return supported.includes(preferred) ? preferred : supported[0];
}

export interface DrillGaugeState {
  label: string;
  value: number;
  min: number;
  max: number;
  targetMin?: number;
  targetMax?: number;
  unit?: string;
  inZone?: boolean;
  textValue?: string;
}

export interface DrillRepOutcome {
  status: "running" | "passed" | "failed";
  /** Rep completion progress in `[0, 1]`. */
  progress: number;
  /** Short live status line shown inside the in-drill HUD. */
  statusText: string;
  /** Post-rep diagnosis toast when `status !== "running"`. */
  feedback?: string;
  /** Optional contextual live meter (distance bar, CoM needle, bend meter, etc.). */
  gauge?: DrillGaugeState;
  /** Optional contextual controls for the current moment/phase in the drill (shown in upper-left HUD). */
  activeControls?: readonly DrillControlHint[];
}

export interface DrillCriteriaState {
  elapsedSecs: number;
  tickCount: number;
  /** Generic numeric scratchpad owned by the drill's `evaluateTick` implementation. */
  metrics: Record<string, number>;
}

export interface DrillCoachTickContext {
  snap: HudSnapshot;
  repElapsedSecs: number;
  repTick: number;
}

export type DrillCoachSpec =
  | {
      kind: "python-coach";
      /** Registered coach ID in `python/drills/coach_bot.py` (e.g. `"coach:epee:distance_pacer"`). */
      botId: string;
      label: string;
      description: string;
      options?: Record<string, unknown>;
      /** Optional in-browser fallback if the Vite `/api/bot` bridge is unavailable. */
      fallbackStep?: (ctx: DrillCoachTickContext) => FencerInput;
    }
  | {
      kind: "scripted";
      label: string;
      description: string;
      step: (ctx: DrillCoachTickContext) => FencerInput;
    }
  | {
      kind: "builtin";
      label: string;
      description: string;
      sparringMode: SparringOpponent;
    };

export interface DrillControlHint {
  action: string;
  gamepad: string;
  kbm: string;
}

export interface DrillDefinition {
  id: string;
  title: string;
  stage: DrillStage;
  category: DrillCategory;
  weapon: DrillWeaponScope;
  targetReps: number;
  /** Short 1-line description shown on the drill selection card. */
  summary: string;
  /** Coaching explanation shown in the drill briefing panel. */
  instructions: string;
  /** Exact Gamepad & KB+M controls relevant to this drill. */
  controls?: readonly DrillControlHint[];
  /** Explicit pass/fail criteria bullet points shown in the briefing & HUD. */
  criteria: readonly string[];
  /** Coach bot driving P2 during the drill. */
  coach: DrillCoachSpec;
  /** Optional starting piste positions (meters; default P1 = -2.0, P2 = +2.0). */
  startPositions?: { p1X: number; p2X: number };
  /** Whether to disable bout score limits / touch halts where possible (practice mode). */
  suppressTouchReset?: boolean;
  /** Evaluates one 60 Hz tick and returns rep progress / pass / fail. */
  evaluateTick: (
    snap: HudSnapshot,
    prevSnap: HudSnapshot | null,
    state: DrillCriteriaState,
    dt: number,
  ) => DrillRepOutcome;
}

export interface DrillProgressRecord {
  completed: boolean;
  bestReps: number;
  attempts: number;
  lastCompletedAt?: number;
}

export interface DrillSessionSnapshot {
  drill: DrillDefinition;
  currentRep: number;
  passedReps: number;
  failedReps: number;
  streak: number;
  completed: boolean;
  outcome: DrillRepOutcome;
  /** Non-null during the brief post-rep banner before auto-resetting to the next rep. */
  toast: { kind: "passed" | "failed"; message: string } | null;
}
