import type { HudSnapshot } from "../ui/formSandbox";
import type {
  DrillCriteriaState,
  DrillDefinition,
  DrillProgressRecord,
  DrillRepOutcome,
  DrillSessionSnapshot,
} from "./types";

const STORAGE_KEY = "fencing_drill_progress_v1";
const POST_REP_HOLD_SECS = 0.85;

export function loadDrillProgress(): Record<string, DrillProgressRecord> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (parsed && typeof parsed === "object") {
      return parsed as Record<string, DrillProgressRecord>;
    }
  } catch {
    // Ignore storage access/parse errors
  }
  return {};
}

export function saveDrillProgress(records: Record<string, DrillProgressRecord>): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(records));
  } catch {
    // Ignore quota/privacy errors
  }
}

/**
 * Stateful 60 Hz evaluator that tracks rep progress, pass/fail transitions, streaks,
 * and automatic rep resets for any `DrillDefinition`.
 */
export class DrillSessionRunner {
  private drill: DrillDefinition | null = null;
  private state: DrillCriteriaState = { elapsedSecs: 0, tickCount: 0, metrics: {} };
  private prevSnap: HudSnapshot | null = null;
  private lastTick = -1;

  private passedReps = 0;
  private failedReps = 0;
  private streak = 0;
  private completed = false;
  private postRepTimer = 0;
  private toast: { kind: "passed" | "failed"; message: string } | null = null;
  private lastOutcome: DrillRepOutcome = {
    status: "running",
    progress: 0,
    statusText: "Ready",
  };

  public onRequestRepReset?: () => void;

  public start(drill: DrillDefinition): void {
    this.drill = drill;
    this.passedReps = 0;
    this.failedReps = 0;
    this.streak = 0;
    this.completed = false;
    this.resetRep();
  }

  public stop(): void {
    this.drill = null;
    this.prevSnap = null;
    this.lastTick = -1;
    this.toast = null;
  }

  public getActiveDrill(): DrillDefinition | null {
    return this.drill;
  }

  public isWaitingForReset(): boolean {
    return this.postRepTimer > 0 || this.completed;
  }

  public getRepElapsedSecs(): number {
    return this.state.elapsedSecs;
  }

  public getRepTick(): number {
    return this.state.tickCount;
  }

  public resetRep(): void {
    this.state = { elapsedSecs: 0, tickCount: 0, metrics: {} };
    this.prevSnap = null;
    this.lastTick = -1;
    this.postRepTimer = 0;
    this.toast = null;
    this.lastOutcome = {
      status: "running",
      progress: 0,
      statusText: "Ready — begin rep",
    };
  }

  public restartDrill(): void {
    if (!this.drill) return;
    this.start(this.drill);
  }

  /**
   * Advances only the post-rep toast hold timer while simulation stepping is frozen
   * (prevents `sim-core`'s TouchScored pause from resetting fencers to center En Garde
   * before the drill resets to its own `startPositions`).
   */
  public advanceHold(dt: number): DrillSessionSnapshot | null {
    if (!this.drill) return null;
    if (this.completed || this.postRepTimer <= 0) {
      return this.snapshot();
    }
    this.postRepTimer = Math.max(0, this.postRepTimer - dt);
    if (this.postRepTimer === 0) {
      this.resetRep();
      this.onRequestRepReset?.();
    }
    return this.snapshot();
  }

  /**
   * Advances the drill evaluator by one `60 Hz` tick.
   * Deduplicates repeated calls for the same `snap.tick`.
   */
  public onTick(snap: HudSnapshot, dt: number = 1 / 60): DrillSessionSnapshot | null {
    if (!this.drill) return null;

    if (this.lastTick >= 0 && snap.tick === this.lastTick) {
      return this.snapshot();
    }
    this.lastTick = snap.tick;

    if (this.completed) {
      return this.snapshot();
    }

    if (this.postRepTimer > 0) {
      this.postRepTimer = Math.max(0, this.postRepTimer - dt);
      if (this.postRepTimer === 0) {
        this.resetRep();
        this.onRequestRepReset?.();
      }
      return this.snapshot();
    }

    this.state.elapsedSecs += dt;
    this.state.tickCount += 1;

    const outcome = this.drill.evaluateTick(snap, this.prevSnap, this.state, dt);
    this.lastOutcome = outcome;
    this.prevSnap = snap;

    if (outcome.status === "passed") {
      this.passedReps += 1;
      this.streak += 1;
      this.toast = {
        kind: "passed",
        message: outcome.feedback ?? `Rep ${this.passedReps} / ${this.drill.targetReps} passed!`,
      };
      this.recordProgress(this.drill, this.passedReps >= this.drill.targetReps);
      if (this.passedReps >= this.drill.targetReps) {
        this.completed = true;
      } else {
        this.postRepTimer = POST_REP_HOLD_SECS;
      }
    } else if (outcome.status === "failed") {
      this.failedReps += 1;
      this.streak = 0;
      this.toast = {
        kind: "failed",
        message: outcome.feedback ?? "Rep failed — resetting…",
      };
      this.recordProgress(this.drill, false);
      this.postRepTimer = POST_REP_HOLD_SECS;
    } else if (snap.matchPhase.toUpperCase().includes("TOUCH")) {
      // Touch occurred during a non-touch drill: hold briefly and reset straight to drill positions
      // without letting sim-core snap fencers to the center En Garde lines.
      this.toast = {
        kind: "failed",
        message: "Touch scored — resetting rep…",
      };
      this.postRepTimer = POST_REP_HOLD_SECS;
    }

    return this.snapshot();
  }

  public snapshot(): DrillSessionSnapshot | null {
    if (!this.drill) return null;
    return {
      drill: this.drill,
      currentRep: Math.min(this.drill.targetReps, this.passedReps + 1),
      passedReps: this.passedReps,
      failedReps: this.failedReps,
      streak: this.streak,
      completed: this.completed,
      outcome: this.lastOutcome,
      toast: this.toast,
    };
  }

  private recordProgress(drill: DrillDefinition, didComplete: boolean): void {
    const all = loadDrillProgress();
    const cur = all[drill.id] ?? { completed: false, bestReps: 0, attempts: 0 };
    cur.attempts += 1;
    cur.bestReps = Math.max(cur.bestReps, this.passedReps);
    if (didComplete) {
      cur.completed = true;
      cur.lastCompletedAt = Date.now();
    }
    all[drill.id] = cur;
    saveDrillProgress(all);
  }
}
