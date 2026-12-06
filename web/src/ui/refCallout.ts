/**
 * Sequential Referee Right-of-Way Callout Overlay.
 *
 * Tracks RoW phrase transitions during active fencing (`HudSnapshot`) and, upon a
 * touch / off-target / simultaneous halt, displays up to 4 brief, punchy Bangers-font
 * referee calls one at a time in sequence, then clears before the next touch.
 */

import type { HudSnapshot } from "./formSandbox";

interface PhraseEvent {
  owner: number | null;
  reason: string;
  text: string;
}

const STEP_DELAY_MS = 320;
const HOLD_AFTER_ALL_MS = 1000;
const READY_STEP_DELAY_MS = 420;
const READY_HOLD_MS = 550;
const FADE_OUT_MS = 240;
const MAX_CALLS = 4;
const TOUCH_PAUSE_TICKS = 60;
const CORPS_PAUSE_TICKS = 45;

function sideLabel(owner: number | null): string {
  if (owner === 0) return "LEFT";
  if (owner === 1) return "RIGHT";
  return "";
}

function formatRowPhrase(owner: number | null, reason: string): string | null {
  const side = sideLabel(owner);
  switch (reason) {
    case "Point-in-Line":
      return side ? `LINE ${side}!` : "POINT IN LINE!";
    case "Attack":
      return side ? `ATTACK ${side}!` : "ATTACK!";
    case "Beat-Attack":
      return side ? `BEAT ${side}!` : "BEAT ATTACK!";
    case "Parry-Riposte":
      return side ? `PARRY ${side}!` : "PARRY!";
    case "Attack-No":
      return "ATTACK NO!";
    default:
      return null;
  }
}

export class RefCalloutOverlay {
  private readonly root: HTMLElement;
  private enabled = true;
  private holding = false;
  private pauseAtTick: number | null = null;

  // Phrase history for the active touch
  private history: PhraseEvent[] = [];
  private lastTick = -1;
  private lastRowOwner: number | null = null;
  private lastRowReason = "Neutral";
  private lastP1Score = 0;
  private lastP2Score = 0;
  private wasHalted = false;
  private boutStartCalled = false;
  private timers: number[] = [];

  constructor(container: HTMLElement) {
    this.root = document.createElement("div");
    this.root.id = "ref-callout-layer";
    this.root.className = "ref-callout-layer";
    this.root.setAttribute("aria-live", "polite");
    container.appendChild(this.root);
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public isHolding(): boolean {
    if (!this.enabled || !this.holding) return false;
    return this.pauseAtTick === null || this.lastTick >= this.pauseAtTick;
  }

  /** Returns the pre-En-Garde halt tick to clamp replay/sim stepping to while callouts finish. */
  public getPauseAtTick(): number | null {
    return this.enabled && this.holding ? this.pauseAtTick : null;
  }

  public setEnabled(on: boolean): void {
    this.enabled = on;
    this.root.classList.toggle("disabled", !on);
    if (!on) {
      this.clearDisplay();
    }
  }

  public reset(): void {
    this.history = [];
    this.lastTick = -1;
    this.lastRowOwner = null;
    this.lastRowReason = "Neutral";
    this.lastP1Score = 0;
    this.lastP2Score = 0;
    this.wasHalted = false;
    this.boutStartCalled = false;
    this.clearDisplay();
  }

  private clearTimers(): void {
    for (const id of this.timers) {
      window.clearTimeout(id);
    }
    this.timers = [];
  }

  private clearDisplay(): void {
    this.clearTimers();
    this.holding = false;
    this.pauseAtTick = null;
    this.root.classList.remove("fading");
    this.root.innerHTML = "";
  }

  public update(snap: HudSnapshot): void {
    // Detect replay scrub backwards or match reset
    if (this.lastTick >= 0 && (snap.tick < this.lastTick || snap.tick - this.lastTick > 90)) {
      this.history = [];
      this.lastRowOwner = snap.rowOwner;
      this.lastRowReason = snap.rowReason;
      this.lastP1Score = snap.p1Score;
      this.lastP2Score = snap.p2Score;
      this.wasHalted = this.isHaltPhase(snap.matchPhase);
      this.boutStartCalled = snap.tick > 2;
      this.lastTick = snap.tick;
      this.clearDisplay();
      if (this.enabled && !this.wasHalted && snap.tick <= 2 && snap.winner == null) {
        this.boutStartCalled = true;
        this.playSequence(["READY?!", "FENCE!"], snap.tick, READY_STEP_DELAY_MS, READY_HOLD_MS);
      }
      return;
    }

    const halted = this.isHaltPhase(snap.matchPhase);
    const hasRow = snap.weapon === "foil" || snap.weapon === "sabre";

    // Bout start callout ("READY?!" -> "FENCE!") at En Garde
    if (!this.boutStartCalled && !halted && snap.winner == null) {
      this.boutStartCalled = true;
      if (this.enabled && snap.tick <= 2) {
        this.playSequence(["READY?!", "FENCE!"], snap.tick, READY_STEP_DELAY_MS, READY_HOLD_MS);
      }
    }

    // Track RoW transitions while fencing is live (including lockout buildup)
    if (!halted && hasRow) {
      if (snap.rowOwner !== this.lastRowOwner || snap.rowReason !== this.lastRowReason) {
        const text = formatRowPhrase(snap.rowOwner, snap.rowReason);
        if (text) {
          const prev = this.history[this.history.length - 1];
          if (!prev || prev.text !== text) {
            this.history.push({ owner: snap.rowOwner, reason: snap.rowReason, text });
            if (this.history.length > 6) {
              this.history.shift();
            }
          }
        }
      }
    }

    // Trigger sequential referee callout on the exact transition into a touch / halt
    const p1Delta = snap.p1Score - this.lastP1Score;
    const p2Delta = snap.p2Score - this.lastP2Score;
    const scoreChanged = p1Delta > 0 || p2Delta > 0;
    const enteredHalt = halted && !this.wasHalted;

    if (enteredHalt || (scoreChanged && !this.wasHalted)) {
      if (this.enabled) {
        const calls = this.buildCallSequence(snap, p1Delta, p2Delta);
        if (calls.length > 0) {
          const pauseTicks = snap.matchPhase.toUpperCase().includes("CORPS")
            ? CORPS_PAUSE_TICKS
            : TOUCH_PAUSE_TICKS;
          this.playSequence(calls, snap.tick + pauseTicks - 1);
        }
      }
      this.history = [];
    } else if (!halted && this.wasHalted) {
      // Returned to En Garde lines for the next touch (after touch, off-target, simultaneous, or corps-a-corps)
      this.history = [];
      if (this.enabled && snap.winner == null) {
        this.playSequence(["READY?!", "FENCE!"], snap.tick, READY_STEP_DELAY_MS, READY_HOLD_MS);
      }
    }

    this.lastTick = snap.tick;
    this.lastRowOwner = snap.rowOwner;
    this.lastRowReason = snap.rowReason;
    this.lastP1Score = snap.p1Score;
    this.lastP2Score = snap.p2Score;
    this.wasHalted = halted;
  }

  private isHaltPhase(phase: string): boolean {
    return (
      phase.startsWith("TOUCH") ||
      phase.includes("TOUCH") ||
      phase.startsWith("OFF-TARGET") ||
      phase.startsWith("SIMULTANEOUS") ||
      phase.startsWith("HALT")
    );
  }

  private buildCallSequence(snap: HudSnapshot, p1Delta: number, p2Delta: number): string[] {
    const phase = snap.matchPhase.toUpperCase();
    const calls: string[] = [];

    // Corps-à-corps halt
    if (phase.includes("CORPS")) {
      return ["HALT!", "CORPS-À-CORPS!"];
    }

    const hasRow = snap.weapon === "foil" || snap.weapon === "sabre";

    if (!hasRow) {
      // Épée: no RoW — punchy single or double touch call
      if ((p1Delta > 0 && p2Delta > 0) || (snap.p1Light && snap.p2Light)) {
        return ["DOUBLE TOUCH!"];
      }
      if (p1Delta > 0 || snap.p1Light) return ["TOUCH LEFT!"];
      if (p2Delta > 0 || snap.p2Light) return ["TOUCH RIGHT!"];
      return [];
    }

    // Foil / Sabre: include up to 2–3 preceding RoW phrase actions + final verdict (max 4 total)
    const phaseP1 = phase.includes("P1");
    const phaseP2 = phase.includes("P2");
    const isOffTarget =
      phase.includes("OFF-TARGET") ||
      ((snap.p1OffTarget || snap.p2OffTarget) && p1Delta === 0 && p2Delta === 0 && !phaseP1 && !phaseP2);
    const isSimultaneous =
      phase.includes("SIMULTANEOUS") ||
      (!isOffTarget &&
        !phaseP1 &&
        !phaseP2 &&
        p1Delta === 0 &&
        p2Delta === 0 &&
        (snap.p1Light || snap.p2Light || phase === "HALT"));

    const verdict: string[] = [];
    if (isSimultaneous) {
      verdict.push("SIMULTANEOUS!", "NO TOUCH!");
    } else if (isOffTarget) {
      verdict.push("OFF-TARGET!", "NO TOUCH!");
    } else if (p1Delta > 0 || phaseP1 || (snap.p1Light && !snap.p2Light)) {
      verdict.push("TOUCH LEFT!");
    } else if (p2Delta > 0 || phaseP2 || (snap.p2Light && !snap.p1Light)) {
      verdict.push("TOUCH RIGHT!");
    } else {
      return [];
    }

    const maxPrefix = Math.max(0, MAX_CALLS - verdict.length);
    const prefix = this.history.slice(-maxPrefix).map((e) => e.text);

    // If a parry preceded a winning touch, label the parry cleanly and avoid duplicate phrasing
    for (const line of prefix) {
      calls.push(line);
    }
    for (const v of verdict) {
      if (calls.length < MAX_CALLS) {
        calls.push(v);
      }
    }
    return calls;
  }

  private playSequence(
    calls: string[],
    pauseAtTick: number,
    stepDelayMs: number = STEP_DELAY_MS,
    holdAfterAllMs: number = HOLD_AFTER_ALL_MS,
  ): void {
    this.clearDisplay();
    this.holding = true;
    this.pauseAtTick = pauseAtTick;

    calls.forEach((text, i) => {
      const id = window.setTimeout(() => {
        const el = document.createElement("div");
        el.className = "ref-call-line";
        if (i === calls.length - 1) {
          el.classList.add("ref-call-verdict");
        }
        el.textContent = text;
        this.root.appendChild(el);
      }, i * stepDelayMs);
      this.timers.push(id);
    });

    const allShownAt = (calls.length - 1) * stepDelayMs;
    const fadeId = window.setTimeout(() => {
      this.root.classList.add("fading");
    }, allShownAt + holdAfterAllMs);
    const clearId = window.setTimeout(() => {
      this.clearDisplay();
    }, allShownAt + holdAfterAllMs + FADE_OUT_MS);
    this.timers.push(fadeId, clearId);
  }
}
