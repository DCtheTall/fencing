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
  tick: number;
}

export interface TouchReplayWindow {
  startTick: number;
  endTick: number;
  resumeTick: number;
  touchTick: number;
}

export interface CallLine {
  text: string;
  owner?: number | null; // 0 = Left (light red tint), 1 = Right (light green tint), null = white
}

export interface RenderedRefCallLine {
  text: string;
  owner?: number | null;
  isVerdict: boolean;
  ageMs: number;
}

export interface RefCallRenderState {
  lines: RenderedRefCallLine[];
  fadeAlpha: number;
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
  private phraseOriginTick = 0;
  private pendingTouchReplay: TouchReplayWindow | null = null;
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

  public consumePendingTouchReplay(): TouchReplayWindow | null {
    const win = this.pendingTouchReplay;
    this.pendingTouchReplay = null;
    return win;
  }

  public clearPendingTouchReplay(): void {
    this.pendingTouchReplay = null;
  }

  public isActive(): boolean {
    return this.holding || this.root.childElementCount > 0;
  }

  public reset(): void {
    this.history = [];
    this.phraseOriginTick = 0;
    this.pendingTouchReplay = null;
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
      this.phraseOriginTick = snap.tick;
      this.pendingTouchReplay = null;
      this.lastRowOwner = snap.rowOwner === 0 || snap.rowOwner === 1 ? snap.rowOwner : null;
      this.lastRowReason = snap.rowReason;
      this.lastP1Score = snap.p1Score;
      this.lastP2Score = snap.p2Score;
      this.wasHalted = this.isHaltPhase(snap.matchPhase);
      this.boutStartCalled = snap.tick > 2;
      this.lastTick = snap.tick;
      this.clearDisplay();
      if (this.enabled && !this.wasHalted && snap.tick <= 2 && snap.winner == null) {
        this.boutStartCalled = true;
        this.playSequence([{ text: "READY?!" }, { text: "FENCE!" }], snap.tick, READY_STEP_DELAY_MS, READY_HOLD_MS);
      }
      return;
    }

    const halted = this.isHaltPhase(snap.matchPhase);
    const hasRow = snap.weapon === "foil" || snap.weapon === "sabre";
    const isNewTick = this.lastTick < 0 || snap.tick > this.lastTick;

    // Bout start callout ("READY?!" -> "FENCE!") at En Garde
    if (!this.boutStartCalled && !halted && snap.winner == null) {
      this.boutStartCalled = true;
      if (this.enabled && snap.tick <= 2) {
        this.playSequence([{ text: "READY?!" }, { text: "FENCE!" }], snap.tick, READY_STEP_DELAY_MS, READY_HOLD_MS);
      }
    }

    // Track ALL 480 Hz RoW transitions while fencing is live AND on the exact tick a touch/halt triggers
    if (hasRow && isNewTick && (!halted || !this.wasHalted)) {
      const recordRow = (rawOwner: number | null | undefined, reason: string) => {
        const currOwner: 0 | 1 | null = rawOwner === 0 || rawOwner === 1 ? rawOwner : null;
        if (currOwner === this.lastRowOwner && reason === this.lastRowReason) {
          return;
        }
        let effectiveOwner: 0 | 1 | null = currOwner;
        if (reason === "Attack-No" && effectiveOwner === null) {
          // `clear_owner(AttackNo)` sets rowOwner = None; attribute the missed attack
          // to the fencer who held Right-of-Way immediately prior.
          const lastAttackerEv = [...this.history]
            .reverse()
            .find((e) => e.owner === 0 || e.owner === 1);
          effectiveOwner =
            this.lastRowOwner === 0 || this.lastRowOwner === 1
              ? this.lastRowOwner
              : lastAttackerEv?.owner === 0 || lastAttackerEv?.owner === 1
                ? lastAttackerEv.owner
                : null;
        }
        const text = formatRowPhrase(effectiveOwner, reason);
        if (text) {
          const prev = this.history[this.history.length - 1];
          if (!prev || prev.text !== text || prev.owner !== effectiveOwner) {
            this.history.push({ owner: effectiveOwner, reason, text, tick: snap.tick });
            if (this.history.length > 8) {
              this.history.shift();
            }
          }
        }
        this.lastRowOwner = currOwner;
        this.lastRowReason = reason;
      };

      if (snap.rowEvents && snap.rowEvents.length > 0) {
        for (const ev of snap.rowEvents) {
          recordRow(ev.owner, ev.reason);
        }
      }
      recordRow(snap.rowOwner, snap.rowReason);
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
          const isCorps = snap.matchPhase.toUpperCase().includes("CORPS");
          const pauseTicks = isCorps ? CORPS_PAUSE_TICKS : TOUCH_PAUSE_TICKS;
          if (!isCorps) {
            // Capture the exact window of the phrase actions shown in the ref call
            const usedEvents = this.history.slice(-3);
            const firstEvTick = usedEvents[0]?.tick;
            const rawStart =
              firstEvTick !== undefined
                ? Math.max(this.phraseOriginTick, Math.max(snap.tick - 180, firstEvTick - 18))
                : Math.max(this.phraseOriginTick, snap.tick - 60);
            this.pendingTouchReplay = {
              startTick: Math.max(0, rawStart),
              endTick: snap.tick + 18,
              resumeTick: snap.tick + pauseTicks,
              touchTick: snap.tick,
            };
          }
          this.playSequence(calls, snap.tick + pauseTicks - 1);
        }
      }
      this.history = [];
    } else if (!halted && this.wasHalted) {
      // Returned to En Garde lines for the next touch (after touch, off-target, simultaneous, or corps-a-corps)
      this.history = [];
      this.phraseOriginTick = snap.tick;
      if (this.enabled && snap.winner == null) {
        this.playSequence([{ text: "READY?!" }, { text: "FENCE!" }], snap.tick, READY_STEP_DELAY_MS, READY_HOLD_MS);
      }
    }

    this.lastTick = snap.tick;
    this.lastRowOwner = snap.rowOwner === 0 || snap.rowOwner === 1 ? snap.rowOwner : null;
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

  private buildCallSequence(snap: HudSnapshot, p1Delta: number, p2Delta: number): CallLine[] {
    const phase = snap.matchPhase.toUpperCase();
    const calls: CallLine[] = [];

    // Corps-à-corps halt
    if (phase.includes("CORPS")) {
      return [{ text: "HALT!" }, { text: "CORPS-À-CORPS!" }];
    }

    const hasRow = snap.weapon === "foil" || snap.weapon === "sabre";

    if (!hasRow) {
      // Épée: no RoW — punchy single or double touch call
      if ((p1Delta > 0 && p2Delta > 0) || (snap.p1Light && snap.p2Light)) {
        return [{ text: "DOUBLE TOUCH!" }];
      }
      if (p1Delta > 0 || snap.p1Light) return [{ text: "TOUCH LEFT!" }];
      if (p2Delta > 0 || snap.p2Light) return [{ text: "TOUCH RIGHT!" }];
      return [];
    }

    // Foil / Sabre: build authentic FIE phrase calls (Attack, Beat, Line, Parry, Riposte,
    // Counter-Riposte, Remise, Counterattack) + final white verdict (max 4 lines total).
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

    const winner: 0 | 1 | null =
      !isSimultaneous && !isOffTarget
        ? p1Delta > 0 || phaseP1 || (snap.p1Light && !snap.p2Light)
          ? 0
          : p2Delta > 0 || phaseP2 || (snap.p2Light && !snap.p1Light)
            ? 1
            : null
        : null;

    if (!isSimultaneous && !isOffTarget && winner === null) {
      return [];
    }

    // Analyze active phrase state without letting stale earlier parries / attack-nos override a fresh action
    const lastEv = this.history.length > 0 ? this.history[this.history.length - 1] : null;
    const activeReason = snap.rowReason !== "Neutral" ? snap.rowReason : (lastEv?.reason ?? "Neutral");
    const activeOwner: 0 | 1 | null =
      snap.rowOwner === 0 || snap.rowOwner === 1
        ? snap.rowOwner
        : lastEv && (lastEv.owner === 0 || lastEv.owner === 1) && activeReason !== "Attack-No"
          ? (lastEv.owner as 0 | 1)
          : null;

    // Count contiguous trailing Parry-Riposte exchanges only when Parry-Riposte is STILL the active RoW
    let parryChainCount = 0;
    if (activeReason === "Parry-Riposte") {
      for (let i = this.history.length - 1; i >= 0; i--) {
        if (this.history[i].reason === "Parry-Riposte") {
          parryChainCount += 1;
        } else {
          break;
        }
      }
      if (parryChainCount === 0) parryChainCount = 1;
    }
    const activeParryOwner: 0 | 1 | null = activeReason === "Parry-Riposte" ? activeOwner : null;
    const endedOnAttackNo = activeReason === "Attack-No" || lastEv?.reason === "Attack-No";
    const attackNoOwner: 0 | 1 | null =
      endedOnAttackNo && lastEv && (lastEv.owner === 0 || lastEv.owner === 1)
        ? (lastEv.owner as 0 | 1)
        : null;

    const tail: CallLine[] = [];

    if (isSimultaneous) {
      tail.push({ text: "SIMULTANEOUS!" }, { text: "NO TOUCH!" });
    } else if (isOffTarget) {
      const offOwner: 0 | 1 | null =
        snap.p1OffTarget && !snap.p2OffTarget
          ? 0
          : snap.p2OffTarget && !snap.p1OffTarget
            ? 1
            : null;
      if (offOwner !== null && activeOwner !== null && offOwner !== activeOwner) {
        // Non-priority fencer hit off-target: Remise if they were parried or missed Attack-No, else Counterattack
        const wasLostPriority =
          (activeParryOwner !== null && activeParryOwner !== offOwner) ||
          (endedOnAttackNo && attackNoOwner === offOwner);
        tail.push({
          text: wasLostPriority ? "REMISE!" : "COUNTERATTACK!",
          owner: offOwner,
        });
      } else if (offOwner !== null && activeParryOwner === offOwner) {
        tail.push({
          text: parryChainCount >= 2 ? "COUNTER-RIPOSTE!" : "RIPOSTE!",
          owner: offOwner,
        });
      }
      tail.push({ text: "OFF-TARGET!", owner: offOwner }, { text: "NO TOUCH!" });
    } else if (winner !== null) {
      const loser: 0 | 1 = winner === 0 ? 1 : 0;
      const loserLit = loser === 0 ? snap.p1Light || snap.p1OffTarget : snap.p2Light || snap.p2OffTarget;

      // Did the winner score via an active Riposte / Counter-Riposte?
      if (activeParryOwner === winner) {
        if (loserLit) {
          // Original attacker tried to remise into the riposte
          tail.push({ text: "REMISE!", owner: loser });
        }
        tail.push({
          text: parryChainCount >= 2 ? "COUNTER-RIPOSTE!" : "RIPOSTE!",
          owner: winner,
        });
      } else if (activeOwner !== null && winner !== activeOwner) {
        // Winner scored WITHOUT Right-of-Way:
        // Remise if they were actively parried or just had Attack-No, else Counterattack!
        const wasLostPriority =
          (activeParryOwner !== null && activeParryOwner !== winner) ||
          (endedOnAttackNo && attackNoOwner === winner);
        tail.push({
          text: wasLostPriority ? "REMISE!" : "COUNTERATTACK!",
          owner: winner,
        });
      } else if (endedOnAttackNo && attackNoOwner === winner) {
        // Same fencer retried after Attack-No and scored
        tail.push({ text: "REMISE!", owner: winner });
      } else if (loserLit) {
        // Winner held Attack/Beat/Line priority and opponent counterattacked into it
        tail.push({ text: "COUNTERATTACK!", owner: loser });
      }

      tail.push({ text: winner === 0 ? "TOUCH LEFT!" : "TOUCH RIGHT!" });
    }

    // Reserve space for the final verdict + key resolution calls, then prepend the latest RoW setup calls
    const trimmedTail = tail.length > MAX_CALLS ? tail.slice(-MAX_CALLS) : tail;
    const maxPrefix = Math.max(0, MAX_CALLS - trimmedTail.length);
    const prefix = maxPrefix > 0 ? this.history.slice(-maxPrefix) : [];

    for (const ev of prefix) {
      calls.push({ text: ev.text, owner: ev.owner });
    }
    for (const line of trimmedTail) {
      if (calls.length < MAX_CALLS) {
        calls.push(line);
      }
    }
    return calls;
  }

  private playSequence(
    calls: CallLine[],
    pauseAtTick: number,
    stepDelayMs: number = STEP_DELAY_MS,
    holdAfterAllMs: number = HOLD_AFTER_ALL_MS,
  ): void {
    this.clearDisplay();
    this.holding = true;
    this.pauseAtTick = pauseAtTick;

    calls.forEach((line, i) => {
      const id = window.setTimeout(() => {
        const el = document.createElement("div");
        el.className = "ref-call-line";
        const isLast = i === calls.length - 1;
        if (isLast) {
          el.classList.add("ref-call-verdict");
        } else if (line.owner === 0) {
          el.classList.add("ref-call-left");
        } else if (line.owner === 1) {
          el.classList.add("ref-call-right");
        }
        if (i > 0) {
          const arrow = document.createElement("span");
          arrow.className = "ref-call-arrow";
          arrow.setAttribute("aria-hidden", "true");
          arrow.innerHTML =
            '<svg viewBox="0 0 28 28" focusable="false"><polygon points="5,4 24,14 5,24 10,14" /></svg>';
          this.root.appendChild(arrow);
        }
        el.textContent = line.text;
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

/**
 * Timestamp-driven Referee Callout tracker for offscreen 2D Canvas `.webm` video rendering.
 * Reuses the exact phrase-classification and pause-clamping logic of `RefCalloutOverlay`
 * without DOM nodes or `window.setTimeout` jitter.
 */
export class HeadlessRefCalloutTracker {
  private readonly delegate: RefCalloutOverlay;
  private activeCalls: CallLine[] = [];
  private seqStartMs = 0;
  private stepDelayMs = STEP_DELAY_MS;
  private holdAfterAllMs = HOLD_AFTER_ALL_MS;
  private pauseAtTick: number | null = null;
  private lastTick = -1;

  constructor() {
    // Reuse RefCalloutOverlay's exact RoW history & sequence builder via a detached dummy host
    const dummy = document.createElement("div");
    this.delegate = new RefCalloutOverlay(dummy);
    // Intercept playSequence by overriding on instance so no timers/DOM mutations run
    (this.delegate as unknown as {
      playSequence: (
        calls: CallLine[],
        pauseAtTick: number,
        stepDelayMs?: number,
        holdAfterAllMs?: number,
      ) => void;
    }).playSequence = (
      calls: CallLine[],
      pauseAtTick: number,
      stepDelayMs: number = STEP_DELAY_MS,
      holdAfterAllMs: number = HOLD_AFTER_ALL_MS,
    ) => {
      this.activeCalls = calls;
      this.seqStartMs = this.currentNowMs;
      this.stepDelayMs = stepDelayMs;
      this.holdAfterAllMs = holdAfterAllMs;
      this.pauseAtTick = pauseAtTick;
    };
  }

  private currentNowMs = 0;

  public update(snap: HudSnapshot, nowMs: number): void {
    this.currentNowMs = nowMs;
    this.lastTick = snap.tick;
    this.delegate.update(snap);
  }

  private totalDurationMs(): number {
    if (this.activeCalls.length === 0) return 0;
    return (this.activeCalls.length - 1) * this.stepDelayMs + this.holdAfterAllMs + FADE_OUT_MS;
  }

  public isActive(nowMs: number): boolean {
    if (this.activeCalls.length === 0) return false;
    return nowMs - this.seqStartMs < this.totalDurationMs();
  }

  public isHolding(nowMs: number): boolean {
    if (!this.isActive(nowMs)) return false;
    return this.pauseAtTick === null || this.lastTick >= this.pauseAtTick;
  }

  public getPauseAtTick(nowMs: number): number | null {
    return this.isActive(nowMs) ? this.pauseAtTick : null;
  }

  public consumePendingTouchReplay(): TouchReplayWindow | null {
    return this.delegate.consumePendingTouchReplay();
  }

  public clearPendingTouchReplay(): void {
    this.delegate.clearPendingTouchReplay();
  }

  public getRenderState(nowMs: number): RefCallRenderState | null {
    if (this.activeCalls.length === 0) return null;
    const elapsed = nowMs - this.seqStartMs;
    const total = this.totalDurationMs();
    if (elapsed < 0 || elapsed >= total) {
      this.activeCalls = [];
      this.pauseAtTick = null;
      return null;
    }

    const lines: RenderedRefCallLine[] = [];
    for (let i = 0; i < this.activeCalls.length; i++) {
      const startAt = i * this.stepDelayMs;
      if (elapsed >= startAt) {
        const line = this.activeCalls[i];
        lines.push({
          text: line.text,
          owner: line.owner,
          isVerdict: i === this.activeCalls.length - 1,
          ageMs: elapsed - startAt,
        });
      }
    }

    const fadeStart = (this.activeCalls.length - 1) * this.stepDelayMs + this.holdAfterAllMs;
    const fadeAlpha =
      elapsed <= fadeStart ? 1.0 : Math.max(0, 1 - (elapsed - fadeStart) / FADE_OUT_MS);
    return { lines, fadeAlpha };
  }
}
