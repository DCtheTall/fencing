import { ARM, FOOTWORK, GUARD_LINE, STANCE_DEPTH } from "../input/types";
import type { DrillDefinition } from "./types";

const TARGET_MIN_M = 1.80;
const TARGET_MAX_M = 2.35;
const HOLD_TARGET_SECS = 3.0;
const TOO_CLOSE_M = 0.72;
const TOO_FAR_M = 3.60;

/**
 * Registry of all human training drills.
 *
 * Currently contains one simple verification drill ("Distance & Measure Hold") paired with
 * `DistancePacerCoach` (`coach:epee:distance_pacer`) to exercise the full drill engine
 * (non-touch footwork criteria, explanatory briefing text, live gauge, and coach bot bridge).
 */
export const DRILL_CATALOG: readonly DrillDefinition[] = [
  {
    id: "footwork_distance_hold",
    title: "Distance & Measure Hold",
    stage: 0,
    category: "footwork",
    weapon: "epee",
    targetReps: 3,
    summary: "Track the pacing coach and hold lunge measure (1.80m – 2.35m) for 3.0 seconds.",
    instructions:
      "Match the Distance Pacer Coach's advances and retreats using smooth footwork. Keep your separation inside the green measure band without crowding into corps-à-corps or retreating out of range.",
    criteria: [
      `Stay between ${TARGET_MIN_M.toFixed(2)} m and ${TARGET_MAX_M.toFixed(2)} m for ${HOLD_TARGET_SECS.toFixed(1)} s cumulative per rep.`,
      `Do not crowd closer than ${TOO_CLOSE_M.toFixed(2)} m or retreat past ${TOO_FAR_M.toFixed(2)} m.`,
      "No touch required — focus purely on reading the coach's pace and controlling distance.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:distance_pacer",
      label: "Distance Pacer Coach",
      description: "Steadily alternates slow advances and retreats in neutral Sixte guard.",
      options: {
        cycleSecs: 3.6,
        minDistM: 1.75,
        maxDistM: 2.65,
      },
      // Identical scripted fallback if the Vite Python bot bridge is offline
      fallbackStep: ({ snap, repElapsedSecs }) => {
        const phase = (repElapsedSecs % 3.6) / 3.6;
        let footwork: number = FOOTWORK.IDLE;
        if (phase < 0.35 && snap.distance > 1.75) {
          footwork = FOOTWORK.ADVANCE;
        } else if (phase >= 0.50 && phase < 0.85 && snap.distance < 2.65) {
          footwork = FOOTWORK.RETREAT;
        }
        return {
          footwork,
          arm: ARM.NEUTRAL,
          line: GUARD_LINE.SIXTE,
          wristPitch: 0,
          wristYaw: 0,
          stance: STANCE_DEPTH.STANDARD,
        };
      },
    },
    startPositions: { p1X: -1.05, p2X: 1.05 },
    evaluateTick: (snap, _prevSnap, state, dt) => {
      const distM = snap.distance;
      const inZone = distM >= TARGET_MIN_M && distM <= TARGET_MAX_M;
      const held = (state.metrics.heldSecs ?? 0) + (inZone ? dt : 0);
      state.metrics.heldSecs = held;

      const gauge = {
        label: "Measure Distance",
        value: distM,
        min: 0.6,
        max: 3.8,
        targetMin: TARGET_MIN_M,
        targetMax: TARGET_MAX_M,
        unit: "m",
        inZone,
        textValue: `${distM.toFixed(2)} m`,
      };

      if (distM < TOO_CLOSE_M) {
        return {
          status: "failed",
          progress: Math.min(1, held / HOLD_TARGET_SECS),
          statusText: "Too close — corps-à-corps!",
          feedback: `Crowded inside ${TOO_CLOSE_M.toFixed(2)} m — retreat sooner as the coach steps in.`,
          gauge,
        };
      }
      if (distM > TOO_FAR_M) {
        return {
          status: "failed",
          progress: Math.min(1, held / HOLD_TARGET_SECS),
          statusText: "Out of measure!",
          feedback: `Drifted past ${TOO_FAR_M.toFixed(2)} m — follow the coach's retreat to keep pressure.`,
          gauge,
        };
      }
      if (held >= HOLD_TARGET_SECS) {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean measure hold!",
          feedback: `Held ${TARGET_MIN_M.toFixed(2)}–${TARGET_MAX_M.toFixed(2)} m for ${HOLD_TARGET_SECS.toFixed(1)} s (${state.elapsedSecs.toFixed(1)} s total).`,
          gauge,
        };
      }

      const pct = Math.min(1, held / HOLD_TARGET_SECS);
      return {
        status: "running",
        progress: pct,
        statusText: inZone
          ? `In measure! Hold ${held.toFixed(1)} / ${HOLD_TARGET_SECS.toFixed(1)} s`
          : distM < TARGET_MIN_M
            ? `Too close (${distM.toFixed(2)} m) — step back`
            : `Too far (${distM.toFixed(2)} m) — step in`,
        gauge,
      };
    },
  },
  {
    id: "offensive_straight_lunge",
    title: "Straight Extension & Lunge Finish",
    stage: 1,
    category: "offensive",
    weapon: "epee",
    targetReps: 3,
    summary: "Extend your sword arm first, then drive a clean single-light straight lunge.",
    instructions:
      "The Open-Line Target Coach holds a calm low-outside guard at lunge measure (~2.15 m). Step into the green lunge zone, extend your arm to threaten the torso, and finish with a crisp lunge.",
    criteria: [
      "Extend your sword arm before/during the finish (arm extension ≥ 65%).",
      "Land a clean single-light touch (Red light only, no double touch).",
      "Finish within 8.0 seconds per rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:open_line_target",
      label: "Open-Line Target Coach",
      description: "Steps into lunge measure (~2.15 m) and holds an open low-outside guard.",
      options: { targetDistM: 2.15 },
      fallbackStep: ({ snap }) => {
        let footwork: number = FOOTWORK.IDLE;
        if (snap.distance > 2.27) footwork = FOOTWORK.ADVANCE;
        else if (snap.distance < 1.90) footwork = FOOTWORK.RETREAT;
        return {
          footwork,
          arm: ARM.RETRACT,
          line: GUARD_LINE.OCTAVE,
          wristPitch: -0.25,
          wristYaw: 0.25,
          stance: STANCE_DEPTH.STANDARD,
        };
      },
    },
    startPositions: { p1X: -1.20, p2X: 1.20 },
    evaluateTick: (snap, prevSnap, state, _dt) => {
      const distM = snap.distance;
      const inLungeRange = distM >= 1.85 && distM <= 2.38;
      if (snap.p1ArmExt >= 0.65) {
        state.metrics.extended = 1;
      }
      const hasExtended = (state.metrics.extended ?? 0) > 0;
      const p1Scored =
        snap.p1Light || (prevSnap !== null && snap.p1Score > prevSnap.p1Score);
      const p2Hit =
        snap.p2Light || (prevSnap !== null && snap.p2Score > prevSnap.p2Score);

      const gauge = {
        label: "Lunge Measure",
        value: distM,
        min: 1.0,
        max: 3.2,
        targetMin: 1.85,
        targetMax: 2.38,
        unit: "m",
        inZone: inLungeRange,
        textValue: `${distM.toFixed(2)} m · Arm ${Math.round(snap.p1ArmExt * 100)}%`,
      };

      if (p2Hit && !p1Scored) {
        return {
          status: "failed",
          progress: 0,
          statusText: "Hit by coach!",
          feedback: "Coach scored — keep your point online and extend before lunging.",
          gauge,
        };
      }
      if (p1Scored && p2Hit) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Double touch!",
          feedback: "Double touch — aim for a clean single light by extending first.",
          gauge,
        };
      }
      if (p1Scored) {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean straight lunge!",
          feedback: `Single-light finish in ${state.elapsedSecs.toFixed(2)} s (dist ${distM.toFixed(2)} m).`,
          gauge,
        };
      }
      if (state.elapsedSecs >= 8.0) {
        return {
          status: "failed",
          progress: 0,
          statusText: "Time expired",
          feedback: "Rep timed out (8.0 s) — step into lunge measure, extend, and lunge.",
          gauge,
        };
      }

      const progress = hasExtended ? 0.5 : inLungeRange ? 0.25 : 0;
      return {
        status: "running",
        progress,
        statusText: !inLungeRange
          ? distM > 2.38
            ? `Close into lunge measure (${distM.toFixed(2)} m)`
            : `Slightly close (${distM.toFixed(2)} m) — extend & finish`
          : hasExtended
            ? "Arm extended — LUNGE to finish!"
            : "In lunge measure — extend your arm & lunge!",
        gauge,
      };
    },
  },
  {
    id: "defensive_parry_riposte",
    title: "Parry & Riposte",
    stage: 1,
    category: "defensive",
    weapon: "epee",
    targetReps: 3,
    summary: "Deflect the coach's straight lunge with a clean blade parry, then riposte within 1.6 s.",
    instructions:
      "The Straight Lunge Feeder telegraphs an extension and lunges straight into your Quarte line every ~2.8 s. Meet the blade with a Quarte or Sixte parry to deflect the attack without getting hit, then immediately extend to land your riposte.",
    criteria: [
      "Register a blade parry (Blade Contact, Beat, or Guard Block) without getting hit.",
      "Land a clean riposte touch within 1.6 seconds after parrying.",
      "Getting hit before parrying fails the rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:straight_lunge_feeder",
      label: "Straight Lunge Feeder",
      description: "Delivers a telegraphed straight lunge every ~2.8 s, pausing for your parry-riposte.",
      options: { cycleSecs: 2.8 },
      fallbackStep: ({ snap, repElapsedSecs }) => {
        const t = repElapsedSecs % 2.8;
        if (t < 0.85) {
          let footwork: number = FOOTWORK.IDLE;
          if (snap.distance > 2.25) footwork = FOOTWORK.ADVANCE;
          else if (snap.distance < 1.95) footwork = FOOTWORK.RETREAT;
          return {
            footwork,
            arm: ARM.NEUTRAL,
            line: GUARD_LINE.SIXTE,
            wristPitch: 0,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        if (t < 1.10) {
          return {
            footwork: snap.distance > 2.15 ? FOOTWORK.ADVANCE : FOOTWORK.IDLE,
            arm: ARM.EXTEND,
            line: GUARD_LINE.QUARTE,
            wristPitch: 0.02,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        if (t < 1.65) {
          return {
            footwork: FOOTWORK.LUNGE,
            arm: ARM.EXTEND,
            line: GUARD_LINE.QUARTE,
            wristPitch: 0.02,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        return {
          footwork: FOOTWORK.RECOVER,
          arm: ARM.NEUTRAL,
          line: GUARD_LINE.SIXTE,
          wristPitch: 0,
          wristYaw: 0,
          stance: STANCE_DEPTH.STANDARD,
        };
      },
    },
    startPositions: { p1X: -1.15, p2X: 1.15 },
    evaluateTick: (snap, prevSnap, state, dt) => {
      const RIPOSTE_WINDOW_SECS = 1.6;
      const events =
        snap.tickEvents && snap.tickEvents.length > 0
          ? snap.tickEvents
          : snap.tickEvent
            ? [snap.tickEvent]
            : [];
      const madeBladeContact = events.some(
        (e) =>
          e.kind === "Blade Contact" ||
          e.kind === "Blade Beat" ||
          e.kind === "Guard Block",
      );
      const p1Hit =
        snap.p1Light || (prevSnap !== null && snap.p1Score > prevSnap.p1Score);
      const p2Hit =
        snap.p2Light || (prevSnap !== null && snap.p2Score > prevSnap.p2Score);

      let parried = (state.metrics.parried ?? 0) > 0;
      if (!parried && madeBladeContact && !p2Hit) {
        parried = true;
        state.metrics.parried = 1;
        state.metrics.riposteElapsed = 0;
      } else if (parried) {
        state.metrics.riposteElapsed = (state.metrics.riposteElapsed ?? 0) + dt;
      }

      const riposteElapsed = state.metrics.riposteElapsed ?? 0;
      const gauge = parried
        ? {
            label: "Riposte Window",
            value: Math.max(0, RIPOSTE_WINDOW_SECS - riposteElapsed),
            min: 0,
            max: RIPOSTE_WINDOW_SECS,
            targetMin: 0.25,
            targetMax: RIPOSTE_WINDOW_SECS,
            unit: "s",
            inZone: riposteElapsed <= RIPOSTE_WINDOW_SECS,
            textValue: `${Math.max(0, RIPOSTE_WINDOW_SECS - riposteElapsed).toFixed(2)} s left`,
          }
        : {
            label: "Incoming Attack Distance",
            value: snap.distance,
            min: 0.8,
            max: 3.0,
            targetMin: 1.4,
            targetMax: 2.3,
            unit: "m",
            inZone: snap.distance <= 2.3,
            textValue: `${snap.distance.toFixed(2)} m · Ready to Parry`,
          };

      if (p2Hit && !p1Hit) {
        return {
          status: "failed",
          progress: parried ? 0.5 : 0,
          statusText: "Hit by coach's lunge!",
          feedback: parried
            ? "Coach hit through — keep the line closed as you riposte."
            : "Coach's lunge landed — close Quarte (4) or Sixte (6) to deflect the blade.",
          gauge,
        };
      }
      if (p1Hit && parried) {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean Parry-Riposte!",
          feedback: `Parry-riposte landed in ${riposteElapsed.toFixed(2)} s!`,
          gauge,
        };
      }
      if (p1Hit && !parried) {
        return {
          status: "failed",
          progress: 0.25,
          statusText: "Counterattacked without parrying",
          feedback: "You scored without blade contact — parry the incoming blade first, then riposte.",
          gauge,
        };
      }
      if (parried && riposteElapsed > RIPOSTE_WINDOW_SECS) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Riposte window expired",
          feedback: `Parried cleanly, but riposte took > ${RIPOSTE_WINDOW_SECS.toFixed(1)} s — extend immediately off the parry!`,
          gauge,
        };
      }

      return {
        status: "running",
        progress: parried ? 0.55 : 0.1,
        statusText: parried
          ? "PARRIED! Extend & riposte now!"
          : "Wait for the coach's lunge — close line to PARRY!",
        gauge,
      };
    },
  },
];

export function getDrillById(id: string): DrillDefinition | undefined {
  return DRILL_CATALOG.find((d) => d.id === id);
}
