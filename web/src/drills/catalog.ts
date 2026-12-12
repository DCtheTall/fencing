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
];

export function getDrillById(id: string): DrillDefinition | undefined {
  return DRILL_CATALOG.find((d) => d.id === id);
}
