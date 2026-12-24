import { ARM, FOOTWORK, GUARD_LINE, STANCE_DEPTH } from "../input/types";
import type { DrillDefinition } from "./types";

const TARGET_MIN_M = 2.20;
const TARGET_MAX_M = 2.70;
const HOLD_TARGET_SECS = 4.0;
const TOO_CLOSE_M = 0.72;
const TOO_FAR_M = 3.95;

interface CueStep {
  kind: "line" | "stance";
  target: string;
  prompt: string;
  fastSecs: number;
  gamepad: string;
  kbm: string;
}

const POINT_WEAPON_CUES: readonly CueStep[] = [
  { kind: "line", target: "Quarte (4)", prompt: "Guard: Quarte (4)", fastSecs: 0.85, gamepad: "X (□)", kbm: "4" },
  { kind: "stance", target: "Deep", prompt: "Stance: DEEP", fastSecs: 1.25, gamepad: "D-Pad Down", kbm: "S / ↓" },
  { kind: "line", target: "Octave (8)", prompt: "Guard: Octave (8)", fastSecs: 0.85, gamepad: "B (○)", kbm: "8" },
  { kind: "stance", target: "High", prompt: "Stance: HIGH", fastSecs: 1.25, gamepad: "D-Pad Up", kbm: "W / ↑" },
  { kind: "line", target: "Septime (7)", prompt: "Guard: Septime (7)", fastSecs: 0.85, gamepad: "A (✕)", kbm: "7" },
  { kind: "stance", target: "Duck", prompt: "Stance: DUCK", fastSecs: 1.25, gamepad: "Hold D-Pad Down", kbm: "S / ↓ (x3)" },
  { kind: "line", target: "Sixte (6)", prompt: "Guard: Sixte (6)", fastSecs: 0.85, gamepad: "Y (△)", kbm: "6" },
  { kind: "stance", target: "Standard", prompt: "Stance: STANDARD", fastSecs: 1.25, gamepad: "D-Pad Up", kbm: "W / ↑" },
];

const SABRE_CUES: readonly CueStep[] = [
  { kind: "line", target: "Quarte (4)", prompt: "Guard: Quarte (4)", fastSecs: 0.85, gamepad: "X (□)", kbm: "4" },
  { kind: "stance", target: "Deep", prompt: "Stance: DEEP", fastSecs: 1.25, gamepad: "D-Pad Down", kbm: "S / ↓" },
  { kind: "line", target: "Quinte (5)", prompt: "Guard: Quinte (5)", fastSecs: 0.85, gamepad: "Y (△)", kbm: "5" },
  { kind: "stance", target: "High", prompt: "Stance: HIGH", fastSecs: 1.25, gamepad: "D-Pad Up", kbm: "W / ↑" },
  { kind: "line", target: "Prime (1)", prompt: "Guard: Prime (1)", fastSecs: 0.85, gamepad: "Hold LB + X (□)", kbm: "1" },
  { kind: "stance", target: "Duck", prompt: "Stance: DUCK", fastSecs: 1.25, gamepad: "Hold D-Pad Down", kbm: "S / ↓ (x3)" },
  { kind: "line", target: "Seconde (2)", prompt: "Guard: Seconde (2)", fastSecs: 0.85, gamepad: "A (✕)", kbm: "2" },
  { kind: "stance", target: "Standard", prompt: "Stance: STANDARD", fastSecs: 1.25, gamepad: "D-Pad Up", kbm: "W / ↑" },
  { kind: "line", target: "Tierce (3)", prompt: "Guard: Tierce (3)", fastSecs: 0.85, gamepad: "B (○)", kbm: "3" },
];

interface AimZone {
  label: string;
  pitchMin: number;
  pitchMax: number;
  maxAbsYaw: number;
}

const WRIST_AIM_ZONES: readonly AimZone[] = [
  { label: "Mask / High", pitchMin: 14, pitchMax: 48, maxAbsYaw: 22 },
  { label: "Chest / Center", pitchMin: -8, pitchMax: 8, maxAbsYaw: 16 },
  { label: "Wrist / Foot (Low)", pitchMin: -36, pitchMax: -14, maxAbsYaw: 24 },
];

function staticDummyFallback(defaultLine: number) {
  return () => ({
    footwork: FOOTWORK.IDLE,
    arm: ARM.NEUTRAL,
    line: defaultLine,
    wristPitch: 0,
    wristYaw: 0,
    stance: STANCE_DEPTH.STANDARD,
  });
}

function makeCueEvaluator(cues: readonly CueStep[]): DrillDefinition["evaluateTick"] {
  const MAX_CUE_SECS = 3.2;
  return (snap, _prevSnap, state, dt) => {
    const idx = Math.floor(state.metrics.cueIdx ?? 0);
    const cue = cues[Math.min(idx, cues.length - 1)];
    const cueElapsed = (state.metrics.cueElapsed ?? 0) + dt;
    state.metrics.cueElapsed = cueElapsed;

    const matched =
      cue.kind === "line" ? snap.p1Line === cue.target : snap.p1Stance === cue.target;

    if (matched) {
      const nextIdx = idx + 1;
      const totalRt = (state.metrics.totalRt ?? 0) + cueElapsed;
      state.metrics.totalRt = totalRt;
      state.metrics.cueIdx = nextIdx;
      state.metrics.cueElapsed = 0;

      if (nextIdx >= cues.length) {
        const avgRt = totalRt / cues.length;
        return {
          status: "passed",
          progress: 1,
          statusText: `All ${cues.length} cues hit!`,
          feedback: `Completed ${cues.length} transitions — avg response ${(avgRt * 1000).toFixed(0)} ms.`,
          gauge: {
            label: "Cue Response Time",
            value: avgRt,
            min: 0,
            max: MAX_CUE_SECS,
            targetMin: 0,
            targetMax: 1.0,
            unit: "s",
            inZone: avgRt <= 1.0,
            textValue: `Avg ${(avgRt * 1000).toFixed(0)} ms`,
          },
        };
      }
    } else if (cueElapsed > MAX_CUE_SECS) {
      return {
        status: "failed",
        progress: idx / cues.length,
        statusText: `Missed cue: ${cue.prompt}`,
        feedback: `Timed out (${MAX_CUE_SECS.toFixed(1)} s) waiting for ${cue.prompt}. Current: ${cue.kind === "line" ? snap.p1Line : snap.p1Stance}.`,
        gauge: {
          label: `Cue ${idx + 1}/${cues.length}: ${cue.prompt}`,
          value: cueElapsed,
          min: 0,
          max: MAX_CUE_SECS,
          targetMin: 0,
          targetMax: cue.fastSecs,
          unit: "s",
          inZone: false,
          textValue: `${cueElapsed.toFixed(2)} s`,
        },
      };
    }

    const activeIdx = Math.floor(state.metrics.cueIdx ?? 0);
    const activeCue = cues[Math.min(activeIdx, cues.length - 1)];
    const activeElapsed = state.metrics.cueElapsed ?? 0;

    return {
      status: "running",
      progress: activeIdx / cues.length,
      statusText: `Cue ${activeIdx + 1}/${cues.length} → ${activeCue.prompt}`,
      activeControls: [
        { action: activeCue.prompt, gamepad: activeCue.gamepad, kbm: activeCue.kbm },
      ],
      gauge: {
        label: `Target: ${activeCue.prompt}`,
        value: activeElapsed,
        min: 0,
        max: MAX_CUE_SECS,
        targetMin: 0,
        targetMax: activeCue.fastSecs,
        unit: "s",
        inZone: activeElapsed <= activeCue.fastSecs,
        textValue: `${(activeElapsed * 1000).toFixed(0)} ms`,
      },
    };
  };
}

/**
 * Registry of all human training drills.
 */
export const DRILL_CATALOG: readonly DrillDefinition[] = [
  // =========================================================================
  // STAGE 0 — CONTROLS, FOOTWORK & BIOMECHANICS
  // =========================================================================
  {
    id: "footwork_distance_hold",
    title: "0.1 · Distance & Measure Calibration",
    stage: 0,
    category: "footwork",
    weapon: "any",
    targetReps: 3,
    summary: `Track the pacing dummy and hold lunge measure (${TARGET_MIN_M.toFixed(2)}m – ${TARGET_MAX_M.toFixed(2)}m) for ${HOLD_TARGET_SECS.toFixed(1)}s per rep.`,
    instructions:
      "Match the Distance Pacer Coach's advances and retreats using smooth footwork. Keep your separation inside the green measure band without crowding into corps-à-corps or drifting out of range.",
    controls: [
      { action: "Advance / Retreat", gamepad: "Left Stick L/R", kbm: "A / D or ← / →" },
      { action: "Micro-Step / Brake", gamepad: "D-Pad L/R", kbm: "Tap A / D" },
      { action: "Reset Rep", gamepad: "Start", kbm: "R" },
    ],
    criteria: [
      `Stay between ${TARGET_MIN_M.toFixed(2)} m and ${TARGET_MAX_M.toFixed(2)} m for ${HOLD_TARGET_SECS.toFixed(1)} s cumulative per rep.`,
      `Do not crowd closer than ${TOO_CLOSE_M.toFixed(2)} m or retreat past ${TOO_FAR_M.toFixed(2)} m.`,
      "No touch required — focus purely on reading the coach's pace and controlling measure.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:distance_pacer",
      label: "Distance Pacer Coach",
      description: "Steadily alternates slow advances and retreats in neutral Sixte guard.",
      options: {
        cycleSecs: 3.6,
        minDistM: 2.15,
        maxDistM: 3.00,
      },
      // Identical scripted fallback if the Vite Python bot bridge is offline
      fallbackStep: ({ snap, repElapsedSecs }) => {
        const phase = (repElapsedSecs % 3.6) / 3.6;
        let footwork: number = FOOTWORK.IDLE;
        if (phase < 0.35 && snap.distance > 2.15) {
          footwork = FOOTWORK.ADVANCE;
        } else if (phase >= 0.50 && phase < 0.85 && snap.distance < 3.00) {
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
    startPositions: { p1X: -1.22, p2X: 1.22 },
    evaluateTick: (snap, _prevSnap, state, dt) => {
      const distM = snap.distance;
      const inZone = distM >= TARGET_MIN_M && distM <= TARGET_MAX_M;
      const held = (state.metrics.heldSecs ?? 0) + (inZone ? dt : 0);
      state.metrics.heldSecs = held;

      const gauge = {
        label: "Measure Distance",
        value: distM,
        min: 0.6,
        max: 4.1,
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
      const activeControls = inZone
        ? [
            { action: "Track Coach Pace", gamepad: "Left Stick L/R", kbm: "A / D" },
            { action: "Fine Adjust", gamepad: "D-Pad L/R", kbm: "Tap A / D" },
          ]
        : distM < TARGET_MIN_M
          ? [{ action: "Step Back (Retreat)", gamepad: "Left Stick Left", kbm: "A / ←" }]
          : [{ action: "Step In (Advance)", gamepad: "Left Stick Right", kbm: "D / →" }];
      return {
        status: "running",
        progress: pct,
        statusText: inZone
          ? `In measure! Hold ${held.toFixed(1)} / ${HOLD_TARGET_SECS.toFixed(1)} s`
          : distM < TARGET_MIN_M
            ? `Too close (${distM.toFixed(2)} m) — step back`
            : `Too far (${distM.toFixed(2)} m) — step in`,
        activeControls,
        gauge,
      };
    },
  },
  {
    id: "stage0_com_lunge_balance",
    title: "0.2 · CoM Balance & Lunge Timing",
    stage: 0,
    category: "footwork",
    weapon: "any",
    targetReps: 5,
    summary: "Launch 5 clean full-power lunges from optimal measure with balanced CoM, then recover.",
    instructions:
      "Step into optimal lunge distance (1.90m – 2.55m), let your Center of Mass settle into the green balance zone (Lunge Power ≥ 95%), launch a lunge, and immediately recover back to En Garde. Rapid direction spamming shifts your CoM and saps lunge power.",
    controls: [
      { action: "Advance / Retreat", gamepad: "Left Stick L/R", kbm: "A / D or ← / →" },
      { action: "Lunge (release to recover)", gamepad: "RB (R1)", kbm: "Space" },
      { action: "Reset Rep", gamepad: "Start", kbm: "R" },
    ],
    criteria: [
      "Launch your lunge from 1.90 m – 2.55 m distance.",
      "Keep CoM balanced at launch so Lunge Power is ≥ 95% (|CoM| ≤ 0.18).",
      "Recover cleanly back to En Garde immediately after the lunge.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:static_dummy",
      label: "Static Target Dummy",
      description: "Stands still in neutral Sixte so you can isolate CoM balance and lunge recovery.",
      fallbackStep: staticDummyFallback(GUARD_LINE.SIXTE),
    },
    startPositions: { p1X: -1.45, p2X: 1.45 },
    evaluateTick: (snap, _prevSnap, state, _dt) => {
      const LUNGE_MIN_M = 1.90;
      const LUNGE_MAX_M = 2.55;
      const MIN_LUNGE_MULT = 0.95;

      const distM = snap.distance;
      const inDist = distM >= LUNGE_MIN_M && distM <= LUNGE_MAX_M;
      const isBalanced = snap.p1LungeMult >= MIN_LUNGE_MULT;
      const fw = snap.p1Footwork;
      const isLunging = fw === "Lunge" || fw === "Balestra Lunge" || fw === "Lunge (Hold)";
      const isRecovering = fw === "Recover" || fw === "Reprise Recover";
      const phase = state.metrics.phase ?? 0; // 0 = prep, 1 = lunging, 2 = recovering

      const gauge = {
        label: "CoM Balance & Lunge Power",
        value: snap.p1ComOffset,
        min: -0.6,
        max: 0.6,
        targetMin: -0.18,
        targetMax: 0.18,
        inZone: isBalanced,
        textValue: `CoM ${snap.p1ComOffset >= 0 ? "+" : ""}${snap.p1ComOffset.toFixed(2)} · Power ${Math.round(snap.p1LungeMult * 100)}%`,
      };

      if (phase === 0 && isLunging) {
        if (!inDist) {
          return {
            status: "failed",
            progress: 0.2,
            statusText: "Lunged out of optimal measure!",
            feedback: `Launched from ${distM.toFixed(2)} m — step into ${LUNGE_MIN_M.toFixed(2)}–${LUNGE_MAX_M.toFixed(2)} m before lunging.`,
            gauge,
          };
        }
        if (!isBalanced) {
          return {
            status: "failed",
            progress: 0.25,
            statusText: "Off-balance lunge!",
            feedback: `Lunge power dropped to ${Math.round(snap.p1LungeMult * 100)}% (CoM ${snap.p1ComOffset.toFixed(2)}) — settle your balance before launching.`,
            gauge,
          };
        }
        state.metrics.phase = 1;
        state.metrics.launchPower = snap.p1LungeMult;
        state.metrics.launchDist = distM;
      }

      const curPhase = state.metrics.phase ?? 0;
      if (curPhase === 1) {
        if (snap.p1Light) {
          return {
            status: "passed",
            progress: 1,
            statusText: "Balanced lunge hit!",
            feedback: `Full-power lunge (${Math.round((state.metrics.launchPower ?? 1) * 100)}%) from ${(state.metrics.launchDist ?? distM).toFixed(2)} m!`,
            gauge,
          };
        }
        if (isRecovering) {
          state.metrics.phase = 2;
        } else if (fw === "En Garde") {
          return {
            status: "passed",
            progress: 1,
            statusText: "Clean balanced lunge & recovery!",
            feedback: `Power ${Math.round((state.metrics.launchPower ?? 1) * 100)}% from ${(state.metrics.launchDist ?? distM).toFixed(2)} m + crisp recovery.`,
            gauge,
          };
        }
      } else if (curPhase === 2 && fw === "En Garde") {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean balanced lunge & recovery!",
          feedback: `Power ${Math.round((state.metrics.launchPower ?? 1) * 100)}% from ${(state.metrics.launchDist ?? distM).toFixed(2)} m + crisp recovery.`,
          gauge,
        };
      }

      if (state.elapsedSecs > 10.0) {
        return {
          status: "failed",
          progress: curPhase * 0.35,
          statusText: "Rep timed out",
          feedback: "Take a smooth step into measure, launch a balanced lunge, and recover within 10 s.",
          gauge,
        };
      }

      const activePhase = state.metrics.phase ?? 0;
      const statusText =
        activePhase === 0
          ? !inDist
            ? distM > LUNGE_MAX_M
              ? `Advance into measure (${distM.toFixed(2)} m → 1.90–2.55 m)`
              : `Too close (${distM.toFixed(2)} m) — step back slightly`
            : isBalanced
              ? `Balanced (${Math.round(snap.p1LungeMult * 100)}%) — LUNGE now!`
              : `Hold a beat to settle CoM (${Math.round(snap.p1LungeMult * 100)}% < 95%)`
          : activePhase === 1
            ? "Clean launch! Release to RECOVER to En Garde"
            : "Recovering cleanly…";

      const activeControls =
        activePhase === 0
          ? !inDist
            ? distM > LUNGE_MAX_M
              ? [{ action: "Advance into Measure", gamepad: "Left Stick Right", kbm: "D / →" }]
              : [{ action: "Step Back Slightly", gamepad: "Left Stick Left", kbm: "A / ←" }]
            : isBalanced
              ? [{ action: "Launch Balanced Lunge", gamepad: "Press RB (R1)", kbm: "Space" }]
              : [{ action: "Pause to Settle CoM", gamepad: "Release Left Stick", kbm: "Release A / D" }]
          : [{ action: "Recover to En Garde", gamepad: "Release RB (R1)", kbm: "Release Space" }];

      return {
        status: "running",
        progress: activePhase === 0 ? (inDist && isBalanced ? 0.3 : 0.1) : activePhase === 1 ? 0.65 : 0.85,
        statusText,
        activeControls,
        gauge,
      };
    },
  },
  {
    id: "stage0_leap_momentum",
    title: "0.3 · The Leap & Momentum Landing",
    stage: 0,
    category: "footwork",
    weapon: "any",
    targetReps: 4,
    summary: "Trigger a forward or backward Leap and flow with your landing momentum without braking.",
    instructions:
      "Build brief forward or backward movement, trigger LEAP, and keep stepping in the same direction as you land so your CoM stays smooth. Reversing against landing momentum causes a Direction Plant penalty.",
    controls: [
      { action: "Move Fwd / Back", gamepad: "Left Stick L/R", kbm: "A / D or ← / →" },
      { action: "Balestra / Leap", gamepad: "L3 (Left Stick Click)", kbm: "Q or Shift + A" },
      { action: "Reset Rep", gamepad: "Start", kbm: "R" },
    ],
    criteria: [
      "Launch a Leap Forward or Leap Back.",
      "Continue moving with your landing momentum for 0.60 s after touchdown.",
      "Do not trigger a Direction Plant or destabilize CoM past ±0.38.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:static_dummy",
      label: "Static Target Dummy",
      description: "Stands clear at long range so you have open piste to practice forward and backward leaps.",
      fallbackStep: staticDummyFallback(GUARD_LINE.SIXTE),
    },
    startPositions: { p1X: -1.80, p2X: 2.40 },
    evaluateTick: (snap, _prevSnap, state, dt) => {
      const LAND_HOLD_SECS = 0.60;
      const MAX_COM = 0.38;
      const fw = snap.p1Footwork;
      const isLeapFwd = fw === "Leap Forward";
      const isLeapBack = fw === "Leap Back";
      const isAirborne = isLeapFwd || isLeapBack;
      const phase = state.metrics.phase ?? 0; // 0 = wait leap, 1 = airborne, 2 = landing flow

      const absCom = Math.abs(snap.p1ComOffset);
      const gauge = {
        label: "Landing CoM Stability",
        value: snap.p1ComOffset,
        min: -0.55,
        max: 0.55,
        targetMin: -0.26,
        targetMax: 0.26,
        inZone: absCom <= 0.26,
        textValue: `CoM ${snap.p1ComOffset >= 0 ? "+" : ""}${snap.p1ComOffset.toFixed(2)} · Vx ${snap.p1Vx.toFixed(2)} m/s`,
      };

      if (phase === 0 && isAirborne) {
        state.metrics.phase = 1;
        state.metrics.leapDir = isLeapFwd ? 1 : -1;
        state.metrics.landElapsed = 0;
        state.metrics.flowSecs = 0;
      } else if (phase === 1 && !isAirborne) {
        state.metrics.phase = 2;
      }

      const curPhase = state.metrics.phase ?? 0;
      if (curPhase === 2) {
        if (fw === "Direction Plant") {
          return {
            status: "failed",
            progress: 0.45,
            statusText: "Braked on landing (Direction Plant)!",
            feedback: "You reversed against your landing momentum — keep moving in your leap direction after landing.",
            gauge,
          };
        }
        if (absCom > MAX_COM) {
          return {
            status: "failed",
            progress: 0.5,
            statusText: "Off-balance landing!",
            feedback: `CoM spiked to ${snap.p1ComOffset.toFixed(2)} on landing — ride your momentum smoothly instead of braking.`,
            gauge,
          };
        }

        const dir = state.metrics.leapDir ?? 1;
        const movingWithMomentum = dir > 0 ? snap.p1Vx > 0.20 : snap.p1Vx < -0.20;
        const landElapsed = (state.metrics.landElapsed ?? 0) + dt;
        const flowSecs = (state.metrics.flowSecs ?? 0) + (movingWithMomentum ? dt : 0);
        state.metrics.landElapsed = landElapsed;
        state.metrics.flowSecs = flowSecs;

        if (landElapsed >= LAND_HOLD_SECS) {
          if (flowSecs >= 0.18) {
            return {
              status: "passed",
              progress: 1,
              statusText: "Smooth momentum landing!",
              feedback: `${dir > 0 ? "Forward" : "Backward"} leap landed cleanly with CoM ${snap.p1ComOffset.toFixed(2)}.`,
              gauge,
            };
          }
          if (landElapsed >= 0.90) {
            return {
              status: "failed",
              progress: 0.6,
              statusText: "Stopped dead after landing",
              feedback: `Keep stepping ${dir > 0 ? "forward (D)" : "backward (A)"} with your landing momentum right after touchdown.`,
              gauge,
            };
          }
        }
      }

      const dirLabel = (state.metrics.leapDir ?? 1) > 0 ? "FORWARD" : "BACKWARD";
      const landPct = Math.min(1, (state.metrics.landElapsed ?? 0) / LAND_HOLD_SECS);
      const isFwd = (state.metrics.leapDir ?? 1) > 0;
      const activeControls =
        curPhase === 0
          ? [
              { action: "Build Momentum", gamepad: "Left Stick L/R", kbm: "A / D" },
              { action: "Trigger Leap", gamepad: "L3 (Left Stick Click)", kbm: "Q or Shift + A" },
            ]
          : [
              {
                action: isFwd ? "Flow Forward on Landing" : "Flow Back on Landing",
                gamepad: isFwd ? "Hold Left Stick Right" : "Hold Left Stick Left",
                kbm: isFwd ? "Hold D / →" : "Hold A / ←",
              },
            ];
      return {
        status: "running",
        progress: curPhase === 0 ? 0.05 : curPhase === 1 ? 0.4 : 0.4 + landPct * 0.6,
        statusText:
          curPhase === 0
            ? "Move forward or back and press LEAP (Q / Shift+A)"
            : curPhase === 1
              ? `Airborne (${dirLabel}) — prepare to flow ${dirLabel} on landing!`
              : `Ride momentum ${dirLabel} cleanly (${(state.metrics.landElapsed ?? 0).toFixed(2)} / ${LAND_HOLD_SECS.toFixed(2)} s)`,
        activeControls,
        gauge,
      };
    },
  },
  {
    id: "stage0_guard_stance_epee",
    title: "0.4a · Guard Lines & Stance Depth (Foil / Épée)",
    stage: 0,
    category: "defensive",
    weapon: "point",
    targetReps: 2,
    summary: "Hit prompted point-weapon guards (4, 6, 7, 8) and stances (Deep, High, Duck, Std) on cue.",
    instructions:
      "Respond to each live prompt by switching to the requested guard line or stance depth. Stance changes have a 1-second biomechanical cooldown and apply between steps, so cues alternate lines and stances cleanly.",
    controls: [
      { action: "Guards 6 / 4 / 8 / 7", gamepad: "Y(6) · X(4) · B(8) · A(7)", kbm: "Keys 6 · 4 · 8 · 7" },
      { action: "Stance Up / Down", gamepad: "D-Pad Up / Down (Hold Dn = Duck)", kbm: "W / S or ↑ / ↓" },
      { action: "Reset Rep", gamepad: "Start", kbm: "R" },
    ],
    criteria: [
      "Match all 8 prompted guard-line & stance cues in order per rep.",
      "Hit each cue within 3.2 s (aim for the green zone: < 850 ms on lines, < 1.25 s on stances).",
      "Stand steady between steps so stance depth shifts engage immediately.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:static_dummy",
      label: "Static Target Dummy",
      description: "Passive reference dummy while you drill rapid guard-line and stance-depth transitions.",
      fallbackStep: staticDummyFallback(GUARD_LINE.SIXTE),
    },
    startPositions: { p1X: -1.30, p2X: 1.30 },
    evaluateTick: makeCueEvaluator(POINT_WEAPON_CUES),
  },
  {
    id: "stage0_guard_stance_sabre",
    title: "0.4b · Guard Lines & Stance Depth (Sabre)",
    stage: 0,
    category: "defensive",
    weapon: "sabre",
    targetReps: 2,
    summary: "Hit prompted Sabre cutting guards (3, 4, 5, 1, 2) and stance depths on cue.",
    instructions:
      "Respond to each live prompt by snapping into the requested Sabre guard or stance depth. Focus on crisp Quinte (5) head parries and Prime/Seconde (1/2) low-line transitions.",
    controls: [
      { action: "Guards 5 / 4 / 3 / 2", gamepad: "Y(5) · X(4) · B(3) · A(2)", kbm: "Keys 5 · 4 · 3 · 2" },
      { action: "Prime (1) Alt Guard", gamepad: "Hold LB + X (□)", kbm: "Key 1" },
      { action: "Stance Up / Down", gamepad: "D-Pad Up / Down (Hold Dn = Duck)", kbm: "W / S or ↑ / ↓" },
    ],
    criteria: [
      "Match all 9 prompted Sabre guard & stance cues in order per rep.",
      "Hit each cue within 3.2 s (aim for < 850 ms on guards, < 1.25 s on stances).",
      "Keep your feet settled between steps when shifting stance depth.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:sabre:static_dummy",
      label: "Static Sabre Target",
      description: "Passive Sabre reference dummy for guard-line and stance-depth transitions.",
      fallbackStep: staticDummyFallback(GUARD_LINE.TIERCE),
    },
    startPositions: { p1X: -1.30, p2X: 1.30 },
    evaluateTick: makeCueEvaluator(SABRE_CUES),
  },
  {
    id: "stage0_point_control_wrist",
    title: "0.5 · Point Control & Wrist Aiming",
    stage: 0,
    category: "offensive",
    weapon: "any",
    targetReps: 3,
    summary: "Hold an extended arm and paint 3 target heights (Mask, Chest, Wrist/Foot) with your wrist.",
    instructions:
      "Hold your sword arm extended and steadily paint each prompted target zone — Mask/High, Chest/Center, then Wrist/Foot (Low) — for 0.65 s each using wrist pitch & yaw.",
    controls: [
      { action: "Extend Arm", gamepad: "Hold RT (R2)", kbm: "Hold Left Click (click arena to lock)" },
      { action: "Wrist Aim (Pitch/Yaw)", gamepad: "Right Stick", kbm: "Mouse Move (C = center)" },
      { action: "Reset Rep", gamepad: "Start", kbm: "R" },
    ],
    criteria: [
      "Keep sword arm extended (≥ 70%) while painting each zone.",
      "Hold the tip steadily inside the green pitch window (and centered yaw) for 0.65 s per zone.",
      "Paint all 3 zones (Mask → Chest → Low) in sequence to complete each rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:static_dummy",
      label: "Static Target Dummy",
      description: "Stationary dummy positioned just outside arm's reach so you can aim cleanly without accidental hits.",
      fallbackStep: staticDummyFallback(GUARD_LINE.SIXTE),
    },
    startPositions: { p1X: -1.35, p2X: 1.35 },
    evaluateTick: (snap, _prevSnap, state, dt) => {
      const ZONE_HOLD_SECS = 0.65;
      const zoneIdx = Math.floor(state.metrics.zoneIdx ?? 0);
      const zone = WRIST_AIM_ZONES[Math.min(zoneIdx, WRIST_AIM_ZONES.length - 1)];

      const extended = snap.p1ArmExt >= 0.70;
      const pitchOk =
        snap.p1WristPitchDeg >= zone.pitchMin && snap.p1WristPitchDeg <= zone.pitchMax;
      const yawOk = Math.abs(snap.p1WristYawDeg) <= zone.maxAbsYaw;
      const inZone = extended && pitchOk && yawOk;

      let holdSecs = state.metrics.zoneHold ?? 0;
      if (inZone) {
        holdSecs += dt;
      } else {
        holdSecs = Math.max(0, holdSecs - dt * 0.5);
      }
      state.metrics.zoneHold = holdSecs;

      if (holdSecs >= ZONE_HOLD_SECS) {
        const nextIdx = zoneIdx + 1;
        state.metrics.zoneIdx = nextIdx;
        state.metrics.zoneHold = 0;

        if (nextIdx >= WRIST_AIM_ZONES.length) {
          return {
            status: "passed",
            progress: 1,
            statusText: "All 3 target zones painted!",
            feedback: `Clean point control across Mask, Chest, and Low lines in ${state.elapsedSecs.toFixed(1)} s.`,
            gauge: {
              label: "Wrist Pitch",
              value: snap.p1WristPitchDeg,
              min: -36,
              max: 48,
              targetMin: zone.pitchMin,
              targetMax: zone.pitchMax,
              unit: "°",
              inZone: true,
              textValue: `Pitch ${snap.p1WristPitchDeg.toFixed(0)}° · Yaw ${snap.p1WristYawDeg.toFixed(0)}°`,
            },
          };
        }
      }

      const activeIdx = Math.floor(state.metrics.zoneIdx ?? 0);
      const activeZone = WRIST_AIM_ZONES[Math.min(activeIdx, WRIST_AIM_ZONES.length - 1)];
      const activeHold = state.metrics.zoneHold ?? 0;
      const activePitchOk =
        snap.p1WristPitchDeg >= activeZone.pitchMin &&
        snap.p1WristPitchDeg <= activeZone.pitchMax;
      const activeYawOk = Math.abs(snap.p1WristYawDeg) <= activeZone.maxAbsYaw;

      const hint = !extended
        ? "Hold EXTEND (LMB / R2) to aim!"
        : !activePitchOk
          ? snap.p1WristPitchDeg < activeZone.pitchMin
            ? `Aim HIGHER → ${activeZone.label}`
            : `Aim LOWER → ${activeZone.label}`
          : !activeYawOk
            ? `Center wrist yaw (${snap.p1WristYawDeg.toFixed(0)}°)`
            : `On target (${activeZone.label}) — hold ${activeHold.toFixed(2)} / ${ZONE_HOLD_SECS.toFixed(2)} s`;

      const activeControls = !extended
        ? [{ action: "Extend Sword Arm", gamepad: "Hold RT (R2)", kbm: "Hold Left Click" }]
        : !activePitchOk
          ? [
              { action: "Keep Arm Extended", gamepad: "Hold RT (R2)", kbm: "Hold Left Click" },
              {
                action:
                  snap.p1WristPitchDeg < activeZone.pitchMin
                    ? `Aim Higher (${activeZone.label})`
                    : `Aim Lower (${activeZone.label})`,
                gamepad: snap.p1WristPitchDeg < activeZone.pitchMin ? "Right Stick Up" : "Right Stick Down",
                kbm: snap.p1WristPitchDeg < activeZone.pitchMin ? "Mouse Up" : "Mouse Down",
              },
            ]
          : !activeYawOk
            ? [{ action: "Center Wrist Yaw", gamepad: "Center Right Stick X", kbm: "Center Mouse (C)" }]
            : [{ action: `Hold Steady (${activeZone.label})`, gamepad: "Hold RT + Right Stick", kbm: "Hold Left Click" }];

      return {
        status: "running",
        progress: (activeIdx + Math.min(1, activeHold / ZONE_HOLD_SECS)) / WRIST_AIM_ZONES.length,
        statusText: `Zone ${activeIdx + 1}/3 · ${hint}`,
        activeControls,
        gauge: {
          label: `Wrist Pitch → ${activeZone.label}`,
          value: snap.p1WristPitchDeg,
          min: -36,
          max: 48,
          targetMin: activeZone.pitchMin,
          targetMax: activeZone.pitchMax,
          unit: "°",
          inZone: extended && activePitchOk && activeYawOk,
          textValue: `Pitch ${snap.p1WristPitchDeg.toFixed(0)}° · Yaw ${snap.p1WristYawDeg.toFixed(0)}° · Arm ${Math.round(snap.p1ArmExt * 100)}%`,
        },
      };
    },
  },

  // =========================================================================
  // STAGE 1 — MICRO-SKILL BLADEWORK (STARTER DRILLS)
  // =========================================================================
  {
    id: "offensive_straight_lunge",
    title: "1.1 · Straight Extension & Lunge Finish",
    stage: 1,
    category: "offensive",
    weapon: "any",
    targetReps: 3,
    summary: "Extend your sword arm first, then drive a clean single-light straight lunge.",
    instructions:
      "The Open-Line Target Coach holds a calm low-outside guard at lunge measure (~2.15 m). Step into the green lunge zone, extend your arm to threaten the torso, and finish with a crisp lunge.",
    controls: [
      { action: "Set Measure", gamepad: "Left Stick L/R", kbm: "A / D or ← / →" },
      { action: "Extend Arm", gamepad: "Hold RT (R2)", kbm: "Hold Left Click" },
      { action: "Lunge Finish", gamepad: "RB (R1)", kbm: "Space" },
    ],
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
      const activeControls = !inLungeRange
        ? distM > 2.38
          ? [{ action: "Close into Measure", gamepad: "Left Stick Right", kbm: "D / →" }]
          : [{ action: "Extend & Finish", gamepad: "Hold RT + RB", kbm: "Left Click + Space" }]
        : hasExtended
          ? [{ action: "Lunge to Finish!", gamepad: "Press RB (R1)", kbm: "Space" }]
          : [
              { action: "Extend Arm First", gamepad: "Hold RT (R2)", kbm: "Hold Left Click" },
              { action: "Then Lunge", gamepad: "RB (R1)", kbm: "Space" },
            ];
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
        activeControls,
        gauge,
      };
    },
  },
  {
    id: "stage1_disengage_beat",
    title: "1.2 · Disengage Around the Beat",
    stage: 1,
    category: "offensive",
    weapon: "any",
    targetReps: 3,
    summary: "Dip your tip under the coach's blade beat without getting beaten and land a clean hit.",
    instructions:
      "The Blade-Beat Feeder steps into measure (~2.10 m) and sweeps across into Quarte every ~2.6 s to beat your blade. Dip your tip downward/around the guard with your wrist to evade the beat, then extend and lunge into the open line.",
    controls: [
      { action: "Dip Tip / Disengage", gamepad: "Right Stick", kbm: "Mouse Move" },
      { action: "Extend & Lunge", gamepad: "Hold RT (R2) + RB (R1)", kbm: "Left Click + Space" },
      { action: "Adjust Measure", gamepad: "Left Stick L/R", kbm: "A / D" },
    ],
    criteria: [
      "Avoid having your blade beaten (no Blade Beat contact).",
      "Land a clean single-light touch (Red light only, no double touch).",
      "Finish within 9.0 seconds per rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:beat_feeder",
      label: "Blade-Beat Feeder",
      description: "Steps into measure and hunts your blade with a telegraphed Sixte/Quarte beat.",
      options: { cycleSecs: 2.6 },
      fallbackStep: ({ snap, repElapsedSecs }) => {
        const t = repElapsedSecs % 2.6;
        if (t < 0.80) {
          let footwork: number = FOOTWORK.IDLE;
          if (snap.distance > 2.22) footwork = FOOTWORK.ADVANCE;
          else if (snap.distance < 1.92) footwork = FOOTWORK.RETREAT;
          return {
            footwork,
            arm: ARM.NEUTRAL,
            line: GUARD_LINE.SIXTE,
            wristPitch: 0,
            wristYaw: 0.15,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        if (t < 1.35) {
          return {
            footwork: snap.distance > 2.05 ? FOOTWORK.ADVANCE : FOOTWORK.IDLE,
            arm: ARM.EXTEND,
            line: GUARD_LINE.QUARTE,
            wristPitch: 0,
            wristYaw: -0.55,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        return {
          footwork: FOOTWORK.IDLE,
          arm: ARM.NEUTRAL,
          line: GUARD_LINE.QUARTE,
          wristPitch: -0.10,
          wristYaw: -0.35,
          stance: STANCE_DEPTH.STANDARD,
        };
      },
    },
    startPositions: { p1X: -1.18, p2X: 1.18 },
    evaluateTick: (snap, prevSnap, state, _dt) => {
      const events =
        snap.tickEvents && snap.tickEvents.length > 0
          ? snap.tickEvents
          : snap.tickEvent
            ? [snap.tickEvent]
            : [];
      const gotBeaten = events.some((e) => e.kind === "Blade Beat");
      const p1Hit =
        snap.p1Light || (prevSnap !== null && snap.p1Score > prevSnap.p1Score);
      const p2Hit =
        snap.p2Light || (prevSnap !== null && snap.p2Score > prevSnap.p2Score);

      const wristDip = Math.hypot(snap.p1WristPitchDeg, snap.p1WristYawDeg);
      const maxDip = Math.max(state.metrics.maxDip ?? 0, wristDip);
      state.metrics.maxDip = maxDip;

      const gauge = {
        label: "Wrist Disengage Angle",
        value: wristDip,
        min: 0,
        max: 45,
        targetMin: 10,
        targetMax: 38,
        unit: "°",
        inZone: wristDip >= 10,
        textValue: `${wristDip.toFixed(0)}° (Peak ${maxDip.toFixed(0)}°) · ${snap.distance.toFixed(2)} m`,
      };

      if (gotBeaten) {
        return {
          status: "failed",
          progress: 0.2,
          statusText: "Blade was beaten!",
          feedback: "Coach beat your blade — dip your tip earlier with wrist pitch/yaw to disengage around the sweep.",
          gauge,
        };
      }
      if (p2Hit && !p1Hit) {
        return {
          status: "failed",
          progress: 0,
          statusText: "Hit by coach!",
          feedback: "Coach landed first — evade the beat and finish immediately into the open line.",
          gauge,
        };
      }
      if (p1Hit && p2Hit) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Double touch!",
          feedback: "Double touch — disengage cleanly around the coach's extension to score a single light.",
          gauge,
        };
      }
      if (p1Hit) {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean disengage finish!",
          feedback: `Evaded the beat (peak wrist ${maxDip.toFixed(0)}°) and scored single light in ${state.elapsedSecs.toFixed(2)} s!`,
          gauge,
        };
      }
      if (state.elapsedSecs >= 9.0) {
        return {
          status: "failed",
          progress: 0.1,
          statusText: "Time expired",
          feedback: "Rep timed out (9.0 s) — dip around the beat and finish with a lunge.",
          gauge,
        };
      }

      return {
        status: "running",
        progress: maxDip >= 10 ? 0.5 : 0.15,
        statusText:
          maxDip >= 10
            ? "Good tip dip — extend & LUNGE around the guard!"
            : "Watch the coach's beat — dip your tip to disengage!",
        activeControls:
          maxDip >= 10
            ? [{ action: "Extend & Lunge Around Guard", gamepad: "Hold RT (R2) + RB (R1)", kbm: "Left Click + Space" }]
            : [{ action: "Dip Tip Under Beat", gamepad: "Right Stick Down / Side", kbm: "Mouse Down / Side" }],
        gauge,
      };
    },
  },
  {
    id: "defensive_parry_riposte",
    title: "1.3a · Straight Lunge Parry & Riposte",
    stage: 1,
    category: "defensive",
    weapon: "any",
    targetReps: 3,
    summary: "Deflect the coach's straight lunge with a clean blade parry, then riposte within 1.6 s.",
    instructions:
      "The Straight Lunge Feeder telegraphs an extension and lunges straight into your Quarte line every ~2.8 s. Meet the blade with a Quarte or Sixte parry to deflect the attack without getting hit, then immediately extend to land your riposte.",
    controls: [
      { action: "Parry Quarte (4) / Sixte (6)", gamepad: "X (□) / Y (△) · Tap LB (Parry Assist)", kbm: "Keys 4 / 6 · E" },
      { action: "Riposte (Extend / Lunge)", gamepad: "RT (R2) (+ RB to lunge)", kbm: "Left Click (+ Space)" },
      { action: "Aim Riposte", gamepad: "Right Stick", kbm: "Mouse Move" },
    ],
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
        activeControls: parried
          ? [{ action: "Riposte Immediately!", gamepad: "RT (R2) (+ RB to lunge)", kbm: "Left Click (+ Space)" }]
          : [{ action: "Parry Quarte (4) / Sixte (6)", gamepad: "X (□) / Y (△) · Tap LB", kbm: "Keys 4 / 6" }],
        gauge,
      };
    },
  },
  {
    id: "stage1_sabre_parry_riposte",
    title: "1.3b · Head Parry & Riposte (Sabre)",
    stage: 1,
    category: "defensive",
    weapon: "sabre",
    targetReps: 3,
    summary: "Parry the Sabre coach's overhead cut in Quinte (5), then riposte within 1.6 s.",
    instructions:
      "The Sabre Head-Cut Feeder telegraphs a high overhead lunge cut every ~2.8 s. Snap into Quinte (5) to catch the cut on your blade without getting hit, then immediately cut back for a clean riposte.",
    controls: [
      { action: "Parry Quinte (5)", gamepad: "Y (△) · Tap LB (Parry Assist)", kbm: "Key 5 · E" },
      { action: "Riposte Cut", gamepad: "RT (R2) + Right Stick Snap", kbm: "Left Click + Mouse Snap" },
      { action: "Lunge (if needed)", gamepad: "RB (R1)", kbm: "Space" },
    ],
    criteria: [
      "Catch the overhead cut with blade contact (Quinte 5 / Guard Block) without getting hit.",
      "Land a clean Sabre riposte within 1.6 seconds after parrying.",
      "Getting hit before parrying fails the rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:sabre:head_cut_feeder",
      label: "Sabre Head-Cut Feeder",
      description: "Telegraphs a high overhead lunge cut every ~2.8 s for Quinte (5) parry-riposte.",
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
            line: GUARD_LINE.TIERCE,
            wristPitch: 0.15,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        if (t < 1.15) {
          return {
            footwork: snap.distance > 2.15 ? FOOTWORK.ADVANCE : FOOTWORK.IDLE,
            arm: ARM.EXTEND,
            line: GUARD_LINE.QUARTE,
            wristPitch: 0.90,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        if (t < 1.65) {
          return {
            footwork: FOOTWORK.LUNGE,
            arm: ARM.EXTEND,
            line: GUARD_LINE.QUARTE,
            wristPitch: 0.32,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        return {
          footwork: FOOTWORK.RECOVER,
          arm: ARM.RETRACT,
          line: GUARD_LINE.TIERCE,
          wristPitch: 0,
          wristYaw: 0.25,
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
            label: "Incoming Head Cut Distance",
            value: snap.distance,
            min: 0.8,
            max: 3.0,
            targetMin: 1.4,
            targetMax: 2.3,
            unit: "m",
            inZone: snap.p1Line === "Quinte (5)",
            textValue: `${snap.distance.toFixed(2)} m · Guard: ${snap.p1Line}`,
          };

      if (p2Hit && !p1Hit) {
        return {
          status: "failed",
          progress: parried ? 0.5 : 0,
          statusText: "Hit by overhead cut!",
          feedback: "Head cut landed — snap into Quinte (5) early to catch the blade overhead.",
          gauge,
        };
      }
      if (p1Hit && parried) {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean Quinte Parry-Riposte!",
          feedback: `Caught the cut and riposted in ${riposteElapsed.toFixed(2)} s!`,
          gauge,
        };
      }
      if (p1Hit && !parried) {
        return {
          status: "failed",
          progress: 0.25,
          statusText: "Cut without parrying first",
          feedback: "Parry the incoming overhead cut in Quinte (5) first, then deliver your riposte.",
          gauge,
        };
      }
      if (parried && riposteElapsed > RIPOSTE_WINDOW_SECS) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Riposte window expired",
          feedback: `Parried cleanly, but riposte took > ${RIPOSTE_WINDOW_SECS.toFixed(1)} s — whip your cut right off the parry!`,
          gauge,
        };
      }

      return {
        status: "running",
        progress: parried ? 0.55 : 0.1,
        statusText: parried
          ? "PARRIED! Snap your riposte cut now!"
          : "Raise Quinte (5) to parry the incoming head cut!",
        activeControls: parried
          ? [{ action: "Snap Riposte Cut!", gamepad: "RT (R2) + Right Stick", kbm: "Left Click + Mouse" }]
          : [{ action: "Parry Overhead (Quinte 5)", gamepad: "Y (△) · Tap LB", kbm: "Key 5" }],
        gauge,
      };
    },
  },
  {
    id: "stage1_blade_bend_flick",
    title: "1.4 · Blade Bend & Flick / Whip",
    stage: 1,
    category: "offensive",
    weapon: "any",
    targetReps: 3,
    summary: "Whip your wrist to generate ≥ 12° of elastic blade bend and land a flick around the high guard.",
    instructions:
      "The High-Guard Flick Target holds a raised Prime shield guard at ~1.92 m that blocks straight thrusts. Close into range, extend your arm, and snap your wrist sharply (raise high then snap down/around) to load ≥ 12° of elastic blade bend and whip the tip over or around the bell guard.",
    controls: [
      { action: "Extend Arm", gamepad: "Hold RT (R2)", kbm: "Hold Left Click" },
      { action: "Whip / Flick Snap", gamepad: "Right Stick Up → Down · R3 (Wrist Lock)", kbm: "Mouse Up → Down · Middle Click" },
      { action: "Close Distance", gamepad: "Left Stick / RB (Lunge)", kbm: "D / Space" },
    ],
    criteria: [
      "Generate at least 12° of elastic blade bend (p1TotalBendDeg ≥ 12°).",
      "Land a clean single-light flick touch (no double touch).",
      "Finish within 10.0 seconds per rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:high_guard_flick_target",
      label: "High-Guard Flick Target",
      description: "Holds a raised protective Prime guard at ~1.92 m that blocks straight thrusts — flick over/around the bell.",
      options: { targetDistM: 1.92 },
      fallbackStep: ({ snap }) => {
        let footwork: number = FOOTWORK.IDLE;
        if (snap.distance > 2.04) footwork = FOOTWORK.ADVANCE;
        else if (snap.distance < 1.76) footwork = FOOTWORK.RETREAT;
        return {
          footwork,
          arm: ARM.NEUTRAL,
          line: GUARD_LINE.PRIME,
          wristPitch: 0.15,
          wristYaw: -0.15,
          stance: STANCE_DEPTH.STANDARD,
        };
      },
    },
    startPositions: { p1X: -1.10, p2X: 1.10 },
    evaluateTick: (snap, prevSnap, state, _dt) => {
      const MIN_FLICK_BEND_DEG = 12.0;
      const peakBend = Math.max(state.metrics.peakBend ?? 0, snap.p1TotalBendDeg);
      state.metrics.peakBend = peakBend;
      const peakTipSpeed = Math.max(state.metrics.peakTipSpeed ?? 0, snap.p1TipSpeed);
      state.metrics.peakTipSpeed = peakTipSpeed;

      const p1Hit =
        snap.p1Light || (prevSnap !== null && snap.p1Score > prevSnap.p1Score);
      const p2Hit =
        snap.p2Light || (prevSnap !== null && snap.p2Score > prevSnap.p2Score);

      const gauge = {
        label: "Peak Elastic Blade Bend",
        value: Math.max(snap.p1TotalBendDeg, peakBend),
        min: 0,
        max: 28,
        targetMin: MIN_FLICK_BEND_DEG,
        targetMax: 28,
        unit: "°",
        inZone: peakBend >= MIN_FLICK_BEND_DEG,
        textValue: `Now ${snap.p1TotalBendDeg.toFixed(1)}° · Peak ${peakBend.toFixed(1)}° (Need ≥ 12°)`,
      };

      if (p2Hit && !p1Hit) {
        return {
          status: "failed",
          progress: 0,
          statusText: "Hit by coach!",
          feedback: "Ran into the guard — maintain measure and snap the wrist to flick over/around the bell.",
          gauge,
        };
      }
      if (p1Hit && p2Hit) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Double touch!",
          feedback: "Double touch — stay slightly outside their point and whip the flick cleanly.",
          gauge,
        };
      }
      if (p1Hit) {
        if (peakBend >= MIN_FLICK_BEND_DEG) {
          return {
            status: "passed",
            progress: 1,
            statusText: "Clean elastic flick hit!",
            feedback: `Whipped ${peakBend.toFixed(1)}° bend (tip ${peakTipSpeed.toFixed(1)} m/s) around the guard!`,
            gauge,
          };
        }
        return {
          status: "failed",
          progress: 0.45,
          statusText: "Straight hit — not enough blade bend!",
          feedback: `Peak bend was only ${peakBend.toFixed(1)}° (< 12°) — snap your wrist sharply up-then-down to load elastic whip!`,
          gauge,
        };
      }
      if (state.elapsedSecs >= 10.0) {
        return {
          status: "failed",
          progress: Math.min(0.6, peakBend / MIN_FLICK_BEND_DEG * 0.6),
          statusText: "Time expired",
          feedback: `Timed out (peak bend ${peakBend.toFixed(1)}°) — extend and snap your wrist sharply to flick over the guard.`,
          gauge,
        };
      }

      const bendPct = Math.min(1, peakBend / MIN_FLICK_BEND_DEG);
      return {
        status: "running",
        progress: bendPct * 0.65,
        statusText:
          peakBend >= MIN_FLICK_BEND_DEG
            ? `Whip loaded (${peakBend.toFixed(1)}°) — land the flick!`
            : `Extend & snap wrist to bend blade (${peakBend.toFixed(1)}° / 12°)`,
        activeControls:
          peakBend >= MIN_FLICK_BEND_DEG
            ? [{ action: "Finish the Flick!", gamepad: "RT (R2) + RB (Lunge)", kbm: "Left Click + Space" }]
            : [
                { action: "Extend Arm", gamepad: "Hold RT (R2)", kbm: "Hold Left Click" },
                { action: "Snap Wrist to Whip", gamepad: "Right Stick Up → Down (R3 Lock)", kbm: "Mouse Up → Down" },
              ],
        gauge,
      };
    },
  },
  {
    id: "stage1_bind_prise_de_fer",
    title: "1.5 · Bind / Prise de Fer & Finish",
    stage: 1,
    category: "offensive",
    weapon: "any",
    targetReps: 3,
    summary: "Take the coach's extended Sixte blade on your forte, then close and score a single light.",
    instructions:
      "The Extended Sixte Target holds a threatening point-in-line at ~2.15 m. Do not lunge straight onto the point — engage and take their blade with Sixte (6) or Quarte (4) leverage first, then drive forward to finish a clean single light within 2.0 s.",
    controls: [
      { action: "Take Blade (Sixte / Quarte)", gamepad: "Y (6) / X (4) + Right Stick", kbm: "Keys 6 / 4 + Mouse" },
      { action: "Close & Finish", gamepad: "Left Stick Fwd + RT (R2) + RB", kbm: "D + Left Click + Space" },
      { action: "Reset Rep", gamepad: "Start", kbm: "R" },
    ],
    criteria: [
      "Engage and control the coach's extended blade (Blade Contact / Beat / Guard Block) without getting hit.",
      "Close and land a clean single-light touch within 2.0 seconds of taking the blade.",
      "Running onto the point (coach hit or double touch) fails the rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:extended_sixte_target",
      label: "Extended Sixte Target",
      description: "Holds a threatening extended blade in Sixte (~2.15 m) — take the blade before closing.",
      options: { targetDistM: 2.15 },
      fallbackStep: ({ snap }) => {
        let footwork: number = FOOTWORK.IDLE;
        if (snap.distance > 2.29) footwork = FOOTWORK.ADVANCE;
        else if (snap.distance < 1.80) footwork = FOOTWORK.RETREAT;
        return {
          footwork,
          arm: ARM.EXTEND,
          line: GUARD_LINE.SIXTE,
          wristPitch: 0.02,
          wristYaw: 0,
          stance: STANCE_DEPTH.STANDARD,
        };
      },
    },
    startPositions: { p1X: -1.20, p2X: 1.20 },
    evaluateTick: (snap, prevSnap, state, dt) => {
      const FINISH_WINDOW_SECS = 2.0;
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

      let tookBlade = (state.metrics.tookBlade ?? 0) > 0;
      if (!tookBlade && madeBladeContact && !p2Hit) {
        tookBlade = true;
        state.metrics.tookBlade = 1;
        state.metrics.bindElapsed = 0;
      } else if (tookBlade) {
        state.metrics.bindElapsed = (state.metrics.bindElapsed ?? 0) + dt;
      }

      const bindElapsed = state.metrics.bindElapsed ?? 0;
      const gauge = tookBlade
        ? {
            label: "Prise de Fer Finish Window",
            value: Math.max(0, FINISH_WINDOW_SECS - bindElapsed),
            min: 0,
            max: FINISH_WINDOW_SECS,
            targetMin: 0.3,
            targetMax: FINISH_WINDOW_SECS,
            unit: "s",
            inZone: bindElapsed <= FINISH_WINDOW_SECS,
            textValue: `${Math.max(0, FINISH_WINDOW_SECS - bindElapsed).toFixed(2)} s left`,
          }
        : {
            label: "Engagement Distance",
            value: snap.distance,
            min: 1.0,
            max: 3.0,
            targetMin: 1.55,
            targetMax: 2.25,
            unit: "m",
            inZone: snap.distance <= 2.25,
            textValue: `${snap.distance.toFixed(2)} m · Take Blade in 6/4`,
          };

      if (p2Hit && !p1Hit) {
        return {
          status: "failed",
          progress: 0,
          statusText: "Ran onto the extended point!",
          feedback: "Coach's point-in-line hit you — take the blade in Sixte (6) or Quarte (4) before closing.",
          gauge,
        };
      }
      if (p1Hit && p2Hit) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Double touch!",
          feedback: "Double touch — control the coach's blade with stronger line closure as you finish.",
          gauge,
        };
      }
      if (p1Hit && tookBlade) {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean Prise de Fer finish!",
          feedback: `Took the blade and finished single light in ${bindElapsed.toFixed(2)} s!`,
          gauge,
        };
      }
      if (p1Hit && !tookBlade) {
        return {
          status: "failed",
          progress: 0.3,
          statusText: "Scored without taking the blade",
          feedback: "Engage and bind the coach's extended blade first, then close to finish.",
          gauge,
        };
      }
      if (tookBlade && bindElapsed > FINISH_WINDOW_SECS) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Finish window expired",
          feedback: `You took the blade, but waited > ${FINISH_WINDOW_SECS.toFixed(1)} s — drive straight through immediately!`,
          gauge,
        };
      }

      return {
        status: "running",
        progress: tookBlade ? 0.55 : 0.15,
        statusText: tookBlade
          ? "BLADE TAKEN! Drive forward & finish single light!"
          : "Close & take the coach's extended Sixte blade on your forte!",
        activeControls: tookBlade
          ? [{ action: "Drive Forward & Finish!", gamepad: "Left Stick Right + RT + RB", kbm: "D + Left Click + Space" }]
          : [{ action: "Take Blade (Sixte / Quarte)", gamepad: "Y (6) / X (4) + Left Stick Right", kbm: "6 / 4 + D" }],
        gauge,
      };
    },
  },
  {
    id: "stage1_tempo_distance_trap",
    title: "1.6 · Tempo-Break & Distance Trap",
    stage: 1,
    category: "defensive",
    weapon: "any",
    targetReps: 3,
    summary: "Draw the marching coach's lunge, pull short with a retreat or backward Leap, and punish recovery.",
    instructions:
      "The Marching Lunger Coach advances steadily and launches a lunge once you let them inside ~2.18 m. Retreat smoothly to draw the lunge, snap back (Retreat or backward Leap) to make the lunge fall short, then immediately counter-lunge to punish their recovery!",
    controls: [
      { action: "Retreat / Pull Short", gamepad: "Left Stick Left · L3 (Leap Back)", kbm: "A / ← · Q or Shift+A (Leap)" },
      { action: "Punish Counter-Lunge", gamepad: "RT (R2) + RB (R1)", kbm: "Left Click + Space" },
      { action: "Reset Rep", gamepad: "Start", kbm: "R" },
    ],
    criteria: [
      "Bait the coach's lunge and make it fall short without getting hit.",
      "Punish the coach's recovery with a clean single-light touch within 2.2 seconds.",
      "Getting hit by the lunge or trading a double touch fails the rep.",
    ],
    coach: {
      kind: "python-coach",
      botId: "coach:epee:marching_lunger",
      label: "Marching Lunger Coach",
      description: "Marches steadily forward and commits to a lunge at ~2.18 m, then recovers open.",
      options: { triggerDistM: 2.18 },
      fallbackStep: ({ repElapsedSecs }) => {
        const t = repElapsedSecs % 3.2;
        if (t < 1.15) {
          return {
            footwork: FOOTWORK.ADVANCE,
            arm: t > 0.90 ? ARM.EXTEND : ARM.NEUTRAL,
            line: GUARD_LINE.SIXTE,
            wristPitch: 0.02,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        if (t < 1.65) {
          return {
            footwork: FOOTWORK.LUNGE,
            arm: ARM.EXTEND,
            line: GUARD_LINE.SIXTE,
            wristPitch: 0.02,
            wristYaw: 0,
            stance: STANCE_DEPTH.STANDARD,
          };
        }
        return {
          footwork: FOOTWORK.RECOVER,
          arm: ARM.RETRACT,
          line: GUARD_LINE.OCTAVE,
          wristPitch: -0.20,
          wristYaw: 0.15,
          stance: STANCE_DEPTH.STANDARD,
        };
      },
    },
    startPositions: { p1X: -1.45, p2X: 1.45 },
    evaluateTick: (snap, prevSnap, state, dt) => {
      const PUNISH_WINDOW_SECS = 2.2;
      const p1Hit =
        snap.p1Light || (prevSnap !== null && snap.p1Score > prevSnap.p1Score);
      const p2Hit =
        snap.p2Light || (prevSnap !== null && snap.p2Score > prevSnap.p2Score);

      // Detect coach lunge surge from rapid P2 forward velocity (toward -X)
      const p2AdvSpeed = prevSnap !== null ? -(snap.p2X - prevSnap.p2X) / Math.max(dt, 1e-4) : 0;
      let phase = state.metrics.phase ?? 0; // 0 = bait march, 1 = coach lunging, 2 = pulled short (punish!)

      if (phase === 0 && p2AdvSpeed > 1.85) {
        phase = 1;
        state.metrics.phase = 1;
        state.metrics.lungeTicks = 0;
      } else if (phase === 1) {
        state.metrics.lungeTicks = (state.metrics.lungeTicks ?? 0) + 1;
        if (p2AdvSpeed < 0.75 && (state.metrics.lungeTicks ?? 0) >= 8 && !p2Hit) {
          phase = 2;
          state.metrics.phase = 2;
          state.metrics.punishElapsed = 0;
        }
      } else if (phase === 2) {
        state.metrics.punishElapsed = (state.metrics.punishElapsed ?? 0) + dt;
      }

      const punishElapsed = state.metrics.punishElapsed ?? 0;
      const gauge =
        phase === 2
          ? {
              label: "Recovery Punish Window",
              value: Math.max(0, PUNISH_WINDOW_SECS - punishElapsed),
              min: 0,
              max: PUNISH_WINDOW_SECS,
              targetMin: 0.35,
              targetMax: PUNISH_WINDOW_SECS,
              unit: "s",
              inZone: punishElapsed <= PUNISH_WINDOW_SECS,
              textValue: `${Math.max(0, PUNISH_WINDOW_SECS - punishElapsed).toFixed(2)} s left`,
            }
          : {
              label: "Trap Distance",
              value: snap.distance,
              min: 1.0,
              max: 3.4,
              targetMin: 2.0,
              targetMax: 2.55,
              unit: "m",
              inZone: snap.distance >= 2.0 && snap.distance <= 2.55,
              textValue: `${snap.distance.toFixed(2)} m · ${phase === 1 ? "COACH LUNGING — PULL BACK!" : "Bait the lunge"}`,
            };

      if (p2Hit && !p1Hit) {
        return {
          status: "failed",
          progress: 0,
          statusText: "Caught by the coach's lunge!",
          feedback: "Coach's lunge reached you — pull back earlier with a crisp Retreat or backward Leap.",
          gauge,
        };
      }
      if (p1Hit && p2Hit) {
        return {
          status: "failed",
          progress: 0.5,
          statusText: "Double touch!",
          feedback: "Double touch — make the lunge fall completely short before launching your counter-lunge.",
          gauge,
        };
      }
      if (p1Hit && phase >= 1) {
        return {
          status: "passed",
          progress: 1,
          statusText: "Clean Pull-Short Punish!",
          feedback:
            phase === 2
              ? `Made the lunge fall short and punished recovery in ${punishElapsed.toFixed(2)} s!`
              : `Clean counter-time punish on the coach's lunge!`,
          gauge,
        };
      }
      if (p1Hit && phase === 0) {
        return {
          status: "failed",
          progress: 0.25,
          statusText: "Attacked before baiting the lunge",
          feedback: "Draw the coach's lunge first, pull it short, then punish the recovery.",
          gauge,
        };
      }
      if (phase === 2 && punishElapsed > PUNISH_WINDOW_SECS) {
        return {
          status: "failed",
          progress: 0.6,
          statusText: "Missed the recovery window",
          feedback: `Pulled the lunge short, but waited > ${PUNISH_WINDOW_SECS.toFixed(1)} s — explode forward the instant the lunge misses!`,
          gauge,
        };
      }

      return {
        status: "running",
        progress: phase === 0 ? 0.15 : phase === 1 ? 0.45 : 0.65,
        statusText:
          phase === 0
            ? `Let coach march to ~2.18 m (${snap.distance.toFixed(2)} m) to bait the lunge…`
            : phase === 1
              ? "LUNGE INCOMING — pull back to make it fall short!"
              : "FELL SHORT! Explode forward & PUNISH recovery!",
        activeControls:
          phase === 0
            ? [{ action: "Manage Measure to Bait", gamepad: "Left Stick L/R", kbm: "A / D" }]
            : phase === 1
              ? [{ action: "Pull Short NOW!", gamepad: "Left Stick Left · L3 (Leap Back)", kbm: "A · Q / Shift+A" }]
              : [{ action: "Punish Recovery!", gamepad: "RT (R2) + RB (R1)", kbm: "Left Click + Space" }],
        gauge,
      };
    },
  },
];

export function getDrillById(id: string): DrillDefinition | undefined {
  return DRILL_CATALOG.find((d) => d.id === id);
}

export function getNextDrill(currentId: string): DrillDefinition | undefined {
  const idx = DRILL_CATALOG.findIndex((d) => d.id === currentId);
  if (idx < 0 || idx + 1 >= DRILL_CATALOG.length) return undefined;
  return DRILL_CATALOG[idx + 1];
}
