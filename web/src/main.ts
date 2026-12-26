import "./style.css";
import initWasm, { WasmMatch } from "./wasm-pkg/sim_wasm";
import { ArenaCamera } from "./renderer/camera";
import {
  isBetweenTouchesPhase,
  WireframeRenderer,
  type ContactMarker,
  type FencerGender,
} from "./renderer/wireframePipeline";
import { ARM, FOOTWORK, GUARD_LINE, SandboxInputController, type FencerInput } from "./input/controller";
import { PlayerAssistProcessor, readP1ActualBladeNorm } from "./input/assists";
import { DrillSessionRunner } from "./drills/evaluator";
import type { DrillCoachTickContext, DrillDefinition } from "./drills/types";
import { BladeAimHud } from "./ui/bladeAimHud";
import { DrillStudioUI, type DrillPlayerConfig } from "./ui/drillStudio";
import {
  attachReplayDropZone,
  ReplayTheaterController,
  type ReplayLoadSummary,
} from "./replay/theater";
import { HeadlessReplayRenderer } from "./replay/headlessRender";
import { ReplayTheatreBrowser } from "./ui/replayTheatre";
import { V14OnnxBotEngine } from "./bots/v14OnnxBot";
import { BoutLobbyUI, type BoutSetupSelection } from "./ui/boutLobby";
import { HomeLauncherUI } from "./ui/homeLauncher";
import { FencerBuilderUI } from "./ui/fencerBuilder";
import { loadPlayerProfile, type PlayerProfile } from "./ui/playerProfile";
import {
  resolveFencerMaskFlag,
  resolveFencerShoeColorway,
  resolveFencerWhiteMask,
  resolveLegacyShoeRgbToColorway,
  type MaskFlagId,
  type ShoeColorwayId,
} from "./renderer/shoeColorways";
import type { GamepadLiveState } from "./input/gamepad";
import {
  FormSandboxUI,
  type BalanceTuning,
  type BladeTuning,
  type FormTuning,
  type HudSnapshot,
  type PostureDummyMode,
  type SandboxMode,
  type SparringOpponent,
  type TargetBladeMode,
  type WeaponMode,
  MAX_BLADE_SEGMENTS,
  MIN_BLADE_SEGMENTS,
} from "./ui/formSandbox";

function parseGenderStr(raw: string | null | undefined, fallback: FencerGender): FencerGender {
  const s = (raw ?? "").trim().toLowerCase();
  if (s === "male") return "male";
  if (s === "female") return "female";
  return fallback;
}

function resolveGenderFlags(): [FencerGender, FencerGender] {
  const params = new URLSearchParams(window.location.search);
  const base = parseGenderStr(params.get("gender"), "female");
  const p1 = parseGenderStr(params.get("p1gender"), base);
  const p2 = parseGenderStr(params.get("p2gender"), base);
  return [p1, p2];
}

function resolveWeaponFlag(): WeaponMode {
  const params = new URLSearchParams(window.location.search);
  const raw = (params.get("weapon") ?? "epee").toLowerCase();
  if (raw === "foil") return "foil";
  if (raw === "sabre") return "sabre";
  return "epee";
}

const LIVE_BLADE_SEGMENTS = 16;
const REPLAY_DEFAULT_BLADE_SEGMENTS = 16;

/**
 * Blade segment count flag. Priority: `?segments=N` (alias `?bladeSegments=N`) URL query param,
 * then the `VITE_BLADE_SEGMENTS` env var at dev-server/build time, then mode default (`16`;
 * loaded replays always adopt their own recorded `bladeSegments`).
 */
function resolveBladeSegmentsFlag(defaultSegments: number): number {
  const params = new URLSearchParams(window.location.search);
  const raw =
    params.get("segments") ??
    params.get("bladeSegments") ??
    (import.meta.env.VITE_BLADE_SEGMENTS as string | undefined) ??
    String(defaultSegments);
  const n = Math.round(Number(raw));
  if (!Number.isFinite(n)) {
    return defaultSegments;
  }
  return Math.min(MAX_BLADE_SEGMENTS, Math.max(MIN_BLADE_SEGMENTS, n));
}

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById("gpu-canvas") as HTMLCanvasElement;
  const hudRoot = document.getElementById("hud-overlay") as HTMLElement;

  const earlyParams = new URLSearchParams(window.location.search);
  if (earlyParams.has("cliRender")) {
    try {
      const wasmExports = await initWasm();
      const replayResp = await fetch("/__cli/replay.json");
      if (!replayResp.ok) {
        throw new Error(`Failed to fetch /__cli/replay.json: HTTP ${replayResp.status}`);
      }
      const replayJson = await replayResp.text();
      const styleParam = earlyParams.get("style");
      const style = styleParam === "cel3d" ? "cel3d" : "model3d";
      const width = Math.max(320, Math.round(Number(earlyParams.get("width") ?? 854)) || 854);
      const height = Math.max(180, Math.round(Number(earlyParams.get("height") ?? 480)) || 480);
      const overheadLight = earlyParams.get("overhead") !== "0";
      const pixelArt = earlyParams.get("pixelArt") === "1";
      const lightsaber = earlyParams.get("lightsaber") === "1";
      const lightningTrail = earlyParams.get("lightning") === "1";
      const fireTrail = earlyParams.get("fire") === "1";
      const baseGenders = resolveGenderFlags();
      let p1Gender: FencerGender = baseGenders[0];
      let p2Gender: FencerGender = baseGenders[1];
      try {
        const parsedReplay = JSON.parse(replayJson) as { p1Gender?: string; p2Gender?: string };
        if (!earlyParams.has("p1gender") && !earlyParams.has("gender")) {
          p1Gender = parseGenderStr(parsedReplay.p1Gender, p1Gender);
        }
        if (!earlyParams.has("p2gender") && !earlyParams.has("gender")) {
          p2Gender = parseGenderStr(parsedReplay.p2Gender, p2Gender);
        }
      } catch {
        // Let sim-wasm report JSON syntax errors cleanly
      }
      const fencerGenders: [FencerGender, FencerGender] = [p1Gender, p2Gender];
      const cameraParam = earlyParams.get("camera");
      const cameraMode =
        cameraParam === "firstPerson" || cameraParam === "shoulder" || cameraParam === "front34" || cameraParam === "orbit"
          ? cameraParam
          : "side";
      const slowMoTouchReplays = earlyParams.get("slowmo") === "1";
      const baseName = earlyParams.get("baseName") ?? "replay";

      const headless = new HeadlessReplayRenderer();
      let lastPostedPct = -10;
      const blob = await headless.renderToBlob({
        replayJson,
        baseName,
        width,
        height,
        cameraMode,
        slowMoTouchReplays,
        fencerGenders,
        visualSettings: { style, pixelArt, overheadLight, lightsaber, lightningTrail, fireTrail },
        wasmMemory: wasmExports.memory,
        onProgress: (pct, tick, totalTicks, status) => {
          if (pct !== lastPostedPct && (pct - lastPostedPct >= 5 || pct === 100 || pct === 0)) {
            lastPostedPct = pct;
            void fetch("/__cli/progress", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ pct, tick, totalTicks, status }),
            }).catch(() => {});
          }
        },
      });
      if (!blob) {
        throw new Error("Headless render produced an empty video blob.");
      }
      const upResp = await fetch("/__cli/upload", {
        method: "POST",
        headers: { "Content-Type": "video/webm" },
        body: blob,
      });
      if (!upResp.ok) {
        throw new Error(`Upload failed: HTTP ${upResp.status}`);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.stack || err.message : String(err);
      await fetch("/__cli/error", {
        method: "POST",
        headers: { "Content-Type": "text/plain" },
        body: msg,
      }).catch(() => {});
    }
    return;
  }
  if (earlyParams.has("rigging")) {
    const { launchRiggingStudio } = await import("./rigging/riggingStudio");
    await launchRiggingStudio(canvas, hudRoot);
    return;
  }

  const initialGenders = resolveGenderFlags();
  let renderer: WireframeRenderer;
  let wasmExports: Awaited<ReturnType<typeof initWasm>>;
  try {
    wasmExports = await initWasm();
    renderer = await WireframeRenderer.create(canvas, initialGenders);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    hudRoot.innerHTML = `<div class="error-banner"><h2>WebGPU / WASM Initialization Error</h2><p>${message}</p></div>`;
    return;
  }

  const match = new WasmMatch(42);
  match.set_fencer_gender(0, initialGenders[0]);
  match.set_fencer_gender(1, initialGenders[1]);
  const camera = new ArenaCamera();
  camera.setMode("side");
  camera.attachPointerControls(canvas);

  const launchParams = new URLSearchParams(window.location.search);
  const isTheatreLaunch = launchParams.has("theatre") || launchParams.has("theater");
  const isDrillLaunch = launchParams.has("drill") || launchParams.has("drills");
  const isBuilderLaunch = launchParams.has("builder") || launchParams.has("fencer");
  const isBoutLaunch = launchParams.has("bout") || launchParams.has("lobby");
  const isSandboxLaunch = launchParams.has("sandbox");
  const defaultBladeSegments = isTheatreLaunch
    ? REPLAY_DEFAULT_BLADE_SEGMENTS
    : LIVE_BLADE_SEGMENTS;

  let playerProfile: PlayerProfile = loadPlayerProfile();
  if (!launchParams.has("gender") && !launchParams.has("p1gender") && !isTheatreLaunch) {
    renderer.setFencerGenderFor(0, playerProfile.gender);
    match.set_fencer_gender(0, playerProfile.gender);
  }

  let sandboxMode: SandboxMode = "playground";
  let sparringMode: SparringOpponent = 1; // ReactiveGuard default
  let boutScoreLimit = 5;
  let boutDurationSecs = 180.0;
  let postureDummyMode: PostureDummyMode = "stationary";
  let targetMode: TargetBladeMode = "static";
  let targetLine: number = GUARD_LINE.SIXTE;
  let targetDistance = 2.1;
  let bladeSegments = resolveBladeSegmentsFlag(defaultBladeSegments);
  match.set_blade_segments(bladeSegments);
  let weaponMode: WeaponMode = launchParams.has("weapon")
    ? resolveWeaponFlag()
    : playerProfile.weapon;
  renderer.setWeapon(weaponMode);

  let p1LeftHanded = playerProfile.leftHanded;
  let p2LeftHanded = false;
  let p1FrenchGrip = weaponMode === "epee" && playerProfile.frenchGrip;
  let p2FrenchGrip = false;
  let p1Stats: number[] = [...playerProfile.stats];
  let p2Stats: number[] = [0, 0, 0, 0, 0, 0];
  let p1HeightM = playerProfile.heightM;
  let p2HeightM = 1.80;
  let p1ShoeColorway: ShoeColorwayId = playerProfile.shoeColorway;
  let p2ShoeColorway: ShoeColorwayId = "classic_white";
  let p1WhiteMask = playerProfile.whiteMask;
  let p2WhiteMask = false;
  let p1MaskFlag: MaskFlagId = "none";
  let p2MaskFlag: MaskFlagId = "none";

  const setupArenaPositions = () => {
    // Loading a replay adopts its recorded segment count & weapon; restore the user's choice afterwards.
    if (match.weapon() !== weaponMode) {
      match.set_weapon(weaponMode);
    }
    if (match.blade_segments() !== bladeSegments) {
      match.set_blade_segments(bladeSegments);
    }
    match.set_en_garde_v2_enabled(true);
    match.set_offhand_v2_enabled(true);
    renderer.setOffHandV2Enabled(true);
    match.set_handedness(0, p1LeftHanded);
    match.set_handedness(1, p2LeftHanded);
    match.set_french_grip(0, p1FrenchGrip);
    match.set_french_grip(1, p2FrenchGrip);
    match.set_fencer_stats(0, p1Stats[0], p1Stats[1], p1Stats[2], p1Stats[3], p1Stats[4], p1Stats[5]);
    match.set_fencer_stats(1, p2Stats[0], p2Stats[1], p2Stats[2], p2Stats[3], p2Stats[4], p2Stats[5]);
    match.set_fencer_height(0, p1HeightM);
    match.set_fencer_height(1, p2HeightM);
    renderer.setFrenchGrip(0, p1FrenchGrip);
    renderer.setFrenchGrip(1, p2FrenchGrip);
    renderer.setShoeColorway(0, p1ShoeColorway);
    renderer.setShoeColorway(1, p2ShoeColorway);
    renderer.setWhiteMask(0, p1WhiteMask);
    renderer.setWhiteMask(1, p2WhiteMask);
    renderer.setMaskFlag(0, p1MaskFlag);
    renderer.setMaskFlag(1, p2MaskFlag);
    if (sandboxMode === "playground") {
      match.start_bout(42, boutScoreLimit, boutDurationSecs);
    } else {
      match.start_bout(42, 0, 0.0); // Unlimited clock/score in isolated sandboxes
      if (sandboxMode === "posture") {
        if (postureDummyMode === "solo") {
          match.place_fencer(0, -2.0);
          match.place_fencer(1, 3.5);
        } else {
          match.place_fencer(0, -0.95);
          match.place_fencer(1, 0.95);
        }
      } else if (sandboxMode === "blade") {
        if (targetMode === "solo") {
          match.place_fencer(0, -2.0);
          match.place_fencer(1, 3.5);
        } else {
          const half = targetDistance * 0.5;
          match.place_fencer(0, -half);
          match.place_fencer(1, half);
        }
      }
    }
  };
  setupArenaPositions();

  const input = new SandboxInputController();
  const playerAssists = new PlayerAssistProcessor();
  input.setParryAssistEnabled(playerAssists.settings.parryAssist);
  input.onAutoParryTrigger = () => {
    playerAssists.triggerAutoParry();
  };
  input.onAutoParryCancel = () => {
    playerAssists.cancelAutoParry();
  };
  input.attach(canvas, () => {
    const homeOpen = homeLauncher?.isVisible() ?? false;
    const builderOpen = fencerBuilder?.isVisible() ?? false;
    const lobbyOpen = boutLobby?.isVisible() ?? false;
    const drillMenuOpen = drillStudio?.isSelectorVisible() ?? false;
    const drillCompleted = drillRunner.snapshot()?.completed ?? false;
    return (
      !homeOpen &&
      !builderOpen &&
      !lobbyOpen &&
      !drillMenuOpen &&
      !drillCompleted &&
      sandboxMode !== "form" &&
      sandboxMode !== "replay" &&
      camera.mode !== "orbit"
    );
  });
  const theater = new ReplayTheaterController();
  let homeLauncher: HomeLauncherUI | null = null;
  let fencerBuilder: FencerBuilderUI | null = null;
  let boutLobby: BoutLobbyUI | null = null;
  let awaitingBoutReady = false;
  let readyGamepadRequireRelease = false;

  const boutReadyOverlay = document.createElement("div");
  boutReadyOverlay.id = "bout-ready-overlay";
  boutReadyOverlay.className = "bout-ready-overlay hidden";
  boutReadyOverlay.innerHTML = `
    <div class="bout-ready-card">
      <div class="bout-ready-eyebrow">EN GARDE · PRÊTS?</div>
      <div id="bout-ready-matchup" class="bout-ready-matchup">Ready to Fence</div>
      <button id="btn-bout-ready" class="bout-ready-btn" type="button">Ready</button>
      <div class="bout-ready-hint">Click Ready or press any gamepad button to begin</div>
    </div>
  `;
  document.body.appendChild(boutReadyOverlay);
  const boutReadyMatchupEl = boutReadyOverlay.querySelector("#bout-ready-matchup") as HTMLElement;
  const boutReadyBtnEl = boutReadyOverlay.querySelector("#btn-bout-ready") as HTMLButtonElement;

  const hideBoutReady = () => {
    awaitingBoutReady = false;
    readyGamepadRequireRelease = false;
    boutReadyOverlay.classList.add("hidden");
  };

  const confirmBoutReady = () => {
    if (!awaitingBoutReady) return;
    hideBoutReady();
    accumulator = 0;
    paused = false;
  };

  const showBoutReady = (weaponLabel: string, opponentLabel: string) => {
    boutReadyMatchupEl.textContent = `${weaponLabel.toUpperCase()} · vs ${opponentLabel}`;
    awaitingBoutReady = true;
    readyGamepadRequireRelease = true;
    paused = true;
    accumulator = 0;
    boutReadyOverlay.classList.remove("hidden");
    boutReadyBtnEl.focus();
  };

  boutReadyBtnEl.addEventListener("click", () => confirmBoutReady());
  const v14OnnxBot = new V14OnnxBotEngine();
  let activeNeuralBotId: string | null = null;
  let activeOnnxBot = false;
  let neuralActInFlight = false;
  let neuralTickCounter = 0;
  let latestNeuralAct = {
    footwork: FOOTWORK.IDLE as number,
    arm: ARM.NEUTRAL as number,
    line: GUARD_LINE.SIXTE as number,
    wristPitch: 0,
    wristYaw: 0,
    stance: 0,
  };

  // Interactive Training Drills (`?drill` mode)
  const drillRunner = new DrillSessionRunner();
  let drillStudio: DrillStudioUI | null = null;
  let activeDrill: DrillDefinition | null = null;
  let activeDrillWeapon: WeaponMode = weaponMode;
  let activeDrillCoachMode: "python" | "scripted" | "builtin" = "builtin";
  let activeDrillScriptStep: ((ctx: DrillCoachTickContext) => FencerInput) | null = null;
  let lastDrillTouchMidX: number | null = null;
  let prevP1Form = "";
  let prevBetweenTouches = false;
  let postContactSyncTicks = 0;

  const resetNeuralBot = async () => {
    latestNeuralAct = {
      footwork: FOOTWORK.IDLE,
      arm: ARM.NEUTRAL,
      line: weaponMode === "sabre" ? GUARD_LINE.TIERCE : GUARD_LINE.SIXTE,
      wristPitch: 0,
      wristYaw: 0,
      stance: 0,
    };
    neuralTickCounter = 0;
    if (activeNeuralBotId) {
      if (activeOnnxBot) {
        v14OnnxBot.reset(42);
      } else {
        try {
          await fetch("/api/bot/reset", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ seed: 42 }),
          });
        } catch {
          // Non-fatal if bridge unavailable
        }
      }
    }
  };

  input.onReset = () => {
    if (sandboxMode === "replay") {
      if (theater.loaded) {
        const t = theater.seek(0);
        match.seek_replay(t);
        renderer.resetPoseSmoothing();
        ui.setReplayTick(t, theater.totalTicks);
      }
    } else {
      setupArenaPositions();
      void resetNeuralBot();
    }
  };
  let playbackSpeed = 1.0;
  let paused = false;
  let accumulator = 0;
  const activeMarkers: ContactMarker[] = [];
  const MIN_BLADE_SPARK_MOVE_DIST = 0.10; // meters: prolonged contact only re-sparks after moving >= 10 cm
  const PROLONGED_CONTACT_TICK_GAP = 4; // ticks (~67 ms): contacts within this gap are treated as prolonged
  let lastBladeContactTick = -999;
  let lastBladeSparkPos: [number, number, number] | null = null;
  let lastCorpsTick = -999;
  let sparkPrngState = (Date.now() ^ 0x9e3779b9) >>> 0;
  const nextSparkSeed = (): number => {
    let x = sparkPrngState || 0x12345678;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    sparkPrngState = x >>> 0;
    return sparkPrngState;
  };

  const pushTickMarker = (snap: HudSnapshot) => {
    const events =
      snap.tickEvents && snap.tickEvents.length > 0
        ? snap.tickEvents
        : snap.tickEvent
          ? [snap.tickEvent]
          : [];
    for (const ev of events) {
      const isBladeClash =
        ev.kind === "Blade Contact" || ev.kind === "Blade Beat" || ev.kind === "Guard Block";
      if (isBladeClash) {
        const isProlonged =
          ev.kind === "Blade Contact" &&
          lastBladeSparkPos !== null &&
          snap.tick >= lastBladeContactTick &&
          snap.tick - lastBladeContactTick <= PROLONGED_CONTACT_TICK_GAP;
        lastBladeContactTick = snap.tick;
        if (isProlonged && lastBladeSparkPos !== null) {
          const moved = Math.hypot(
            ev.x - lastBladeSparkPos[0],
            ev.y - lastBladeSparkPos[1],
            ev.z - lastBladeSparkPos[2],
          );
          if (moved < MIN_BLADE_SPARK_MOVE_DIST) {
            continue;
          }
        }
        lastBladeSparkPos = [ev.x, ev.y, ev.z];
        if (sandboxMode !== "replay") {
          input.triggerHaptic(ev.kind === "Blade Beat" ? "parry" : "clash");
        }
      } else if (ev.kind === "Tip Hit") {
        if (sandboxMode !== "replay") {
          input.triggerHaptic("touch");
        }
      } else if (ev.kind === "Corps-a-Corps Halt") {
        const isRepeat = snap.tick >= lastCorpsTick && snap.tick - lastCorpsTick <= 6;
        lastCorpsTick = snap.tick;
        if (isRepeat) {
          continue;
        }
      }
      const team: 0 | 1 = ev.p2U > ev.p1U ? 1 : 0;
      const offTarget =
        ev.kind === "Tip Hit" &&
        (team === 0 ? !snap.p1Light && snap.p1OffTarget : !snap.p2Light && snap.p2OffTarget);
      activeMarkers.push({
        x: ev.x,
        y: ev.y,
        z: ev.z,
        alpha: 1.0,
        seed: nextSparkSeed(),
        team,
        offTarget,
        kind: ev.kind,
      });
      if (activeMarkers.length > 24) {
        activeMarkers.shift();
      }
    }
  };

  const applyFormTuning = (t: FormTuning) => {
    match.set_form_params(
      t.minStepSize,
      t.maxStepSize,
      t.maxStepHold,
      t.directionChangeDelay,
      t.lungeReach,
      t.lungeDuration,
      t.recoverDuration,
      t.flecheSpeed,
      t.flecheDuration,
    );
  };

  const applyBladeTuning = (t: BladeTuning) => {
    input.mouseSensitivity = t.mouseSensitivity;
    match.set_blade_params(
      t.wristKp,
      t.wristKd,
      t.maxWristTorque,
      t.forteStiffness,
      t.foibleStiffnessRatio,
      t.bladeDamping,
      t.whipCoupling,
    );
    match.set_wrist_rom(t.maxWristPitchUp, t.maxWristPitchDown, t.maxWristYaw);
    match.set_blade_rest_arc(t.restArcCm);
  };

  const applyBalanceTuning = (t: BalanceTuning) => {
    match.set_balance_params(
      t.stabilityThreshold,
      t.swingMomentumGain,
      t.swingRecoveryRate,
      t.maxPenalty,
      t.corpsACorpsGraceSecs,
    );
  };

  const stepOnce = () => {
    const rawP1 = input.sample();
    // Apply optional player-only handicaps (Aim Assist on extension + Line-Locked Auto-Parry)
    // strictly to human P1 — never to P2 bots.
    const liveBones = new Float32Array(
      wasmExports.memory.buffer,
      match.bones_ptr(),
      match.bones_f32_len(),
    );
    const p1 = playerAssists.apply(
      rawP1,
      liveBones,
      match.bones_count(),
      match.blade_segments(),
      weaponMode,
      p1LeftHanded,
      FIXED_DT,
    );

    if (sandboxMode === "playground") {
      if (activeDrill !== null && activeDrillCoachMode === "scripted" && activeDrillScriptStep !== null) {
        const preSnap = match.hud_snapshot() as HudSnapshot;
        const p2 = activeDrillScriptStep({
          snap: preSnap,
          repElapsedSecs: drillRunner.getRepElapsedSecs(),
          repTick: drillRunner.getRepTick(),
        });
        match.set_desired_stance(1, p2.stance);
        match.step(
          p1.footwork,
          p1.arm,
          p1.line,
          p1.wristPitch,
          p1.wristYaw,
          p2.footwork,
          p2.arm,
          p2.line,
          p2.wristPitch,
          p2.wristYaw,
        );
      } else if (activeNeuralBotId !== null) {
        neuralTickCounter += 1;
        if (activeOnnxBot) {
          // Client-side lazy ONNX v14.0 bot: push 60 Hz obs for perception delay, infer at 15 Hz
          v14OnnxBot.pushObservation(match.ego_observation(1));
          if (!neuralActInFlight && neuralTickCounter % 4 === 0) {
            neuralActInFlight = true;
            void v14OnnxBot
              .step15Hz()
              .then((act) => {
                latestNeuralAct = act;
              })
              .catch(() => {
                // Hold last action on transient error
              })
              .finally(() => {
                neuralActInFlight = false;
              });
          }
        } else if (!neuralActInFlight && neuralTickCounter % 2 === 0) {
          // Live Python neural bot (local dev bridge): non-blocking 30 Hz inference poll
          neuralActInFlight = true;
          const obs = Array.from(match.ego_observation(1));
          void fetch("/api/bot/act", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ obs }),
          })
            .then((r) => (r.ok ? r.json() : null))
            .then((data: { ok?: boolean; action?: typeof latestNeuralAct } | null) => {
              if (data?.ok && data.action) {
                latestNeuralAct = data.action;
              }
            })
            .catch(() => {
              // Hold last action on transient error
            })
            .finally(() => {
              neuralActInFlight = false;
            });
        }
        match.set_desired_stance(1, latestNeuralAct.stance);
        match.step(
          p1.footwork,
          p1.arm,
          p1.line,
          p1.wristPitch,
          p1.wristYaw,
          latestNeuralAct.footwork,
          latestNeuralAct.arm,
          latestNeuralAct.line,
          latestNeuralAct.wristPitch,
          latestNeuralAct.wristYaw,
        );
      } else {
        match.step_with_sparring(
          p1.footwork,
          p1.arm,
          p1.line,
          p1.wristPitch,
          p1.wristYaw,
          sparringMode,
        );
      }
    } else {
      let p2Footwork: number = FOOTWORK.IDLE;
      let p2Arm: number = ARM.NEUTRAL;
      let p2Line: number = targetLine;
      let p2Pitch = 0.0;
      let p2Yaw = 0.0;

      if (sandboxMode === "posture") {
        p2Line = GUARD_LINE.SIXTE;
        if (postureDummyMode === "advancing") {
          p2Footwork = match.tick() % 28 < 6 ? FOOTWORK.ADVANCE : FOOTWORK.IDLE;
        }
      } else if (sandboxMode === "blade" && targetMode !== "solo") {
        p2Arm = ARM.EXTEND;
        if (targetMode === "oscillating") {
          const t = match.tick() / 60.0;
          p2Yaw = Math.sin(t * 2.4) * 0.45;
          p2Pitch = Math.cos(t * 1.7) * 0.25;
        }
      }

      match.step(
        p1.footwork,
        p1.arm,
        p1.line,
        p1.wristPitch,
        p1.wristYaw,
        p2Footwork,
        p2Arm,
        p2Line,
        p2Pitch,
        p2Yaw,
      );
    }

    const snap = match.hud_snapshot() as HudSnapshot;
    if (isBetweenTouchesPhase(snap.matchPhase)) {
      input.clearParryOffset();
      postContactSyncTicks = 0;
    } else {
      const events =
        snap.tickEvents && snap.tickEvents.length > 0
          ? snap.tickEvents
          : snap.tickEvent
            ? [snap.tickEvent]
            : [];
      const hadBladeContact = events.some(
        (e) =>
          e.kind === "Blade Contact" ||
          e.kind === "Blade Beat" ||
          e.kind === "Guard Block",
      );
      if (hadBladeContact) {
        postContactSyncTicks = 12; // ~200ms post-contact follow window
      } else if (postContactSyncTicks > 0) {
        postContactSyncTicks -= 1;
      }
      const p1Obs = match.ego_observation(0);
      const p1BladeLost = p1Obs.length > 49 ? p1Obs[49] : 0;
      const postBones = new Float32Array(
        wasmExports.memory.buffer,
        match.bones_ptr(),
        match.bones_f32_len(),
      );
      const actual = readP1ActualBladeNorm(
        postBones,
        match.bones_count(),
        match.blade_segments(),
        weaponMode,
        p1LeftHanded,
      );
      if (actual !== null) {
        input.syncPhysicalBladeDeflection(
          actual.pitch,
          actual.yaw,
          p1BladeLost,
          postContactSyncTicks > 0,
        );
      }
      if (hadBladeContact || p1BladeLost > 0.01) {
        playerAssists.onP1BladeDeflected(Math.max(p1BladeLost, 0.1));
      }
    }
    if (playerAssists.onPostTick(snap)) {
      input.triggerHaptic("parry");
    }
    pushTickMarker(snap);
    // Feed every simulated tick to the HUD/RefCalloutOverlay so sub-frame RoW transitions are never skipped
    ui.updateHud(snap);
    if (activeDrill !== null) {
      if (snap.p1Light || snap.p2Light || snap.p1OffTarget || snap.p2OffTarget) {
        lastDrillTouchMidX = 0.5 * (snap.p1X + snap.p2X);
      }
      const ds = drillRunner.onTick(snap, FIXED_DT);
      if (ds) {
        if (ds.completed && document.pointerLockElement === canvas) {
          document.exitPointerLock?.();
        }
        drillStudio?.updateHud(ds);
      }
    }
  };

  const exportReplay = () => {
    const json = match.export_replay_json();
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${weaponMode}_bout_${match.state_hash_hex().slice(0, 8)}.replay.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  let lastReplayBaseName = "replay";
  let lastReplayJson = "";
  let activeRecorder: MediaRecorder | null = null;
  let stopRecordTimer: number | null = null;
  const headlessRenderer = new HeadlessReplayRenderer();

  const stopReplayRecording = () => {
    if (stopRecordTimer !== null) {
      window.clearTimeout(stopRecordTimer);
      stopRecordTimer = null;
    }
    if (activeRecorder && activeRecorder.state !== "inactive") {
      activeRecorder.stop();
    }
  };

  const toggleReplayRecording = () => {
    if (activeRecorder && activeRecorder.state !== "inactive") {
      stopReplayRecording();
      return;
    }
    if (!theater.loaded || theater.totalTicks <= 0 || typeof MediaRecorder === "undefined") {
      return;
    }
    const stream = canvas.captureStream(60);
    const mimeCandidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
    ];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
    const recorder = new MediaRecorder(
      stream,
      mimeType ? { mimeType, videoBitsPerSecond: 8_000_000 } : { videoBitsPerSecond: 8_000_000 },
    );
    const chunks: Blob[] = [];
    const downloadName = `${lastReplayBaseName}_3d.webm`;

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        chunks.push(ev.data);
      }
    };
    recorder.onstop = () => {
      for (const track of stream.getTracks()) track.stop();
      activeRecorder = null;
      ui.setReplayRecording(false);
      if (chunks.length > 0) {
        const blob = new Blob(chunks, { type: mimeType || "video/webm" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = downloadName;
        a.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 5000);
      }
    };

    // Restart cleanly from tick 0 at 1.0x speed so the recording captures the entire bout
    const t0 = theater.seek(0);
    match.seek_replay(t0);
    renderer.resetPoseSmoothing();
    activeMarkers.length = 0;
    theater.speed = 1.0;
    theater.playing = true;
    ui.setReplayTick(t0, theater.totalTicks);
    ui.setReplayPlaying(true);
    ui.setReplayRecording(true);

    activeRecorder = recorder;
    recorder.start(250);
  };

  const loadReplayJson = (json: string, fileName?: string) => {
    try {
      stopReplayRecording();
      const summary = match.load_replay_json(json) as ReplayLoadSummary;
      if (summary.weapon === "epee" || summary.weapon === "foil" || summary.weapon === "sabre") {
        weaponMode = summary.weapon;
        renderer.setWeapon(summary.weapon);
        ui.syncWeaponRom(summary.weapon);
      }
      renderer.setFrenchGrip(0, Boolean(summary.p1FrenchGrip));
      renderer.setFrenchGrip(1, Boolean(summary.p2FrenchGrip));
      renderer.setOffHandV2Enabled(match.offhand_v2_enabled());
      const vsParts = fileName ? fileName.split(/(?:_vs_|\s+vs\.?\s+)/i) : [];
      const p1FileTag = vsParts.length >= 2 ? vsParts[0] : undefined;
      const p2FileTag = vsParts.length >= 2 ? vsParts.slice(1).join(" ") : undefined;
      const p1ReplayShoe =
        resolveFencerShoeColorway(p1FileTag) ?? resolveLegacyShoeRgbToColorway(summary.p1ShoeColor);
      const p2ReplayShoe =
        resolveFencerShoeColorway(p2FileTag) ?? resolveLegacyShoeRgbToColorway(summary.p2ShoeColor);
      renderer.setShoeColorway(0, p1ReplayShoe);
      renderer.setShoeColorway(1, p2ReplayShoe);
      renderer.setWhiteMask(0, resolveFencerWhiteMask(p1FileTag));
      renderer.setWhiteMask(1, resolveFencerWhiteMask(p2FileTag));
      renderer.setMaskFlag(0, resolveFencerMaskFlag(p1FileTag));
      renderer.setMaskFlag(1, resolveFencerMaskFlag(p2FileTag));
      if (summary.p1Gender === "male" || summary.p1Gender === "female") {
        renderer.setFencerGenderFor(0, summary.p1Gender);
        match.set_fencer_gender(0, summary.p1Gender);
      }
      if (summary.p2Gender === "male" || summary.p2Gender === "female") {
        renderer.setFencerGenderFor(1, summary.p2Gender);
        match.set_fencer_gender(1, summary.p2Gender);
      }
      syncAllVisualUis();
      if (fileName) {
        lastReplayBaseName = fileName.replace(/\.replay\.json$/i, "").replace(/\.json$/i, "");
      } else {
        lastReplayBaseName = `${weaponMode}_replay`;
      }
      lastReplayJson = json;
      theater.loadSummary(summary);
      cancelLiveSlowMo();
      ui.clearPendingTouchReplay();
      ui.setReplayLoaded(summary);
      theatreBrowser?.setReplayAvailable(true);
      activeMarkers.length = 0;
      renderer.resetPoseSmoothing();
    } catch (err) {
      console.error("Failed to load replay:", err);
    }
  };

  let theatreBrowser: ReplayTheatreBrowser | null = null;
  let slowMoTouchReplays = false;
  let liveSlowMo: {
    startTick: number;
    endTick: number;
    resumeTick: number;
    tickFloat: number;
    lastIntTick: number;
    endHoldSec: number;
  } | null = null;
  const slowMoBadgeEl = document.createElement("div");
  slowMoBadgeEl.className = "slowmo-replay-badge hidden";
  slowMoBadgeEl.innerHTML = `<span class="slowmo-replay-dot"></span><span>REPLAY · 0.25×</span>`;
  hudRoot.appendChild(slowMoBadgeEl);
  const cancelLiveSlowMo = () => {
    liveSlowMo = null;
    slowMoBadgeEl.classList.add("hidden");
  };
  let syncAllVisualUis = () => {};

  const ui = new FormSandboxUI(hudRoot, {
    onModeChange: (mode) => {
      if (mode !== "replay") {
        stopReplayRecording();
      }
      sandboxMode = mode;
      if (mode === "replay") {
        if (document.pointerLockElement === canvas) {
          document.exitPointerLock?.();
        }
        camera.setMode("orbit");
        ui.setActiveCamera("orbit");
      } else if (mode === "form") {
        if (document.pointerLockElement === canvas) {
          document.exitPointerLock?.();
        }
        camera.setMode("side");
        ui.setActiveCamera("side");
      } else if (mode === "blade") {
        camera.setMode("shoulder");
        ui.setActiveCamera("shoulder");
      } else {
        camera.setMode("side");
        ui.setActiveCamera("side");
      }
      if (mode !== "replay") {
        setupArenaPositions();
      }
    },
    onCameraChange: (mode) => {
      if (mode === "orbit" && document.pointerLockElement === canvas) {
        document.exitPointerLock?.();
      }
      camera.setMode(mode);
    },
    onWireframeStyleChange: (style) => {
      renderer.setWireframeStyle(style);
      syncAllVisualUis();
    },
    onSpeedChange: (speed) => {
      playbackSpeed = speed;
    },
    onTogglePause: () => {
      paused = !paused;
      return paused;
    },
    onStepOneTick: () => {
      paused = true;
      stepOnce();
    },
    onReset: () => {
      input.centerWrist();
      playerAssists.reset();
      setupArenaPositions();
    },
    onWeaponChange: (weapon) => {
      weaponMode = weapon;
      renderer.setWeapon(weapon);
      const url = new URL(window.location.href);
      if (weapon === "epee") {
        url.searchParams.delete("weapon");
      } else {
        url.searchParams.set("weapon", weapon);
      }
      window.history.replaceState(null, "", url);
      ui.syncWeaponRom(weapon);
      input.centerWrist();
      playerAssists.reset();
      setupArenaPositions();
      applyBladeTuning(ui.getBladeTuning());
    },
    onHandednessChange: (fencerIdx, leftHanded) => {
      if (fencerIdx === 0) {
        p1LeftHanded = leftHanded;
      } else {
        p2LeftHanded = leftHanded;
      }
      match.set_handedness(fencerIdx, leftHanded);
    },
    onFrenchGripChange: (fencerIdx, frenchGrip) => {
      if (fencerIdx === 0) {
        p1FrenchGrip = frenchGrip;
      } else {
        p2FrenchGrip = frenchGrip;
      }
      match.set_french_grip(fencerIdx, frenchGrip);
      renderer.setFrenchGrip(fencerIdx, frenchGrip);
    },
    onFencerStatsChange: (fencerIdx, raw) => {
      const norm = Array.from(
        match.set_fencer_stats(fencerIdx, raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]),
      );
      if (fencerIdx === 0) {
        p1Stats = norm;
      } else {
        p2Stats = norm;
      }
      return norm;
    },
    onFencerHeightChange: (fencerIdx, heightM) => {
      const applied = match.set_fencer_height(fencerIdx, heightM);
      if (fencerIdx === 0) {
        p1HeightM = applied;
      } else {
        p2HeightM = applied;
      }
      return applied;
    },
    onStartBout: (limit) => {
      boutScoreLimit = limit;
      input.centerWrist();
      playerAssists.reset();
      setupArenaPositions();
    },
    onSparringChange: (mode) => {
      sparringMode = mode;
    },
    onExportReplay: exportReplay,
    onReplayLoadCurrentBout: () => {
      const json = match.export_replay_json();
      loadReplayJson(json);
    },
    onReplayFileText: (json, name) => {
      loadReplayJson(json, name);
    },
    onReplaySeek: (tick) => {
      cancelLiveSlowMo();
      ui.clearPendingTouchReplay();
      const t = theater.seek(tick);
      match.seek_replay(t);
      renderer.resetPoseSmoothing();
      ui.setReplayTick(t, theater.totalTicks);
      pushTickMarker(match.hud_snapshot() as HudSnapshot);
    },
    onReplayTogglePlay: () => {
      if (!theater.playing && theater.totalTicks > 0 && theater.currentTick >= theater.totalTicks) {
        const t = theater.seek(0);
        match.seek_replay(t);
        ui.setReplayTick(t, theater.totalTicks);
      }
      theater.playing = !theater.playing;
      return theater.playing;
    },
    onReplayStepDelta: (delta) => {
      const t = theater.stepDelta(delta);
      match.seek_replay(t);
      renderer.resetPoseSmoothing();
      ui.setReplayTick(t, theater.totalTicks);
      ui.setReplayPlaying(false);
      pushTickMarker(match.hud_snapshot() as HudSnapshot);
    },
    onReplaySpeedChange: (speed) => {
      theater.speed = speed;
    },
    onReplayRecordVideo: toggleReplayRecording,
    onOpenTheatre: () => {
      if (sandboxMode !== "replay") {
        ui.activateModeTab("replay");
      }
      theatreBrowser?.open();
    },
    onTriggerFootwork: (cmd) => input.triggerFootworkOnce(cmd),
    onSetLine: (line) => {
      input.activeLine = line;
    },
    onSetStance: (stance) => {
      input.activeStance = stance;
      match.set_desired_stance(0, stance);
    },
    onSetArm: (arm) => input.setForcedArm(arm),
    onCenterWrist: () => input.centerWrist(),
    onFlickDemo: () => input.triggerFlickDemo(),
    onWildSwingDemo: () => input.triggerWildSwingDemo(),
    onTargetModeChange: (mode) => {
      targetMode = mode;
      setupArenaPositions();
    },
    onTargetLineChange: (line) => {
      targetLine = line;
    },
    onTargetDistanceChange: (dist) => {
      targetDistance = dist;
      if (sandboxMode === "blade" && targetMode !== "solo") {
        const snap = match.hud_snapshot() as HudSnapshot;
        match.place_fencer(1, snap.p1X + targetDistance);
      }
    },
    onPostureDummyChange: (mode) => {
      postureDummyMode = mode;
      setupArenaPositions();
    },
    onDepthPrepassToggle: (enabled) => {
      renderer.enableDepthPrepass = enabled;
    },
    onOverheadLightToggle: (enabled) => {
      renderer.setOverheadLight(enabled);
      syncAllVisualUis();
    },
    onLightsaberModeToggle: (enabled) => {
      renderer.setLightsaberMode(enabled);
      syncAllVisualUis();
    },
    onLightningTrailToggle: (enabled) => {
      renderer.setLightningTrail(enabled);
      syncAllVisualUis();
    },
    onFireTrailToggle: (enabled) => {
      renderer.setFireTrail(enabled);
      syncAllVisualUis();
    },
    onPixelArtModeToggle: (enabled) => {
      renderer.setPixelArtMode(enabled);
      syncAllVisualUis();
    },
    onFormTuningChange: applyFormTuning,
    onBladeTuningChange: applyBladeTuning,
    onBalanceTuningChange: applyBalanceTuning,
    onBladeSegmentsChange: (segments) => {
      bladeSegments = segments;
      const url = new URL(window.location.href);
      if (segments === defaultBladeSegments) {
        url.searchParams.delete("segments");
      } else {
        url.searchParams.set("segments", String(segments));
      }
      url.searchParams.delete("bladeSegments");
      window.history.replaceState(null, "", url);
      if (sandboxMode !== "replay") {
        input.centerWrist();
      playerAssists.reset();
        setupArenaPositions();
      }
    },
  }, bladeSegments, weaponMode);

  input.onLineChange = (line) => ui.setActiveLine(line);
  input.onStanceChange = (stance) => {
    match.set_desired_stance(0, stance);
    ui.setActiveStance(stance);
  };
  input.onPointerLockChange = (locked) => ui.setPointerLocked(locked);
  ui.syncWeaponRom(weaponMode);
  attachReplayDropZone(canvas, (json, name) => {
    if (sandboxMode !== "replay") {
      ui.activateModeTab("replay");
    }
    loadReplayJson(json, name);
  });

  syncAllVisualUis = () => {
    const s = renderer.getVisualSettings();
    ui.syncVisualSettings(s);
    theatreBrowser?.syncVisualSettings({ ...s, slowMoTouchReplays });
    boutLobby?.syncVisualSettings(s);
  };
  const triggerHeadlessRender = () => {
    if (headlessRenderer.isRendering()) {
      headlessRenderer.cancel();
      theatreBrowser?.setRenderState(false, 0, "Render cancelled.");
      return;
    }
    if (!lastReplayJson) return;
    const renderBaseName = lastReplayBaseName;
    const visualSettings = renderer.getVisualSettings();
    theatreBrowser?.setRenderState(true, 0, "Starting headless render...");
    void headlessRenderer
      .renderAndDownload({
        replayJson: lastReplayJson,
        baseName: renderBaseName,
        width: 854,
        height: 480,
        slowMoTouchReplays,
        fencerGenders: visualSettings.fencerGenders,
        visualSettings,
        wasmMemory: wasmExports.memory,
        onProgress: (pct, _tick, _total, status) => {
          theatreBrowser?.setRenderState(true, pct, status);
        },
      })
      .then((completed) => {
        theatreBrowser?.setRenderState(
          false,
          0,
          completed ? `Saved ${renderBaseName}_headless.webm` : "Render cancelled.",
        );
      })
      .catch((err) => {
        console.error("Headless replay render failed:", err);
        theatreBrowser?.setRenderState(false, 0, `Render failed: ${String(err)}`);
      });
  };

  theatreBrowser = new ReplayTheatreBrowser(
    hudRoot,
    (json, name) => {
      if (sandboxMode !== "replay") {
        ui.activateModeTab("replay");
      }
      loadReplayJson(json, name);
    },
    triggerHeadlessRender,
    {
      onStyleChange: (style) => {
        renderer.setWireframeStyle(style);
        syncAllVisualUis();
      },
      onGenderChange: (idx, gender) => {
        renderer.setFencerGenderFor(idx, gender);
        match.set_fencer_gender(idx, gender);
        syncAllVisualUis();
      },
      onPixelArtChange: (enabled) => {
        const cur = renderer.getVisualSettings();
        if (enabled && cur.style !== "model3d" && cur.style !== "cel3d") {
          renderer.setWireframeStyle("model3d");
        }
        renderer.setPixelArtMode(enabled);
        syncAllVisualUis();
      },
      onOverheadLightChange: (enabled) => {
        renderer.setOverheadLight(enabled);
        syncAllVisualUis();
      },
      onLightsaberChange: (enabled) => {
        if (enabled) {
          renderer.setOverheadLight(false);
        }
        renderer.setLightsaberMode(enabled);
        syncAllVisualUis();
      },
      onLightningTrailChange: (enabled) => {
        renderer.setLightningTrail(enabled);
        syncAllVisualUis();
      },
      onFireTrailChange: (enabled) => {
        renderer.setFireTrail(enabled);
        syncAllVisualUis();
      },
      onSlowMoReplayChange: (enabled) => {
        slowMoTouchReplays = enabled;
        if (!enabled) {
          cancelLiveSlowMo();
          ui.clearPendingTouchReplay();
        }
        syncAllVisualUis();
      },
    },
  );
  syncAllVisualUis();

  // Compact in-bout floating controls (Setup button + Camera switcher + Gamepad Mini-Reticle HUD Pill)
  const inBoutBar = document.createElement("div");
  inBoutBar.className = "in-bout-bar hidden";
  inBoutBar.innerHTML = `
    <button type="button" id="btn-open-lobby" class="in-bout-btn">Bout Setup (Esc)</button>
    <div class="in-bout-cam-seg" id="in-bout-cam-seg">
      <button type="button" data-cam="side" class="active">Side</button>
      <button type="button" data-cam="front34">3/4</button>
      <button type="button" data-cam="shoulder">Shoulder</button>
      <button type="button" data-cam="firstPerson">1st</button>
    </div>
    <div id="gp-hud-pill" class="gp-hud-pill hidden">
      <div class="gp-mini-reticle"><div class="gp-mini-dot" id="gp-mini-dot"></div></div>
      <div class="gp-hud-meta">
        <span class="gp-hud-name" id="gp-hud-name">GAMEPAD</span>
        <span class="gp-hud-sub" id="gp-hud-sub">Sixte · Standard</span>
      </div>
    </div>
  `;
  hudRoot.appendChild(inBoutBar);
  const bladeAimHud = new BladeAimHud(hudRoot);
  bladeAimHud.onTargetLock = () => {
    if (!paused && sandboxMode !== "replay" && !prevBetweenTouches) {
      input.triggerHaptic("onTarget");
    }
  };
  const inBoutCamBtns = Array.from(inBoutBar.querySelectorAll<HTMLButtonElement>("#in-bout-cam-seg button"));
  const setActiveCameraView = (mode: "side" | "front34" | "shoulder" | "firstPerson" | "orbit") => {
    camera.setMode(mode);
    input.setFirstPersonMoveAxis(mode === "firstPerson");
    inBoutCamBtns.forEach((b) => b.classList.toggle("active", b.dataset.cam === mode));
    boutLobby?.setCameraMode(mode);
  };
  for (const btn of inBoutCamBtns) {
    btn.addEventListener("click", () => {
      const m = (btn.dataset.cam ?? "side") as "side" | "front34" | "shoulder" | "firstPerson";
      setActiveCameraView(m);
    });
  }
  const gpHudPill = inBoutBar.querySelector("#gp-hud-pill") as HTMLElement;
  const gpMiniDot = inBoutBar.querySelector("#gp-mini-dot") as HTMLElement;
  const gpHudName = inBoutBar.querySelector("#gp-hud-name") as HTMLElement;
  const gpHudSub = inBoutBar.querySelector("#gp-hud-sub") as HTMLElement;
  const LINE_SHORT = ["Quarte", "Sixte", "Septime", "Octave", "Quinte", "Prime", "Seconde", "Tierce"];
  const STANCE_SHORT = ["Std", "Deep", "High", "Duck"];

  const updateInBoutGamepadHud = (gp: GamepadLiveState) => {
    const anyMenuOpen =
      (homeLauncher?.isVisible() ?? false) ||
      (fencerBuilder?.isVisible() ?? false) ||
      (boutLobby?.isVisible() ?? false);
    if (!gp.connected || anyMenuOpen || sandboxMode === "replay") {
      gpHudPill.classList.add("hidden");
      return;
    }
    gpHudPill.classList.remove("hidden");
    gpMiniDot.style.transform = `translate(${(gp.wristYaw * 12).toFixed(1)}px, ${(-gp.wristPitch * 12).toFixed(1)}px)`;
    gpMiniDot.classList.toggle("locked", gp.angleLocked);
    gpHudName.textContent = `${gp.mirrored ? "LH · " : ""}${gp.curveMode === "precision" ? "PREC" : "BAL"}`;
    gpHudSub.textContent = `${LINE_SHORT[gp.activeLine] ?? "Sixte"} · ${STANCE_SHORT[gp.activeStance] ?? "Std"}`;
  };

  const applyLobbyPreview = (setup: BoutSetupSelection) => {
    const weaponChanged = weaponMode !== setup.weapon;
    weaponMode = setup.weapon;
    boutScoreLimit = setup.scoreLimit;
    boutDurationSecs = setup.boutDurationSecs;
    p1HeightM = setup.p1HeightM;
    p1LeftHanded = setup.p1LeftHanded;
    p1FrenchGrip = setup.weapon === "epee" && setup.p1FrenchGrip;
    p1Stats = [...setup.p1Stats];
    p1ShoeColorway = setup.p1ShoeColorway ?? "classic_white";
    p1WhiteMask = Boolean(setup.p1WhiteMask);
    input.setWeaponMode(setup.weapon);
    input.setHandedness(setup.p1LeftHanded);
    if (weaponChanged) {
      match.set_weapon(setup.weapon);
      ui.syncWeaponRom(setup.weapon);
      ui.applyFirmnessPreset(setup.weapon, setup.p1Firmness, true);
    } else {
      ui.applyFirmnessPreset(setup.weapon, setup.p1Firmness, true);
    }
    renderer.setWeapon(setup.weapon);
    setupArenaPositions();
  };

  if (isTheatreLaunch) {
    ui.activateModeTab("replay");
    theatreBrowser.open(launchParams.get("replay") ?? undefined);
  } else if (isDrillLaunch) {
    document.body.classList.add("lobby-mode");
    sandboxMode = "playground";
    paused = true;

    // Canonical NadiBot build used unconditionally for the Drill Coach
    const applyNadiCoachBuild = () => {
      p2HeightM = 1.88;
      p2LeftHanded = false;
      p2FrenchGrip = false;
      p2Stats = [0.2, -0.2, 0.4, 0.2, -0.2, -0.4];
      p2ShoeColorway = "classic_white";
      p2WhiteMask = false;
      p2MaskFlag = "none";
      renderer.setFencerGenderFor(1, "male");
      match.set_fencer_gender(1, "male");
      syncAllVisualUis();
    };

    const resetDrillRep = async (
      drill: DrillDefinition,
      activeWeapon: WeaponMode,
      inPlaceOnTouch = false,
    ) => {
      weaponMode = activeWeapon;
      boutScoreLimit = 99;
      boutDurationSecs = 0;
      input.setWeaponMode(activeWeapon);
      match.set_weapon(activeWeapon);
      ui.syncWeaponRom(activeWeapon);
      renderer.setWeapon(activeWeapon);
      setupArenaPositions();
      if (inPlaceOnTouch && lastDrillTouchMidX !== null) {
        // Foil-off-target style reset: re-set En Garde at the touch location (clamped inside piste bounds)
        const halfSep = drill.startPositions
          ? Math.max(0.95, 0.5 * Math.abs(drill.startPositions.p2X - drill.startPositions.p1X))
          : 1.75;
        const safeMid = Math.max(-6.2 + halfSep, Math.min(6.2 - halfSep, lastDrillTouchMidX));
        match.place_fencer(0, safeMid - halfSep);
        match.place_fencer(1, safeMid + halfSep);
      } else if (drill.startPositions) {
        match.place_fencer(0, drill.startPositions.p1X);
        match.place_fencer(1, drill.startPositions.p2X);
      }
      lastDrillTouchMidX = null;
      input.centerWrist();
      playerAssists.reset();
      latestNeuralAct = {
        footwork: FOOTWORK.IDLE,
        arm: ARM.NEUTRAL,
        line: activeWeapon === "sabre" ? GUARD_LINE.TIERCE : GUARD_LINE.SIXTE,
        wristPitch: 0,
        wristYaw: 0,
        stance: 0,
      };
      if (activeDrillCoachMode === "python" && activeNeuralBotId !== null) {
        try {
          await fetch("/api/bot/reset", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ seed: 42 }),
          });
        } catch {
          // Ignore transient reset error
        }
      }
      neuralTickCounter = 0;
    };

    const applyDrillPlayerConfig = (player: DrillPlayerConfig) => {
      playerProfile = loadPlayerProfile();
      p1LeftHanded = player.leftHanded;
      p1HeightM = player.heightM;
      p1Stats = [...playerProfile.stats];
      p1ShoeColorway = playerProfile.shoeColorway;
      p1WhiteMask = playerProfile.whiteMask;
      p1FrenchGrip = weaponMode === "epee" && playerProfile.frenchGrip;
      input.setHandedness(player.leftHanded);
      match.set_handedness(0, player.leftHanded);
      match.set_fencer_height(0, player.heightM);
      match.set_french_grip(0, p1FrenchGrip);
      match.set_fencer_stats(0, p1Stats[0], p1Stats[1], p1Stats[2], p1Stats[3], p1Stats[4], p1Stats[5]);
      renderer.setFrenchGrip(0, p1FrenchGrip);
      renderer.setShoeColorway(0, p1ShoeColorway);
      renderer.setWhiteMask(0, p1WhiteMask);
      renderer.setFencerGenderFor(0, player.gender);
      match.set_fencer_gender(0, player.gender);
      ui.applyFirmnessPreset(weaponMode, playerProfile.firmness, true);
      syncAllVisualUis();
    };

    const startDrill = async (
      drill: DrillDefinition,
      activeWeapon: WeaponMode,
      player: DrillPlayerConfig,
    ) => {
      weaponMode = activeWeapon;
      applyDrillPlayerConfig(player);
      activeDrill = drill;
      activeDrillWeapon = activeWeapon;
      activeDrillScriptStep = null;
      lastDrillTouchMidX = null;
      let fallbackNotice: string | undefined;

      if (drill.coach.kind === "python-coach") {
        let bridgeOk = false;
        try {
          const resp = await fetch("/api/bot/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              botId: drill.coach.botId,
              seed: 42,
              options: { ...(drill.coach.options ?? {}), weapon: activeWeapon },
            }),
          });
          const data = (await resp.json()) as {
            ok?: boolean;
            error?: string;
            loadout?: {
              heightM: number;
              leftHanded: boolean;
              frenchGrip: boolean;
              stats: number[];
              shoeColor: [number, number, number] | null;
              gender?: string | null;
            };
          };
          if (resp.ok && data.ok && data.loadout) {
            bridgeOk = true;
            activeDrillCoachMode = "python";
            activeNeuralBotId = drill.coach.botId;
            latestNeuralAct = {
              footwork: FOOTWORK.IDLE,
              arm: ARM.NEUTRAL,
              line: activeWeapon === "sabre" ? GUARD_LINE.TIERCE : GUARD_LINE.SIXTE,
              wristPitch: 0,
              wristYaw: 0,
              stance: 0,
            };
          }
        } catch {
          bridgeOk = false;
        }
        if (!bridgeOk) {
          if (drill.coach.fallbackStep) {
            activeDrillCoachMode = "scripted";
            activeNeuralBotId = null;
            activeDrillScriptStep = drill.coach.fallbackStep;
            fallbackNotice = "local coach";
          } else {
            throw new Error(`Python coach ${drill.coach.botId} unavailable (start Vite dev server)`);
          }
        }
      } else if (drill.coach.kind === "scripted") {
        activeDrillCoachMode = "scripted";
        activeNeuralBotId = null;
        activeDrillScriptStep = drill.coach.step;
      } else {
        activeDrillCoachMode = "builtin";
        activeNeuralBotId = null;
        sparringMode = drill.coach.sparringMode;
      }
      // Always use NadiBot physical & stat build for the coach
      applyNadiCoachBuild();

      sandboxMode = "playground";
      drillRunner.start(drill);
      await resetDrillRep(drill, activeWeapon, false);
      paused = false;
      inBoutBar.classList.remove("hidden");
      const openBtn = inBoutBar.querySelector("#btn-open-lobby");
      if (openBtn) openBtn.textContent = "Drills (Esc)";
      drillStudio?.showHud(drill, activeWeapon, fallbackNotice);
      const initDs = drillRunner.snapshot();
      if (initDs) drillStudio?.updateHud(initDs);
    };

    drillRunner.onRequestRepReset = () => {
      if (activeDrill) {
        void resetDrillRep(activeDrill, activeDrillWeapon, true);
      }
    };

    drillStudio = new DrillStudioUI(hudRoot, {
      onStartDrill: startDrill,
      onPlayerConfigChange: (player) => {
        applyDrillPlayerConfig(player);
        applyNadiCoachBuild();
        setupArenaPositions();
      },
      onResetRep: () => {
        if (activeDrill) {
          lastDrillTouchMidX = null;
          drillRunner.resetRep();
          void resetDrillRep(activeDrill, activeDrillWeapon, false);
        }
      },
      onRestartDrill: () => {
        if (activeDrill) {
          lastDrillTouchMidX = null;
          drillRunner.restartDrill();
          void resetDrillRep(activeDrill, activeDrillWeapon, false);
        }
      },
      onOpenSelector: () => {
        paused = true;
        if (document.pointerLockElement === canvas) {
          document.exitPointerLock?.();
        }
        inBoutBar.classList.add("hidden");
        drillStudio?.hideHud();
        drillStudio?.showSelector();
      },
      onExitToLobby: () => {
        window.location.href = "./";
      },
      onAimAssistChange: (enabled) => playerAssists.setAimAssist(enabled),
      onParryAssistChange: (enabled) => {
        playerAssists.setParryAssist(enabled);
        input.setParryAssistEnabled(enabled);
      },
    });
    drillStudio.syncAssistSettings(
      playerAssists.settings.aimAssist,
      playerAssists.settings.parryAssist,
    );

    inBoutBar.querySelector("#btn-open-lobby")?.addEventListener("click", () => {
      paused = true;
      inBoutBar.classList.add("hidden");
      drillStudio?.hideHud();
      drillStudio?.showSelector();
    });

    input.onReset = () => {
      if (activeDrill) {
        lastDrillTouchMidX = null;
        drillRunner.resetRep();
        void resetDrillRep(activeDrill, activeDrillWeapon, false);
      }
    };

    window.addEventListener("keydown", (e) => {
      if (e.code === "Escape" && !input.pointerLocked && drillStudio) {
        if (!drillStudio.isSelectorVisible()) {
          paused = true;
          inBoutBar.classList.add("hidden");
          drillStudio.hideHud();
          drillStudio.showSelector();
        }
      } else if (e.code === "Enter" && drillStudio?.isSelectorVisible()) {
        void drillStudio.triggerStartSelected();
      }
    });

    applyDrillPlayerConfig(drillStudio.getPlayerConfig());
    applyNadiCoachBuild();
    drillStudio.setDefaultWeapon(weaponMode, launchParams.has("weapon"));
    const requestedDrill = launchParams.get("drill") || launchParams.get("drills") || "";
    if (requestedDrill) {
      drillStudio.selectDrillById(requestedDrill);
    }
    setupArenaPositions();
    drillStudio.showSelector();
  } else {
    document.body.classList.add("lobby-mode");
    sandboxMode = "playground";
    paused = true;

    const applyProfileToP1 = (profile: PlayerProfile) => {
      playerProfile = { ...profile, stats: [...profile.stats] };
      const weaponChanged = weaponMode !== profile.weapon;
      weaponMode = profile.weapon;
      p1HeightM = profile.heightM;
      p1LeftHanded = profile.leftHanded;
      p1FrenchGrip = profile.weapon === "epee" && profile.frenchGrip;
      p1Stats = [...profile.stats];
      p1ShoeColorway = profile.shoeColorway;
      p1WhiteMask = profile.whiteMask;
      renderer.setFencerGenderFor(0, profile.gender);
      match.set_fencer_gender(0, profile.gender);
      input.setWeaponMode(profile.weapon);
      input.setHandedness(profile.leftHanded);
      if (weaponChanged) {
        match.set_weapon(profile.weapon);
        ui.syncWeaponRom(profile.weapon);
      }
      ui.applyFirmnessPreset(profile.weapon, profile.firmness, true);
      renderer.setWeapon(profile.weapon);
      setupArenaPositions();
      syncAllVisualUis();
      homeLauncher?.syncProfile(playerProfile);
      boutLobby?.applyPlayerProfile(playerProfile);
    };

    const showHome = () => {
      paused = true;
      hideBoutReady();
      document.body.classList.add("lobby-mode");
      inBoutBar.classList.add("hidden");
      fencerBuilder?.hide();
      boutLobby?.hide();
      homeLauncher?.syncProfile(playerProfile);
      homeLauncher?.show();
      camera.setMode("side");
    };

    const showBuilder = () => {
      paused = true;
      hideBoutReady();
      document.body.classList.add("lobby-mode");
      inBoutBar.classList.add("hidden");
      homeLauncher?.hide();
      boutLobby?.hide();
      fencerBuilder?.setProfile(playerProfile);
      fencerBuilder?.show();
      camera.setMode("front34");
    };

    const showBoutLobby = () => {
      paused = true;
      hideBoutReady();
      document.body.classList.add("lobby-mode");
      inBoutBar.classList.add("hidden");
      homeLauncher?.hide();
      fencerBuilder?.hide();
      boutLobby?.applyPlayerProfile(playerProfile);
      boutLobby?.show();
    };

    homeLauncher = new HomeLauncherUI(hudRoot, {
      onSelect: (dest) => {
        if (dest === "builder") {
          showBuilder();
        } else if (dest === "drills") {
          window.location.href = "./?drill";
        } else if (dest === "bout") {
          showBoutLobby();
        } else if (dest === "theatre") {
          window.location.href = "./?theatre";
        } else if (dest === "sandbox") {
          homeLauncher?.hide();
          document.body.classList.remove("lobby-mode");
          inBoutBar.classList.remove("hidden");
          paused = false;
        }
      },
    });

    fencerBuilder = new FencerBuilderUI(hudRoot, playerProfile, {
      onChange: (profile) => {
        applyProfileToP1(profile);
      },
      onBackHome: () => showHome(),
      onGoDrills: () => {
        window.location.href = "./?drill";
      },
      onGoBout: () => showBoutLobby(),
    });

    boutLobby = new BoutLobbyUI(hudRoot, {
      onPreviewChange: (setup) => {
        p1ShoeColorway = setup.p1ShoeColorway ?? "classic_white";
        p2ShoeColorway =
          resolveFencerShoeColorway(setup.opponent.id) ??
          resolveFencerShoeColorway(setup.opponent.label) ??
          "classic_white";
        p1WhiteMask = Boolean(setup.p1WhiteMask);
        p2WhiteMask =
          resolveFencerWhiteMask(setup.opponent.id) || resolveFencerWhiteMask(setup.opponent.label);
        p1MaskFlag = "none";
        p2MaskFlag =
          resolveFencerMaskFlag(setup.opponent.id) !== "none"
            ? resolveFencerMaskFlag(setup.opponent.id)
            : resolveFencerMaskFlag(setup.opponent.label);
        applyLobbyPreview(setup);
      },
      onStartBout: async (setup) => {
        applyLobbyPreview(setup);
        if (setup.opponent.kind === "neural") {
          let botLoadout: {
            heightM: number;
            leftHanded: boolean;
            frenchGrip: boolean;
            stats: number[];
            shoeColor: [number, number, number] | null;
            gender?: string | null;
          };
          if (setup.opponent.id.startsWith("v14_2:") || setup.opponent.id.startsWith("v14_1:") || setup.opponent.id.startsWith("v14_0:")) {
            const entry = await v14OnnxBot.selectBot(setup.opponent.id, 42);
            activeOnnxBot = true;
            botLoadout = entry.loadout;
          } else {
            activeOnnxBot = false;
            const resp = await fetch("/api/bot/select", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ botId: setup.opponent.id, seed: 42 }),
            });
            const data = (await resp.json()) as {
              ok?: boolean;
              error?: string;
              loadout?: typeof botLoadout;
            };
            if (!resp.ok || !data.ok || !data.loadout) {
              throw new Error(data.error ?? `HTTP ${resp.status}`);
            }
            botLoadout = data.loadout;
          }
          activeNeuralBotId = setup.opponent.id;
          p2HeightM = botLoadout.heightM;
          p2LeftHanded = botLoadout.leftHanded;
          p2FrenchGrip = setup.weapon === "epee" && botLoadout.frenchGrip;
          const bs = botLoadout.stats;
          p2Stats = [bs[0] ?? 0, bs[1] ?? 0, bs[2] ?? 0, bs[3] ?? 0, bs[4] ?? 0, bs[5] ?? 0];
          p1ShoeColorway = setup.p1ShoeColorway ?? "classic_white";
          p2ShoeColorway =
            resolveFencerShoeColorway(setup.opponent.id) ??
            resolveFencerShoeColorway(setup.opponent.label) ??
            resolveLegacyShoeRgbToColorway(botLoadout.shoeColor);
          p1WhiteMask = Boolean(setup.p1WhiteMask);
          p2WhiteMask =
            resolveFencerWhiteMask(setup.opponent.id) || resolveFencerWhiteMask(setup.opponent.label);
          p1MaskFlag = "none";
          p2MaskFlag =
            resolveFencerMaskFlag(setup.opponent.id) !== "none"
              ? resolveFencerMaskFlag(setup.opponent.id)
              : resolveFencerMaskFlag(setup.opponent.label);
          if (botLoadout.gender === "male" || botLoadout.gender === "female") {
            renderer.setFencerGenderFor(1, botLoadout.gender);
            match.set_fencer_gender(1, botLoadout.gender);
            syncAllVisualUis();
          }
          latestNeuralAct = {
            footwork: FOOTWORK.IDLE,
            arm: ARM.NEUTRAL,
            line: setup.weapon === "sabre" ? GUARD_LINE.TIERCE : GUARD_LINE.SIXTE,
            wristPitch: 0,
            wristYaw: 0,
            stance: 0,
          };
          neuralTickCounter = 0;
        } else {
          activeNeuralBotId = null;
          activeOnnxBot = false;
          sparringMode = (setup.opponent.sparringMode ?? 0) as SparringOpponent;
          p2HeightM = 1.80;
          p2LeftHanded = false;
          p2FrenchGrip = false;
          p2Stats = [0, 0, 0, 0, 0, 0];
          p1ShoeColorway = setup.p1ShoeColorway ?? "classic_white";
          p2ShoeColorway = "classic_white";
          p1WhiteMask = Boolean(setup.p1WhiteMask);
          p2WhiteMask = false;
          p1MaskFlag = "none";
          p2MaskFlag = "none";
        }

        sandboxMode = "playground";
        setActiveCameraView(setup.cameraMode);
        setupArenaPositions();
        input.centerWrist();
        playerAssists.reset();
        document.body.classList.add("lobby-mode");
        inBoutBar.classList.remove("hidden");
        showBoutReady(setup.weapon, setup.opponent.label);
      },
      onCameraChange: (mode) => setActiveCameraView(mode),
      onStyleChange: (style) => {
        renderer.setWireframeStyle(style);
        syncAllVisualUis();
      },
      onGenderChange: (idx, gender) => {
        renderer.setFencerGenderFor(idx, gender);
        match.set_fencer_gender(idx, gender);
        syncAllVisualUis();
      },
      onPixelArtChange: (enabled) => {
        const cur = renderer.getVisualSettings();
        if (enabled && cur.style !== "model3d" && cur.style !== "cel3d") {
          renderer.setWireframeStyle("model3d");
        }
        renderer.setPixelArtMode(enabled);
        syncAllVisualUis();
      },
      onOverheadLightChange: (enabled) => {
        renderer.setOverheadLight(enabled);
        syncAllVisualUis();
      },
      onLightsaberChange: (enabled) => {
        if (enabled) {
          renderer.setOverheadLight(false);
        }
        renderer.setLightsaberMode(enabled);
        syncAllVisualUis();
      },
      onLightningTrailChange: (enabled) => {
        renderer.setLightningTrail(enabled);
        syncAllVisualUis();
      },
      onFireTrailChange: (enabled) => {
        renderer.setFireTrail(enabled);
        syncAllVisualUis();
      },
      onOrientationChange: (orientation) => input.setControllerOrientation(orientation),
      onHapticsChange: (enabled) => input.setHapticsEnabled(enabled),
      onAimAssistChange: (enabled) => playerAssists.setAimAssist(enabled),
      onParryAssistChange: (enabled) => {
        playerAssists.setParryAssist(enabled);
        input.setParryAssistEnabled(enabled);
      },
      onCurveChange: (mode) => input.setCurveMode(mode),
      onTestRumble: () => input.triggerHaptic("touch"),
      onToggleSandboxPanel: () => {
        document.body.classList.remove("lobby-mode");
        inBoutBar.classList.remove("hidden");
        paused = false;
      },
      onBackHome: () => showHome(),
      onOpenBuilder: () => showBuilder(),
    });

    input.gamepad.onStartBout = () => {
      if (boutLobby?.isVisible()) {
        void boutLobby.triggerStart();
      }
    };

    inBoutBar.querySelector("#btn-open-lobby")?.addEventListener("click", () => {
      showBoutLobby();
    });

    window.addEventListener("keydown", (e) => {
      if (e.code === "Escape" && !input.pointerLocked && sandboxMode !== "replay" && boutLobby) {
        if (fencerBuilder?.isVisible()) {
          showHome();
        } else if (boutLobby.isVisible()) {
          showHome();
        } else if (!(homeLauncher?.isVisible() ?? false)) {
          showBoutLobby();
        }
      }
    });

    // Apply saved profile & initial lobby defaults to the live 3D preview
    applyProfileToP1(playerProfile);
    boutLobby.syncAssistSettings(
      playerAssists.settings.aimAssist,
      playerAssists.settings.parryAssist,
    );
    syncAllVisualUis();

    if (isSandboxLaunch) {
      homeLauncher.hide();
      boutLobby.hide();
      document.body.classList.remove("lobby-mode");
      inBoutBar.classList.remove("hidden");
      paused = false;
    } else if (isBuilderLaunch) {
      showBuilder();
    } else if (isBoutLaunch) {
      showBoutLobby();
    } else {
      showHome();
    }
  }

  const resizeCanvas = () => {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      renderer.resize(w, h);
    }
  };
  resizeCanvas();
  window.addEventListener("resize", resizeCanvas);

  let lastTime = performance.now();
  const FIXED_DT = 1 / 60;

  const frame = (now: number) => {
    const dt = Math.min((now - lastTime) / 1000, 0.1);
    lastTime = now;

    const refHolding = activeDrill === null && ui.isRefCalloutHolding();
    let renderDt = dt;

    if (boutLobby?.isVisible()) {
      const gp = input.pollGamepadLobby();
      boutLobby.updateGamepadPreview(gp);
    } else if (awaitingBoutReady) {
      // Poll gamepad buttons ONLY (ignore analog sticks) to dismiss the pre-bout Ready gate.
      const pads = typeof navigator.getGamepads === "function" ? navigator.getGamepads() : [];
      let anyButtonHeld = false;
      for (let p = 0; p < pads.length; p++) {
        const pad = pads[p];
        if (!pad || !pad.connected) continue;
        for (let b = 0; b < pad.buttons.length; b++) {
          const btn = pad.buttons[b];
          if (btn && (btn.pressed || btn.value > 0.5)) {
            anyButtonHeld = true;
            break;
          }
        }
        if (anyButtonHeld) break;
      }
      if (readyGamepadRequireRelease) {
        if (!anyButtonHeld) {
          readyGamepadRequireRelease = false;
        }
      } else if (anyButtonHeld) {
        confirmBoutReady();
      }
    } else if (sandboxMode === "replay") {
      if (liveSlowMo !== null) {
        if (!theater.playing) {
          // Respect pause button during slow-mo replay
          renderDt = 0;
        } else {
          renderDt = dt * 0.25;
          if (liveSlowMo.lastIntTick < liveSlowMo.endTick) {
            liveSlowMo.tickFloat = Math.min(
              liveSlowMo.endTick,
              liveSlowMo.tickFloat + dt * 60 * 0.25,
            );
            const target = Math.floor(liveSlowMo.tickFloat);
            for (let t = liveSlowMo.lastIntTick + 1; t <= target; t++) {
              match.seek_replay(t);
              const s = match.hud_snapshot() as HudSnapshot;
              pushTickMarker(s);
            }
            liveSlowMo.lastIntTick = Math.max(liveSlowMo.lastIntTick, target);
            ui.setReplayTick(liveSlowMo.lastIntTick, theater.totalTicks);
          } else {
            liveSlowMo.endHoldSec -= dt;
            if (liveSlowMo.endHoldSec <= 0) {
              const resumeT = Math.min(
                theater.totalTicks,
                Math.max(theater.currentTick, liveSlowMo.resumeTick),
              );
              cancelLiveSlowMo();
              activeMarkers.length = 0;
              renderer.resetPoseSmoothing();
              const t = theater.seek(resumeT);
              match.seek_replay(t);
              ui.setReplayTick(t, theater.totalTicks);
            }
          }
        }
      } else {
        if (slowMoTouchReplays && theater.playing && !ui.isRefCalloutActive()) {
          const win = ui.consumePendingTouchReplay();
          if (win && win.endTick > win.startTick) {
            const clampedEnd = Math.min(theater.totalTicks, win.endTick);
            const clampedStart = Math.max(0, Math.min(clampedEnd - 1, win.startTick));
            liveSlowMo = {
              startTick: clampedStart,
              endTick: clampedEnd,
              resumeTick: Math.min(theater.totalTicks, win.resumeTick),
              tickFloat: clampedStart,
              lastIntTick: clampedStart,
              endHoldSec: 0.35,
            };
            slowMoBadgeEl.classList.remove("hidden");
            activeMarkers.length = 0;
            renderer.resetPoseSmoothing();
            match.seek_replay(clampedStart);
            renderDt = dt * 0.25;
          }
        } else if (!slowMoTouchReplays) {
          ui.clearPendingTouchReplay();
        }

        if (liveSlowMo === null) {
          const prevTick = theater.currentTick;
          let nextTick = refHolding ? null : theater.advance(dt);
          const clampTick = ui.getRefPauseAtTick();
          if (nextTick !== null && clampTick !== null && nextTick > clampTick) {
            nextTick = theater.seek(clampTick);
          }
          if (nextTick !== null) {
            // Walk every intermediate tick when rAF advances >1 tick (e.g. frame drop or >1x speed)
            // so Tip Hit hit-confirms, blade sparks, and RoW transitions between rendered frames are never skipped.
            const startT = nextTick > prevTick && nextTick - prevTick <= 32 ? prevTick + 1 : nextTick;
            for (let t = startT; t <= nextTick; t++) {
              match.seek_replay(t);
              const s = match.hud_snapshot() as HudSnapshot;
              pushTickMarker(s);
              if (t < nextTick) {
                ui.updateHud(s);
                const nextClamp = ui.getRefPauseAtTick();
                if (nextClamp !== null && t >= nextClamp) {
                  nextTick = theater.seek(t);
                  break;
                }
              }
            }
            ui.setReplayTick(nextTick, theater.totalTicks);
            ui.setReplayPlaying(theater.playing);
            if (
              activeRecorder &&
              activeRecorder.state === "recording" &&
              !theater.playing &&
              nextTick >= theater.totalTicks &&
              stopRecordTimer === null
            ) {
              stopRecordTimer = window.setTimeout(() => stopReplayRecording(), 350);
            }
          }
        }
      }
      for (let i = activeMarkers.length - 1; i >= 0; i--) {
        const k = activeMarkers[i].kind;
        const decay = k === "Tip Hit" || k === "Corps-a-Corps Halt" ? 1.75 : 2.65;
        activeMarkers[i].alpha -= renderDt * decay;
        if (activeMarkers[i].alpha <= 0) {
          activeMarkers.splice(i, 1);
        }
      }
    } else if (!paused) {
      if (activeDrill !== null && drillRunner.isWaitingForReset()) {
        // Freeze the touch/result pose during the brief post-rep toast hold so sim-core never
        // snaps fencers to the center En Garde lines before resetting directly to drill positions.
        accumulator = 0;
        const ds = drillRunner.advanceHold(dt);
        if (ds) {
          drillStudio?.updateHud(ds);
        }
      } else if (!refHolding) {
        accumulator += dt * playbackSpeed;
        while (accumulator >= FIXED_DT) {
          stepOnce();
          accumulator -= FIXED_DT;
          if (activeDrill !== null && drillRunner.isWaitingForReset()) {
            accumulator = 0;
            break;
          }
          const clampTick = activeDrill === null ? ui.getRefPauseAtTick() : null;
          if (clampTick !== null && match.tick() >= clampTick) {
            accumulator = 0;
            break;
          }
        }
      }
      for (let i = activeMarkers.length - 1; i >= 0; i--) {
        const k = activeMarkers[i].kind;
        const decay = k === "Tip Hit" || k === "Corps-a-Corps Halt" ? 1.75 : 2.65;
        activeMarkers[i].alpha -= dt * decay;
        if (activeMarkers[i].alpha <= 0) {
          activeMarkers.splice(i, 1);
        }
      }
    }

    const snap = match.hud_snapshot() as HudSnapshot;
    if (
      sandboxMode !== "replay" &&
      !(boutLobby?.isVisible() ?? false) &&
      snap.p1Footwork === "Direction Plant" &&
      prevP1Form !== "Direction Plant"
    ) {
      input.triggerHaptic("plant");
    }
    prevP1Form = snap.p1Footwork;
    updateInBoutGamepadHud(input.getGamepadState());
    ui.updateHud(snap, liveSlowMo !== null);
    renderer.setTouchLights(snap.p1Light, snap.p2Light, snap.p1OffTarget, snap.p2OffTarget);
    renderer.setScoreMachineState(
      snap.p1Score,
      snap.p2Score,
      snap.boutClockSecs,
      snap.p1Light,
      snap.p2Light,
      snap.p1OffTarget,
      snap.p2OffTarget,
      snap.priorityFencer,
    );
    renderer.setBetweenTouches(isBetweenTouchesPhase(snap.matchPhase));
    const showMidpoint =
      camera.mode !== "shoulder" &&
      camera.mode !== "firstPerson" &&
      (sandboxMode === "playground" ||
        sandboxMode === "replay" ||
        (sandboxMode === "blade" && targetMode !== "solo") ||
        (sandboxMode === "posture" && postureDummyMode !== "solo"));
    const focusX = showMidpoint ? (snap.p1X + snap.p2X) * 0.5 : snap.p1X;
    camera.track(focusX);

    // Zero-copy Float32Array views directly into WASM linear memory
    const ptr = match.bones_ptr();
    const floatLen = match.bones_f32_len();
    const boneCount = match.bones_count();
    const boneView = new Float32Array(wasmExports.memory.buffer, ptr, floatLen);

    if (camera.mode === "firstPerson" && boneView.length >= 24) {
      // Bone 2 (offset 16) is P1's neck -> head_top; place camera just forward of mask visor
      // and aim at the 3D midpoint between P1's and P2's blade fortes (~22% from guard to tip).
      const eyeX = 0.5 * (boneView[16] + boneView[20]) + 0.16;
      const eyeY = 0.45 * boneView[17] + 0.55 * boneView[21];
      const eyeZ = 0.5 * (boneView[18] + boneView[22]);

      const readForte = (baseIdx: number, endIdx: number): [number, number, number] | null => {
        const nodes: Array<[number, number, number]> = [];
        for (let i = baseIdx + 14; i < endIdx; i++) {
          const o = i * 8;
          const localStyle = boneView[o + 7] % 10.0;
          if (localStyle < 1.5 || localStyle > 2.5) break;
          if (nodes.length === 0) {
            nodes.push([boneView[o + 0], boneView[o + 1], boneView[o + 2]]);
          }
          nodes.push([boneView[o + 4], boneView[o + 5], boneView[o + 6]]);
        }
        if (nodes.length < 2) return null;
        // Forte = 22% of the way from bell guard (index 0) toward blade tip (last index)
        const fIdx = 0.22 * (nodes.length - 1);
        const i0 = Math.floor(fIdx);
        const i1 = Math.min(nodes.length - 1, i0 + 1);
        const frac = fIdx - i0;
        const a = nodes[i0];
        const b = nodes[i1];
        return [
          a[0] + (b[0] - a[0]) * frac,
          a[1] + (b[1] - a[1]) * frac,
          a[2] + (b[2] - a[2]) * frac,
        ];
      };

      let p2Start = -1;
      for (let i = 0; i < boneCount; i++) {
        if (boneView[i * 8 + 7] >= 9.5) {
          p2Start = i;
          break;
        }
      }
      const p1End = p2Start > 0 ? p2Start : boneCount;
      const p1Forte = readForte(0, p1End);
      const p2Forte = p2Start > 0 ? readForte(p2Start, boneCount) : null;

      const baseLookX = Math.max(eyeX + 1.8, snap.p2X);
      const baseLookY = Math.max(0.72, eyeY - 0.38);
      let lookX = baseLookX;
      let lookY = baseLookY;
      let lookZ = 0.0;
      if (p1Forte && p2Forte) {
        // Blend subtly (45%) toward the 3D blade-forte midpoint so the camera gently tracks blade
        // engagements without swinging wildly during close infighting.
        const midX = Math.max(eyeX + 0.55, 0.5 * (p1Forte[0] + p2Forte[0]));
        const midY = Math.max(0.60, Math.min(eyeY + 0.18, 0.5 * (p1Forte[1] + p2Forte[1])));
        const midZ = Math.max(-0.45, Math.min(0.45, 0.5 * (p1Forte[2] + p2Forte[2])));
        lookX = baseLookX * 0.55 + midX * 0.45;
        lookY = baseLookY * 0.55 + midY * 0.45;
        lookZ = midZ * 0.45;
      }
      const curBetweenTouches = isBetweenTouchesPhase(snap.matchPhase);
      const justResetEnGarde = prevBetweenTouches && !curBetweenTouches;
      camera.updateFirstPerson(
        [eyeX, eyeY, eyeZ],
        [lookX, lookY, lookZ],
        dt,
        curBetweenTouches,
        justResetEnGarde,
      );
    }
    prevBetweenTouches = isBetweenTouchesPhase(snap.matchPhase);

    const torsoPtr = match.torso_verts_ptr();
    const torsoFloatLen = match.torso_verts_f32_len();
    const torsoCount = match.torso_count();
    const torsoView = new Float32Array(wasmExports.memory.buffer, torsoPtr, torsoFloatLen);

    const showBladeAimHud =
      sandboxMode !== "replay" &&
      sandboxMode !== "form" &&
      !(homeLauncher?.isVisible() ?? false) &&
      !(fencerBuilder?.isVisible() ?? false) &&
      !(boutLobby?.isVisible() ?? false) &&
      !(drillStudio?.isSelectorVisible() ?? false);
    bladeAimHud.setVisible(showBladeAimHud);
    if (showBladeAimHud) {
      bladeAimHud.update(snap, boneView, boneCount, torsoView, torsoCount);
    }

    const aspect = canvas.width / Math.max(1, canvas.height);
    const viewProj = camera.computeViewProj(aspect);
    const eyePos = camera.getEyePos();
    renderer.setHideP1Mask(camera.mode === "firstPerson");
    renderer.render(viewProj, boneView, boneCount, torsoView, torsoCount, activeMarkers, eyePos, renderDt);

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

void bootstrap();
