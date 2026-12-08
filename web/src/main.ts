import "./style.css";
import initWasm, { WasmMatch } from "./wasm-pkg/sim_wasm";
import { ArenaCamera } from "./renderer/camera";
import { WireframeRenderer, type ContactMarker, type FencerGender } from "./renderer/wireframePipeline";
import { ARM, FOOTWORK, GUARD_LINE, SandboxInputController } from "./input/controller";
import {
  attachReplayDropZone,
  ReplayTheaterController,
  type ReplayLoadSummary,
} from "./replay/theater";
import { HeadlessReplayRenderer } from "./replay/headlessRender";
import { ReplayTheatreBrowser } from "./ui/replayTheatre";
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
  DEFAULT_BLADE_SEGMENTS,
  MAX_BLADE_SEGMENTS,
  MIN_BLADE_SEGMENTS,
} from "./ui/formSandbox";

function resolveGenderFlag(): FencerGender {
  const params = new URLSearchParams(window.location.search);
  const raw = (params.get("gender") ?? "female").toLowerCase();
  return raw === "male" ? "male" : "female";
}

function resolveWeaponFlag(): WeaponMode {
  const params = new URLSearchParams(window.location.search);
  const raw = (params.get("weapon") ?? "epee").toLowerCase();
  if (raw === "foil") return "foil";
  if (raw === "sabre") return "sabre";
  return "epee";
}

/**
 * Blade segment count flag. Priority: `?segments=N` (alias `?bladeSegments=N`) URL query param,
 * then the `VITE_BLADE_SEGMENTS` env var at dev-server/build time, then the 4-segment default.
 */
function resolveBladeSegmentsFlag(): number {
  const params = new URLSearchParams(window.location.search);
  const raw =
    params.get("segments") ??
    params.get("bladeSegments") ??
    (import.meta.env.VITE_BLADE_SEGMENTS as string | undefined) ??
    String(DEFAULT_BLADE_SEGMENTS);
  const n = Math.round(Number(raw));
  if (!Number.isFinite(n)) {
    return DEFAULT_BLADE_SEGMENTS;
  }
  return Math.min(MAX_BLADE_SEGMENTS, Math.max(MIN_BLADE_SEGMENTS, n));
}

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById("gpu-canvas") as HTMLCanvasElement;
  const hudRoot = document.getElementById("hud-overlay") as HTMLElement;

  let renderer: WireframeRenderer;
  let wasmExports: Awaited<ReturnType<typeof initWasm>>;
  try {
    wasmExports = await initWasm();
    renderer = await WireframeRenderer.create(canvas, resolveGenderFlag());
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    hudRoot.innerHTML = `<div class="error-banner"><h2>WebGPU / WASM Initialization Error</h2><p>${message}</p></div>`;
    return;
  }

  const match = new WasmMatch(42);
  const camera = new ArenaCamera();
  camera.setMode("side");
  camera.attachPointerControls(canvas);

  let sandboxMode: SandboxMode = "playground";
  let sparringMode: SparringOpponent = 1; // ReactiveGuard default
  let boutScoreLimit = 5;
  let postureDummyMode: PostureDummyMode = "stationary";
  let targetMode: TargetBladeMode = "static";
  let targetLine: number = GUARD_LINE.SIXTE;
  let targetDistance = 2.1;
  let bladeSegments = resolveBladeSegmentsFlag();
  let weaponMode: WeaponMode = resolveWeaponFlag();
  renderer.setWeapon(weaponMode);

  let p1LeftHanded = false;
  let p2LeftHanded = false;
  let p1FrenchGrip = false;
  let p2FrenchGrip = false;
  let p1Stats: number[] = [0, 0, 0, 0, 0, 0];
  let p2Stats: number[] = [0, 0, 0, 0, 0, 0];
  let p1HeightM = 1.80;
  let p2HeightM = 1.80;

  const setupArenaPositions = () => {
    // Loading a replay adopts its recorded segment count & weapon; restore the user's choice afterwards.
    if (match.weapon() !== weaponMode) {
      match.set_weapon(weaponMode);
    }
    if (match.blade_segments() !== bladeSegments) {
      match.set_blade_segments(bladeSegments);
    }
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
    renderer.setShoeColor(0, null);
    renderer.setShoeColor(1, null);
    if (sandboxMode === "playground") {
      match.start_bout(42, boutScoreLimit, 180.0);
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
  input.attach(canvas, () => sandboxMode !== "form" && sandboxMode !== "replay" && camera.mode !== "orbit");
  const theater = new ReplayTheaterController();
  input.onReset = () => {
    if (sandboxMode === "replay") {
      if (theater.loaded) {
        const t = theater.seek(0);
        match.seek_replay(t);
        ui.setReplayTick(t, theater.totalTicks);
      }
    } else {
      setupArenaPositions();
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
    if (snap.tickEvent) {
      const ev = snap.tickEvent;
      const isBladeClash =
        ev.kind === "Blade Contact" || ev.kind === "Blade Beat" || ev.kind === "Guard Block";
      if (isBladeClash) {
        const isProlonged =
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
            return;
          }
        }
        lastBladeSparkPos = [ev.x, ev.y, ev.z];
      } else if (ev.kind === "Corps-a-Corps Halt") {
        const isRepeat = snap.tick >= lastCorpsTick && snap.tick - lastCorpsTick <= 6;
        lastCorpsTick = snap.tick;
        if (isRepeat) {
          return;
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
    const p1 = input.sample();

    if (sandboxMode === "playground") {
      match.step_with_sparring(
        p1.footwork,
        p1.arm,
        p1.line,
        p1.wristPitch,
        p1.wristYaw,
        sparringMode,
      );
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
    pushTickMarker(snap);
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
      renderer.setShoeColor(0, summary.p1ShoeColor ?? null);
      renderer.setShoeColor(1, summary.p2ShoeColor ?? null);
      if (fileName) {
        lastReplayBaseName = fileName.replace(/\.replay\.json$/i, "").replace(/\.json$/i, "");
      } else {
        lastReplayBaseName = `${weaponMode}_replay`;
      }
      lastReplayJson = json;
      theater.loadSummary(summary);
      ui.setReplayLoaded(summary);
      theatreBrowser?.setReplayAvailable(true);
      activeMarkers.length = 0;
    } catch (err) {
      console.error("Failed to load replay:", err);
    }
  };

  let theatreBrowser: ReplayTheatreBrowser | null = null;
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
      const t = theater.seek(tick);
      match.seek_replay(t);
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
      if (segments === DEFAULT_BLADE_SEGMENTS) {
        url.searchParams.delete("segments");
      } else {
        url.searchParams.set("segments", String(segments));
      }
      url.searchParams.delete("bladeSegments");
      window.history.replaceState(null, "", url);
      if (sandboxMode !== "replay") {
        input.centerWrist();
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
    theatreBrowser?.syncVisualSettings(s);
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
        width: 1280,
        height: 720,
        fencerGender: visualSettings.fencerGender,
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
      onGenderChange: (gender) => {
        renderer.setFencerGender(gender);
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
    },
  );
  syncAllVisualUis();

  const launchParams = new URLSearchParams(window.location.search);
  if (launchParams.has("theatre") || launchParams.has("theater")) {
    ui.activateModeTab("replay");
    theatreBrowser.open(launchParams.get("replay") ?? undefined);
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

    const refHolding = ui.isRefCalloutHolding();

    if (sandboxMode === "replay") {
      let nextTick = refHolding ? null : theater.advance(dt);
      const clampTick = ui.getRefPauseAtTick();
      if (nextTick !== null && clampTick !== null && nextTick > clampTick) {
        nextTick = theater.seek(clampTick);
      }
      if (nextTick !== null) {
        match.seek_replay(nextTick);
        ui.setReplayTick(nextTick, theater.totalTicks);
        ui.setReplayPlaying(theater.playing);
        pushTickMarker(match.hud_snapshot() as HudSnapshot);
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
      for (let i = activeMarkers.length - 1; i >= 0; i--) {
        const k = activeMarkers[i].kind;
        const decay = k === "Tip Hit" || k === "Corps-a-Corps Halt" ? 1.75 : 2.65;
        activeMarkers[i].alpha -= dt * decay;
        if (activeMarkers[i].alpha <= 0) {
          activeMarkers.splice(i, 1);
        }
      }
    } else if (!paused) {
      if (!refHolding) {
        accumulator += dt * playbackSpeed;
        while (accumulator >= FIXED_DT) {
          stepOnce();
          accumulator -= FIXED_DT;
          const clampTick = ui.getRefPauseAtTick();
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
    ui.updateHud(snap);
    renderer.setTouchLights(snap.p1Light, snap.p2Light, snap.p1OffTarget, snap.p2OffTarget);
    const showMidpoint =
      camera.mode !== "shoulder" &&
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

    const torsoPtr = match.torso_verts_ptr();
    const torsoFloatLen = match.torso_verts_f32_len();
    const torsoCount = match.torso_count();
    const torsoView = new Float32Array(wasmExports.memory.buffer, torsoPtr, torsoFloatLen);

    const aspect = canvas.width / Math.max(1, canvas.height);
    const viewProj = camera.computeViewProj(aspect);
    const eyePos = camera.getEyePos();
    renderer.render(viewProj, boneView, boneCount, torsoView, torsoCount, activeMarkers, eyePos);

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

void bootstrap();
