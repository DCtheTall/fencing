import "./style.css";
import initWasm, { WasmMatch } from "./wasm-pkg/sim_wasm";
import { ArenaCamera } from "./renderer/camera";
import { Canvas2DRenderer } from "./renderer/canvas2dRenderer";
import { WireframeRenderer, type ContactMarker } from "./renderer/wireframePipeline";
import { ARM, FOOTWORK, GUARD_LINE, SandboxInputController } from "./input/controller";
import {
  attachReplayDropZone,
  ReplayTheaterController,
  type ReplayLoadSummary,
} from "./replay/theater";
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
  type ViewMode,
  type WeaponMode,
  DEFAULT_BLADE_SEGMENTS,
  MAX_BLADE_SEGMENTS,
  MIN_BLADE_SEGMENTS,
} from "./ui/formSandbox";

function resolveWeaponFlag(): WeaponMode {
  const params = new URLSearchParams(window.location.search);
  const raw = (params.get("weapon") ?? "epee").toLowerCase();
  if (raw === "foil") return "foil";
  if (raw === "sabre") return "sabre";
  return "epee";
}

function resolveViewFlag(): ViewMode {
  const params = new URLSearchParams(window.location.search);
  const raw = (params.get("view") ?? "2d").toLowerCase();
  return raw === "3d" ? "3d" : "2d";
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
  const canvas2d = document.getElementById("canvas-2d") as HTMLCanvasElement;
  const hudRoot = document.getElementById("hud-overlay") as HTMLElement;

  let renderer: WireframeRenderer | null = null;
  let wasmExports: Awaited<ReturnType<typeof initWasm>>;
  try {
    wasmExports = await initWasm();
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    hudRoot.innerHTML = `<div class="error-banner"><h2>WASM Initialization Error</h2><p>${message}</p></div>`;
    return;
  }

  try {
    renderer = await WireframeRenderer.create(canvas);
  } catch {
    renderer = null;
  }

  const canvas2dRenderer = new Canvas2DRenderer(canvas2d);
  canvas2dRenderer.anatomyDebugMode =
    new URLSearchParams(window.location.search).get("debug") === "anatomy";
  void canvas2dRenderer.loadSpecAssets();
  let viewMode: ViewMode = renderer ? resolveViewFlag() : "2d";
  const applyViewVisibility = () => {
    canvas2d.style.display = viewMode === "2d" ? "block" : "none";
    canvas.style.opacity = viewMode === "3d" ? "1" : "0";
  };
  applyViewVisibility();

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

  const setupArenaPositions = () => {
    // Loading a replay adopts its recorded segment count & weapon; restore the user's choice afterwards.
    if (match.weapon() !== weaponMode) {
      match.set_weapon(weaponMode);
    }
    if (match.blade_segments() !== bladeSegments) {
      match.set_blade_segments(bladeSegments);
    }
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

  const pushTickMarker = (snap: HudSnapshot) => {
    if (snap.tickEvent) {
      activeMarkers.push({
        x: snap.tickEvent.x,
        y: snap.tickEvent.y,
        z: snap.tickEvent.z,
        alpha: 1.0,
        kind: snap.tickEvent.kind,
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
    if (snap.tickEvent) {
      activeMarkers.push({
        x: snap.tickEvent.x,
        y: snap.tickEvent.y,
        z: snap.tickEvent.z,
        alpha: 1.0,
        kind: snap.tickEvent.kind,
      });
      if (activeMarkers.length > 24) {
        activeMarkers.shift();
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

  const loadReplayJson = (json: string) => {
    try {
      const summary = match.load_replay_json(json) as ReplayLoadSummary;
      theater.loadSummary(summary);
      ui.setReplayLoaded(summary);
      activeMarkers.length = 0;
    } catch (err) {
      console.error("Failed to load replay:", err);
    }
  };

  const ui = new FormSandboxUI(hudRoot, {
    onModeChange: (mode) => {
      sandboxMode = mode;
      if (mode === "form" || mode === "replay") {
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
    onViewModeChange: (nextView) => {
      if (nextView === "3d" && !renderer) return;
      viewMode = nextView;
      applyViewVisibility();
      const url = new URL(window.location.href);
      if (viewMode === "2d") {
        url.searchParams.delete("view");
      } else {
        url.searchParams.set("view", viewMode);
      }
      window.history.replaceState(null, "", url);
    },
    onCameraChange: (mode) => {
      if (mode === "orbit" && document.pointerLockElement === canvas) {
        document.exitPointerLock?.();
      }
      camera.setMode(mode);
    },
    onWireframeStyleChange: (style) => renderer?.setWireframeStyle(style),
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
    onReplayFileText: (json) => {
      loadReplayJson(json);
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
    onTriggerFootwork: (cmd) => input.triggerFootworkOnce(cmd),
    onSetLine: (line) => {
      input.activeLine = line;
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
      if (renderer) renderer.enableDepthPrepass = enabled;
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
  }, bladeSegments, weaponMode, viewMode, renderer !== null);

  input.onLineChange = (line) => ui.setActiveLine(line);
  input.onPointerLockChange = (locked) => ui.setPointerLocked(locked);
  ui.syncWeaponRom(weaponMode);
  attachReplayDropZone(canvas, (json) => {
    if (sandboxMode !== "replay") {
      ui.activateModeTab("replay");
    }
    loadReplayJson(json);
  });

  const resizeCanvas = () => {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      renderer?.resize(w, h);
    }
    canvas2dRenderer.resize(w, h);
  };
  resizeCanvas();
  window.addEventListener("resize", resizeCanvas);

  let lastTime = performance.now();
  const FIXED_DT = 1 / 60;

  const frame = (now: number) => {
    const dt = Math.min((now - lastTime) / 1000, 0.1);
    lastTime = now;

    if (sandboxMode === "replay") {
      const nextTick = theater.advance(dt);
      if (nextTick !== null) {
        match.seek_replay(nextTick);
        ui.setReplayTick(nextTick, theater.totalTicks);
        ui.setReplayPlaying(theater.playing);
        pushTickMarker(match.hud_snapshot() as HudSnapshot);
      }
      for (let i = activeMarkers.length - 1; i >= 0; i--) {
        activeMarkers[i].alpha -= dt * 2.2;
        if (activeMarkers[i].alpha <= 0) {
          activeMarkers.splice(i, 1);
        }
      }
    } else if (!paused) {
      accumulator += dt * playbackSpeed;
      while (accumulator >= FIXED_DT) {
        stepOnce();
        accumulator -= FIXED_DT;
      }
      for (let i = activeMarkers.length - 1; i >= 0; i--) {
        activeMarkers[i].alpha -= dt * 2.2;
        if (activeMarkers[i].alpha <= 0) {
          activeMarkers.splice(i, 1);
        }
      }
    }

    const snap = match.hud_snapshot() as HudSnapshot;
    ui.updateHud(snap);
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
    if (viewMode === "2d" || !renderer) {
      const activeWeapon = match.weapon() as WeaponMode;
      canvas2dRenderer.render(
        viewProj,
        boneView,
        boneCount,
        match.blade_segments(),
        activeWeapon,
        activeMarkers,
      );
    } else {
      renderer.render(viewProj, boneView, boneCount, torsoView, torsoCount, activeMarkers);
    }

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

void bootstrap();
