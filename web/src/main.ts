import "./style.css";
import initWasm, { WasmMatch } from "./wasm-pkg/sim_wasm";
import { ArenaCamera } from "./renderer/camera";
import { WireframeRenderer, type ContactMarker } from "./renderer/wireframePipeline";
import { ARM, GUARD_LINE, SandboxInputController } from "./input/controller";
import {
  FormSandboxUI,
  type BladeTuning,
  type FormTuning,
  type HudSnapshot,
  type SandboxMode,
  type TargetBladeMode,
} from "./ui/formSandbox";

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById("gpu-canvas") as HTMLCanvasElement;
  const hudRoot = document.getElementById("hud-overlay") as HTMLElement;

  let renderer: WireframeRenderer;
  let wasmExports: Awaited<ReturnType<typeof initWasm>>;
  try {
    wasmExports = await initWasm();
    renderer = await WireframeRenderer.create(canvas);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    hudRoot.innerHTML = `<div class="error-banner"><h2>WebGPU / WASM Initialization Error</h2><p>${message}</p></div>`;
    return;
  }

  const match = new WasmMatch(42);
  const camera = new ArenaCamera();
  camera.setMode("shoulder");
  camera.attachPointerControls(canvas);

  let sandboxMode: SandboxMode = "blade";
  let targetMode: TargetBladeMode = "static";
  let targetLine: number = GUARD_LINE.SIXTE;
  let targetDistance = 2.1;

  const setupArenaPositions = () => {
    match.reset(42);
    if (sandboxMode === "blade") {
      if (targetMode === "solo") {
        match.place_fencer(0, -2.0);
        match.place_fencer(1, 3.5);
      } else {
        const half = targetDistance * 0.5;
        match.place_fencer(0, -half);
        match.place_fencer(1, half);
      }
    }
  };
  setupArenaPositions();

  const input = new SandboxInputController();
  input.attach(canvas, () => sandboxMode === "blade" && camera.mode !== "orbit");
  input.onReset = setupArenaPositions;

  let playbackSpeed = 1.0;
  let paused = false;
  let accumulator = 0;
  const activeMarkers: ContactMarker[] = [];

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
  };

  const stepOnce = () => {
    const p1 = input.sample();
    let p2Arm: number = ARM.NEUTRAL;
    let p2Pitch = 0.0;
    let p2Yaw = 0.0;

    if (sandboxMode === "blade" && targetMode !== "solo") {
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
      0,
      p2Arm,
      targetLine,
      p2Pitch,
      p2Yaw,
    );

    // Spawn 3D visual marker if a blade contact/beat/guard-block occurred on this tick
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

  const ui = new FormSandboxUI(hudRoot, {
    onModeChange: (mode) => {
      sandboxMode = mode;
      if (mode === "form") {
        if (document.pointerLockElement === canvas) {
          document.exitPointerLock?.();
        }
        camera.setMode("side");
        ui.setActiveCamera("side");
      } else {
        camera.setMode("shoulder");
        ui.setActiveCamera("shoulder");
      }
      setupArenaPositions();
    },
    onCameraChange: (mode) => {
      if (mode === "orbit" && document.pointerLockElement === canvas) {
        document.exitPointerLock?.();
      }
      camera.setMode(mode);
    },
    onWireframeStyleChange: (style) => renderer.setWireframeStyle(style),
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
    onTriggerFootwork: (cmd) => input.triggerFootworkOnce(cmd),
    onSetLine: (line) => {
      input.activeLine = line;
    },
    onSetArm: (arm) => input.setForcedArm(arm),
    onCenterWrist: () => input.centerWrist(),
    onFlickDemo: () => input.triggerFlickDemo(),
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
    onDepthPrepassToggle: (enabled) => {
      renderer.enableDepthPrepass = enabled;
    },
    onFormTuningChange: applyFormTuning,
    onBladeTuningChange: applyBladeTuning,
  });

  input.onLineChange = (line) => ui.setActiveLine(line);
  input.onPointerLockChange = (locked) => ui.setPointerLocked(locked);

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

    if (!paused) {
      accumulator += dt * playbackSpeed;
      while (accumulator >= FIXED_DT) {
        stepOnce();
        accumulator -= FIXED_DT;
      }
      // Fade active contact markers smoothly
      for (let i = activeMarkers.length - 1; i >= 0; i--) {
        activeMarkers[i].alpha -= dt * 2.2;
        if (activeMarkers[i].alpha <= 0) {
          activeMarkers.splice(i, 1);
        }
      }
    }

    const snap = match.hud_snapshot() as HudSnapshot;
    ui.updateHud(snap);
    const focusX =
      sandboxMode === "blade" && targetMode !== "solo" && camera.mode !== "shoulder"
        ? (snap.p1X + snap.p2X) * 0.5
        : snap.p1X;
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
    renderer.render(viewProj, boneView, boneCount, torsoView, torsoCount, activeMarkers);

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

void bootstrap();
