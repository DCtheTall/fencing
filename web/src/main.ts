import "./style.css";
import initWasm, { WasmMatch } from "./wasm-pkg/sim_wasm";
import { ArenaCamera } from "./renderer/camera";
import { WireframeRenderer } from "./renderer/wireframePipeline";
import { SandboxInputController } from "./input/controller";
import { FormSandboxUI, type FormTuning, type HudSnapshot } from "./ui/formSandbox";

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
  camera.attachPointerControls(canvas);

  const input = new SandboxInputController();
  input.attach();
  input.onReset = () => match.reset(42);

  let playbackSpeed = 1.0;
  let paused = false;
  let accumulator = 0;

  const applyTuning = (t: FormTuning) => {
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

  const stepOnce = () => {
    const p1 = input.sample();
    match.step(p1.footwork, p1.arm, p1.line, p1.wristPitch, p1.wristYaw, 0, 0, 1, 0, 0);
  };

  const ui = new FormSandboxUI(hudRoot, {
    onCameraChange: (mode) => camera.setMode(mode),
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
    onReset: () => match.reset(42),
    onTriggerFootwork: (cmd) => input.triggerFootworkOnce(cmd),
    onSetLine: (line) => {
      input.activeLine = line;
    },
    onSetArm: (arm) => input.setForcedArm(arm),
    onDepthPrepassToggle: (enabled) => {
      renderer.enableDepthPrepass = enabled;
    },
    onTuningChange: applyTuning,
  });

  input.onLineChange = (line) => ui.setActiveLine(line);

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
    }

    const snap = match.hud_snapshot() as HudSnapshot;
    ui.updateHud(snap);
    camera.track(snap.p1X);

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
    renderer.render(viewProj, boneView, boneCount, torsoView, torsoCount);

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

void bootstrap();
