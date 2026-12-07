import { WasmMatch } from "../wasm-pkg/sim_wasm";
import { ArenaCamera } from "../renderer/camera";
import {
  WireframeRenderer,
  type ContactMarker,
  type FencerGender,
  type WireframeStyle,
} from "../renderer/wireframePipeline";
import type { HudSnapshot } from "../ui/formSandbox";
import type { ReplayLoadSummary } from "./theater";

export interface HeadlessVisualSettings {
  style: WireframeStyle;
  pixelArt: boolean;
  overheadLight: boolean;
  lightsaber: boolean;
}

export interface HeadlessRenderOptions {
  replayJson: string;
  baseName: string;
  width?: number;
  height?: number;
  fencerGender: FencerGender;
  visualSettings: HeadlessVisualSettings;
  wasmMemory: WebAssembly.Memory;
  onProgress?: (pct: number, tick: number, totalTicks: number, status: string) => void;
}

/**
 * Renders a deterministic `.replay.json` onto a dedicated offscreen 16:9 WebGPU canvas
 * using the active visual settings and exports a high-bitrate `.webm` ready for `ffmpeg` -> `.mp4`.
 */
export class HeadlessReplayRenderer {
  private cancelled = false;
  private active = false;

  public isRendering(): boolean {
    return this.active;
  }

  public cancel(): void {
    this.cancelled = true;
  }

  public async renderAndDownload(opts: HeadlessRenderOptions): Promise<boolean> {
    if (this.active) return false;
    if (typeof MediaRecorder === "undefined") {
      throw new Error("MediaRecorder is not supported in this browser.");
    }

    this.active = true;
    this.cancelled = false;

    const width = opts.width ?? 1280;
    const height = opts.height ?? 720;

    // Offscreen hidden canvas (kept in DOM with tiny opacity so Chrome/Safari paint every captureStream frame)
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.style.cssText =
      `position:fixed;left:-10000px;top:0;width:${width}px;height:${height}px;` +
      `opacity:0.001;pointer-events:none;z-index:-1;`;
    document.body.appendChild(canvas);

    let renderer: WireframeRenderer | null = null;
    let match: WasmMatch | null = null;
    let stream: MediaStream | null = null;
    let recorder: MediaRecorder | null = null;

    try {
      opts.onProgress?.(0, 0, 1, "Initializing headless WebGPU canvas...");
      renderer = await WireframeRenderer.create(canvas, opts.fencerGender);
      await renderer.waitForAssets();
      if (this.cancelled) return false;

      renderer.setWireframeStyle(opts.visualSettings.style);
      renderer.setPixelArtMode(opts.visualSettings.pixelArt);
      renderer.setOverheadLight(opts.visualSettings.overheadLight);
      renderer.setLightsaberMode(opts.visualSettings.lightsaber);

      match = new WasmMatch(4);
      const summary = match.load_replay_json(opts.replayJson) as ReplayLoadSummary;
      const totalTicks = Math.max(1, summary.totalTicks);

      if (summary.weapon === "epee" || summary.weapon === "foil" || summary.weapon === "sabre") {
        renderer.setWeapon(summary.weapon);
      }
      renderer.setFrenchGrip(0, Boolean(summary.p1FrenchGrip));
      renderer.setFrenchGrip(1, Boolean(summary.p2FrenchGrip));
      renderer.setShoeColor(0, summary.p1ShoeColor ?? null);
      renderer.setShoeColor(1, summary.p2ShoeColor ?? null);

      const camera = new ArenaCamera();
      camera.setMode("side");

      const mimeCandidates = [
        "video/webm;codecs=vp9",
        "video/webm;codecs=vp8",
        "video/webm",
      ];
      const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
      stream = canvas.captureStream(60);
      const chunks: Blob[] = [];
      recorder = new MediaRecorder(
        stream,
        mimeType
          ? { mimeType, videoBitsPerSecond: 12_000_000 }
          : { videoBitsPerSecond: 12_000_000 },
      );
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };

      const stopPromise = new Promise<void>((resolve) => {
        recorder!.onstop = () => resolve();
      });

      const activeMarkers: ContactMarker[] = [];
      const MIN_SPARK_MOVE = 0.10;
      const PROLONGED_GAP = 4;
      let lastBladeTick = -999;
      let lastBladePos: [number, number, number] | null = null;
      let lastCorpsTick = -999;
      let prng = 0x51a7c0de;
      const nextSeed = (): number => {
        let x = prng || 0x12345678;
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        prng = x >>> 0;
        return prng;
      };

      const pushMarker = (snap: HudSnapshot) => {
        if (!snap.tickEvent) return;
        const ev = snap.tickEvent;
        const isClash =
          ev.kind === "Blade Contact" || ev.kind === "Blade Beat" || ev.kind === "Guard Block";
        if (isClash) {
          const prolonged =
            lastBladePos !== null &&
            snap.tick >= lastBladeTick &&
            snap.tick - lastBladeTick <= PROLONGED_GAP;
          lastBladeTick = snap.tick;
          if (prolonged && lastBladePos !== null) {
            const moved = Math.hypot(
              ev.x - lastBladePos[0],
              ev.y - lastBladePos[1],
              ev.z - lastBladePos[2],
            );
            if (moved < MIN_SPARK_MOVE) return;
          }
          lastBladePos = [ev.x, ev.y, ev.z];
        } else if (ev.kind === "Corps-a-Corps Halt") {
          const repeat = snap.tick >= lastCorpsTick && snap.tick - lastCorpsTick <= 6;
          lastCorpsTick = snap.tick;
          if (repeat) return;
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
          seed: nextSeed(),
          team,
          offTarget,
          kind: ev.kind,
        });
        if (activeMarkers.length > 24) activeMarkers.shift();
      };

      const drawTick = (tick: number, dt: number) => {
        match!.seek_replay(tick);
        const snap = match!.hud_snapshot() as HudSnapshot;
        pushMarker(snap);

        for (let i = activeMarkers.length - 1; i >= 0; i--) {
          const k = activeMarkers[i].kind;
          const decay = k === "Tip Hit" || k === "Corps-a-Corps Halt" ? 1.75 : 2.65;
          activeMarkers[i].alpha -= dt * decay;
          if (activeMarkers[i].alpha <= 0) activeMarkers.splice(i, 1);
        }

        renderer!.setTouchLights(snap.p1Light, snap.p2Light, snap.p1OffTarget, snap.p2OffTarget);
        camera.track((snap.p1X + snap.p2X) * 0.5);

        const ptr = match!.bones_ptr();
        const floatLen = match!.bones_f32_len();
        const boneCount = match!.bones_count();
        const boneView = new Float32Array(opts.wasmMemory.buffer, ptr, floatLen);
        const torsoPtr = match!.torso_verts_ptr();
        const torsoFloatLen = match!.torso_verts_f32_len();
        const torsoCount = match!.torso_count();
        const torsoView = new Float32Array(opts.wasmMemory.buffer, torsoPtr, torsoFloatLen);
        const vp = camera.computeViewProj(width / height);
        renderer!.render(vp, boneView, boneCount, torsoView, torsoCount, activeMarkers, camera.getEyePos());
      };

      // Prime frame 0 before starting MediaRecorder so stream starts on a clean frame
      drawTick(0, 1 / 60);
      recorder.start(250);

      // Step in real-time 60 Hz cadence so MediaRecorder timestamps match 1.0x playback for ffmpeg
      const startTime = performance.now();
      let lastNow = startTime;
      let currentTick = 0;

      await new Promise<void>((resolve) => {
        const stepFrame = (now: number) => {
          if (this.cancelled) {
            resolve();
            return;
          }
          const dt = Math.min(Math.max((now - lastNow) / 1000, 1 / 240), 0.1);
          lastNow = now;
          const elapsedSec = (now - startTime) / 1000;
          const targetTick = Math.min(totalTicks, Math.floor(elapsedSec * 60));

          if (targetTick > currentTick) {
            // Advance intermediate ticks so spark markers aren't missed on any frame drop
            for (let t = currentTick + 1; t < targetTick; t++) {
              match!.seek_replay(t);
              pushMarker(match!.hud_snapshot() as HudSnapshot);
            }
            currentTick = targetTick;
          }

          drawTick(currentTick, dt);
          const pct = Math.min(100, Math.round((currentTick / totalTicks) * 100));
          opts.onProgress?.(pct, currentTick, totalTicks, `Rendering ${width}×${height}... ${pct}%`);

          if (currentTick >= totalTicks) {
            // Hold final frame ~300ms so the last touch/result is clearly visible
            window.setTimeout(() => resolve(), 300);
            return;
          }
          requestAnimationFrame(stepFrame);
        };
        requestAnimationFrame(stepFrame);
      });

      if (recorder.state !== "inactive") {
        recorder.stop();
      }
      await stopPromise;

      if (this.cancelled || chunks.length === 0) {
        return false;
      }

      const blob = new Blob(chunks, { type: mimeType || "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${opts.baseName}_headless.webm`;
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 5000);
      opts.onProgress?.(100, totalTicks, totalTicks, `Downloaded ${opts.baseName}_headless.webm`);
      return true;
    } finally {
      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.stop();
        } catch {
          // ignore
        }
      }
      if (stream) {
        for (const track of stream.getTracks()) track.stop();
      }
      match?.free();
      renderer?.destroy();
      canvas.remove();
      this.active = false;
    }
  }
}
