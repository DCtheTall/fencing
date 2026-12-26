import { WasmMatch } from "../wasm-pkg/sim_wasm";
import { ArenaCamera, type CameraMode } from "../renderer/camera";
import {
  isBetweenTouchesPhase,
  WireframeRenderer,
  type ContactMarker,
  type FencerGender,
  type WireframeStyle,
} from "../renderer/wireframePipeline";
import type { HudSnapshot } from "../ui/formSandbox";
import { HeadlessRefCalloutTracker, type RefCallRenderState } from "../ui/refCallout";
import {
  resolveFencerMaskFlag,
  resolveFencerShoeColorway,
  resolveFencerWhiteMask,
  resolveLegacyShoeRgbToColorway,
} from "../renderer/shoeColorways";
import type { ReplayLoadSummary } from "./theater";

export interface HeadlessVisualSettings {
  style: WireframeStyle;
  pixelArt: boolean;
  overheadLight: boolean;
  lightsaber: boolean;
  lightningTrail?: boolean;
  fireTrail?: boolean;
}

export interface HeadlessRenderOptions {
  replayJson: string;
  baseName: string;
  width?: number;
  height?: number;
  cameraMode?: CameraMode;
  slowMoTouchReplays?: boolean;
  fencerGender?: FencerGender;
  fencerGenders?: [FencerGender, FencerGender];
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
    const blob = await this.renderToBlob(opts);
    if (!blob) return false;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${opts.baseName}_headless.webm`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 5000);
    opts.onProgress?.(100, 1, 1, `Downloaded ${opts.baseName}_headless.webm`);
    return true;
  }

  public async renderToBlob(opts: HeadlessRenderOptions): Promise<Blob | null> {
    if (this.active) return null;
    if (typeof MediaRecorder === "undefined") {
      throw new Error("MediaRecorder is not supported in this browser.");
    }

    this.active = true;
    this.cancelled = false;

    const width = opts.width ?? 854;
    const height = opts.height ?? 480;

    // Offscreen WebGPU canvas + 2D composite canvas (kept in DOM with tiny opacity so Chrome/Safari paint every frame)
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.style.cssText =
      `position:fixed;left:-10000px;top:0;width:${width}px;height:${height}px;` +
      `opacity:0.001;pointer-events:none;z-index:-1;`;
    document.body.appendChild(canvas);

    const compCanvas = document.createElement("canvas");
    compCanvas.width = width;
    compCanvas.height = height;
    compCanvas.style.cssText =
      `position:fixed;left:-10000px;top:0;width:${width}px;height:${height}px;` +
      `opacity:0.001;pointer-events:none;z-index:-1;`;
    document.body.appendChild(compCanvas);
    const compCtx = compCanvas.getContext("2d");
    if (!compCtx) {
      canvas.remove();
      compCanvas.remove();
      this.active = false;
      throw new Error("Could not create 2D composite context for headless replay render.");
    }

    let renderer: WireframeRenderer | null = null;
    let match: WasmMatch | null = null;
    let stream: MediaStream | null = null;
    let recorder: MediaRecorder | null = null;

    try {
      // Ensure Bangers webfont is loaded before rendering ref callouts onto 2D canvas
      if (typeof document !== "undefined" && document.fonts?.ready) {
        await document.fonts.ready;
      }
      opts.onProgress?.(0, 0, 1, "Initializing headless WebGPU canvas...");
      const initialGenders: [FencerGender, FencerGender] = opts.fencerGenders
        ? [opts.fencerGenders[0], opts.fencerGenders[1]]
        : [opts.fencerGender ?? "female", opts.fencerGender ?? "female"];
      renderer = await WireframeRenderer.create(canvas, initialGenders);
      await renderer.waitForAssets();
      if (this.cancelled) return null;

      renderer.setWireframeStyle(opts.visualSettings.style);
      renderer.setPixelArtMode(opts.visualSettings.pixelArt);
      renderer.setModel3dOutline1px(true);
      renderer.setOverheadLight(opts.visualSettings.overheadLight);
      renderer.setLightsaberMode(opts.visualSettings.lightsaber);
      renderer.setLightningTrail(Boolean(opts.visualSettings.lightningTrail));
      renderer.setFireTrail(Boolean(opts.visualSettings.fireTrail));

      match = new WasmMatch(4);
      const summary = match.load_replay_json(opts.replayJson) as ReplayLoadSummary;
      const totalTicks = Math.max(1, summary.totalTicks);

      if (summary.weapon === "epee" || summary.weapon === "foil" || summary.weapon === "sabre") {
        renderer.setWeapon(summary.weapon);
      }
      renderer.setFrenchGrip(0, Boolean(summary.p1FrenchGrip));
      renderer.setFrenchGrip(1, Boolean(summary.p2FrenchGrip));
      const vsParts = opts.baseName ? opts.baseName.split(/(?:_vs_|\s+vs\.?\s+)/i) : [];
      const p1FileTag = vsParts.length >= 2 ? vsParts[0] : undefined;
      const p2FileTag = vsParts.length >= 2 ? vsParts.slice(1).join(" ") : undefined;
      renderer.setShoeColorway(
        0,
        resolveFencerShoeColorway(p1FileTag) ?? resolveLegacyShoeRgbToColorway(summary.p1ShoeColor),
      );
      renderer.setShoeColorway(
        1,
        resolveFencerShoeColorway(p2FileTag) ?? resolveLegacyShoeRgbToColorway(summary.p2ShoeColor),
      );
      renderer.setWhiteMask(0, resolveFencerWhiteMask(p1FileTag));
      renderer.setWhiteMask(1, resolveFencerWhiteMask(p2FileTag));
      renderer.setMaskFlag(0, resolveFencerMaskFlag(p1FileTag));
      renderer.setMaskFlag(1, resolveFencerMaskFlag(p2FileTag));

      const camera = new ArenaCamera();
      const cameraMode: CameraMode = opts.cameraMode ?? "side";
      camera.setMode(cameraMode);
      renderer.setHideP1Mask(cameraMode === "firstPerson");
      const refTracker = new HeadlessRefCalloutTracker();
      let prevBetweenTouches = false;

      const mimeCandidates = [
        "video/webm;codecs=vp9",
        "video/webm;codecs=vp8",
        "video/webm",
      ];
      const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
      stream = compCanvas.captureStream(60);
      const chunks: Blob[] = [];
      recorder = new MediaRecorder(
        stream,
        mimeType
          ? { mimeType, videoBitsPerSecond: 4_000_000 }
          : { videoBitsPerSecond: 4_000_000 },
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
        const events =
          snap.tickEvents && snap.tickEvents.length > 0
            ? snap.tickEvents
            : snap.tickEvent
              ? [snap.tickEvent]
              : [];
        for (const ev of events) {
          const isClash =
            ev.kind === "Blade Contact" || ev.kind === "Blade Beat" || ev.kind === "Guard Block";
          if (isClash) {
            const prolonged =
              ev.kind === "Blade Contact" &&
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
              if (moved < MIN_SPARK_MOVE) continue;
            }
            lastBladePos = [ev.x, ev.y, ev.z];
          } else if (ev.kind === "Corps-a-Corps Halt") {
            const repeat = snap.tick >= lastCorpsTick && snap.tick - lastCorpsTick <= 6;
            lastCorpsTick = snap.tick;
            if (repeat) continue;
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
        }
      };

      let slowMoActive: {
        startTick: number;
        endTick: number;
        resumeTick: number;
        tickFloat: number;
        lastIntTick: number;
        endHoldSec: number;
      } | null = null;
      const slowMoEnabled = Boolean(opts.slowMoTouchReplays);

      const drawTick = (
        tick: number,
        dt: number,
        nowMs: number,
        updateCallout: boolean,
        inSlowMo = false,
      ) => {
        match!.seek_replay(tick);
        const snap = match!.hud_snapshot() as HudSnapshot;
        renderer!.setBetweenTouches(isBetweenTouchesPhase(snap.matchPhase));
        if (updateCallout) {
          pushMarker(snap);
          refTracker.update(snap, nowMs);
        }

        for (let i = activeMarkers.length - 1; i >= 0; i--) {
          const k = activeMarkers[i].kind;
          const decay = k === "Tip Hit" || k === "Corps-a-Corps Halt" ? 1.75 : 2.65;
          activeMarkers[i].alpha -= dt * decay;
          if (activeMarkers[i].alpha <= 0) activeMarkers.splice(i, 1);
        }

        renderer!.setTouchLights(snap.p1Light, snap.p2Light, snap.p1OffTarget, snap.p2OffTarget);
        renderer!.setScoreMachineState(
          snap.p1Score,
          snap.p2Score,
          snap.boutClockSecs,
          snap.p1Light,
          snap.p2Light,
          snap.p1OffTarget,
          snap.p2OffTarget,
          snap.priorityFencer,
        );
        const focusX =
          cameraMode === "shoulder" || cameraMode === "firstPerson"
            ? snap.p1X
            : (snap.p1X + snap.p2X) * 0.5;
        camera.track(focusX);

        const ptr = match!.bones_ptr();
        const floatLen = match!.bones_f32_len();
        const boneCount = match!.bones_count();
        const boneView = new Float32Array(opts.wasmMemory.buffer, ptr, floatLen);

        if (cameraMode === "firstPerson" && boneView.length >= 24) {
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
          prevBetweenTouches = curBetweenTouches;
        }

        const torsoPtr = match!.torso_verts_ptr();
        const torsoFloatLen = match!.torso_verts_f32_len();
        const torsoCount = match!.torso_count();
        const torsoView = new Float32Array(opts.wasmMemory.buffer, torsoPtr, torsoFloatLen);
        const vp = camera.computeViewProj(width / height);
        renderer!.render(vp, boneView, boneCount, torsoView, torsoCount, activeMarkers, camera.getEyePos(), dt);

        // Composite WebGPU frame + Broadcast Scoreboard HUD + Sequential Ref Callouts onto compCanvas
        // (HUD & callouts draw in canonical 1280×720 coordinates scaled to the output resolution)
        compCtx.clearRect(0, 0, width, height);
        compCtx.drawImage(canvas, 0, 0, width, height);
        compCtx.save();
        compCtx.scale(width / 1280, height / 720);
        drawScoreboardHud(compCtx, 1280, snap);
        if (inSlowMo) {
          drawSlowMoBadge(compCtx);
        } else {
          const refState = refTracker.getRenderState(nowMs);
          if (refState) {
            drawRefCallouts(compCtx, 1280, 720, refState);
          }
        }
        compCtx.restore();
      };

      // Prime frame 0 before starting MediaRecorder so stream starts on a clean frame
      const startTime = performance.now();
      drawTick(0, 1 / 60, startTime, true);
      recorder.start(250);

      // Step in real-time 60 Hz cadence, pausing cleanly during ref callout holds just like Theatre playback
      let lastNow = startTime;
      let simTimeSec = 0;
      let currentTick = 0;
      let endHoldStartMs: number | null = null;

      await new Promise<void>((resolve) => {
        const stepFrame = (now: number) => {
          if (this.cancelled) {
            resolve();
            return;
          }
          const dt = Math.min(Math.max((now - lastNow) / 1000, 1 / 240), 0.1);
          lastNow = now;

          if (slowMoActive !== null) {
            const effDt = dt * 0.25;
            if (slowMoActive.lastIntTick < slowMoActive.endTick) {
              slowMoActive.tickFloat = Math.min(
                slowMoActive.endTick,
                slowMoActive.tickFloat + dt * 60 * 0.25,
              );
              const target = Math.floor(slowMoActive.tickFloat);
              for (let t = slowMoActive.lastIntTick + 1; t <= target; t++) {
                match!.seek_replay(t);
                const s = match!.hud_snapshot() as HudSnapshot;
                pushMarker(s);
              }
              slowMoActive.lastIntTick = Math.max(slowMoActive.lastIntTick, target);
              drawTick(slowMoActive.lastIntTick, effDt, now, false, true);
            } else {
              slowMoActive.endHoldSec -= dt;
              drawTick(slowMoActive.lastIntTick, effDt, now, false, true);
              if (slowMoActive.endHoldSec <= 0) {
                const resumeT = Math.min(totalTicks, Math.max(currentTick, slowMoActive.resumeTick));
                slowMoActive = null;
                activeMarkers.length = 0;
                renderer!.resetPoseSmoothing();
                currentTick = resumeT;
                simTimeSec = resumeT / 60;
                match!.seek_replay(currentTick);
              }
            }
          } else {
            const holding = refTracker.isHolding(now);
            if (slowMoEnabled && !refTracker.isActive(now)) {
              const win = refTracker.consumePendingTouchReplay();
              if (win && win.endTick > win.startTick) {
                const clampedEnd = Math.min(totalTicks, win.endTick);
                const clampedStart = Math.max(0, Math.min(clampedEnd - 1, win.startTick));
                slowMoActive = {
                  startTick: clampedStart,
                  endTick: clampedEnd,
                  resumeTick: Math.min(totalTicks, win.resumeTick),
                  tickFloat: clampedStart,
                  lastIntTick: clampedStart,
                  endHoldSec: 0.35,
                };
                activeMarkers.length = 0;
                renderer!.resetPoseSmoothing();
                match!.seek_replay(clampedStart);
                drawTick(clampedStart, dt * 0.25, now, false, true);
                requestAnimationFrame(stepFrame);
                return;
              }
            } else if (!slowMoEnabled) {
              refTracker.clearPendingTouchReplay();
            }

            if (!holding && currentTick < totalTicks) {
              simTimeSec += dt;
              let targetTick = Math.min(totalTicks, Math.floor(simTimeSec * 60));
              const clampTick = refTracker.getPauseAtTick(now);
              if (clampTick !== null && targetTick > clampTick) {
                targetTick = clampTick;
                simTimeSec = targetTick / 60;
              }

              if (targetTick > currentTick) {
                // Advance intermediate ticks so spark markers & RoW history aren't missed on any frame drop
                for (let t = currentTick + 1; t <= targetTick; t++) {
                  match!.seek_replay(t);
                  const s = match!.hud_snapshot() as HudSnapshot;
                  pushMarker(s);
                  refTracker.update(s, now);
                  const nextClamp = refTracker.getPauseAtTick(now);
                  if (nextClamp !== null && t >= nextClamp) {
                    targetTick = t;
                    simTimeSec = t / 60;
                    break;
                  }
                }
                currentTick = targetTick;
              }
            }

            drawTick(currentTick, dt, now, false, false);
          }

          const pct = Math.min(100, Math.round((currentTick / totalTicks) * 100));
          opts.onProgress?.(pct, currentTick, totalTicks, `Rendering ${width}×${height}... ${pct}%`);

          if (currentTick >= totalTicks) {
            // Wait until the final referee callout + optional 0.25x slow-mo replay finish + 300ms tail hold
            if (!refTracker.isActive(now) && slowMoActive === null) {
              if (slowMoEnabled) {
                const finalWin = refTracker.consumePendingTouchReplay();
                if (finalWin && finalWin.endTick > finalWin.startTick) {
                  const clampedEnd = Math.min(totalTicks, finalWin.endTick);
                  const clampedStart = Math.max(0, Math.min(clampedEnd - 1, finalWin.startTick));
                  slowMoActive = {
                    startTick: clampedStart,
                    endTick: clampedEnd,
                    resumeTick: totalTicks,
                    tickFloat: clampedStart,
                    lastIntTick: clampedStart,
                    endHoldSec: 0.35,
                  };
                  activeMarkers.length = 0;
                  renderer!.resetPoseSmoothing();
                  match!.seek_replay(clampedStart);
                  requestAnimationFrame(stepFrame);
                  return;
                }
              }
              if (endHoldStartMs === null) {
                endHoldStartMs = now;
              } else if (now - endHoldStartMs >= 300) {
                resolve();
                return;
              }
            }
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
        return null;
      }

      return new Blob(chunks, { type: mimeType || "video/webm" });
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
      compCanvas.remove();
      this.active = false;
    }
  }
}

function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rr = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  ctx.lineTo(x + rr, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
  ctx.lineTo(x, y + rr);
  ctx.quadraticCurveTo(x, y, x + rr, y);
  ctx.closePath();
}

function formatClock(secs: number): string {
  const s = Math.max(0, Math.ceil(secs));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, "0")}`;
}

/** Draws the top-center Olympic broadcast scoreboard HUD onto the 2D composite canvas. */
function drawScoreboardHud(ctx: CanvasRenderingContext2D, width: number, snap: HudSnapshot): void {
  const cx = width * 0.5;
  ctx.save();

  // 1. Weapon / Priority top pill
  const weaponLabel =
    snap.weapon === "foil" ? "FOIL" : snap.weapon === "sabre" ? "SABRE" : "ÉPÉE";
  const pillText =
    snap.priorityFencer === 0
      ? `${weaponLabel} · PRIORITY RED`
      : snap.priorityFencer === 1
        ? `${weaponLabel} · PRIORITY GREEN`
        : weaponLabel;

  ctx.font = "800 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  const pillW = Math.max(76, ctx.measureText(pillText).width + 26);
  const pillH = 22;
  const pillX = cx - pillW * 0.5;
  const pillY = 12;

  roundRectPath(ctx, pillX, pillY, pillW, pillH, 11);
  ctx.fillStyle = "rgba(10, 16, 28, 0.86)";
  ctx.fill();
  ctx.strokeStyle = "rgba(110, 175, 230, 0.42)";
  ctx.lineWidth = 1.25;
  ctx.stroke();

  ctx.fillStyle = snap.priorityFencer !== null ? "#ffd475" : "#9ed8ff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(pillText, cx, pillY + pillH * 0.5 + 0.5);

  // 2. Main scoreboard bar
  const barW = 472;
  const barH = 54;
  const barX = cx - barW * 0.5;
  const barY = pillY + pillH + 6;

  roundRectPath(ctx, barX, barY, barW, barH, 11);
  ctx.fillStyle = "rgba(10, 15, 26, 0.88)";
  ctx.fill();
  ctx.strokeStyle = "rgba(110, 175, 230, 0.34)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Center clock box
  const clockW = 92;
  const clockX = cx - clockW * 0.5;
  ctx.fillStyle = "rgba(255, 255, 255, 0.05)";
  ctx.fillRect(clockX, barY + 4, clockW, barH - 8);

  ctx.font = "800 24px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#f2f7ff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(formatClock(snap.boutClockSecs), cx, barY + barH * 0.5 + 1);

  // Left (RED / P1) side
  const leftPadX = barX + 14;
  const p1ScoreX = clockX - 28;
  ctx.font = "800 30px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#ff7878";
  ctx.textAlign = "center";
  ctx.fillText(String(snap.p1Score), p1ScoreX, barY + barH * 0.5 + 1);

  ctx.font = "800 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#ffb8b8";
  ctx.textAlign = "left";
  ctx.fillText("RED", leftPadX, barY + 18);

  if (snap.p1Light || snap.p1OffTarget) {
    ctx.font = "800 10px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillStyle = snap.p1Light ? "#ff5c5c" : "#ffffff";
    ctx.textAlign = "right";
    ctx.fillText(snap.p1Light ? "TOUCH" : "OFF-TARGET", p1ScoreX - 28, barY + 18);
  }

  // P1 touch lamp bar
  const lampW = p1ScoreX - 28 - leftPadX;
  const lampY = barY + 30;
  roundRectPath(ctx, leftPadX, lampY, lampW, 12, 6);
  if (snap.p1Light) {
    ctx.shadowColor = "rgba(255, 68, 68, 0.9)";
    ctx.shadowBlur = 14;
    ctx.fillStyle = "#ff4545";
  } else if (snap.p1OffTarget) {
    ctx.shadowColor = "rgba(255, 255, 255, 0.85)";
    ctx.shadowBlur = 12;
    ctx.fillStyle = "#f4f7fb";
  } else {
    ctx.shadowBlur = 0;
    ctx.fillStyle = "rgba(255, 90, 90, 0.16)";
  }
  ctx.fill();
  ctx.shadowBlur = 0;

  // Right (GREEN / P2) side
  const rightPadX = barX + barW - 14;
  const p2ScoreX = clockX + clockW + 28;
  ctx.font = "800 30px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#52f5a8";
  ctx.textAlign = "center";
  ctx.fillText(String(snap.p2Score), p2ScoreX, barY + barH * 0.5 + 1);

  ctx.font = "800 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#aefcd0";
  ctx.textAlign = "right";
  ctx.fillText("GREEN", rightPadX, barY + 18);

  if (snap.p2Light || snap.p2OffTarget) {
    ctx.font = "800 10px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillStyle = snap.p2Light ? "#36f59f" : "#ffffff";
    ctx.textAlign = "left";
    ctx.fillText(snap.p2Light ? "TOUCH" : "OFF-TARGET", p2ScoreX + 28, barY + 18);
  }

  // P2 touch lamp bar
  const rLampX = p2ScoreX + 28;
  const rLampW = rightPadX - rLampX;
  roundRectPath(ctx, rLampX, lampY, rLampW, 12, 6);
  if (snap.p2Light) {
    ctx.shadowColor = "rgba(42, 245, 148, 0.9)";
    ctx.shadowBlur = 14;
    ctx.fillStyle = "#2cf095";
  } else if (snap.p2OffTarget) {
    ctx.shadowColor = "rgba(255, 255, 255, 0.85)";
    ctx.shadowBlur = 12;
    ctx.fillStyle = "#f4f7fb";
  } else {
    ctx.shadowBlur = 0;
    ctx.fillStyle = "rgba(54, 245, 159, 0.16)";
  }
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.restore();
}

/** Draws sequential Bangers-font referee callouts horizontally across the screen (wrapping only if needed), sized proportionally to screen width. */
function drawRefCallouts(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: RefCallRenderState,
): void {
  if (state.lines.length === 0 || state.fadeAlpha <= 0.001) return;
  const cx = width * 0.5;
  // Scoreboard bottom sits at y=94 in 1280x720 canonical coords; place row 1 cleanly below it
  const startY = Math.max(138, Math.round(height * 0.195));
  const maxRowW = width * 0.90;
  const gapX = Math.round(width * 0.014);
  const rowGapY = Math.round(width * 0.012);
  const baseFont = Math.round(width * 0.036);
  const verdictFont = Math.round(width * 0.043);
  const arrowSize = Math.round(width * 0.023);

  ctx.save();
  ctx.globalAlpha = state.fadeAlpha;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";

  interface MeasuredItem {
    line: RefCallRenderState["lines"][number];
    fontSize: number;
    w: number;
    hasLeadingArrow: boolean;
  }
  const rows: { items: MeasuredItem[]; totalW: number; maxFont: number }[] = [];
  for (let i = 0; i < state.lines.length; i++) {
    const line = state.lines[i];
    const fontSize = line.isVerdict ? verdictFont : baseFont;
    ctx.font = `900 ${fontSize}px "Bangers", Impact, "Arial Black", sans-serif`;
    const w = ctx.measureText(line.text).width + Math.round(fontSize * 0.2);
    const hasLeadingArrow = i > 0;
    const arrowAdvance = hasLeadingArrow ? arrowSize + gapX : 0;
    const cur = rows[rows.length - 1];
    if (!cur || cur.totalW + gapX + arrowAdvance + w > maxRowW) {
      rows.push({
        items: [{ line, fontSize, w, hasLeadingArrow }],
        totalW: arrowAdvance + w,
        maxFont: fontSize,
      });
    } else {
      cur.items.push({ line, fontSize, w, hasLeadingArrow });
      cur.totalW += gapX + arrowAdvance + w;
      if (fontSize > cur.maxFont) cur.maxFont = fontSize;
    }
  }

  let cursorY = startY;
  for (const row of rows) {
    let x = cx - row.totalW * 0.5;
    for (const item of row.items) {
      const { line, fontSize, w, hasLeadingArrow } = item;
      // Match CSS `@keyframes ref-call-pop` (220ms spring pop 0.55 -> 1.07 -> 1.0)
      const p = Math.min(1, line.ageMs / 220);
      let scale = 1.0;
      let yOff = 0;
      if (p < 0.7) {
        const t = p / 0.7;
        scale = 0.55 + (1.07 - 0.55) * (1 - (1 - t) * (1 - t));
        yOff = 14 * (1 - t);
      } else {
        const t = (p - 0.7) / 0.3;
        scale = 1.07 - 0.07 * t;
      }

      if (hasLeadingArrow) {
        const arrowCx = x + arrowSize * 0.5;
        const r = arrowSize * 0.5;
        ctx.save();
        ctx.translate(arrowCx, cursorY + yOff);
        ctx.scale(scale, scale);
        ctx.beginPath();
        ctx.moveTo(-r * 0.65, -r * 0.72);
        ctx.lineTo(r * 0.78, 0);
        ctx.lineTo(-r * 0.65, r * 0.72);
        ctx.lineTo(-r * 0.25, 0);
        ctx.closePath();

        ctx.shadowColor = "rgba(0, 0, 0, 0.65)";
        ctx.shadowOffsetX = 3;
        ctx.shadowOffsetY = 5;
        ctx.shadowBlur = 10;
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = Math.max(4, Math.round(baseFont * 0.145));
        ctx.stroke();

        ctx.shadowBlur = 0;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 0;
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.restore();

        x += arrowSize + gapX;
      }

      const itemCx = x + w * 0.5;
      const fillColor = line.isVerdict
        ? "#ffffff"
        : line.owner === 0
          ? "#ffb0b0"
          : line.owner === 1
            ? "#aefcd0"
            : "#ffffff";

      ctx.save();
      ctx.translate(itemCx, cursorY + yOff);
      ctx.scale(scale, scale);
      ctx.font = `900 ${fontSize}px "Bangers", Impact, "Arial Black", sans-serif`;

      ctx.shadowColor = "rgba(0, 0, 0, 0.65)";
      ctx.shadowOffsetX = 3;
      ctx.shadowOffsetY = 5;
      ctx.shadowBlur = 10;
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = Math.max(5, Math.round(fontSize * 0.145));
      ctx.strokeText(line.text, 0, 0);

      ctx.shadowBlur = 0;
      ctx.shadowOffsetX = 0;
      ctx.shadowOffsetY = 0;
      ctx.fillStyle = fillColor;
      ctx.fillText(line.text, 0, 0);
      ctx.restore();

      x += w + gapX;
    }
    cursorY += Math.round(row.maxFont * 1.15) + rowGapY;
  }

  ctx.restore();
}

/** Draws a Grand Palais Nocturne broadcast `● REPLAY  0.25×` badge in canonical 1280×720 space. */
function drawSlowMoBadge(ctx: CanvasRenderingContext2D): void {
  ctx.save();
  const x = 22;
  const y = 20;
  const w = 176;
  const h = 34;
  roundRectPath(ctx, x, y, w, h, 17);
  ctx.fillStyle = "rgba(9, 15, 28, 0.88)";
  ctx.fill();
  ctx.strokeStyle = "rgba(217, 180, 106, 0.72)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Pulsing crimson live-replay dot
  ctx.beginPath();
  ctx.arc(x + 18, y + h * 0.5, 5, 0, Math.PI * 2);
  ctx.fillStyle = "#e8364a";
  ctx.shadowColor = "rgba(232, 54, 74, 0.85)";
  ctx.shadowBlur = 8;
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.font = "800 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "#ecd08e";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText("REPLAY  ·  0.25×", x + 31, y + h * 0.5 + 0.5);
  ctx.restore();
}
