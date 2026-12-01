import type { CameraMode } from "../renderer/camera";
import type { WireframeStyle } from "../renderer/wireframePipeline";
import { ARM, FOOTWORK, GUARD_LINE } from "../input/controller";

export interface HudSnapshot {
  tick: number;
  stateHash: string;
  p1X: number;
  p1Vx: number;
  p1HipY: number;
  p1Footwork: string;
  p1Line: string;
  p1ArmExt: number;
  p2X: number;
  distance: number;
  boneCount: number;
}

export interface FormTuning {
  minStepSize: number;
  maxStepSize: number;
  maxStepHold: number;
  directionChangeDelay: number;
  lungeReach: number;
  lungeDuration: number;
  recoverDuration: number;
  flecheSpeed: number;
  flecheDuration: number;
}

export const DEFAULT_FORM_TUNING: FormTuning = {
  minStepSize: 0.18,
  maxStepSize: 0.64,
  maxStepHold: 0.26,
  directionChangeDelay: 0.065,
  lungeReach: 0.78,
  lungeDuration: 0.28,
  recoverDuration: 0.26,
  flecheSpeed: 4.6,
  flecheDuration: 0.44,
};

export interface SandboxCallbacks {
  onCameraChange: (mode: CameraMode) => void;
  onWireframeStyleChange: (style: WireframeStyle) => void;
  onSpeedChange: (speed: number) => void;
  onTogglePause: () => boolean;
  onStepOneTick: () => void;
  onReset: () => void;
  onTriggerFootwork: (cmd: number) => void;
  onSetLine: (line: number) => void;
  onSetArm: (arm: number | null) => void;
  onDepthPrepassToggle: (enabled: boolean) => void;
  onTuningChange: (tuning: FormTuning) => void;
}

export class FormSandboxUI {
  private pauseBtn: HTMLButtonElement;
  private lineButtons: HTMLButtonElement[];
  private statEls: {
    footwork: HTMLElement;
    line: HTMLElement;
    posX: HTMLElement;
    velX: HTMLElement;
    hipY: HTMLElement;
    armExt: HTMLElement;
    tick: HTMLElement;
    hash: HTMLElement;
  };
  private tuning: FormTuning = { ...DEFAULT_FORM_TUNING };

  constructor(container: HTMLElement, cb: SandboxCallbacks) {
    container.innerHTML = `
      <div class="panel panel-left">
        <div class="panel-header">
          <span class="badge">PHASE 1</span>
          <h1>Form &amp; Footwork Sandbox</h1>
        </div>
        <div id="hud-stats" class="stats-grid"></div>
        <div class="section">
          <div class="section-title">Camera</div>
          <div class="btn-row" id="cam-btns">
            <button data-cam="side" class="active">Side Piste</button>
            <button data-cam="orbit">Free Orbit</button>
            <button data-cam="front34">Front 3/4</button>
          </div>
          <div class="hint">Free Orbit: drag canvas to orbit, scroll to zoom.</div>
        </div>
        <div class="section">
          <div class="section-title">Time &amp; Stepping</div>
          <div class="btn-row" id="speed-btns">
            <button data-speed="0.25">0.25x</button>
            <button data-speed="0.5">0.5x</button>
            <button data-speed="1" class="active">1.0x</button>
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-pause">Pause</button>
            <button id="btn-step">+1 Tick</button>
            <button id="btn-reset">Reset (R)</button>
          </div>
        </div>
        <div class="section">
          <div class="section-title">Quick Form Triggers</div>
          <div class="btn-row">
            <button id="btn-lunge">Lunge</button>
            <button id="btn-recover">Recover</button>
            <button id="btn-fleche">Flèche</button>
          </div>
          <div class="btn-row" style="margin-top:6px" id="line-btns">
            <button data-line="${GUARD_LINE.QUARTE}">4 Quarte</button>
            <button data-line="${GUARD_LINE.SIXTE}" class="active">6 Sixte</button>
            <button data-line="${GUARD_LINE.SEPTIME}">7 Septime</button>
            <button data-line="${GUARD_LINE.OCTAVE}">8 Octave</button>
          </div>
          <div class="btn-row" style="margin-top:6px" id="arm-btns">
            <button data-arm="null" class="active">Arm Neutral</button>
            <button data-arm="${ARM.EXTEND}">Extend</button>
            <button data-arm="${ARM.RETRACT}">Retract</button>
          </div>
        </div>
        <div class="section controls-legend">
          <div class="section-title">Keyboard Controls</div>
          <div><kbd>D</kbd> / <kbd>A</kbd> Advance / Retreat &nbsp;|&nbsp; <kbd>Space</kbd> Lunge</div>
          <div><kbd>S</kbd> Recover &nbsp;|&nbsp; <kbd>Shift</kbd> Flèche &nbsp;|&nbsp; <kbd>R</kbd> Reset</div>
          <div><kbd>E</kbd> Extend &nbsp;|&nbsp; <kbd>Q</kbd> Retract &nbsp;|&nbsp; <kbd>1</kbd>-<kbd>4</kbd> Lines</div>
        </div>
      </div>

      <div class="panel panel-right">
        <div class="panel-header">
          <h2>Wireframe &amp; Form Tuning</h2>
          <label class="toggle-inline">
            <input type="checkbox" id="chk-depth" checked />
            Occlusion
          </label>
        </div>
        <div class="section" style="margin-top:0;padding-top:0;border-top:none;margin-bottom:10px">
          <div class="section-title">Wireframe Geometry Proposal</div>
          <div class="btn-row" id="wire-btns">
            <button data-wire="cylinder12" class="active">1. Cylinder 12</button>
            <button data-wire="octaTaper">2. Octa Taper</button>
            <button data-wire="hexPrism">3. Hex Prism</button>
            <button data-wire="doubleRing">4. Double Ring</button>
          </div>
        </div>
        <div id="tuning-sliders" class="sliders"></div>
      </div>
    `;

    const statsEl = container.querySelector("#hud-stats") as HTMLElement;
    statsEl.innerHTML = `
      <div><span class="k">Form</span><span class="v accent" data-stat="footwork">-</span></div>
      <div><span class="k">Guard</span><span class="v" data-stat="line">-</span></div>
      <div><span class="k">Pos X</span><span class="v" data-stat="posX">-</span></div>
      <div><span class="k">Vel X</span><span class="v" data-stat="velX">-</span></div>
      <div><span class="k">Hip Y</span><span class="v" data-stat="hipY">-</span></div>
      <div><span class="k">Arm Ext</span><span class="v" data-stat="armExt">-</span></div>
      <div><span class="k">Tick</span><span class="v" data-stat="tick">0</span></div>
      <div><span class="k">Hash</span><span class="v mono" data-stat="hash">-</span></div>
    `;
    this.statEls = {
      footwork: statsEl.querySelector('[data-stat="footwork"]') as HTMLElement,
      line: statsEl.querySelector('[data-stat="line"]') as HTMLElement,
      posX: statsEl.querySelector('[data-stat="posX"]') as HTMLElement,
      velX: statsEl.querySelector('[data-stat="velX"]') as HTMLElement,
      hipY: statsEl.querySelector('[data-stat="hipY"]') as HTMLElement,
      armExt: statsEl.querySelector('[data-stat="armExt"]') as HTMLElement,
      tick: statsEl.querySelector('[data-stat="tick"]') as HTMLElement,
      hash: statsEl.querySelector('[data-stat="hash"]') as HTMLElement,
    };
    this.pauseBtn = container.querySelector("#btn-pause") as HTMLButtonElement;
    this.lineButtons = Array.from(container.querySelectorAll<HTMLButtonElement>("#line-btns button"));

    const wireGroup = (selector: string, handler: (btn: HTMLButtonElement) => void) => {
      const buttons = Array.from(container.querySelectorAll<HTMLButtonElement>(`${selector} button`));
      for (const btn of buttons) {
        btn.addEventListener("click", () => {
          buttons.forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          handler(btn);
        });
      }
    };

    wireGroup("#cam-btns", (b) => cb.onCameraChange(b.dataset.cam as CameraMode));
    wireGroup("#wire-btns", (b) => cb.onWireframeStyleChange(b.dataset.wire as WireframeStyle));
    wireGroup("#speed-btns", (b) => cb.onSpeedChange(Number(b.dataset.speed)));
    wireGroup("#line-btns", (b) => cb.onSetLine(Number(b.dataset.line)));
    wireGroup("#arm-btns", (b) => {
      const val = b.dataset.arm === "null" ? null : Number(b.dataset.arm);
      cb.onSetArm(val);
    });

    this.pauseBtn.addEventListener("click", () => {
      const paused = cb.onTogglePause();
      this.setPausedState(paused);
    });
    container.querySelector("#btn-step")?.addEventListener("click", () => {
      cb.onStepOneTick();
      this.setPausedState(true);
    });
    container.querySelector("#btn-reset")?.addEventListener("click", () => cb.onReset());
    container.querySelector("#btn-lunge")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.LUNGE));
    container.querySelector("#btn-recover")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.RECOVER));
    container.querySelector("#btn-fleche")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.FLECHE));

    const chkDepth = container.querySelector("#chk-depth") as HTMLInputElement;
    chkDepth.addEventListener("change", () => cb.onDepthPrepassToggle(chkDepth.checked));

    const sliderDefs: Array<{ key: keyof FormTuning; label: string; min: number; max: number; step: number; unit: string }> = [
      { key: "minStepSize", label: "Short Tap Step", min: 0.08, max: 0.35, step: 0.01, unit: "m" },
      { key: "maxStepSize", label: "Long Hold Sweep", min: 0.30, max: 0.85, step: 0.02, unit: "m" },
      { key: "maxStepHold", label: "Max Hold Time", min: 0.14, max: 0.50, step: 0.01, unit: "s" },
      { key: "directionChangeDelay", label: "Dir Plant Delay", min: 0.0, max: 0.20, step: 0.005, unit: "s" },
      { key: "lungeReach", label: "Lunge Reach", min: 0.4, max: 1.2, step: 0.02, unit: "m" },
      { key: "lungeDuration", label: "Lunge Duration", min: 0.16, max: 0.50, step: 0.01, unit: "s" },
      { key: "recoverDuration", label: "Recover Duration", min: 0.16, max: 0.50, step: 0.01, unit: "s" },
      { key: "flecheSpeed", label: "Flèche Speed", min: 2.5, max: 6.5, step: 0.1, unit: "m/s" },
    ];

    const slidersHost = container.querySelector("#tuning-sliders") as HTMLElement;
    for (const def of sliderDefs) {
      const row = document.createElement("label");
      row.className = "slider-row";
      const decimals = def.step < 0.01 ? 3 : 2;
      const valSpan = document.createElement("span");
      valSpan.className = "slider-val";
      valSpan.textContent = `${this.tuning[def.key].toFixed(decimals)} ${def.unit}`;

      const input = document.createElement("input");
      input.type = "range";
      input.min = String(def.min);
      input.max = String(def.max);
      input.step = String(def.step);
      input.value = String(this.tuning[def.key]);
      input.addEventListener("input", () => {
        this.tuning[def.key] = Number(input.value);
        valSpan.textContent = `${this.tuning[def.key].toFixed(decimals)} ${def.unit}`;
        cb.onTuningChange({ ...this.tuning });
      });

      const header = document.createElement("div");
      header.className = "slider-head";
      header.innerHTML = `<span>${def.label}</span>`;
      header.appendChild(valSpan);
      row.appendChild(header);
      row.appendChild(input);
      slidersHost.appendChild(row);
    }
  }

  public setPausedState(paused: boolean): void {
    this.pauseBtn.textContent = paused ? "Resume" : "Pause";
  }

  public setActiveLine(line: number): void {
    for (const btn of this.lineButtons) {
      btn.classList.toggle("active", Number(btn.dataset.line) === line);
    }
  }

  public updateHud(snap: HudSnapshot): void {
    this.statEls.footwork.textContent = snap.p1Footwork;
    this.statEls.line.textContent = snap.p1Line;
    this.statEls.posX.textContent = `${snap.p1X.toFixed(2)} m`;
    this.statEls.velX.textContent = `${snap.p1Vx.toFixed(2)} m/s`;
    this.statEls.hipY.textContent = `${snap.p1HipY.toFixed(2)} m`;
    this.statEls.armExt.textContent = `${(snap.p1ArmExt * 100).toFixed(0)}%`;
    this.statEls.tick.textContent = String(snap.tick);
    this.statEls.hash.textContent = snap.stateHash.slice(0, 8);
  }
}
