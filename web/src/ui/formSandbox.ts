import type { CameraMode } from "../renderer/camera";
import type { WireframeStyle } from "../renderer/wireframePipeline";
import { ARM, FOOTWORK, GUARD_LINE } from "../input/controller";

export type SandboxMode = "form" | "blade";
export type TargetBladeMode = "solo" | "static" | "oscillating";

export interface ContactEventJs {
  tick: number;
  kind: "Blade Beat" | "Blade Contact" | "Guard Block";
  x: number;
  y: number;
  z: number;
  intensity: number;
  p1U: number;
  p2U: number;
}

export interface HudSnapshot {
  tick: number;
  stateHash: string;
  p1X: number;
  p1Vx: number;
  p1HipY: number;
  p1Footwork: string;
  p1Line: string;
  p1ArmExt: number;
  p1WristPitchDeg: number;
  p1WristYawDeg: number;
  p1TorqueSat: number;
  p1TipSpeed: number;
  p1MaxBendDeg: number;
  p2X: number;
  distance: number;
  boneCount: number;
  tickEvent: ContactEventJs | null;
  lastContact: ContactEventJs | null;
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

export interface BladeTuning {
  mouseSensitivity: number;
  wristKp: number;
  wristKd: number;
  maxWristTorque: number;
  forteStiffness: number;
  foibleStiffnessRatio: number;
  bladeDamping: number;
  whipCoupling: number;
}

export const DEFAULT_BLADE_TUNING: BladeTuning = {
  mouseSensitivity: 0.0045,
  wristKp: 28.0,
  wristKd: 2.2,
  maxWristTorque: 14.0,
  forteStiffness: 175.0,
  foibleStiffnessRatio: 0.12,
  bladeDamping: 0.30,
  whipCoupling: 1.8,
};

export interface SandboxCallbacks {
  onModeChange: (mode: SandboxMode) => void;
  onCameraChange: (mode: CameraMode) => void;
  onWireframeStyleChange: (style: WireframeStyle) => void;
  onSpeedChange: (speed: number) => void;
  onTogglePause: () => boolean;
  onStepOneTick: () => void;
  onReset: () => void;
  onTriggerFootwork: (cmd: number) => void;
  onSetLine: (line: number) => void;
  onSetArm: (arm: number | null) => void;
  onCenterWrist: () => void;
  onFlickDemo: () => void;
  onTargetModeChange: (mode: TargetBladeMode) => void;
  onTargetLineChange: (line: number) => void;
  onTargetDistanceChange: (dist: number) => void;
  onDepthPrepassToggle: (enabled: boolean) => void;
  onFormTuningChange: (tuning: FormTuning) => void;
  onBladeTuningChange: (tuning: BladeTuning) => void;
}

export class FormSandboxUI {
  private pauseBtn: HTMLButtonElement;
  private lineButtons: HTMLButtonElement[];
  private camButtons: HTMLButtonElement[];
  private lockBadge: HTMLElement;
  private formSlidersHost: HTMLElement;
  private bladeSlidersHost: HTMLElement;
  private bladeControlsSec: HTMLElement;
  private formTriggersSec: HTMLElement;
  private statEls: {
    footwork: HTMLElement;
    line: HTMLElement;
    wristAim: HTMLElement;
    torqueSat: HTMLElement;
    tipSpeed: HTMLElement;
    maxBend: HTMLElement;
    contact: HTMLElement;
    hash: HTMLElement;
  };
  private formTuning: FormTuning = { ...DEFAULT_FORM_TUNING };
  private bladeTuning: BladeTuning = { ...DEFAULT_BLADE_TUNING };

  constructor(container: HTMLElement, cb: SandboxCallbacks) {
    container.innerHTML = `
      <div class="panel panel-left">
        <div class="panel-header">
          <span class="badge">PHASE 2</span>
          <h1>Fencing Engine Sandbox</h1>
        </div>
        <div class="btn-row" id="mode-btns" style="margin-bottom:8px">
          <button data-mode="blade" class="active">Blade Sandbox</button>
          <button data-mode="form">Form Sandbox</button>
        </div>
        <div id="hud-stats" class="stats-grid"></div>
        <div class="section">
          <div class="section-title">Camera</div>
          <div class="btn-row" id="cam-btns">
            <button data-cam="side">Side</button>
            <button data-cam="shoulder" class="active">Shoulder</button>
            <button data-cam="front34">Front 3/4</button>
            <button data-cam="orbit">Free Orbit</button>
          </div>
          <div class="hint" id="lock-hint">Click canvas to lock mouse for blade control (ESC to unlock).</div>
        </div>
        <div class="section">
          <div class="section-title">Time &amp; Stepping</div>
          <div class="btn-row" id="speed-btns">
            <button data-speed="0.2">0.2x</button>
            <button data-speed="0.5">0.5x</button>
            <button data-speed="1" class="active">1.0x</button>
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-pause">Pause</button>
            <button id="btn-step">+1 Tick</button>
            <button id="btn-reset">Reset (R)</button>
          </div>
        </div>

        <div class="section" id="blade-controls-sec">
          <div class="section-title">Blade &amp; Target Test <span id="lock-badge" class="badge" style="float:right">UNLOCKED</span></div>
          <div class="btn-row" id="target-mode-btns">
            <button data-tmode="solo">Solo Flick</button>
            <button data-tmode="static" class="active">Static Target</button>
            <button data-tmode="oscillating">Oscillating</button>
          </div>
          <div class="btn-row" style="margin-top:6px" id="target-line-btns">
            <button data-tline="${GUARD_LINE.QUARTE}">Tgt 4</button>
            <button data-tline="${GUARD_LINE.SIXTE}" class="active">Tgt 6</button>
            <button data-tline="${GUARD_LINE.SEPTIME}">Tgt 7</button>
            <button data-tline="${GUARD_LINE.OCTAVE}">Tgt 8</button>
          </div>
          <label class="slider-row" style="margin-top:6px">
            <div class="slider-head"><span>Target Distance</span><span id="tgt-dist-val" class="slider-val">2.10 m</span></div>
            <input type="range" id="tgt-dist-slider" min="1.45" max="3.40" step="0.05" value="2.10" />
          </label>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-center-wrist">Center Aim (C)</button>
            <button id="btn-flick-demo">Flick Demo</button>
          </div>
        </div>

        <div class="section" id="form-triggers-sec">
          <div class="section-title">Guard Lines &amp; Forms</div>
          <div class="btn-row" id="line-btns">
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
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-lunge">Lunge</button>
            <button id="btn-recover">Recover</button>
            <button id="btn-fleche">Flèche</button>
          </div>
        </div>

        <div class="section controls-legend">
          <div class="section-title">Controls</div>
          <div><b>Mouse (Locked):</b> Wrist Torque &nbsp;|&nbsp; <kbd>LMB</kbd>/<kbd>RMB</kbd> Ext/Ret</div>
          <div><kbd>D</kbd>/<kbd>A</kbd> Step (hold=sweep) &nbsp;|&nbsp; <kbd>Space</kbd> Lunge (hold=deep)</div>
          <div><kbd>1</kbd>-<kbd>4</kbd> Arm Line Drive &nbsp;|&nbsp; <kbd>C</kbd> Center &nbsp;|&nbsp; <kbd>R</kbd> Reset</div>
        </div>
      </div>

      <div class="panel panel-right">
        <div class="panel-header">
          <h2 id="tuning-title">Blade Physics Tuning</h2>
          <label class="toggle-inline">
            <input type="checkbox" id="chk-depth" checked />
            Occlusion
          </label>
        </div>
        <div class="section" style="margin-top:0;padding-top:0;border-top:none;margin-bottom:10px">
          <div class="section-title">Wireframe Geometry</div>
          <div class="btn-row" id="wire-btns">
            <button data-wire="octaTaper" class="active">Octa Taper</button>
            <button data-wire="cylinder12">Cylinder 12</button>
            <button data-wire="hexPrism">Hex Prism</button>
            <button data-wire="doubleRing">Double Ring</button>
          </div>
        </div>
        <div id="blade-sliders" class="sliders"></div>
        <div id="form-sliders" class="sliders" style="display:none"></div>
      </div>
    `;

    const statsEl = container.querySelector("#hud-stats") as HTMLElement;
    statsEl.innerHTML = `
      <div><span class="k">Form</span><span class="v accent" data-stat="footwork">-</span></div>
      <div><span class="k">Guard</span><span class="v" data-stat="line">-</span></div>
      <div><span class="k">Wrist P/Y</span><span class="v mono" data-stat="wristAim">0° / 0°</span></div>
      <div><span class="k">Torque Sat</span><span class="v" data-stat="torqueSat">0%</span></div>
      <div><span class="k">Tip Speed</span><span class="v" data-stat="tipSpeed">0.0 m/s</span></div>
      <div><span class="k">Max Bend</span><span class="v" data-stat="maxBend">0.0°</span></div>
      <div style="grid-column:span 2"><span class="k">Last Contact (P1 u / P2 u)</span><span class="v mono" data-stat="contact">None</span></div>
      <div style="grid-column:span 2"><span class="k">Tick / Hash</span><span class="v mono" data-stat="hash">0</span></div>
    `;
    this.statEls = {
      footwork: statsEl.querySelector('[data-stat="footwork"]') as HTMLElement,
      line: statsEl.querySelector('[data-stat="line"]') as HTMLElement,
      wristAim: statsEl.querySelector('[data-stat="wristAim"]') as HTMLElement,
      torqueSat: statsEl.querySelector('[data-stat="torqueSat"]') as HTMLElement,
      tipSpeed: statsEl.querySelector('[data-stat="tipSpeed"]') as HTMLElement,
      maxBend: statsEl.querySelector('[data-stat="maxBend"]') as HTMLElement,
      contact: statsEl.querySelector('[data-stat="contact"]') as HTMLElement,
      hash: statsEl.querySelector('[data-stat="hash"]') as HTMLElement,
    };

    this.pauseBtn = container.querySelector("#btn-pause") as HTMLButtonElement;
    this.lineButtons = Array.from(container.querySelectorAll<HTMLButtonElement>("#line-btns button"));
    this.camButtons = Array.from(container.querySelectorAll<HTMLButtonElement>("#cam-btns button"));
    this.lockBadge = container.querySelector("#lock-badge") as HTMLElement;
    this.bladeSlidersHost = container.querySelector("#blade-sliders") as HTMLElement;
    this.formSlidersHost = container.querySelector("#form-sliders") as HTMLElement;
    this.bladeControlsSec = container.querySelector("#blade-controls-sec") as HTMLElement;
    this.formTriggersSec = container.querySelector("#form-triggers-sec") as HTMLElement;
    const tuningTitle = container.querySelector("#tuning-title") as HTMLElement;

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

    wireGroup("#mode-btns", (b) => {
      const mode = b.dataset.mode as SandboxMode;
      const isBlade = mode === "blade";
      this.bladeControlsSec.style.display = isBlade ? "" : "none";
      this.bladeSlidersHost.style.display = isBlade ? "" : "none";
      this.formSlidersHost.style.display = isBlade ? "none" : "";
      this.formTriggersSec.style.display = "";
      tuningTitle.textContent = isBlade ? "Blade Physics Tuning" : "Form & Footwork Tuning";
      cb.onModeChange(mode);
    });

    wireGroup("#cam-btns", (b) => cb.onCameraChange(b.dataset.cam as CameraMode));
    wireGroup("#wire-btns", (b) => cb.onWireframeStyleChange(b.dataset.wire as WireframeStyle));
    wireGroup("#speed-btns", (b) => cb.onSpeedChange(Number(b.dataset.speed)));
    wireGroup("#target-mode-btns", (b) => cb.onTargetModeChange(b.dataset.tmode as TargetBladeMode));
    wireGroup("#target-line-btns", (b) => cb.onTargetLineChange(Number(b.dataset.tline)));
    wireGroup("#line-btns", (b) => cb.onSetLine(Number(b.dataset.line)));
    wireGroup("#arm-btns", (b) => {
      const val = b.dataset.arm === "null" ? null : Number(b.dataset.arm);
      cb.onSetArm(val);
    });

    const tgtSlider = container.querySelector("#tgt-dist-slider") as HTMLInputElement;
    const tgtVal = container.querySelector("#tgt-dist-val") as HTMLElement;
    tgtSlider.addEventListener("input", () => {
      const d = Number(tgtSlider.value);
      tgtVal.textContent = `${d.toFixed(2)} m`;
      cb.onTargetDistanceChange(d);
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
    container.querySelector("#btn-center-wrist")?.addEventListener("click", () => cb.onCenterWrist());
    container.querySelector("#btn-flick-demo")?.addEventListener("click", () => cb.onFlickDemo());
    container.querySelector("#btn-lunge")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.LUNGE));
    container.querySelector("#btn-recover")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.RECOVER));
    container.querySelector("#btn-fleche")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.FLECHE));

    const chkDepth = container.querySelector("#chk-depth") as HTMLInputElement;
    chkDepth.addEventListener("change", () => cb.onDepthPrepassToggle(chkDepth.checked));

    // Build Blade Physics Sliders
    this.buildSliders(
      this.bladeSlidersHost,
      [
        { key: "mouseSensitivity", label: "Mouse Sensitivity", min: 0.001, max: 0.012, step: 0.0005, unit: "" },
        { key: "wristKp", label: "Wrist Kp (Gain)", min: 8.0, max: 65.0, step: 1.0, unit: "N·m/r" },
        { key: "wristKd", label: "Wrist Kd (Damp)", min: 0.5, max: 6.0, step: 0.1, unit: "" },
        { key: "maxWristTorque", label: "Max Wrist Torque", min: 4.0, max: 30.0, step: 0.5, unit: "N·m" },
        { key: "forteStiffness", label: "Forte Stiffness", min: 80.0, max: 380.0, step: 5.0, unit: "" },
        { key: "foibleStiffnessRatio", label: "Foible Ratio", min: 0.05, max: 0.40, step: 0.01, unit: "×" },
        { key: "bladeDamping", label: "Blade Damping", min: 0.10, max: 0.85, step: 0.02, unit: "" },
        { key: "whipCoupling", label: "Flick Whip Gain", min: 0.4, max: 3.0, step: 0.1, unit: "×" },
      ],
      this.bladeTuning,
      () => cb.onBladeTuningChange({ ...this.bladeTuning }),
    );

    // Build Form & Footwork Sliders
    this.buildSliders(
      this.formSlidersHost,
      [
        { key: "minStepSize", label: "Short Tap Step", min: 0.08, max: 0.35, step: 0.01, unit: "m" },
        { key: "maxStepSize", label: "Long Hold Sweep", min: 0.30, max: 0.85, step: 0.02, unit: "m" },
        { key: "maxStepHold", label: "Max Hold Time", min: 0.14, max: 0.50, step: 0.01, unit: "s" },
        { key: "directionChangeDelay", label: "Dir Plant Delay", min: 0.0, max: 0.20, step: 0.005, unit: "s" },
        { key: "lungeReach", label: "Lunge Reach", min: 0.4, max: 1.2, step: 0.02, unit: "m" },
        { key: "lungeDuration", label: "Lunge Duration", min: 0.16, max: 0.50, step: 0.01, unit: "s" },
        { key: "recoverDuration", label: "Recover Duration", min: 0.16, max: 0.50, step: 0.01, unit: "s" },
        { key: "flecheSpeed", label: "Flèche Speed", min: 2.5, max: 6.5, step: 0.1, unit: "m/s" },
      ],
      this.formTuning,
      () => cb.onFormTuningChange({ ...this.formTuning }),
    );
  }

  private buildSliders<T extends object>(
    host: HTMLElement,
    defs: Array<{ key: keyof T; label: string; min: number; max: number; step: number; unit: string }>,
    target: T,
    onChange: () => void,
  ): void {
    for (const def of defs) {
      const decimals = def.step < 0.001 ? 4 : def.step < 0.01 ? 3 : 2;
      const row = document.createElement("label");
      row.className = "slider-row";
      const valSpan = document.createElement("span");
      valSpan.className = "slider-val";
      const curVal = Number(target[def.key]);
      valSpan.textContent = `${curVal.toFixed(decimals)}${def.unit ? " " + def.unit : ""}`;

      const input = document.createElement("input");
      input.type = "range";
      input.min = String(def.min);
      input.max = String(def.max);
      input.step = String(def.step);
      input.value = String(curVal);
      input.addEventListener("input", () => {
        const next = Number(input.value);
        (target[def.key] as unknown as number) = next;
        valSpan.textContent = `${next.toFixed(decimals)}${def.unit ? " " + def.unit : ""}`;
        onChange();
      });

      const header = document.createElement("div");
      header.className = "slider-head";
      header.innerHTML = `<span>${def.label}</span>`;
      header.appendChild(valSpan);
      row.appendChild(header);
      row.appendChild(input);
      host.appendChild(row);
    }
  }

  public setPausedState(paused: boolean): void {
    this.pauseBtn.textContent = paused ? "Resume" : "Pause";
  }

  public setPointerLocked(locked: boolean): void {
    this.lockBadge.textContent = locked ? "LOCKED" : "UNLOCKED";
    this.lockBadge.style.color = locked ? "#4dffb8" : "#5ee7f6";
  }

  public setActiveLine(line: number): void {
    for (const btn of this.lineButtons) {
      btn.classList.toggle("active", Number(btn.dataset.line) === line);
    }
  }

  public setActiveCamera(mode: CameraMode): void {
    for (const btn of this.camButtons) {
      btn.classList.toggle("active", btn.dataset.cam === mode);
    }
  }

  public updateHud(snap: HudSnapshot): void {
    this.statEls.footwork.textContent = snap.p1Footwork;
    this.statEls.line.textContent = snap.p1Line;
    this.statEls.wristAim.textContent = `${snap.p1WristPitchDeg.toFixed(0)}° / ${snap.p1WristYawDeg.toFixed(0)}°`;
    this.statEls.torqueSat.textContent = `${(snap.p1TorqueSat * 100).toFixed(0)}%`;
    this.statEls.tipSpeed.textContent = `${snap.p1TipSpeed.toFixed(1)} m/s`;
    this.statEls.maxBend.textContent = `${snap.p1MaxBendDeg.toFixed(1)}°`;
    if (snap.lastContact) {
      const c = snap.lastContact;
      const p1Zone = c.p1U < 0.35 ? "Forte" : c.p1U > 0.65 ? "Foible" : "Mid";
      const p2Zone = c.p2U < 0.35 ? "Forte" : c.p2U > 0.65 ? "Foible" : "Mid";
      this.statEls.contact.textContent = `${c.kind} (${p1Zone} ${(c.p1U * 100).toFixed(0)}% vs ${p2Zone} ${(c.p2U * 100).toFixed(0)}%)`;
    } else {
      this.statEls.contact.textContent = "None";
    }
    this.statEls.hash.textContent = `${snap.tick} | ${snap.stateHash.slice(0, 8)}`;
  }
}
