import type { CameraMode } from "../renderer/camera";
import type { WireframeStyle } from "../renderer/wireframePipeline";
import type { ReplayLoadSummary } from "../replay/theater";
import { ARM, FOOTWORK, GUARD_LINE, STANCE_DEPTH } from "../input/controller";
import { RefCalloutOverlay, type TouchReplayWindow } from "./refCallout";

export type SandboxMode = "playground" | "replay" | "posture" | "blade" | "form";
export type WeaponMode = "epee" | "foil" | "sabre";
export type TargetBladeMode = "solo" | "static" | "oscillating";
export type PostureDummyMode = "stationary" | "advancing" | "solo";
export type SparringOpponent = 0 | 1 | 2; // 0=IdleDummy, 1=ReactiveGuard, 2=AggressiveLunger

export interface ContactEventJs {
  tick: number;
  kind:
    | "Blade Beat"
    | "Blade Contact"
    | "Guard Block"
    | "Corps-a-Corps Halt"
    | "Body Deflect"
    | "Tip Hit";
  x: number;
  y: number;
  z: number;
  intensity: number;
  p1U: number;
  p2U: number;
}

export interface RowTransitionJs {
  owner: number | null;
  reason: string;
}

export interface HudSnapshot {
  tick: number;
  stateHash: string;
  weapon: string;
  matchPhase: string;
  p1Score: number;
  p2Score: number;
  scoreLimit: number;
  boutClockSecs: number;
  priorityFencer: number | null;
  rowOwner: number | null;
  rowReason: string;
  winner: number | null;
  p1Light: boolean;
  p2Light: boolean;
  p1OffTarget: boolean;
  p2OffTarget: boolean;
  p1X: number;
  p1Vx: number;
  p1HipY: number;
  p1Stance: string;
  p2Stance: string;
  p1Stamina: number;
  p2Stamina: number;
  p1Footwork: string;
  p1Line: string;
  p1ArmExt: number;
  p1WristPitchDeg: number;
  p1WristYawDeg: number;
  p1TorqueSat: number;
  p1TipSpeed: number;
  p1MaxBendDeg: number;
  /** Total guard-to-tip elastic bend (comparable across segment counts). */
  p1TotalBendDeg: number;
  bladeSegments: number;
  p1ComOffset: number;
  p1LungeMult: number;
  p1ParryMult: number;
  corpsACorpsMs: number;
  inCorpsACorps: boolean;
  p2X: number;
  distance: number;
  boneCount: number;
  tickEvent: ContactEventJs | null;
  tickEvents?: ContactEventJs[];
  rowEvents?: RowTransitionJs[];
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
  maxWristPitchUp: number;
  maxWristPitchDown: number;
  maxWristYaw: number;
  restArcCm: number;
}

export type BladeFirmnessId = "flexible" | "medium" | "firm" | "extraFirm";

export interface BladeFirmnessPreset {
  id: BladeFirmnessId;
  label: string;
  /** Approximate FIE 200 g deflection (cm) for tooltip clarity. */
  fieDeflectionCm: number;
  forteStiffness: number;
  foibleStiffnessRatio: number;
  bladeDamping: number;
  whipCoupling: number;
}

/**
 * 4 FIE-legal blade firmness presets per weapon (Book 3 Material Rules:
 * Foil m.8: 5.5–9.5 cm, Épée m.16: 4.5–7.0 cm, Sabre m.23: 4.0–7.0 cm under 200 g load).
 * Foil is noticeably more flexible overall than Épée and Sabre.
 */
export const FIE_BLADE_FIRMNESS_PRESETS: Record<WeaponMode, readonly BladeFirmnessPreset[]> = {
  foil: [
    { id: "flexible", label: "Flexible", fieDeflectionCm: 9.4, forteStiffness: 106, foibleStiffnessRatio: 0.072, bladeDamping: 0.22, whipCoupling: 2.60 },
    { id: "medium", label: "Medium", fieDeflectionCm: 7.8, forteStiffness: 132, foibleStiffnessRatio: 0.10, bladeDamping: 0.27, whipCoupling: 2.05 },
    { id: "firm", label: "Firm", fieDeflectionCm: 6.7, forteStiffness: 152, foibleStiffnessRatio: 0.12, bladeDamping: 0.30, whipCoupling: 1.80 },
    { id: "extraFirm", label: "X-Firm", fieDeflectionCm: 5.7, forteStiffness: 174, foibleStiffnessRatio: 0.15, bladeDamping: 0.34, whipCoupling: 1.55 },
  ],
  epee: [
    { id: "flexible", label: "Flexible", fieDeflectionCm: 7.0, forteStiffness: 140, foibleStiffnessRatio: 0.09, bladeDamping: 0.25, whipCoupling: 2.28 },
    { id: "medium", label: "Medium", fieDeflectionCm: 5.8, forteStiffness: 175, foibleStiffnessRatio: 0.12, bladeDamping: 0.30, whipCoupling: 1.80 },
    { id: "firm", label: "Firm", fieDeflectionCm: 5.1, forteStiffness: 205, foibleStiffnessRatio: 0.15, bladeDamping: 0.34, whipCoupling: 1.52 },
    { id: "extraFirm", label: "X-Firm", fieDeflectionCm: 4.6, forteStiffness: 235, foibleStiffnessRatio: 0.18, bladeDamping: 0.38, whipCoupling: 1.28 },
  ],
  sabre: [
    { id: "flexible", label: "Flexible", fieDeflectionCm: 6.7, forteStiffness: 138, foibleStiffnessRatio: 0.09, bladeDamping: 0.25, whipCoupling: 2.20 },
    { id: "medium", label: "Medium", fieDeflectionCm: 5.7, forteStiffness: 168, foibleStiffnessRatio: 0.12, bladeDamping: 0.29, whipCoupling: 1.85 },
    { id: "firm", label: "Firm", fieDeflectionCm: 4.9, forteStiffness: 202, foibleStiffnessRatio: 0.15, bladeDamping: 0.33, whipCoupling: 1.55 },
    { id: "extraFirm", label: "X-Firm", fieDeflectionCm: 4.2, forteStiffness: 242, foibleStiffnessRatio: 0.19, bladeDamping: 0.37, whipCoupling: 1.25 },
  ],
};

export function weaponRomDefaults(weapon: WeaponMode): {
  maxWristPitchUp: number;
  maxWristPitchDown: number;
  maxWristYaw: number;
} {
  if (weapon === "sabre") {
    return { maxWristPitchUp: 1.45, maxWristPitchDown: 0.78, maxWristYaw: 1.30 };
  }
  if (weapon === "foil") {
    return { maxWristPitchUp: 1.00, maxWristPitchDown: 0.62, maxWristYaw: 1.00 };
  }
  return { maxWristPitchUp: 0.85, maxWristPitchDown: 0.56, maxWristYaw: 0.85 };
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
  maxWristPitchUp: 0.85,
  maxWristPitchDown: 0.56,
  maxWristYaw: 0.85,
  restArcCm: 0.0,
};

export interface BalanceTuning {
  stabilityThreshold: number;
  swingMomentumGain: number;
  swingRecoveryRate: number;
  maxPenalty: number;
  corpsACorpsGraceSecs: number;
}

export const DEFAULT_BALANCE_TUNING: BalanceTuning = {
  stabilityThreshold: 0.55,
  swingMomentumGain: 0.065,
  swingRecoveryRate: 4.0,
  maxPenalty: 0.45,
  corpsACorpsGraceSecs: 0.200,
};

export interface SandboxCallbacks {
  onModeChange: (mode: SandboxMode) => void;
  onCameraChange: (mode: CameraMode) => void;
  onWireframeStyleChange: (style: WireframeStyle) => void;
  onSpeedChange: (speed: number) => void;
  onTogglePause: () => boolean;
  onStepOneTick: () => void;
  onReset: () => void;
  onWeaponChange: (weapon: WeaponMode) => void;
  onHandednessChange: (fencerIdx: 0 | 1, leftHanded: boolean) => void;
  onFrenchGripChange: (fencerIdx: 0 | 1, frenchGrip: boolean) => void;
  onFencerStatsChange: (fencerIdx: 0 | 1, rawStats: number[]) => number[];
  onFencerHeightChange?: (fencerIdx: 0 | 1, heightM: number) => number;
  onStartBout: (scoreLimit: number) => void;
  onSparringChange: (mode: SparringOpponent) => void;
  onExportReplay: () => void;
  onReplayLoadCurrentBout: () => void;
  onReplayFileText: (json: string, name: string) => void;
  onReplaySeek: (tick: number) => void;
  onReplayTogglePlay: () => boolean;
  onReplayStepDelta: (delta: number) => void;
  onReplaySpeedChange: (speed: number) => void;
  onReplayRecordVideo: () => void;
  onOpenTheatre?: () => void;
  onTriggerFootwork: (cmd: number) => void;
  onSetLine: (line: number) => void;
  onSetStance: (stance: number) => void;
  onSetArm: (arm: number | null) => void;
  onCenterWrist: () => void;
  onFlickDemo: () => void;
  onWildSwingDemo: () => void;
  onTargetModeChange: (mode: TargetBladeMode) => void;
  onTargetLineChange: (line: number) => void;
  onTargetDistanceChange: (dist: number) => void;
  onPostureDummyChange: (mode: PostureDummyMode) => void;
  onDepthPrepassToggle: (enabled: boolean) => void;
  onOverheadLightToggle: (enabled: boolean) => void;
  onLightsaberModeToggle: (enabled: boolean) => void;
  onLightningTrailToggle?: (enabled: boolean) => void;
  onFireTrailToggle?: (enabled: boolean) => void;
  onPixelArtModeToggle: (enabled: boolean) => void;
  onFormTuningChange: (tuning: FormTuning) => void;
  onBladeTuningChange: (tuning: BladeTuning) => void;
  onBalanceTuningChange: (tuning: BalanceTuning) => void;
  /** Structural blade change: restarts the bout with `segments` elastic segments per blade. */
  onBladeSegmentsChange: (segments: number) => void;
}

/** Min / max / default elastic blade segments (mirrors `sim-core` limits). */
export const MIN_BLADE_SEGMENTS = 1;
export const MAX_BLADE_SEGMENTS = 32;
export const DEFAULT_BLADE_SEGMENTS = 4;

export class FormSandboxUI {
  private pauseBtn: HTMLButtonElement;
  private lineButtons: HTMLButtonElement[];
  private stanceButtons: HTMLButtonElement[];
  private camButtons: HTMLButtonElement[];
  private lockBadge: HTMLElement;
  private scoreboardBar: HTMLElement;
  private playgroundControlsSec: HTMLElement;
  private replayControlsSec: HTMLElement;
  private postureControlsSec: HTMLElement;
  private bladeControlsSec: HTMLElement;
  private replayPlayBtn: HTMLButtonElement;
  private replayRecordBtn: HTMLButtonElement;
  private replayScrub: HTMLInputElement;
  private replayTickLabel: HTMLElement;
  private replayHashBadge: HTMLElement;
  private compactPlayBtn: HTMLButtonElement;
  private compactPrevBtn: HTMLButtonElement;
  private compactSpeedBtn: HTMLButtonElement;
  private compactScrubWrap: HTMLElement;
  private compactScrub: HTMLInputElement;
  private compactTimeLabel: HTMLElement;
  private wireButtons: HTMLButtonElement[];
  private chkOverheadLightEl: HTMLInputElement;
  private saberRowEl: HTMLElement;
  private chkLightsaberEl: HTMLInputElement;
  private chkLightningEl: HTMLInputElement;
  private chkFireEl: HTMLInputElement;
  private pixelArtRowEl: HTMLElement;
  private chkPixelArtEl: HTMLInputElement;
  private activeMode: SandboxMode = "playground";
  private livePaused = false;
  private replayPlaying = false;
  private replayLoaded = false;
  private liveSpeed = 1.0;
  private replaySpeed = 1.0;
  private formSlidersHost: HTMLElement;
  private bladeSlidersHost: HTMLElement;
  private balanceSlidersHost: HTMLElement;
  private sbEls: {
    p1Lamp: HTMLElement;
    p2Lamp: HTMLElement;
    p1Score: HTMLElement;
    p2Score: HTMLElement;
    clock: HTMLElement;
    phase: HTMLElement;
  };
  private statEls: {
    phase: HTMLElement;
    row: HTMLElement;
    footwork: HTMLElement;
    stance: HTMLElement;
    stamina: HTMLElement;
    comOffset: HTMLElement;
    balanceMult: HTMLElement;
    corpsTimer: HTMLElement;
    tipSpeed: HTMLElement;
    segments: HTMLElement;
    tipBend: HTMLElement;
    contact: HTMLElement;
    hash: HTMLElement;
  };
  private formTuning: FormTuning = { ...DEFAULT_FORM_TUNING };
  private bladeTuning: BladeTuning = { ...DEFAULT_BLADE_TUNING };
  private balanceTuning: BalanceTuning = { ...DEFAULT_BALANCE_TUNING };
  private bladeSliderEls = new Map<
    keyof BladeTuning,
    { input: HTMLInputElement; valSpan: HTMLElement; labelSpan: HTMLElement; decimals: number; unit: string }
  >();
  private firmnessButtons: HTMLButtonElement[] = [];
  private activeFirmness: BladeFirmnessId | null = "medium";
  private activeWeapon: WeaponMode = "epee";
  private onBladeTuningChangeCb!: (tuning: BladeTuning) => void;
  private segmentsInput!: HTMLInputElement;
  private segmentsVal!: HTMLElement;
  private refCallout!: RefCalloutOverlay;
  private refCallToggleBtn!: HTMLButtonElement;

  constructor(
    container: HTMLElement,
    cb: SandboxCallbacks,
    initialBladeSegments: number = DEFAULT_BLADE_SEGMENTS,
    initialWeapon: WeaponMode = "epee",
  ) {
    container.innerHTML = `
      <div id="scoreboard-bar" class="scoreboard-bar">
        <div id="sb-phase" class="sb-weapon-pill">ÉPÉE</div>
        <div class="sb-main">
          <div id="sb-side-p1" class="sb-plate sb-plate-left">
            <div class="sb-plate-info">
              <div class="sb-label-row">
                <span class="sb-side-name">RED</span>
                <span class="sb-touch-tag">TOUCH</span>
              </div>
              <div id="sb-lamp-p1" class="sb-light-bar bar-left"></div>
            </div>
            <div id="sb-score-p1" class="sb-score p1">0</div>
          </div>
          <div class="sb-center">
            <div id="sb-clock" class="sb-clock">3:00</div>
          </div>
          <div id="sb-side-p2" class="sb-plate sb-plate-right">
            <div id="sb-score-p2" class="sb-score p2">0</div>
            <div class="sb-plate-info">
              <div class="sb-label-row">
                <span class="sb-touch-tag">TOUCH</span>
                <span class="sb-side-name">GREEN</span>
              </div>
              <div id="sb-lamp-p2" class="sb-light-bar bar-right"></div>
            </div>
          </div>
        </div>
      </div>

      <div class="panel panel-left">
        <div class="panel-header">
          <span class="badge">PHASE 7</span>
          <h1>Playground &amp; Replay</h1>
        </div>
        <div class="btn-row" id="mode-btns" style="margin-bottom:8px">
          <button data-mode="playground" class="active">Bout</button>
          <button data-mode="replay">Replay</button>
          <button data-mode="posture">Posture</button>
          <button data-mode="blade">Blade</button>
          <button data-mode="form">Form</button>
        </div>
        <div id="hud-stats" class="stats-grid"></div>
        <div class="section">
          <div class="section-title">Camera</div>
          <div class="btn-row" id="cam-btns">
            <button data-cam="side" class="active">Side</button>
            <button data-cam="shoulder">Shoulder</button>
            <button data-cam="front34">Front 3/4</button>
            <button data-cam="orbit">Free Orbit</button>
          </div>
          <div class="hint">Click canvas to lock mouse for blade control (ESC to unlock).</div>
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
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-ref-calls" class="active">Ref Calls: ON</button>
          </div>
        </div>

        <div class="section" id="playground-controls-sec">
          <div class="section-title">Weapon, Bout &amp; Opponent <span id="lock-badge" class="badge" style="float:right">UNLOCKED</span></div>
          <div class="btn-row" id="weapon-btns" style="margin-bottom:6px">
            <button data-weapon="epee" class="${initialWeapon === "epee" ? "active" : ""}">Épée</button>
            <button data-weapon="foil" class="${initialWeapon === "foil" ? "active" : ""}">Foil</button>
            <button data-weapon="sabre" class="${initialWeapon === "sabre" ? "active" : ""}">Sabre</button>
          </div>
          <div class="btn-row" id="p1-hand-btns" style="margin-bottom:4px">
            <button data-hand="right" class="active">P1: Right</button>
            <button data-hand="left">P1: Left</button>
          </div>
          <div class="btn-row" id="p2-hand-btns" style="margin-bottom:4px">
            <button data-hand="right" class="active">P2: Right</button>
            <button data-hand="left">P2: Left</button>
          </div>
          <div id="epee-grip-rows" style="${initialWeapon === "epee" ? "" : "display:none"}">
            <div class="btn-row" id="p1-grip-btns" style="margin-bottom:4px">
              <button data-grip="pistol" class="active">P1: Pistol</button>
              <button data-grip="french">P1: French</button>
            </div>
            <div class="btn-row" id="p2-grip-btns" style="margin-bottom:6px">
              <button data-grip="pistol" class="active">P2: Pistol</button>
              <button data-grip="french">P2: French</button>
            </div>
          </div>
          <div class="sliders" style="margin:6px 0 8px;gap:5px">
            <label class="slider-row">
              <div class="slider-head"><span>P1 Height</span><span id="p1-height-val" class="slider-val">1.80 m</span></div>
              <input type="range" id="p1-height-slider" min="1.60" max="2.05" step="0.01" value="1.80" />
            </label>
            <label class="slider-row">
              <div class="slider-head"><span>P2 Height</span><span id="p2-height-val" class="slider-val">1.80 m</span></div>
              <input type="range" id="p2-height-slider" min="1.60" max="2.05" step="0.01" value="1.80" />
            </label>
            <div class="btn-row" id="height-preset-btns">
              <button data-hpreset="1.66,1.96" type="button">1.66 vs 1.96</button>
              <button data-hpreset="1.80,1.80" type="button" class="active">1.80 vs 1.80</button>
              <button data-hpreset="1.96,1.66" type="button">1.96 vs 1.66</button>
            </div>
          </div>
          <div class="btn-row" id="sparring-btns">
            <button data-spar="0">Idle Dummy</button>
            <button data-spar="1" class="active">Reactive Guard</button>
            <button data-spar="2">Aggressive</button>
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-bout-5">New 5-Touch</button>
            <button id="btn-bout-15">New 15-Touch</button>
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-export-replay">Export .replay.json</button>
          </div>
        </div>

        <div class="section" id="replay-controls-sec" style="display:none">
          <div class="section-title">Replay Theater <span id="replay-hash-badge" class="badge" style="float:right">NO FILE</span></div>
          <div class="btn-row">
            <button id="btn-replay-current">Watch Current Bout</button>
            <button id="btn-replay-open">Open .replay.json</button>
            <input type="file" id="replay-file-input" accept=".json,.replay.json" style="display:none" />
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-replay-library">Browse Replay Library</button>
          </div>
          <div class="hint">Or drag-and-drop any .replay.json onto the canvas.</div>
          <label class="slider-row" style="margin-top:8px">
            <div class="slider-head"><span>Timeline Scrubber</span><span id="replay-tick-val" class="slider-val">0 / 0</span></div>
            <input type="range" id="replay-scrubber" min="0" max="0" step="1" value="0" />
          </label>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-replay-prev">-1 Tick</button>
            <button id="btn-replay-play">Play</button>
            <button id="btn-replay-next">+1 Tick</button>
          </div>
          <div class="btn-row" style="margin-top:6px" id="replay-speed-btns">
            <button data-rspeed="0.1">0.1x</button>
            <button data-rspeed="0.25">0.25x</button>
            <button data-rspeed="0.5">0.5x</button>
            <button data-rspeed="1" class="active">1.0x</button>
            <button data-rspeed="2">2.0x</button>
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-replay-record">Record Video</button>
          </div>
        </div>

        <div class="section" id="posture-controls-sec" style="display:none">
          <div class="section-title">Posture &amp; Corps-à-Corps</div>
          <div class="btn-row" id="posture-dummy-btns">
            <button data-pdummy="stationary" class="active">Stationary Dummy</button>
            <button data-pdummy="advancing">Advancing Dummy</button>
            <button data-pdummy="solo">Solo Balance</button>
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-wild-swing">Wild Swing Demo</button>
            <button id="btn-center-posture">Center Aim (C)</button>
          </div>
        </div>

        <div class="section" id="blade-controls-sec" style="display:none">
          <div class="section-title">Blade &amp; Target Test</div>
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

        <div class="section">
          <div class="section-title">Guard Lines &amp; Forms</div>
          <div class="btn-row" id="line-btns">
            <button data-line="${GUARD_LINE.PRIME}">1 Prime</button>
            <button data-line="${GUARD_LINE.SECONDE}">2 Seconde</button>
            <button data-line="${GUARD_LINE.TIERCE}">3 Tierce</button>
            <button data-line="${GUARD_LINE.QUARTE}">4 Quarte</button>
            <button data-line="${GUARD_LINE.QUINTE}">5 Quinte</button>
            <button data-line="${GUARD_LINE.SIXTE}" class="active">6 Sixte</button>
            <button data-line="${GUARD_LINE.SEPTIME}">7 Septime</button>
            <button data-line="${GUARD_LINE.OCTAVE}">8 Octave</button>
          </div>
          <div class="btn-row" style="margin-top:6px" id="stance-btns">
            <button data-stance="${STANCE_DEPTH.HIGH}" title="Upright stance: fastest stamina recovery, slower footwork">High</button>
            <button data-stance="${STANCE_DEPTH.STANDARD}" class="active" title="Balanced en-garde stance">Std</button>
            <button data-stance="${STANCE_DEPTH.DEEP}" title="Deep athletic squat: fastest footwork & direction changes, higher stamina burn">Deep</button>
            <button data-stance="${STANCE_DEPTH.DUCK}" title="Quick parry-riposte duck: ducks torso to shrink target space with exceptional balance & blade control, slower movement than Deep and highest stamina burn">Duck</button>
          </div>
          <div class="hint"><kbd>W</kbd>/<kbd>S</kbd> or <kbd>↑</kbd>/<kbd>↓</kbd> shift stance. Duck: quick parry-riposte crouch (shrinks target &amp; max blade control, not for movement).</div>
          <div class="btn-row" style="margin-top:6px" id="arm-btns">
            <button data-arm="null" class="active">Arm Neutral</button>
            <button data-arm="${ARM.EXTEND}">Extend</button>
            <button data-arm="${ARM.RETRACT}">Retract</button>
          </div>
          <div class="btn-row" style="margin-top:6px">
            <button id="btn-lunge">Lunge</button>
            <button id="btn-recover">Recover</button>
            <button id="btn-leap">Balestra / Leap</button>
          </div>
        </div>

        <div class="section controls-legend">
          <div class="section-title">Controls</div>
          <div><b>Mouse (Locked):</b> Wrist Torque &nbsp;|&nbsp; <kbd>LMB</kbd>/<kbd>RMB</kbd> Extend/Retract</div>
          <div><kbd>D</kbd>/<kbd>A</kbd> or <kbd>→</kbd>/<kbd>←</kbd> Step &nbsp;|&nbsp; <kbd>W</kbd>/<kbd>S</kbd> or <kbd>↑</kbd>/<kbd>↓</kbd> Shift Stance</div>
          <div><kbd>Space</kbd> Lunge &nbsp;|&nbsp; <kbd>Shift</kbd>/<kbd>Q</kbd> Balestra/Leap &nbsp;|&nbsp; <kbd>1</kbd>-<kbd>8</kbd> Lines &nbsp;|&nbsp; <kbd>R</kbd> Reset</div>
        </div>
      </div>

      <div class="panel panel-right">
        <div class="panel-header">
          <h2 id="tuning-title">Blade Physics Tuning</h2>
          <div class="panel-header-actions">
            <label class="toggle-inline">
              <input type="checkbox" id="chk-depth" checked />
              Occlusion
            </label>
            <button id="btn-settings-close" class="panel-close-btn" type="button" title="Close Settings" aria-label="Close Settings">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <line x1="18" y1="6" x2="6" y2="18"></line>
                <line x1="6" y1="6" x2="18" y2="18"></line>
              </svg>
            </button>
          </div>
        </div>
        <div class="section" style="margin-top:0;padding-top:0;border-top:none;margin-bottom:10px">
          <div class="section-title" style="display:flex;justify-content:space-between;align-items:center">
            <span>Render Geometry</span>
            <label class="toggle-inline" style="text-transform:none;letter-spacing:0">
              <input type="checkbox" id="chk-overhead-light" checked />
              Overhead Light
            </label>
          </div>
          <div id="lightsaber-toggle-row" style="display:none;justify-content:flex-end;margin:-2px 0 6px">
            <label class="toggle-inline" style="text-transform:none;letter-spacing:0;color:#ff9e9e">
              <input type="checkbox" id="chk-lightsaber" />
              Lightsaber Mode
            </label>
          </div>
          <div id="lightning-toggle-row" style="display:flex;justify-content:flex-end;gap:12px;margin:-2px 0 6px">
            <label class="toggle-inline" style="text-transform:none;letter-spacing:0;color:#7dd3fc">
              <input type="checkbox" id="chk-lightning" />
              Lightning Trail
            </label>
            <label class="toggle-inline" style="text-transform:none;letter-spacing:0;color:#fb923c">
              <input type="checkbox" id="chk-fire" />
              Fire Trail
            </label>
          </div>
          <div id="pixelart-toggle-row" style="display:none;justify-content:flex-end;margin:-2px 0 6px">
            <label class="toggle-inline" style="text-transform:none;letter-spacing:0;color:#93e5ff">
              <input type="checkbox" id="chk-pixelart" />
              2D Pixel Art
            </label>
          </div>
          <div class="btn-row" id="wire-btns">
            <button data-wire="model3d" class="active">3D Model</button>
            <button data-wire="cel3d">Cel Shaded</button>
            <button data-wire="octaTaper">Octa Taper</button>
            <button data-wire="cylinder12">Cylinder 12</button>
            <button data-wire="hexPrism">Hex Prism</button>
            <button data-wire="doubleRing">Double Ring</button>
          </div>
        </div>
        <div id="blade-sliders" class="sliders"></div>
        <div id="balance-sliders" class="sliders" style="display:none"></div>
        <div id="form-sliders" class="sliders" style="display:none"></div>
        <div class="section" id="fencer-stats-sec">
          <div class="section-title">Fencer Build (Zero-Sum) <span id="stats-budget-val" class="badge" style="float:right">Σ=0.00</span></div>
          <div class="btn-row" id="stats-fencer-btns" style="margin-bottom:4px">
            <button data-sfencer="0" class="active">P1 Stats</button>
            <button data-sfencer="1">P2 Stats</button>
          </div>
          <div class="btn-row" id="stats-preset-btns" style="margin-bottom:6px">
            <button data-spreset="balanced" class="active">Balanced</button>
            <button data-spreset="speedster">Speedster</button>
            <button data-spreset="power">Power</button>
            <button data-spreset="endurance">Flick/End</button>
          </div>
          <div id="stats-sliders" class="sliders"></div>
          <label class="slider-row" style="margin-top:8px">
            <div class="slider-head"><span>Height (v6 Biomech)</span><span id="fencer-height-val" class="slider-val">1.80 m</span></div>
            <input type="range" id="fencer-height-slider" min="1.60" max="2.05" step="0.01" value="1.80" />
          </label>
        </div>
      </div>

      <div id="compact-playback-bar" class="compact-playback-bar" aria-label="Playback Controls">
        <button id="cp-prev" class="cp-btn" type="button" title="Step Back 1 Tick" style="display:none">-1</button>
        <button id="cp-play" class="cp-btn cp-btn-primary" type="button" title="Play / Pause">&#x23f8;</button>
        <button id="cp-next" class="cp-btn" type="button" title="Step Forward 1 Tick">+1</button>
        <button id="cp-reset" class="cp-btn" type="button" title="Restart">&#x21ba;</button>
        <button id="cp-speed" class="cp-btn cp-speed" type="button" title="Cycle Playback Speed">1.0x</button>
        <div id="cp-scrub-wrap" class="cp-scrub-wrap" style="display:none">
          <input type="range" id="cp-scrubber" class="cp-scrubber" min="0" max="0" step="1" value="0" aria-label="Replay Timeline" />
          <span id="cp-time" class="cp-time">0:00 / 0:00</span>
        </div>
      </div>

      <button
        id="btn-settings-toggle"
        class="settings-gear-btn"
        type="button"
        title="Settings"
        aria-label="Toggle Settings"
        aria-expanded="false"
      >
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="3.2"></circle>
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"></path>
        </svg>
      </button>
    `;

    // Hide settings panels by default (allow ?settings=1 to start open)
    const startOpen = new URLSearchParams(window.location.search).get("settings") === "1";
    const gearBtn = container.querySelector("#btn-settings-toggle") as HTMLButtonElement;
    const closeBtn = container.querySelector("#btn-settings-close") as HTMLButtonElement;
    const setSettingsOpen = (open: boolean) => {
      container.classList.toggle("settings-hidden", !open);
      gearBtn.classList.toggle("open", open);
      gearBtn.setAttribute("aria-expanded", String(open));
    };
    setSettingsOpen(startOpen);
    gearBtn.addEventListener("click", () => setSettingsOpen(true));
    closeBtn.addEventListener("click", () => setSettingsOpen(false));

    this.scoreboardBar = container.querySelector("#scoreboard-bar") as HTMLElement;
    this.sbEls = {
      p1Lamp: container.querySelector("#sb-lamp-p1") as HTMLElement,
      p2Lamp: container.querySelector("#sb-lamp-p2") as HTMLElement,
      p1Score: container.querySelector("#sb-score-p1") as HTMLElement,
      p2Score: container.querySelector("#sb-score-p2") as HTMLElement,
      clock: container.querySelector("#sb-clock") as HTMLElement,
      phase: container.querySelector("#sb-phase") as HTMLElement,
    };

    const statsEl = container.querySelector("#hud-stats") as HTMLElement;
    statsEl.innerHTML = `
      <div><span class="k">Phase</span><span class="v accent" data-stat="phase">Fence</span></div>
      <div><span class="k">Right of Way</span><span class="v" data-stat="row">—</span></div>
      <div><span class="k">Form</span><span class="v" data-stat="footwork">-</span></div>
      <div><span class="k">Stance</span><span class="v" data-stat="stance">Standard</span></div>
      <div><span class="k">Leg Stamina</span><span class="v" data-stat="stamina">100%</span></div>
      <div><span class="k">CoM Offset</span><span class="v" data-stat="comOffset">0%</span></div>
      <div><span class="k">Lunge / Parry</span><span class="v" data-stat="balanceMult">100%</span></div>
      <div><span class="k">Corps-à-Corps</span><span class="v mono" data-stat="corpsTimer">0 ms</span></div>
      <div><span class="k">Tip Speed</span><span class="v" data-stat="tipSpeed">0.0 m/s</span></div>
      <div><span class="k">Blade Segments</span><span class="v accent" data-stat="segments">4</span></div>
      <div><span class="k">Tip Bend</span><span class="v" data-stat="tipBend">0.0°</span></div>
      <div style="grid-column:span 2"><span class="k">Last Event</span><span class="v mono" data-stat="contact">None</span></div>
      <div style="grid-column:span 2"><span class="k">Tick / Hash</span><span class="v mono" data-stat="hash">0</span></div>
    `;
    this.statEls = {
      phase: statsEl.querySelector('[data-stat="phase"]') as HTMLElement,
      row: statsEl.querySelector('[data-stat="row"]') as HTMLElement,
      footwork: statsEl.querySelector('[data-stat="footwork"]') as HTMLElement,
      stance: statsEl.querySelector('[data-stat="stance"]') as HTMLElement,
      stamina: statsEl.querySelector('[data-stat="stamina"]') as HTMLElement,
      comOffset: statsEl.querySelector('[data-stat="comOffset"]') as HTMLElement,
      balanceMult: statsEl.querySelector('[data-stat="balanceMult"]') as HTMLElement,
      corpsTimer: statsEl.querySelector('[data-stat="corpsTimer"]') as HTMLElement,
      tipSpeed: statsEl.querySelector('[data-stat="tipSpeed"]') as HTMLElement,
      segments: statsEl.querySelector('[data-stat="segments"]') as HTMLElement,
      tipBend: statsEl.querySelector('[data-stat="tipBend"]') as HTMLElement,
      contact: statsEl.querySelector('[data-stat="contact"]') as HTMLElement,
      hash: statsEl.querySelector('[data-stat="hash"]') as HTMLElement,
    };

    this.pauseBtn = container.querySelector("#btn-pause") as HTMLButtonElement;
    this.refCallout = new RefCalloutOverlay(container);
    this.refCallToggleBtn = container.querySelector("#btn-ref-calls") as HTMLButtonElement;
    this.refCallToggleBtn.addEventListener("click", () => {
      const next = !this.refCallout.isEnabled();
      this.refCallout.setEnabled(next);
      this.refCallToggleBtn.classList.toggle("active", next);
      this.refCallToggleBtn.textContent = next ? "Ref Calls: ON" : "Ref Calls: OFF";
    });
    this.lineButtons = Array.from(container.querySelectorAll<HTMLButtonElement>("#line-btns button"));
    this.stanceButtons = Array.from(container.querySelectorAll<HTMLButtonElement>("#stance-btns button"));
    this.camButtons = Array.from(container.querySelectorAll<HTMLButtonElement>("#cam-btns button"));
    this.lockBadge = container.querySelector("#lock-badge") as HTMLElement;
    this.playgroundControlsSec = container.querySelector("#playground-controls-sec") as HTMLElement;
    this.replayControlsSec = container.querySelector("#replay-controls-sec") as HTMLElement;
    this.postureControlsSec = container.querySelector("#posture-controls-sec") as HTMLElement;
    this.bladeControlsSec = container.querySelector("#blade-controls-sec") as HTMLElement;
    this.replayPlayBtn = container.querySelector("#btn-replay-play") as HTMLButtonElement;
    this.replayRecordBtn = container.querySelector("#btn-replay-record") as HTMLButtonElement;
    this.replayScrub = container.querySelector("#replay-scrubber") as HTMLInputElement;
    this.replayTickLabel = container.querySelector("#replay-tick-val") as HTMLElement;
    this.replayHashBadge = container.querySelector("#replay-hash-badge") as HTMLElement;
    this.compactPlayBtn = container.querySelector("#cp-play") as HTMLButtonElement;
    this.compactPrevBtn = container.querySelector("#cp-prev") as HTMLButtonElement;
    this.compactSpeedBtn = container.querySelector("#cp-speed") as HTMLButtonElement;
    this.compactScrubWrap = container.querySelector("#cp-scrub-wrap") as HTMLElement;
    this.compactScrub = container.querySelector("#cp-scrubber") as HTMLInputElement;
    this.compactTimeLabel = container.querySelector("#cp-time") as HTMLElement;
    this.balanceSlidersHost = container.querySelector("#balance-sliders") as HTMLElement;
    this.bladeSlidersHost = container.querySelector("#blade-sliders") as HTMLElement;
    this.formSlidersHost = container.querySelector("#form-sliders") as HTMLElement;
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
      this.activeMode = mode;
      this.scoreboardBar.style.display = mode === "playground" || mode === "replay" ? "flex" : "none";
      this.playgroundControlsSec.style.display = mode === "playground" ? "" : "none";
      this.replayControlsSec.style.display = mode === "replay" ? "" : "none";
      this.postureControlsSec.style.display = mode === "posture" ? "" : "none";
      this.bladeControlsSec.style.display = mode === "blade" ? "" : "none";
      this.balanceSlidersHost.style.display = mode === "posture" ? "" : "none";
      this.bladeSlidersHost.style.display =
        mode === "blade" || mode === "playground" || mode === "replay" ? "" : "none";
      this.formSlidersHost.style.display = mode === "form" ? "" : "none";
      tuningTitle.textContent =
        mode === "posture"
          ? "Balance & Posture Tuning"
          : mode === "form"
            ? "Form & Footwork Tuning"
            : "Blade Physics Tuning";
      this.syncCompactPlayback();
      cb.onModeChange(mode);
    });

    wireGroup("#replay-speed-btns", (b) => {
      this.replaySpeed = Number(b.dataset.rspeed);
      this.syncCompactPlayback();
      cb.onReplaySpeedChange(this.replaySpeed);
    });
    container.querySelector("#btn-replay-current")?.addEventListener("click", () => cb.onReplayLoadCurrentBout());
    container.querySelector("#btn-replay-library")?.addEventListener("click", () => cb.onOpenTheatre?.());
    const fileInput = container.querySelector("#replay-file-input") as HTMLInputElement;
    container.querySelector("#btn-replay-open")?.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      const f = fileInput.files?.[0];
      if (f) {
        void f.text().then((text) => cb.onReplayFileText(text, f.name));
      }
      fileInput.value = "";
    });
    this.replayScrub.addEventListener("input", () => cb.onReplaySeek(Number(this.replayScrub.value)));
    this.replayPlayBtn.addEventListener("click", () => {
      const playing = cb.onReplayTogglePlay();
      this.setReplayPlaying(playing);
    });
    container.querySelector("#btn-replay-prev")?.addEventListener("click", () => cb.onReplayStepDelta(-1));
    container.querySelector("#btn-replay-next")?.addEventListener("click", () => cb.onReplayStepDelta(1));
    this.replayRecordBtn.addEventListener("click", () => cb.onReplayRecordVideo());

    const pixelArtRow = container.querySelector("#pixelart-toggle-row") as HTMLElement;
    const chkPixelArt = container.querySelector("#chk-pixelart") as HTMLInputElement;
    this.pixelArtRowEl = pixelArtRow;
    this.chkPixelArtEl = chkPixelArt;
    this.wireButtons = Array.from(container.querySelectorAll<HTMLButtonElement>("#wire-btns button"));
    const syncPixelArtVisibility = (style: WireframeStyle) => {
      pixelArtRow.style.display = style === "cel3d" || style === "model3d" ? "flex" : "none";
    };
    syncPixelArtVisibility("model3d");
    wireGroup("#cam-btns", (b) => cb.onCameraChange(b.dataset.cam as CameraMode));
    wireGroup("#wire-btns", (b) => {
      const style = b.dataset.wire as WireframeStyle;
      syncPixelArtVisibility(style);
      cb.onWireframeStyleChange(style);
    });
    wireGroup("#speed-btns", (b) => {
      this.liveSpeed = Number(b.dataset.speed);
      this.syncCompactPlayback();
      cb.onSpeedChange(this.liveSpeed);
    });

    // Wire compact playback bar (visible when settings are closed)
    this.compactPlayBtn.addEventListener("click", () => {
      if (this.activeMode === "replay") {
        const playing = cb.onReplayTogglePlay();
        this.setReplayPlaying(playing);
      } else {
        const paused = cb.onTogglePause();
        this.setPausedState(paused);
      }
    });
    this.compactPrevBtn.addEventListener("click", () => {
      if (this.activeMode === "replay") {
        cb.onReplayStepDelta(-1);
      }
    });
    container.querySelector("#cp-next")?.addEventListener("click", () => {
      if (this.activeMode === "replay") {
        cb.onReplayStepDelta(1);
      } else {
        cb.onStepOneTick();
        this.setPausedState(true);
      }
    });
    container.querySelector("#cp-reset")?.addEventListener("click", () => {
      if (this.activeMode === "replay") {
        cb.onReplaySeek(0);
      } else {
        cb.onReset();
      }
    });
    this.compactSpeedBtn.addEventListener("click", () => {
      if (this.activeMode === "replay") {
        const steps = [0.25, 0.5, 1.0, 2.0];
        const idx = steps.findIndex((s) => Math.abs(s - this.replaySpeed) < 0.01);
        const next = steps[(idx + 1) % steps.length];
        this.replaySpeed = next;
        const btns = Array.from(container.querySelectorAll<HTMLButtonElement>("#replay-speed-btns button"));
        btns.forEach((b) => b.classList.toggle("active", Math.abs(Number(b.dataset.rspeed) - next) < 0.01));
        this.syncCompactPlayback();
        cb.onReplaySpeedChange(next);
      } else {
        const steps = [0.25, 0.5, 1.0];
        const idx = steps.findIndex((s) => Math.abs(s - this.liveSpeed) < 0.01);
        const next = steps[(idx + 1) % steps.length];
        this.liveSpeed = next;
        const btns = Array.from(container.querySelectorAll<HTMLButtonElement>("#speed-btns button"));
        btns.forEach((b) => b.classList.toggle("active", Math.abs(Number(b.dataset.speed) - next) < 0.01));
        this.syncCompactPlayback();
        cb.onSpeedChange(next);
      }
    });
    this.compactScrub.addEventListener("input", () => cb.onReplaySeek(Number(this.compactScrub.value)));
    this.syncCompactPlayback();
    const epeeGripRows = container.querySelector("#epee-grip-rows") as HTMLElement;
    wireGroup("#weapon-btns", (b) => {
      const w = b.dataset.weapon as WeaponMode;
      epeeGripRows.style.display = w === "epee" ? "" : "none";
      cb.onWeaponChange(w);
    });
    wireGroup("#p1-hand-btns", (b) => cb.onHandednessChange(0, b.dataset.hand === "left"));
    wireGroup("#p2-hand-btns", (b) => cb.onHandednessChange(1, b.dataset.hand === "left"));
    wireGroup("#p1-grip-btns", (b) => cb.onFrenchGripChange(0, b.dataset.grip === "french"));
    wireGroup("#p2-grip-btns", (b) => cb.onFrenchGripChange(1, b.dataset.grip === "french"));
    wireGroup("#sparring-btns", (b) => cb.onSparringChange(Number(b.dataset.spar) as SparringOpponent));
    wireGroup("#posture-dummy-btns", (b) => cb.onPostureDummyChange(b.dataset.pdummy as PostureDummyMode));
    wireGroup("#target-mode-btns", (b) => cb.onTargetModeChange(b.dataset.tmode as TargetBladeMode));
    wireGroup("#target-line-btns", (b) => cb.onTargetLineChange(Number(b.dataset.tline)));
    wireGroup("#line-btns", (b) => cb.onSetLine(Number(b.dataset.line)));
    wireGroup("#stance-btns", (b) => cb.onSetStance(Number(b.dataset.stance)));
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
    container.querySelector("#btn-bout-5")?.addEventListener("click", () => cb.onStartBout(5));
    container.querySelector("#btn-bout-15")?.addEventListener("click", () => cb.onStartBout(15));
    container.querySelector("#btn-export-replay")?.addEventListener("click", () => cb.onExportReplay());
    container.querySelector("#btn-center-wrist")?.addEventListener("click", () => cb.onCenterWrist());
    container.querySelector("#btn-center-posture")?.addEventListener("click", () => cb.onCenterWrist());
    container.querySelector("#btn-flick-demo")?.addEventListener("click", () => cb.onFlickDemo());
    container.querySelector("#btn-wild-swing")?.addEventListener("click", () => cb.onWildSwingDemo());
    container.querySelector("#btn-lunge")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.LUNGE));
    container.querySelector("#btn-recover")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.RECOVER));
    container.querySelector("#btn-leap")?.addEventListener("click", () => cb.onTriggerFootwork(FOOTWORK.LEAP));

    const chkDepth = container.querySelector("#chk-depth") as HTMLInputElement;
    chkDepth.addEventListener("change", () => cb.onDepthPrepassToggle(chkDepth.checked));
    const chkOverheadLight = container.querySelector("#chk-overhead-light") as HTMLInputElement;
    const saberRow = container.querySelector("#lightsaber-toggle-row") as HTMLElement;
    const chkLightsaber = container.querySelector("#chk-lightsaber") as HTMLInputElement;
    const chkLightning = container.querySelector("#chk-lightning") as HTMLInputElement;
    const chkFire = container.querySelector("#chk-fire") as HTMLInputElement;
    this.chkOverheadLightEl = chkOverheadLight;
    this.saberRowEl = saberRow;
    this.chkLightsaberEl = chkLightsaber;
    this.chkLightningEl = chkLightning;
    this.chkFireEl = chkFire;
    const params = new URLSearchParams(window.location.search);
    const initLightsOff = params.get("lights") === "0";
    const initSaber = params.get("saber") === "1";
    const initLightning = params.get("lightning") === "1";
    const initFire = params.get("fire") === "1";
    const initPixelArt = params.get("pixel") === "1";
    const initStyle = params.get("style") as WireframeStyle | null;
    if (initStyle) {
      const wireBtns = Array.from(container.querySelectorAll<HTMLButtonElement>("#wire-btns button"));
      const matchBtn = wireBtns.find((b) => b.dataset.wire === initStyle);
      if (matchBtn) {
        wireBtns.forEach((b) => b.classList.toggle("active", b === matchBtn));
        syncPixelArtVisibility(initStyle);
        cb.onWireframeStyleChange(initStyle);
      }
    }
    if (initPixelArt) {
      chkPixelArt.checked = true;
      cb.onPixelArtModeToggle(true);
    }
    chkPixelArt.addEventListener("change", () => cb.onPixelArtModeToggle(chkPixelArt.checked));
    const syncLightsaberVisibility = () => {
      saberRow.style.display = chkOverheadLight.checked ? "none" : "flex";
    };
    if (initLightsOff) {
      chkOverheadLight.checked = false;
      cb.onOverheadLightToggle(false);
    }
    if (initSaber) {
      chkLightsaber.checked = true;
      cb.onLightsaberModeToggle(true);
    }
    if (initLightning) {
      chkLightning.checked = true;
      cb.onLightningTrailToggle?.(true);
    }
    if (initFire) {
      chkFire.checked = true;
      cb.onFireTrailToggle?.(true);
    }
    syncLightsaberVisibility();
    chkOverheadLight.addEventListener("change", () => {
      cb.onOverheadLightToggle(chkOverheadLight.checked);
      syncLightsaberVisibility();
    });
    chkLightsaber.addEventListener("change", () => cb.onLightsaberModeToggle(chkLightsaber.checked));
    chkLightning.addEventListener("change", () => cb.onLightningTrailToggle?.(chkLightning.checked));
    chkFire.addEventListener("change", () => cb.onFireTrailToggle?.(chkFire.checked));

    // Build Balance & Posture Sliders
    this.buildSliders(
      this.balanceSlidersHost,
      [
        { key: "stabilityThreshold", label: "Stability Threshold", min: 0.25, max: 0.85, step: 0.05, unit: "" },
        { key: "swingMomentumGain", label: "Swing Momentum Gain", min: 0.01, max: 0.16, step: 0.005, unit: "" },
        { key: "swingRecoveryRate", label: "Balance Recovery", min: 1.5, max: 10.0, step: 0.5, unit: "/s" },
        { key: "maxPenalty", label: "Max Off-Balance Penalty", min: 0.10, max: 0.65, step: 0.05, unit: "" },
        { key: "corpsACorpsGraceSecs", label: "Corps-à-Corps Grace", min: 0.08, max: 0.50, step: 0.02, unit: "s" },
      ],
      this.balanceTuning,
      () => cb.onBalanceTuningChange({ ...this.balanceTuning }),
    );

    // Structural blade segment count (restarts the bout; 4 = reference physics)
    const segRow = document.createElement("label");
    segRow.className = "slider-row";
    segRow.innerHTML = `
      <div class="slider-head"><span>Blade Segments</span><span class="slider-val" id="blade-seg-val"></span></div>
      <input type="range" id="blade-seg-slider" min="${MIN_BLADE_SEGMENTS}" max="${MAX_BLADE_SEGMENTS}" step="1" />
      <div class="hint">Restarts the bout. 4 = reference physics (epee_v0 / epee_v1 bots). Or use <code>?segments=N</code>.</div>
    `;
    this.bladeSlidersHost.appendChild(segRow);
    this.segmentsInput = segRow.querySelector("#blade-seg-slider") as HTMLInputElement;
    this.segmentsVal = segRow.querySelector("#blade-seg-val") as HTMLElement;
    this.setBladeSegments(initialBladeSegments);
    this.segmentsInput.addEventListener("input", () => {
      this.segmentsVal.textContent = this.segmentsInput.value;
    });
    this.segmentsInput.addEventListener("change", () => {
      cb.onBladeSegmentsChange(Number(this.segmentsInput.value));
    });

    // FIE Blade Firmness Presets (4 tiers per weapon, tuned within FIE Material Rules deflection bounds)
    this.activeWeapon = initialWeapon;
    this.onBladeTuningChangeCb = cb.onBladeTuningChange;
    const firmnessSec = document.createElement("div");
    firmnessSec.className = "slider-row";
    firmnessSec.innerHTML = `
      <div class="slider-head"><span>FIE Blade Firmness</span><span id="firmness-fie-val" class="slider-val">Medium</span></div>
      <div class="btn-row" id="firmness-btns" style="margin-top:4px">
        <button data-firmness="flexible">Flexible</button>
        <button data-firmness="medium" class="active">Medium</button>
        <button data-firmness="firm">Firm</button>
        <button data-firmness="extraFirm">X-Firm</button>
      </div>
    `;
    this.bladeSlidersHost.appendChild(firmnessSec);
    this.firmnessButtons = Array.from(firmnessSec.querySelectorAll<HTMLButtonElement>("#firmness-btns button"));
    for (const btn of this.firmnessButtons) {
      btn.addEventListener("click", () => {
        const id = btn.dataset.firmness as BladeFirmnessId;
        this.applyFirmnessPreset(this.activeWeapon, id, true);
      });
    }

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
        { key: "maxWristPitchUp", label: "Wrist Pitch Up", min: 0.35, max: 1.55, step: 0.05, unit: "rad" },
        { key: "maxWristPitchDown", label: "Wrist Pitch Down", min: 0.25, max: 0.90, step: 0.02, unit: "rad" },
        { key: "maxWristYaw", label: "Wrist Yaw ROM", min: 0.35, max: 1.50, step: 0.05, unit: "rad" },
        {
          key: "restArcCm",
          label: initialWeapon === "sabre" ? "Blade Resting Arc (-1..+1 cm)" : "Blade Resting Arc (0..1 cm)",
          min: initialWeapon === "sabre" ? -1.0 : 0.0,
          max: 1.0,
          step: 0.05,
          unit: "cm",
        },
      ],
      this.bladeTuning,
      () => {
        this.clearFirmnessHighlight();
        cb.onBladeTuningChange({ ...this.bladeTuning });
      },
      this.bladeSliderEls,
    );
    this.applyFirmnessPreset(initialWeapon, "medium", false);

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

    // Build Zero-Sum 6-Stat Fencer Customization Sliders
    const statDefs: Array<{ label: string; weight: number; fmt: (v: number) => string }> = [
      { label: "Blade Torque (w1.2)", weight: 1.2, fmt: (v) => `${(1 + 0.2 * v).toFixed(2)}×` },
      { label: "Whip Force (w1.0)", weight: 1.0, fmt: (v) => `${(1 + 0.25 * v).toFixed(2)}×` },
      { label: "Move Speed (w1.3)", weight: 1.3, fmt: (v) => `${(1 + 0.16 * v).toFixed(2)}×` },
      { label: "Dir Change (w1.0)", weight: 1.0, fmt: (v) => `${(1 + 0.25 * v).toFixed(2)}×` },
      { label: "Stamina Burn (w0.8)", weight: 0.8, fmt: (v) => `${(1 - 0.25 * v).toFixed(2)}×` },
      { label: "Stamina Regen (w0.7)", weight: 0.7, fmt: (v) => `${(1 + 0.28 * v).toFixed(2)}×` },
    ];
    const statPresets: Record<string, number[]> = {
      balanced: [0, 0, 0, 0, 0, 0],
      speedster: [-0.55, -0.35, 0.85, 0.65, -0.45, -0.55],
      power: [0.95, 0.45, -0.55, -0.45, -0.25, -0.35],
      endurance: [-0.55, 0.75, -0.35, -0.20, 0.75, 0.75],
    };
    const fencerStatsState: [number[], number[]] = [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
    ];
    let activeStatFencer: 0 | 1 = 0;
    const statsHost = container.querySelector("#stats-sliders") as HTMLElement;
    const statsEls: Array<{ input: HTMLInputElement; valSpan: HTMLElement }> = [];
    const syncStatSliders = (vals: number[]) => {
      for (let i = 0; i < 6; i++) {
        statsEls[i].input.value = vals[i].toFixed(3);
        statsEls[i].valSpan.textContent = statDefs[i].fmt(vals[i]);
      }
    };
    for (let i = 0; i < 6; i++) {
      const def = statDefs[i];
      const row = document.createElement("label");
      row.className = "slider-row";
      const labelSpan = document.createElement("span");
      labelSpan.textContent = def.label;
      const valSpan = document.createElement("span");
      valSpan.className = "slider-val";
      valSpan.textContent = def.fmt(0);
      const input = document.createElement("input");
      input.type = "range";
      input.min = "-1";
      input.max = "1";
      input.step = "0.05";
      input.value = "0";
      input.addEventListener("input", () => {
        const next = [...fencerStatsState[activeStatFencer]];
        next[i] = Number(input.value);
        const norm = cb.onFencerStatsChange(activeStatFencer, next);
        fencerStatsState[activeStatFencer] = norm;
        syncStatSliders(norm);
        container.querySelectorAll("#stats-preset-btns button").forEach((b) => b.classList.remove("active"));
      });
      const head = document.createElement("div");
      head.className = "slider-head";
      head.appendChild(labelSpan);
      head.appendChild(valSpan);
      row.appendChild(head);
      row.appendChild(input);
      statsHost.appendChild(row);
      statsEls.push({ input, valSpan });
    }
    const fencerHeightsState: [number, number] = [1.80, 1.80];
    const heightSlider = container.querySelector("#fencer-height-slider") as HTMLInputElement;
    const heightValSpan = container.querySelector("#fencer-height-val") as HTMLElement;
    const p1HeightSlider = container.querySelector("#p1-height-slider") as HTMLInputElement;
    const p1HeightVal = container.querySelector("#p1-height-val") as HTMLElement;
    const p2HeightSlider = container.querySelector("#p2-height-slider") as HTMLInputElement;
    const p2HeightVal = container.querySelector("#p2-height-val") as HTMLElement;
    const heightPresetBtns = Array.from(container.querySelectorAll<HTMLButtonElement>("#height-preset-btns button"));
    const syncAllHeightUis = () => {
      const [h0, h1] = fencerHeightsState;
      p1HeightSlider.value = h0.toFixed(2);
      p1HeightVal.textContent = `${h0.toFixed(2)} m`;
      p2HeightSlider.value = h1.toFixed(2);
      p2HeightVal.textContent = `${h1.toFixed(2)} m`;
      const activeH = fencerHeightsState[activeStatFencer];
      heightSlider.value = activeH.toFixed(2);
      heightValSpan.textContent = `${activeH.toFixed(2)} m`;
      for (const b of heightPresetBtns) {
        const [ph0, ph1] = (b.dataset.hpreset ?? "").split(",").map(Number);
        b.classList.toggle("active", Math.abs(ph0 - h0) < 0.005 && Math.abs(ph1 - h1) < 0.005);
      }
    };
    const applyHeight = (idx: 0 | 1, h: number) => {
      const applied = cb.onFencerHeightChange ? cb.onFencerHeightChange(idx, h) : h;
      fencerHeightsState[idx] = applied;
      syncAllHeightUis();
    };
    heightSlider.addEventListener("input", () => applyHeight(activeStatFencer, Number(heightSlider.value)));
    p1HeightSlider.addEventListener("input", () => applyHeight(0, Number(p1HeightSlider.value)));
    p2HeightSlider.addEventListener("input", () => applyHeight(1, Number(p2HeightSlider.value)));
    for (const b of heightPresetBtns) {
      b.addEventListener("click", () => {
        const [ph0, ph1] = (b.dataset.hpreset ?? "1.80,1.80").split(",").map(Number);
        applyHeight(0, ph0);
        applyHeight(1, ph1);
      });
    }
    wireGroup("#stats-fencer-btns", (b) => {
      activeStatFencer = (Number(b.dataset.sfencer) === 1 ? 1 : 0) as 0 | 1;
      syncStatSliders(fencerStatsState[activeStatFencer]);
      syncAllHeightUis();
    });
    wireGroup("#stats-preset-btns", (b) => {
      const preset = statPresets[b.dataset.spreset ?? "balanced"] ?? statPresets.balanced;
      const norm = cb.onFencerStatsChange(activeStatFencer, preset);
      fencerStatsState[activeStatFencer] = norm;
      syncStatSliders(norm);
    });
  }

  private buildSliders<T extends object>(
    host: HTMLElement,
    defs: Array<{ key: keyof T; label: string; min: number; max: number; step: number; unit: string }>,
    target: T,
    onChange: () => void,
    registry?: Map<keyof T, { input: HTMLInputElement; valSpan: HTMLElement; labelSpan: HTMLElement; decimals: number; unit: string }>,
  ): void {
    for (const def of defs) {
      const decimals = def.step < 0.001 ? 4 : def.step < 0.01 ? 3 : 2;
      const row = document.createElement("label");
      row.className = "slider-row";
      const labelSpan = document.createElement("span");
      labelSpan.textContent = def.label;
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

      if (registry) {
        registry.set(def.key, { input, valSpan, labelSpan, decimals, unit: def.unit });
      }

      const header = document.createElement("div");
      header.className = "slider-head";
      header.appendChild(labelSpan);
      header.appendChild(valSpan);
      row.appendChild(header);
      row.appendChild(input);
      host.appendChild(row);
    }
  }

  private clearFirmnessHighlight(): void {
    this.activeFirmness = null;
    for (const btn of this.firmnessButtons) {
      btn.classList.remove("active");
    }
    const badge = this.bladeSlidersHost.querySelector("#firmness-fie-val");
    if (badge) badge.textContent = "Custom";
  }

  public applyFirmnessPreset(weapon: WeaponMode, presetId: BladeFirmnessId, emit: boolean): void {
    const presets = FIE_BLADE_FIRMNESS_PRESETS[weapon];
    const preset = presets.find((p) => p.id === presetId) ?? presets[1];
    this.activeFirmness = preset.id;

    const keys: Array<"forteStiffness" | "foibleStiffnessRatio" | "bladeDamping" | "whipCoupling"> = [
      "forteStiffness",
      "foibleStiffnessRatio",
      "bladeDamping",
      "whipCoupling",
    ];
    for (const k of keys) {
      this.bladeTuning[k] = preset[k];
      const entry = this.bladeSliderEls.get(k);
      if (entry) {
        entry.input.value = String(preset[k]);
        entry.valSpan.textContent = `${preset[k].toFixed(entry.decimals)}${entry.unit ? " " + entry.unit : ""}`;
      }
    }

    for (const btn of this.firmnessButtons) {
      const p = presets.find((x) => x.id === btn.dataset.firmness);
      btn.classList.toggle("active", btn.dataset.firmness === preset.id);
      if (p) {
        btn.title = `${weapon.toUpperCase()} ${p.label} (~${p.fieDeflectionCm.toFixed(1)} cm FIE 200g flex): Forte ${p.forteStiffness}, Foible ${p.foibleStiffnessRatio}x, Damp ${p.bladeDamping}, Whip ${p.whipCoupling}x`;
      }
    }
    const badge = this.bladeSlidersHost.querySelector("#firmness-fie-val");
    if (badge) badge.textContent = `${preset.label} (~${preset.fieDeflectionCm.toFixed(1)} cm)`;

    if (emit) {
      this.onBladeTuningChangeCb({ ...this.bladeTuning });
    }
  }

  /** Syncs the Wrist ROM, Resting Arc, and FIE Blade Firmness sliders to the active weapon. */
  public syncWeaponRom(weapon: WeaponMode): void {
    this.activeWeapon = weapon;
    const rom = weaponRomDefaults(weapon);
    const keys: Array<keyof typeof rom> = ["maxWristPitchUp", "maxWristPitchDown", "maxWristYaw"];
    for (const k of keys) {
      this.bladeTuning[k] = rom[k];
      const entry = this.bladeSliderEls.get(k);
      if (entry) {
        entry.input.value = String(rom[k]);
        entry.valSpan.textContent = `${rom[k].toFixed(entry.decimals)}${entry.unit ? " " + entry.unit : ""}`;
      }
    }
    const arcEntry = this.bladeSliderEls.get("restArcCm");
    if (arcEntry) {
      const minArc = weapon === "sabre" ? -1.0 : 0.0;
      arcEntry.labelSpan.textContent =
        weapon === "sabre" ? "Blade Resting Arc (-1..+1 cm)" : "Blade Resting Arc (0..1 cm)";
      arcEntry.input.min = String(minArc);
      arcEntry.input.max = "1.0";
      const clampedArc = Math.max(minArc, Math.min(1.0, this.bladeTuning.restArcCm));
      this.bladeTuning.restArcCm = clampedArc;
      arcEntry.input.value = String(clampedArc);
      arcEntry.valSpan.textContent = `${clampedArc.toFixed(arcEntry.decimals)} cm`;
    }
    this.applyFirmnessPreset(weapon, this.activeFirmness ?? "medium", false);
  }

  public getBladeTuning(): BladeTuning {
    return { ...this.bladeTuning };
  }

  public getBladeRestArc(): number {
    return this.bladeTuning.restArcCm;
  }

  /** Syncs the Blade Segments slider without firing the change callback. */
  public setBladeSegments(segments: number): void {
    this.segmentsInput.value = String(segments);
    this.segmentsVal.textContent = String(segments);
  }

  private formatTickTime(tick: number): string {
    const secs = Math.max(0, Math.floor(tick / 60));
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  private syncCompactPlayback(): void {
    const isReplay = this.activeMode === "replay";
    this.compactPrevBtn.style.display = isReplay ? "" : "none";
    this.compactScrubWrap.style.display = isReplay && this.replayLoaded ? "flex" : "none";
    const isPlaying = isReplay ? this.replayPlaying : !this.livePaused;
    this.compactPlayBtn.innerHTML = isPlaying ? "&#x23f8;" : "&#x25b6;";
    this.compactPlayBtn.title = isPlaying ? "Pause" : "Play";
    const spd = isReplay ? this.replaySpeed : this.liveSpeed;
    this.compactSpeedBtn.textContent = `${spd % 1 === 0 ? spd.toFixed(1) : spd}x`;
  }

  public setPausedState(paused: boolean): void {
    this.livePaused = paused;
    this.pauseBtn.textContent = paused ? "Resume" : "Pause";
    this.syncCompactPlayback();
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

  public setActiveStance(stance: number): void {
    for (const btn of this.stanceButtons) {
      btn.classList.toggle("active", Number(btn.dataset.stance) === stance);
    }
  }

  public setActiveCamera(mode: CameraMode): void {
    for (const btn of this.camButtons) {
      btn.classList.toggle("active", btn.dataset.cam === mode);
    }
  }

  public setReplayLoaded(summary: ReplayLoadSummary): void {
    this.replayLoaded = true;
    this.replayScrub.max = String(summary.totalTicks);
    this.replayScrub.value = "0";
    this.replayTickLabel.textContent = `0 / ${summary.totalTicks}`;
    this.compactScrub.max = String(summary.totalTicks);
    this.compactScrub.value = "0";
    this.compactTimeLabel.textContent = `0:00 / ${this.formatTickTime(summary.totalTicks)}`;
    const segTag = summary.bladeSegments !== DEFAULT_BLADE_SEGMENTS ? ` • ${summary.bladeSegments} SEG` : "";
    this.replayHashBadge.textContent = (summary.hashVerified ? "HASH VERIFIED" : "HASH MISMATCH") + segTag;
    this.replayHashBadge.style.color = summary.hashVerified ? "#4dffb8" : "#ff6e66";
    this.setReplayPlaying(true);
  }

  public setReplayTick(tick: number, total: number): void {
    this.replayScrub.value = String(tick);
    this.replayTickLabel.textContent = `${tick} / ${total}`;
    this.compactScrub.max = String(total);
    this.compactScrub.value = String(tick);
    this.compactTimeLabel.textContent = `${this.formatTickTime(tick)} / ${this.formatTickTime(total)}`;
  }

  public setReplayPlaying(playing: boolean): void {
    this.replayPlaying = playing;
    this.replayPlayBtn.textContent = playing ? "Pause" : "Play";
    this.syncCompactPlayback();
  }

  public setReplayRecording(recording: boolean): void {
    this.replayRecordBtn.textContent = recording ? "Stop Recording..." : "Record Video";
    this.replayRecordBtn.classList.toggle("active", recording);
  }

  public isRefCalloutHolding(): boolean {
    return this.refCallout.isHolding();
  }

  public isRefCalloutActive(): boolean {
    return this.refCallout.isActive();
  }

  public getRefPauseAtTick(): number | null {
    return this.refCallout.getPauseAtTick();
  }

  public consumePendingTouchReplay(): TouchReplayWindow | null {
    return this.refCallout.consumePendingTouchReplay();
  }

  public clearPendingTouchReplay(): void {
    this.refCallout.clearPendingTouchReplay();
  }

  public activateModeTab(mode: SandboxMode): void {
    const btn = document.querySelector<HTMLButtonElement>(`#mode-btns button[data-mode="${mode}"]`);
    btn?.click();
  }

  public syncVisualSettings(s: {
    style: WireframeStyle;
    pixelArt: boolean;
    overheadLight: boolean;
    lightsaber: boolean;
    lightningTrail?: boolean;
    fireTrail?: boolean;
  }): void {
    for (const btn of this.wireButtons) {
      btn.classList.toggle("active", btn.dataset.wire === s.style);
    }
    this.pixelArtRowEl.style.display = s.style === "cel3d" || s.style === "model3d" ? "flex" : "none";
    this.chkPixelArtEl.checked = s.pixelArt;
    this.chkOverheadLightEl.checked = s.overheadLight;
    this.saberRowEl.style.display = s.overheadLight ? "none" : "flex";
    this.chkLightsaberEl.checked = s.lightsaber;
    if (s.lightningTrail !== undefined) {
      this.chkLightningEl.checked = s.lightningTrail;
    }
    if (s.fireTrail !== undefined) {
      this.chkFireEl.checked = s.fireTrail;
    }
  }

  public updateHud(snap: HudSnapshot, skipRefCallout = false): void {
    // Olympic broadcast bottom-center scoreboard (Left = Red, Right = Green, Off-Target = White)
    this.sbEls.p1Score.textContent = String(snap.p1Score);
    this.sbEls.p2Score.textContent = String(snap.p2Score);
    this.sbEls.p1Lamp.classList.toggle("lit-p1", snap.p1Light);
    this.sbEls.p1Lamp.classList.toggle("lit-off", !snap.p1Light && snap.p1OffTarget);
    this.sbEls.p2Lamp.classList.toggle("lit-p2", snap.p2Light);
    this.sbEls.p2Lamp.classList.toggle("lit-off", !snap.p2Light && snap.p2OffTarget);
    this.sbEls.p1Lamp.closest(".sb-plate")?.classList.toggle("touch-active", snap.p1Light || snap.p1OffTarget);
    this.sbEls.p2Lamp.closest(".sb-plate")?.classList.toggle("touch-active", snap.p2Light || snap.p2OffTarget);

    const totalSec = Math.max(0, Math.ceil(snap.boutClockSecs));
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    this.sbEls.clock.textContent = `${mins}:${String(secs).padStart(2, "0")}`;
    const hasRow = snap.weapon === "foil" || snap.weapon === "sabre";
    const weaponTag = snap.weapon === "foil" ? "FOIL" : snap.weapon === "sabre" ? "SABRE" : "ÉPÉE";
    this.sbEls.phase.textContent = weaponTag;

    // Update sequential Bangers referee RoW callout overlay
    if (!skipRefCallout) {
      this.refCallout.update(snap);
    }

    // Side telemetry
    this.statEls.phase.textContent = snap.matchPhase;
    this.statEls.phase.style.color =
      snap.matchPhase.startsWith("HALT") ||
      snap.matchPhase.includes("TOUCH") ||
      snap.matchPhase.startsWith("OFF-TARGET") ||
      snap.matchPhase.startsWith("SIMULTANEOUS")
        ? "#ffcf5c"
        : "#5ee7f6";
    if (hasRow) {
      this.statEls.row.textContent =
        snap.rowOwner === 0
          ? `P1 (${snap.rowReason})`
          : snap.rowOwner === 1
            ? `P2 (${snap.rowReason})`
            : snap.rowReason;
      this.statEls.row.style.color =
        snap.rowOwner === 0 ? "#ff6b6b" : snap.rowOwner === 1 ? "#36f59f" : "#9cb2cc";
    } else {
      this.statEls.row.textContent = "N/A (Épée)";
      this.statEls.row.style.color = "#6c7f99";
    }
    this.statEls.footwork.textContent = snap.p1Footwork;
    this.statEls.stance.textContent = snap.p1Stance;
    const stamPct = Math.round(snap.p1Stamina * 100);
    this.statEls.stamina.textContent = `${stamPct}%`;
    this.statEls.stamina.style.color =
      snap.p1Stamina < 0.35 ? "#ff7666" : snap.p1Stamina < 0.65 ? "#ffcf5c" : "#4dffb8";
    this.statEls.comOffset.textContent = `${(snap.p1ComOffset * 100).toFixed(0)}%`;
    this.statEls.comOffset.style.color =
      snap.p1ComOffset > 0.85 ? "#ff7666" : snap.p1ComOffset > 0.55 ? "#ffcf5c" : "#4dffb8";
    this.statEls.balanceMult.textContent = `${(snap.p1LungeMult * 100).toFixed(0)}%`;
    this.statEls.corpsTimer.textContent = snap.inCorpsACorps
      ? `${snap.corpsACorpsMs.toFixed(0)} ms`
      : "0 ms";
    this.statEls.corpsTimer.style.color = snap.inCorpsACorps ? "#ffcf5c" : "#e6eef8";
    this.statEls.tipSpeed.textContent = `${snap.p1TipSpeed.toFixed(1)} m/s`;
    this.statEls.segments.textContent =
      snap.bladeSegments === DEFAULT_BLADE_SEGMENTS ? "4 (ref)" : String(snap.bladeSegments);
    this.statEls.segments.style.color = snap.bladeSegments === DEFAULT_BLADE_SEGMENTS ? "" : "#ffcf5c";
    this.statEls.tipBend.textContent = `${snap.p1TotalBendDeg.toFixed(1)}°`;
    if (snap.lastContact) {
      const c = snap.lastContact;
      if (c.kind === "Corps-a-Corps Halt") {
        this.statEls.contact.textContent = `HALT Corps-à-Corps (tick ${c.tick})`;
      } else if (c.kind === "Tip Hit") {
        const who = c.p1U > 0.5 ? "P1 Tip Hit" : "P2 Tip Hit";
        this.statEls.contact.textContent = `${who} (tick ${c.tick})`;
      } else {
        const p1Zone = c.p1U < 0.35 ? "Forte" : c.p1U > 0.65 ? "Foible" : "Mid";
        const p2Zone = c.p2U < 0.35 ? "Forte" : c.p2U > 0.65 ? "Foible" : "Mid";
        this.statEls.contact.textContent = `${c.kind} (${p1Zone} ${(c.p1U * 100).toFixed(0)}% vs ${p2Zone} ${(c.p2U * 100).toFixed(0)}%)`;
      }
    } else {
      this.statEls.contact.textContent = "None";
    }
    this.statEls.hash.textContent = `${snap.tick} | ${snap.stateHash.slice(0, 8)}`;
  }
}
