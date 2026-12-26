/**
 * Pre-Bout Lobby & Live Gamepad Setup Screen (shown outside `?theatre` mode).
 *
 * Replaces the cluttered sandbox settings sidebar before bouts begin so players can:
 * 1. Pick weapon & bout format (5-Touch Pool / 15-Touch DE / Free Practice)
 * 2. Pick their P1 fencer stat archetype (plus height, handedness, grip, firmness)
 * 3. Pick their P2 opponent: Idle, Reactive, Aggressive, current v7 bots, or choice prior-gen bots
 * 4. Connect, test, and configure their gamepad (auto-mirroring for left-handed, haptics, aim curve)
 */

import type {
  AimCurveMode,
  ControllerOrientation,
  GamepadLiveState,
  WeaponMode,
} from "../input/gamepad";
import type { CameraMode } from "../renderer/camera";
import { SHOE_COLORWAYS, type ShoeColorwayId } from "../renderer/shoeColorways";
import type { FencerGender, WireframeStyle } from "../renderer/wireframePipeline";
import type { BladeFirmnessId } from "./formSandbox";
import type { PlayerProfile } from "./playerProfile";

export interface LobbyVisualSettings {
  style: WireframeStyle;
  fencerGender: FencerGender;
  fencerGenders: [FencerGender, FencerGender];
  pixelArt: boolean;
  overheadLight: boolean;
  lightsaber: boolean;
  lightningTrail: boolean;
  fireTrail: boolean;
}

export interface FencerArchetypePreset {
  id: string;
  weapon: WeaponMode | "all";
  name: string;
  subtitle: string;
  heightM: number;
  leftHanded: boolean;
  frenchGrip: boolean;
  firmness: BladeFirmnessId;
  /** Zero-sum normalized 6-stat vector: [torque, whip, speed, dirSpeed, stamEff, stamRegen] */
  stats: [number, number, number, number, number, number];
}

export interface OpponentOption {
  id: string;
  kind: "builtin" | "neural";
  weapon: WeaponMode | "all";
  gen: "WASM" | "v14.2" | "v14.1" | "v14.0" | "v13.3" | "v13.2" | "v13.1" | "v12.4" | "v12.3" | "v12.2" | "v12.1" | "v12" | "v11.4" | "v11.3" | "v11.2" | "v11.1" | "v10.1" | "v10.2" | "v10.3" | "v7" | "v6.1" | "v5.2" | "v4.5";
  label: string;
  tag: string;
  sparringMode?: number; // 0 = Idle, 1 = Reactive/Guard, 2 = Aggressive
}

export interface BoutSetupSelection {
  weapon: WeaponMode;
  scoreLimit: number;
  boutDurationSecs: number;
  cameraMode: CameraMode;
  p1ArchetypeId: string;
  p1HeightM: number;
  p1LeftHanded: boolean;
  p1FrenchGrip: boolean;
  p1Firmness: BladeFirmnessId;
  p1Stats: [number, number, number, number, number, number];
  p1ShoeColorway: ShoeColorwayId;
  p1WhiteMask: boolean;
  opponent: OpponentOption;
}

export interface BoutLobbyCallbacks {
  onPreviewChange: (setup: BoutSetupSelection) => void;
  onStartBout: (setup: BoutSetupSelection) => Promise<void> | void;
  onCameraChange: (mode: CameraMode) => void;
  onStyleChange: (style: WireframeStyle) => void;
  onGenderChange: (idx: 0 | 1, gender: FencerGender) => void;
  onPixelArtChange: (enabled: boolean) => void;
  onOverheadLightChange: (enabled: boolean) => void;
  onLightsaberChange: (enabled: boolean) => void;
  onLightningTrailChange?: (enabled: boolean) => void;
  onFireTrailChange?: (enabled: boolean) => void;
  onOrientationChange: (orientation: ControllerOrientation) => void;
  onHapticsChange: (enabled: boolean) => void;
  onAimAssistChange: (enabled: boolean) => void;
  onParryAssistChange: (enabled: boolean) => void;
  onCurveChange: (mode: AimCurveMode) => void;
  onTestRumble: () => void;
  onToggleSandboxPanel: () => void;
  onBackHome?: () => void;
  onOpenBuilder?: () => void;
}

export const ARCHETYPE_PRESETS: readonly FencerArchetypePreset[] = [
  // Shared neutral baseline
  {
    id: "balanced",
    weapon: "all",
    name: "Balanced Olympic",
    subtitle: "All-around reference · 1.80 m",
    heightM: 1.80,
    leftHanded: false,
    frenchGrip: false,
    firmness: "medium",
    stats: [0, 0, 0, 0, 0, 0],
  },
  // Épée
  {
    id: "epee_hand_sniper",
    weapon: "epee",
    name: "Hand Sniper",
    subtitle: "Kano · French Grip · Extra Firm",
    heightM: 1.73,
    leftHanded: false,
    frenchGrip: true,
    firmness: "extraFirm",
    stats: [0.337, -0.831, 0.003, 0.169, 0.169, 0.169],
  },
  {
    id: "epee_prise_de_fer",
    weapon: "epee",
    name: "Prise de Fer",
    subtitle: "Heavy Bind Power · Tall 1.96 m",
    heightM: 1.96,
    leftHanded: false,
    frenchGrip: false,
    firmness: "extraFirm",
    stats: [0.968, -0.86, -0.035, -0.36, 0.145, -0.019],
  },
  {
    id: "epee_foot_touch",
    weapon: "epee",
    name: "Foot Touch",
    subtitle: "Agile Tempo & Reversals · 1.79 m",
    heightM: 1.79,
    leftHanded: false,
    frenchGrip: false,
    firmness: "firm",
    stats: [-0.189, -0.519, 0.309, 0.481, -0.015, -0.18],
  },
  {
    id: "epee_fleche_flicker",
    weapon: "epee",
    name: "Flèche Flicker",
    subtitle: "Explosive Speed & Whip · 1.80 m",
    heightM: 1.80,
    leftHanded: false,
    frenchGrip: false,
    firmness: "flexible",
    stats: [-0.359, 0.312, 0.306, -0.021, -0.017, -0.348],
  },
  // Foil
  {
    id: "foil_point_control",
    weapon: "foil",
    name: "Point Control",
    subtitle: "Crisp Precision & Torque · 1.74 m",
    heightM: 1.74,
    leftHanded: false,
    frenchGrip: false,
    firmness: "extraFirm",
    stats: [0.503, -0.831, -0.163, 0.169, 0.335, 0.002],
  },
  {
    id: "foil_dynamic_flicker",
    weapon: "foil",
    name: "Dynamic Flicker",
    subtitle: "Tall Whip Flicks · 1.93 m",
    heightM: 1.93,
    leftHanded: false,
    frenchGrip: false,
    firmness: "flexible",
    stats: [-0.321, 0.177, 0.014, 0.177, 0.009, 0.007],
  },
  {
    id: "foil_in_fighter",
    weapon: "foil",
    name: "In-Fighter",
    subtitle: "Compact Quick Reversals · 1.66 m",
    heightM: 1.66,
    leftHanded: false,
    frenchGrip: false,
    firmness: "flexible",
    stats: [-0.289, 0.204, -0.452, 0.537, 0.363, -0.141],
  },
  {
    id: "foil_absence_baiter",
    weapon: "foil",
    name: "Absence Baiter",
    subtitle: "Long-Range Distance Trap · 1.94 m",
    heightM: 1.94,
    leftHanded: false,
    frenchGrip: false,
    firmness: "firm",
    stats: [0.003, -0.664, 0.17, 0.169, 0.335, 0.002],
  },
  // Sabre
  {
    id: "sabre_off_the_line",
    weapon: "sabre",
    name: "Off The Line",
    subtitle: "Max Box Speed · 1.92 m",
    heightM: 1.92,
    leftHanded: false,
    frenchGrip: false,
    firmness: "flexible",
    stats: [-0.548, -0.207, 0.781, 0.127, -0.032, -0.361],
  },
  {
    id: "sabre_pull_short",
    weapon: "sabre",
    name: "Pull Short",
    subtitle: "Elite Reversals & Traps · 1.80 m",
    heightM: 1.80,
    leftHanded: false,
    frenchGrip: false,
    firmness: "firm",
    stats: [-0.038, -0.532, 0.292, 0.468, -0.026, -0.356],
  },
  {
    id: "sabre_box_parry",
    weapon: "sabre",
    name: "Box Parry",
    subtitle: "Heavy Quinte & Riposte · 1.86 m",
    heightM: 1.86,
    leftHanded: false,
    frenchGrip: false,
    firmness: "extraFirm",
    stats: [0.667, -0.333, -0.5, 0.167, 0.167, -0.167],
  },
  {
    id: "sabre_sky_hook",
    weapon: "sabre",
    name: "Sky Hook",
    subtitle: "Max Whip Overhead Cuts · 1.83 m",
    heightM: 1.83,
    leftHanded: false,
    frenchGrip: false,
    firmness: "flexible",
    stats: [-0.34, 0.661, -0.007, -0.005, -0.004, -0.337],
  },
];

export const BUILTIN_OPPONENTS: readonly OpponentOption[] = [
  {
    id: "builtin:idle",
    kind: "builtin",
    weapon: "all",
    gen: "WASM",
    label: "Idle Bot",
    tag: "En-garde target · Drills & momentum practice",
    sparringMode: 0,
  },
  {
    id: "builtin:aggressive",
    kind: "builtin",
    weapon: "all",
    gen: "WASM",
    label: "Aggressive Bot",
    tag: "Constant pressure, lunges & tempo attacks",
    sparringMode: 2,
  },
];

const LINE_NAMES = ["Quarte (4)", "Sixte (6)", "Septime (7)", "Octave (8)", "Quinte (5)", "Prime (1)", "Seconde (2)", "Tierce (3)"];
const STANCE_NAMES = ["Standard", "Deep", "High", "Duck"];
const STAT_LABELS = ["Torque", "Whip", "Speed", "Reversal", "Stam Eff", "Regen"];

export class BoutLobbyUI {
  private readonly root: HTMLElement;
  private readonly cb: BoutLobbyCallbacks;
  private visible = true;
  private starting = false;

  private weapon: WeaponMode = "epee";
  private scoreLimit = 5;
  private boutDurationSecs = 180;
  private cameraMode: CameraMode = "side";
  private p1ArchetypeId = "balanced";
  private p1HeightM = 1.80;
  private p1LeftHanded = false;
  private p1FrenchGrip = false;
  private p1Firmness: BladeFirmnessId = "medium";
  private p1Stats: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  private p1ShoeColorway: ShoeColorwayId = "classic_white";
  private p1WhiteMask = false;

  private neuralOpponents: OpponentOption[] = [];
  private selectedOpponentId = "builtin:aggressive";

  private orientation: ControllerOrientation = "standard";
  private hapticsEnabled = true;
  private curveMode: AimCurveMode = "balanced";

  // DOM refs
  private archListEl!: HTMLElement;
  private oppListEl!: HTMLElement;
  private heightSliderEl!: HTMLInputElement;
  private heightValEl!: HTMLElement;
  private gripRowEl!: HTMLElement;
  private startBtnEl!: HTMLButtonElement;
  private statusMsgEl!: HTMLElement;
  private gpBannerEl!: HTMLElement;
  private gpDotEl!: HTMLElement;
  private gpMoveFillEl!: HTMLElement;
  private gpLineValEl!: HTMLElement;
  private gpStanceValEl!: HTMLElement;
  private gpRefListEl!: HTMLElement;
  private gpPills: Record<string, HTMLElement> = {};
  private hapticsChkEl!: HTMLInputElement;
  private aimAssistChkEl!: HTMLInputElement;
  private parryAssistChkEl!: HTMLInputElement;
  private parryAssistEnabled = true;
  private pixelChkEl!: HTMLInputElement;
  private lightsChkEl!: HTMLInputElement;
  private saberChkEl!: HTMLInputElement;
  private lightningChkEl!: HTMLInputElement;
  private fireChkEl!: HTMLInputElement;
  private genderSegEl!: HTMLElement;

  constructor(container: HTMLElement, cb: BoutLobbyCallbacks) {
    this.cb = cb;
    this.root = document.createElement("div");
    this.root.id = "bout-lobby-overlay";
    this.root.className = "bout-lobby-overlay";
    this.root.innerHTML = this.buildMarkup();
    container.appendChild(this.root);

    this.bindDom();
    this.renderArchetypes();
    this.renderOpponents();
    this.renderControlReference(false);
    void this.fetchNeuralCatalog();
  }

  private buildMarkup(): string {
    return `
      <div class="bout-lobby-card">
        <div class="bout-lobby-header">
          <div class="bout-lobby-brand">
            <span class="bout-lobby-kicker">BOUT SETUP</span>
            <h2>CHOOSE YOUR FENCER &amp; OPPONENT</h2>
          </div>
          <div class="bout-lobby-top-controls">
            <div class="lobby-ctrl-group">
              <span class="lobby-ctrl-label">Weapon</span>
              <div class="lobby-seg" id="lobby-weapon-seg">
                <button type="button" data-weapon="epee" class="active" title="Épée: Full-body target, no Right-of-Way, double touches count">Épée</button>
                <button type="button" data-weapon="foil" title="Foil: Torso target only, Right-of-Way rules apply">Foil</button>
                <button type="button" data-weapon="sabre" title="Sabre: Cuts &amp; thrusts above the waist, fast Right-of-Way">Sabre</button>
              </div>
            </div>
            <div class="lobby-ctrl-group">
              <span class="lobby-ctrl-label">Bout Rules</span>
              <div class="lobby-seg" id="lobby-format-seg">
                <button type="button" data-format="5,180" class="active" title="Pool bout: First to 5 touches (3 min)">5-Touch</button>
                <button type="button" data-format="15,180" title="Direct Elimination: First to 15 touches (Olympic format)">15-Touch</button>
                <button type="button" data-format="99,0" title="Unlimited touches and no timer — open sparring">Practice</button>
              </div>
            </div>
            <div class="lobby-ctrl-group">
              <span class="lobby-ctrl-label">Camera View</span>
              <div class="lobby-seg" id="lobby-camera-seg">
                <button type="button" data-cam="side" class="active" title="Classic broadcast side-on strip view">Side</button>
                <button type="button" data-cam="front34" title="Angled 3/4 depth view">3/4</button>
                <button type="button" data-cam="shoulder" title="Over-the-shoulder view behind your fencer">Shoulder</button>
                <button type="button" data-cam="firstPerson" title="First-person view from inside your mask">1st Person</button>
              </div>
            </div>
            <div class="lobby-nav-cluster">
              <button type="button" class="lobby-ghost-btn" id="lobby-back-home" title="Return to Main Menu">&larr; Home</button>
              <button type="button" class="lobby-ghost-btn" id="lobby-open-builder" title="Edit and save your default fencer profile">Edit Fencer</button>
              <button type="button" class="lobby-ghost-btn" id="lobby-open-drills" title="Practice footwork, parries &amp; bladework drills">Drills</button>
              <button type="button" class="lobby-ghost-btn" id="lobby-open-theatre" title="Watch v14.2 Olympic AI bout replays">Theatre</button>
              <button type="button" class="lobby-ghost-btn" id="lobby-open-sandbox" title="Open advanced physics &amp; tuning panel">Tuning</button>
            </div>
          </div>
        </div>

        <div class="bout-lobby-visuals">
          <div class="lobby-vis-group">
            <span class="lobby-vis-label">Render Style</span>
            <div class="lobby-mini-seg" id="lobby-style-seg">
              <button type="button" data-style="model3d" class="active" title="Realistic 3D fencer models">3D</button>
              <button type="button" data-style="cel3d" title="Anime cel-shaded models with stylized trails">Cel</button>
              <button type="button" data-style="octaTaper" title="Minimal kinematic wireframe view">Wire</button>
            </div>
          </div>
          <div class="lobby-vis-group" id="lobby-gender-group">
            <span class="lobby-vis-label">P1 Body</span>
            <div class="lobby-mini-seg" id="lobby-p1-gender-seg">
              <button type="button" data-gender="female" class="active" title="Your fencer model: Female">F</button>
              <button type="button" data-gender="male" title="Your fencer model: Male">M</button>
            </div>
            <span class="lobby-vis-label" style="margin-left:4px">P2 Body</span>
            <div class="lobby-mini-seg" id="lobby-p2-gender-seg">
              <button type="button" data-gender="female" class="active" title="Opponent model: Female">F</button>
              <button type="button" data-gender="male" title="Opponent model: Male">M</button>
            </div>
          </div>
          <div class="lobby-vis-toggles">
            <span class="lobby-vis-label">Visual FX</span>
            <label class="lobby-chk" title="Retro low-resolution pixel-art shader"><input type="checkbox" id="lobby-chk-pixel" /> Pixel Art</label>
            <label class="lobby-chk" title="Overhead Grand Palais arena spotlight"><input type="checkbox" id="lobby-chk-lights" checked /> Arena Lights</label>
            <label class="lobby-chk saber-chk" title="Glowing lightsaber blades &amp; light-painting trails"><input type="checkbox" id="lobby-chk-saber" /> Lightsaber</label>
            <label class="lobby-chk" style="color:#7dd3fc" title="Crackling electric lightning blade trails"><input type="checkbox" id="lobby-chk-lightning" /> Lightning</label>
            <label class="lobby-chk" style="color:#fb923c" title="Animated fire / wind-breathing blade ribbons"><input type="checkbox" id="lobby-chk-fire" /> Fire</label>
          </div>
        </div>

        <div class="bout-lobby-grid">
          <!-- Column 1: Player Fencer Archetype -->
          <section class="lobby-col">
            <div class="lobby-col-head">
              <h3>1. Your Fencer (Left · Red)</h3>
            </div>
            <div class="lobby-col-hint">Pick a stat preset below, then fine-tune height, grip &amp; blade stiffness.</div>
            <div class="lobby-scroll" id="lobby-arch-list"></div>
            <div class="lobby-custom-box">
              <div class="lobby-custom-row">
                <label>Fencer Height <strong id="lobby-height-val">1.80 m</strong> <span class="lobby-inline-note">(reach vs. target size)</span></label>
                <input type="range" id="lobby-height-slider" min="1.60" max="2.05" step="0.01" value="1.80" />
              </div>
              <div class="lobby-custom-row two-col">
                <div class="lobby-field">
                  <span class="lobby-opt-label">Handedness</span>
                  <div class="lobby-mini-seg" id="lobby-hand-seg">
                    <button type="button" data-lh="0" class="active" title="Right-handed fencer">Right</button>
                    <button type="button" data-lh="1" title="Left-handed (southpaw) fencer">Left</button>
                  </div>
                </div>
                <div class="lobby-field" title="Épée only: Pistol grip gives stronger binds; French grip adds extra reach">
                  <span class="lobby-opt-label">Grip (Épée Only)</span>
                  <div class="lobby-mini-seg" id="lobby-grip-seg">
                    <button type="button" data-fg="0" class="active" title="Orthopedic pistol grip: stronger blade control &amp; binds">Pistol</button>
                    <button type="button" data-fg="1" title="Pommeled French grip: extra reach for hand snipes">French</button>
                  </div>
                </div>
              </div>
              <div class="lobby-custom-row">
                <span class="lobby-opt-label">Blade Stiffness <span class="lobby-inline-note">(Flex = easier flicks · X-Firm = crisp beats)</span></span>
                <div class="lobby-mini-seg" id="lobby-firm-seg">
                  <button type="button" data-firm="flexible" title="Flexible blade: whips around guards easily for flicks">Flex</button>
                  <button type="button" data-firm="medium" class="active" title="Medium blade: balanced flick &amp; point control">Med</button>
                  <button type="button" data-firm="firm" title="Firm blade: crisp point accuracy &amp; solid parries">Firm</button>
                  <button type="button" data-firm="extraFirm" title="Extra-Firm blade: maximum bind leverage &amp; direct point control">X-Firm</button>
                </div>
              </div>
              <div class="lobby-custom-row">
                <label>Shoe Colorway <strong id="lobby-shoe-val">Classic White</strong></label>
                <div id="lobby-shoe-seg" style="display:flex;gap:6px;flex-wrap:wrap;margin-top:4px;">
                  ${SHOE_COLORWAYS.map(
                    (c, i) =>
                      `<button type="button" data-shoe="${c.id}" title="${c.label}" class="${i === 0 ? "active" : ""}" style="width:24px;height:18px;border-radius:4px;border:2px solid ${i === 0 ? "#ffffff" : "rgba(255,255,255,0.28)"};background:linear-gradient(135deg, ${c.primaryHex} 55%, ${c.secondaryHex} 55%);cursor:pointer;padding:0;"></button>`,
                  ).join("")}
                </div>
              </div>
            </div>
          </section>

          <!-- Column 2: Opponent Bot Selection -->
          <section class="lobby-col">
            <div class="lobby-col-head">
              <h3>2. Opponent (Right · Green)</h3>
              <span class="lobby-bridge-pill" id="lobby-bridge-pill">Loading v14.2 bots…</span>
            </div>
            <div class="lobby-col-hint">Warm up with Idle / Aggressive bots, or challenge a trained v14.2 AI Olympian.</div>
            <div class="lobby-scroll" id="lobby-opp-list"></div>
          </section>

          <!-- Column 3: Gamepad Setup & Live Tester -->
          <section class="lobby-col">
            <div class="lobby-col-head">
              <h3>3. Controller &amp; Assists</h3>
            </div>
            <div class="lobby-col-hint">Move sticks or press buttons to test your gamepad, or play with Keyboard + Mouse.</div>
            <div class="lobby-gp-banner" id="lobby-gp-banner">
              Keyboard &amp; Mouse Active — Connect a gamepad &amp; press any button
            </div>
            <div class="lobby-gp-tester">
              <div class="lobby-reticle-wrap">
                <div class="lobby-reticle">
                  <div class="lobby-reticle-ring inner"></div>
                  <div class="lobby-reticle-cross-h"></div>
                  <div class="lobby-reticle-cross-v"></div>
                  <div class="lobby-reticle-dot" id="lobby-gp-dot"></div>
                </div>
                <div class="lobby-reticle-meta">
                  <div>Line: <strong id="lobby-gp-line">Sixte (6)</strong></div>
                  <div>Stance: <strong id="lobby-gp-stance">Standard</strong></div>
                </div>
              </div>
              <div class="lobby-move-bar-wrap">
                <span>Retreat</span>
                <div class="lobby-move-bar"><div class="lobby-move-fill" id="lobby-gp-move"></div></div>
                <span>Advance</span>
              </div>
              <div class="lobby-gp-pills">
                <span class="gp-pill" data-pill="extend">Extend</span>
                <span class="gp-pill" data-pill="retract">Retract</span>
                <span class="gp-pill" data-pill="lunge">Lunge</span>
                <span class="gp-pill" data-pill="parry">Parry Assist</span>
                <span class="gp-pill" data-pill="micro">Micro-Step</span>
                <span class="gp-pill" data-pill="leap">Balestra</span>
                <span class="gp-pill" data-pill="lock">Wrist Lock</span>
              </div>
            </div>

            <div class="lobby-gp-opts">
              <div class="lobby-opt-label">Stick Layout <span class="lobby-inline-note">(which stick moves vs. aims blade)</span></div>
              <div class="lobby-mini-seg" id="lobby-orient-seg">
                <button type="button" data-orient="standard" class="active" title="Left Stick moves feet, Right Stick aims blade">Standard</button>
                <button type="button" data-orient="mirrored" title="Right Stick moves feet, Left Stick aims blade">Mirrored</button>
                <button type="button" data-orient="auto" title="Automatically mirrors controls when fencing left-handed">Auto</button>
              </div>
              <div class="lobby-opt-label">Blade Stick Sensitivity</div>
              <div class="lobby-mini-seg" id="lobby-curve-seg">
                <button type="button" data-curve="balanced" class="active" title="Faster outer-zone response for flicks &amp; quick parries">Balanced Curve</button>
                <button type="button" data-curve="precision" title="Wider fine-control inner zone for pinpoint hand/torso hits">Precision Curve</button>
              </div>
              <div class="lobby-opt-label">Player Assists &amp; Feedback</div>
              <div class="lobby-chk-row">
                <label class="lobby-chk" title="Vibration feedback on blade clashes, parries, touches &amp; on-target aim"><input type="checkbox" id="lobby-gp-haptics" checked /> Dual-Rumble Haptics</label>
                <button type="button" class="lobby-tiny-btn" id="lobby-test-rumble" title="Send a test pulse to your gamepad">Test</button>
              </div>
              <div class="lobby-chk-row">
                <label class="lobby-chk" title="Subtle magnetic snap toward valid target when extending your arm (player only)"><input type="checkbox" id="lobby-chk-aim-assist" checked /> Aim Assist (Extend)</label>
                <label class="lobby-chk" title="Tap LB (or E) for automatic smart parry defense (player only)"><input type="checkbox" id="lobby-chk-parry-assist" checked /> Neural Parry Assist (LB / E)</label>
              </div>
            </div>

            <div class="lobby-gp-ref" id="lobby-gp-ref"></div>
          </section>
        </div>

        <div class="bout-lobby-footer">
          <div class="lobby-status-msg" id="lobby-status-msg">Ready — plug in a controller or use Keyboard + Mouse.</div>
          <button type="button" class="lobby-start-btn" id="lobby-start-btn">
            START BOUT (FENCE!) <span class="start-hint">or press Start</span>
          </button>
        </div>
      </div>
    `;
  }

  private bindDom(): void {
    this.archListEl = this.root.querySelector("#lobby-arch-list") as HTMLElement;
    this.oppListEl = this.root.querySelector("#lobby-opp-list") as HTMLElement;
    this.heightSliderEl = this.root.querySelector("#lobby-height-slider") as HTMLInputElement;
    this.heightValEl = this.root.querySelector("#lobby-height-val") as HTMLElement;
    this.gripRowEl = this.root.querySelector("#lobby-grip-seg") as HTMLElement;
    this.startBtnEl = this.root.querySelector("#lobby-start-btn") as HTMLButtonElement;
    this.statusMsgEl = this.root.querySelector("#lobby-status-msg") as HTMLElement;
    this.gpBannerEl = this.root.querySelector("#lobby-gp-banner") as HTMLElement;
    this.gpDotEl = this.root.querySelector("#lobby-gp-dot") as HTMLElement;
    this.gpMoveFillEl = this.root.querySelector("#lobby-gp-move") as HTMLElement;
    this.gpLineValEl = this.root.querySelector("#lobby-gp-line") as HTMLElement;
    this.gpStanceValEl = this.root.querySelector("#lobby-gp-stance") as HTMLElement;
    this.gpRefListEl = this.root.querySelector("#lobby-gp-ref") as HTMLElement;
    this.hapticsChkEl = this.root.querySelector("#lobby-gp-haptics") as HTMLInputElement;
    this.aimAssistChkEl = this.root.querySelector("#lobby-chk-aim-assist") as HTMLInputElement;
    this.parryAssistChkEl = this.root.querySelector("#lobby-chk-parry-assist") as HTMLInputElement;
    this.pixelChkEl = this.root.querySelector("#lobby-chk-pixel") as HTMLInputElement;
    this.lightsChkEl = this.root.querySelector("#lobby-chk-lights") as HTMLInputElement;
    this.saberChkEl = this.root.querySelector("#lobby-chk-saber") as HTMLInputElement;
    this.lightningChkEl = this.root.querySelector("#lobby-chk-lightning") as HTMLInputElement;
    this.fireChkEl = this.root.querySelector("#lobby-chk-fire") as HTMLInputElement;
    this.genderSegEl = this.root.querySelector("#lobby-gender-group") as HTMLElement;

    this.root.querySelectorAll<HTMLElement>(".gp-pill").forEach((el) => {
      const k = el.dataset.pill;
      if (k) this.gpPills[k] = el;
    });

    // Weapon tabs
    this.wireSeg("#lobby-weapon-seg", (btn) => {
      const w = (btn.dataset.weapon ?? "epee") as WeaponMode;
      this.weapon = w;
      this.gripRowEl.style.opacity = w === "epee" ? "1" : "0.35";
      this.gripRowEl.style.pointerEvents = w === "epee" ? "auto" : "none";
      if (w !== "epee") {
        this.p1FrenchGrip = false;
        this.syncSeg("#lobby-grip-seg", "fg", "0");
      }
      // Keep balanced or select first archetype of new weapon if current doesn't match
      const currentArch = ARCHETYPE_PRESETS.find((a) => a.id === this.p1ArchetypeId);
      if (currentArch && currentArch.weapon !== "all" && currentArch.weapon !== w) {
        this.applyArchetype("balanced");
      }
      // Ensure selected opponent matches weapon
      const opp = this.getSelectedOpponent();
      if (opp.weapon !== "all" && opp.weapon !== w) {
        const firstCurrent = this.neuralOpponents.find(
          (o) =>
            o.weapon === w &&
            (o.gen === "v14.2" ||
              o.gen === "v14.1" ||
              o.gen === "v14.0" ||
              o.gen === "v13.3" ||
              o.gen === "v13.2" ||
              o.gen === "v13.1" ||
              o.gen === "v12.4" ||
              o.gen === "v12.3" ||
              o.gen === "v12.2" ||
              o.gen === "v12.1" ||
              o.gen === "v12" ||
              o.gen === "v11.4" ||
              o.gen === "v11.3" ||
              o.gen === "v11.2" ||
              o.gen === "v11.1" ||
              o.gen === "v10.2" ||
              o.gen === "v10.3" ||
              o.gen === "v10.1"),
        );
        this.selectedOpponentId = firstCurrent ? firstCurrent.id : "builtin:aggressive";
      }
      this.renderArchetypes();
      this.renderOpponents();
      this.renderControlReference(this.isEffectiveMirrored());
      this.emitPreview();
    });

    // Bout format
    this.wireSeg("#lobby-format-seg", (btn) => {
      const [lim, dur] = (btn.dataset.format ?? "5,180").split(",").map(Number);
      this.scoreLimit = lim || 5;
      this.boutDurationSecs = Number.isFinite(dur) ? dur : 180;
      this.emitPreview();
    });

    // Camera view
    this.wireSeg("#lobby-camera-seg", (btn) => {
      this.cameraMode = (btn.dataset.cam ?? "side") as CameraMode;
      this.cb.onCameraChange(this.cameraMode);
      this.renderControlReference(this.isEffectiveMirrored());
    });

    // Visuals bar (Model, Gender, Pixel Art, Lights, Lightsaber)
    this.wireSeg("#lobby-style-seg", (btn) => {
      this.cb.onStyleChange((btn.dataset.style ?? "model3d") as WireframeStyle);
    });
    this.wireSeg("#lobby-p1-gender-seg", (btn) => {
      this.cb.onGenderChange(0, (btn.dataset.gender ?? "female") as FencerGender);
    });
    this.wireSeg("#lobby-p2-gender-seg", (btn) => {
      this.cb.onGenderChange(1, (btn.dataset.gender ?? "female") as FencerGender);
    });
    this.pixelChkEl.addEventListener("change", () => {
      this.cb.onPixelArtChange(this.pixelChkEl.checked);
    });
    this.lightsChkEl.addEventListener("change", () => {
      this.cb.onOverheadLightChange(this.lightsChkEl.checked);
    });
    this.saberChkEl.addEventListener("change", () => {
      this.cb.onLightsaberChange(this.saberChkEl.checked);
    });
    this.lightningChkEl.addEventListener("change", () => {
      this.cb.onLightningTrailChange?.(this.lightningChkEl.checked);
    });
    this.fireChkEl.addEventListener("change", () => {
      this.cb.onFireTrailChange?.(this.fireChkEl.checked);
    });

    // Height slider
    this.heightSliderEl.addEventListener("input", () => {
      this.p1HeightM = Number(this.heightSliderEl.value);
      this.heightValEl.textContent = `${this.p1HeightM.toFixed(2)} m`;
      this.emitPreview();
    });

    // Handedness
    this.wireSeg("#lobby-hand-seg", (btn) => {
      this.p1LeftHanded = btn.dataset.lh === "1";
      this.renderControlReference(this.isEffectiveMirrored());
      this.emitPreview();
    });

    // Grip (Épée)
    this.wireSeg("#lobby-grip-seg", (btn) => {
      this.p1FrenchGrip = btn.dataset.fg === "1";
      this.emitPreview();
    });

    // Blade firmness
    this.wireSeg("#lobby-firm-seg", (btn) => {
      this.p1Firmness = (btn.dataset.firm ?? "medium") as BladeFirmnessId;
      this.emitPreview();
    });

    // P1 Shoe colorway (8 authentic 2-material options)
    const shoeWrap = this.root.querySelector("#lobby-shoe-seg");
    const shoeLabel = this.root.querySelector("#lobby-shoe-val");
    if (shoeWrap) {
      shoeWrap.querySelectorAll<HTMLButtonElement>("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = (btn.dataset.shoe ?? "classic_white") as ShoeColorwayId;
          this.p1ShoeColorway = id;
          shoeWrap.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
            const on = b === btn;
            b.classList.toggle("active", on);
            b.style.borderColor = on ? "#ffffff" : "rgba(255,255,255,0.28)";
          });
          const spec = SHOE_COLORWAYS.find((c) => c.id === id);
          if (shoeLabel && spec) shoeLabel.textContent = spec.label;
          this.emitPreview();
        });
      });
    }

    // Gamepad options
    this.wireSeg("#lobby-orient-seg", (btn) => {
      this.orientation = (btn.dataset.orient ?? "standard") as ControllerOrientation;
      this.cb.onOrientationChange(this.orientation);
      this.renderControlReference(this.isEffectiveMirrored());
    });
    this.hapticsChkEl.addEventListener("change", () => {
      this.hapticsEnabled = this.hapticsChkEl.checked;
      this.cb.onHapticsChange(this.hapticsEnabled);
    });
    this.aimAssistChkEl.addEventListener("change", () => {
      this.cb.onAimAssistChange(this.aimAssistChkEl.checked);
    });
    this.parryAssistChkEl.addEventListener("change", () => {
      this.parryAssistEnabled = this.parryAssistChkEl.checked;
      this.cb.onParryAssistChange(this.parryAssistEnabled);
      this.renderControlReference(this.isEffectiveMirrored());
    });
    this.root.querySelector("#lobby-test-rumble")?.addEventListener("click", () => {
      this.cb.onTestRumble();
    });
    this.wireSeg("#lobby-curve-seg", (btn) => {
      this.curveMode = (btn.dataset.curve ?? "balanced") as AimCurveMode;
      this.cb.onCurveChange(this.curveMode);
    });

    // Header shortcuts
    this.root.querySelector("#lobby-back-home")?.addEventListener("click", () => {
      if (this.cb.onBackHome) {
        this.cb.onBackHome();
      } else {
        window.location.search = "";
      }
    });
    this.root.querySelector("#lobby-open-builder")?.addEventListener("click", () => {
      if (this.cb.onOpenBuilder) {
        this.cb.onOpenBuilder();
      } else {
        window.location.search = "?builder";
      }
    });
    this.root.querySelector("#lobby-open-drills")?.addEventListener("click", () => {
      window.location.search = "?drill";
    });
    this.root.querySelector("#lobby-open-theatre")?.addEventListener("click", () => {
      window.location.search = "?theatre";
    });
    this.root.querySelector("#lobby-open-sandbox")?.addEventListener("click", () => {
      this.hide();
      this.cb.onToggleSandboxPanel();
    });

    // Start bout CTA
    this.startBtnEl.addEventListener("click", () => {
      void this.triggerStart();
    });
  }

  private wireSeg(selector: string, onSelect: (btn: HTMLButtonElement) => void): void {
    const group = this.root.querySelector(selector);
    if (!group) return;
    const btns = Array.from(group.querySelectorAll<HTMLButtonElement>("button"));
    for (const btn of btns) {
      btn.addEventListener("click", () => {
        btns.forEach((b) => b.classList.toggle("active", b === btn));
        onSelect(btn);
      });
    }
  }

  private syncSeg(selector: string, dataKey: string, val: string): void {
    const group = this.root.querySelector(selector);
    if (!group) return;
    group.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
      b.classList.toggle("active", b.dataset[dataKey] === val);
    });
  }

  private async fetchNeuralCatalog(): Promise<void> {
    const pill = this.root.querySelector("#lobby-bridge-pill") as HTMLElement | null;
    try {
      const rosterUrl = new URL("./bots/v14/roster.json", window.location.href).href;
      const resp = await fetch(rosterUrl, { cache: "no-cache" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = (await resp.json()) as {
        bots?: Array<{ id: string; weapon: WeaponMode; gen: OpponentOption["gen"]; label: string; tag: string }>;
      };
      if (!Array.isArray(data.bots)) throw new Error("Invalid roster payload");
      this.neuralOpponents = data.bots.map((b) => ({
        id: b.id,
        kind: "neural",
        weapon: b.weapon,
        gen: b.gen,
        label: b.label,
        tag: b.tag,
      }));
      if (pill) {
        pill.textContent = `v14.2 ONNX Ready (${this.neuralOpponents.length} bots)`;
        pill.classList.add("ready");
      }
      this.renderOpponents();
    } catch {
      if (pill) {
        pill.textContent = "Built-in WASM Bots";
        pill.classList.add("offline");
      }
      this.renderOpponents();
    }
  }

  private applyArchetype(id: string): void {
    const preset = ARCHETYPE_PRESETS.find((a) => a.id === id) ?? ARCHETYPE_PRESETS[0];
    this.p1ArchetypeId = preset.id;
    this.p1HeightM = preset.heightM;
    this.p1FrenchGrip = this.weapon === "epee" && preset.frenchGrip;
    this.p1Firmness = preset.firmness;
    this.p1Stats = [...preset.stats];

    this.heightSliderEl.value = preset.heightM.toFixed(2);
    this.heightValEl.textContent = `${preset.heightM.toFixed(2)} m`;
    this.syncSeg("#lobby-grip-seg", "fg", this.p1FrenchGrip ? "1" : "0");
    this.syncSeg("#lobby-firm-seg", "firm", this.p1Firmness);
  }

  private renderArchetypes(): void {
    const items = ARCHETYPE_PRESETS.filter((a) => a.weapon === "all" || a.weapon === this.weapon);
    this.archListEl.innerHTML = items
      .map((a) => {
        const active = a.id === this.p1ArchetypeId ? "active" : "";
        const bars = a.stats
          .map((v, idx) => {
            const pct = Math.round(((v + 1) / 2) * 100);
            const cls = v > 0.12 ? "pos" : v < -0.12 ? "neg" : "mid";
            return `
              <div class="arch-stat">
                <span>${STAT_LABELS[idx]}</span>
                <div class="arch-bar"><div class="arch-bar-fill ${cls}" style="width:${pct}%"></div></div>
              </div>
            `;
          })
          .join("");
        return `
          <button type="button" class="lobby-choice-card ${active}" data-arch="${a.id}">
            <div class="choice-top">
              <strong>${a.name}</strong>
              <span class="choice-badge">${a.heightM.toFixed(2)}m</span>
            </div>
            <div class="choice-sub">${a.subtitle}</div>
            <div class="arch-stat-grid">${bars}</div>
          </button>
        `;
      })
      .join("");

    this.archListEl.querySelectorAll<HTMLButtonElement>(".lobby-choice-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.arch ?? "balanced";
        this.applyArchetype(id);
        this.renderArchetypes();
        this.emitPreview();
      });
    });
  }

  private renderOpponents(): void {
    const neuralForWeapon = this.neuralOpponents.filter((o) => o.weapon === this.weapon);
    const v13Bots = neuralForWeapon.filter((o) => o.gen === "v14.2");

    const renderGroup = (title: string, list: readonly OpponentOption[]) => {
      if (list.length === 0) return "";
      const cards = list
        .map((o) => {
          const active = o.id === this.selectedOpponentId ? "active" : "";
          const genCls =
            o.gen === "v14.2" || o.gen === "v14.1" || o.gen === "v14.0"
              ? "gen-v7"
              : o.gen === "WASM"
                ? "gen-wasm"
                : "gen-prior";
          return `
            <button type="button" class="lobby-choice-card opp-card ${active}" data-opp="${o.id}">
              <div class="choice-top">
                <strong>${o.label}</strong>
                <span class="choice-badge ${genCls}">${o.gen}</span>
              </div>
              <div class="choice-sub">${o.tag}</div>
            </button>
          `;
        })
        .join("");
      return `<div class="opp-group-title">${title}</div>${cards}`;
    };

    this.oppListEl.innerHTML = [
      renderGroup("Built-In Starting Bots (Instant)", BUILTIN_OPPONENTS),
      renderGroup(`Olympic v14.2 Bots (${this.weapon.toUpperCase()})`, v13Bots),
    ].join("");

    this.oppListEl.querySelectorAll<HTMLButtonElement>(".opp-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.selectedOpponentId = btn.dataset.opp ?? "builtin:aggressive";
        this.renderOpponents();
        this.emitPreview();
      });
    });
  }

  private renderControlReference(mirrored: boolean): void {
    const moveAxisHint = this.cameraMode === "firstPerson" ? "Up/Dn" : "L/R";
    const moveStick = `${mirrored ? "Right Stick" : "Left Stick"} (${moveAxisHint})`;
    const bladeStick = mirrored ? "Left Stick" : "Right Stick";
    const ext = mirrored ? "LT" : "RT";
    const ret = mirrored ? "RT" : "LT";
    const lunge = mirrored ? "LB" : "RB";
    const parry = mirrored ? "RB" : "LB";
    const moveClick = mirrored ? "R3 (Right Click)" : "L3 (Left Click)";
    const bladeClick = mirrored ? "L3 (Left Click)" : "R3 (Right Click)";
    const guards = mirrored ? "D-Pad" : "Y / X / B / A";
    const stance = mirrored ? "Y / A" : "D-Pad Up/Dn";
    const micro = mirrored ? "X / B" : "D-Pad L/R";
    const primaryLineHint =
      this.weapon === "sabre"
        ? "Top=Quinte(5), In=Quarte(4), Out=Tierce(3), Low=Seconde(2)"
        : "Top=Sixte(6), In=Quarte(4), Out=Octave(8), Low=Septime(7)";

    this.gpRefListEl.innerHTML = `
      <div class="ref-title">Active Mapping (${mirrored ? "Mirrored: R-Move / L-Blade" : "Standard: L-Move / R-Blade"})</div>
      <div class="ref-row"><span>${moveStick}</span><b>Advance / Retreat</b></div>
      <div class="ref-row"><span>${bladeStick}</span><b>Direct Blade Torque &amp; Flicks</b></div>
      <div class="ref-row"><span>${ext} / ${ret}</span><b>Extend / Retract Arm</b></div>
      <div class="ref-row"><span>${lunge}</span><b>Lunge · Reprise (2nd press)</b></div>
      <div class="ref-row"><span>${parry}</span><b>${this.parryAssistEnabled ? "Neural Parry Assist" : "Quick Parry"} · Hold+${guards}: Alt Lines</b></div>
      <div class="ref-row"><span>${moveClick}</span><b>Balestra (forward) / Leap (back)</b></div>
      <div class="ref-row"><span>${bladeClick}</span><b>Wrist Lock (Flicking)</b></div>
      <div class="ref-row"><span>${guards}</span><b>${primaryLineHint}</b></div>
      <div class="ref-row"><span>${stance} / ${micro}</span><b>Stance Depth / Micro-Step · Start: Reset · Select: Curve</b></div>
    `;
  }

  public getSelectedOpponent(): OpponentOption {
    return (
      BUILTIN_OPPONENTS.find((o) => o.id === this.selectedOpponentId) ??
      this.neuralOpponents.find((o) => o.id === this.selectedOpponentId) ??
      BUILTIN_OPPONENTS[1]
    );
  }

  private isEffectiveMirrored(): boolean {
    if (this.orientation === "mirrored") return true;
    if (this.orientation === "auto") return this.p1LeftHanded;
    return false;
  }

  public setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode;
    this.syncSeg("#lobby-camera-seg", "cam", mode);
  }

  public syncAssistSettings(aimAssist: boolean, parryAssist: boolean): void {
    this.aimAssistChkEl.checked = aimAssist;
    this.parryAssistChkEl.checked = parryAssist;
    this.parryAssistEnabled = parryAssist;
    this.renderControlReference(this.isEffectiveMirrored());
  }

  public syncVisualSettings(s: LobbyVisualSettings): void {
    const activeStyle = s.style === "model3d" || s.style === "cel3d" ? s.style : "octaTaper";
    this.syncSeg("#lobby-style-seg", "style", activeStyle);
    this.syncSeg("#lobby-p1-gender-seg", "gender", s.fencerGenders[0]);
    this.syncSeg("#lobby-p2-gender-seg", "gender", s.fencerGenders[1]);
    this.genderSegEl.style.display = s.style === "model3d" ? "flex" : "none";
    this.pixelChkEl.checked = s.pixelArt;
    this.lightsChkEl.checked = s.overheadLight;
    this.saberChkEl.checked = s.lightsaber;
    this.lightningChkEl.checked = s.lightningTrail;
    this.fireChkEl.checked = s.fireTrail;
  }

  public applyPlayerProfile(profile: PlayerProfile): void {
    this.weapon = profile.weapon;
    this.p1ArchetypeId = profile.archetypeId;
    this.p1HeightM = profile.heightM;
    this.p1LeftHanded = profile.leftHanded;
    this.p1FrenchGrip = profile.weapon === "epee" && profile.frenchGrip;
    this.p1Firmness = profile.firmness;
    this.p1Stats = [...profile.stats];
    this.p1ShoeColorway = profile.shoeColorway;
    this.p1WhiteMask = profile.whiteMask;

    this.syncSeg("#lobby-weapon-seg", "weapon", this.weapon);
    this.syncSeg("#lobby-hand-seg", "lh", this.p1LeftHanded ? "1" : "0");
    this.syncSeg("#lobby-grip-seg", "fg", this.p1FrenchGrip ? "1" : "0");
    this.syncSeg("#lobby-firm-seg", "firm", this.p1Firmness);
    this.gripRowEl.style.opacity = this.weapon === "epee" ? "1" : "0.35";
    this.gripRowEl.style.pointerEvents = this.weapon === "epee" ? "auto" : "none";
    this.heightSliderEl.value = this.p1HeightM.toFixed(2);
    this.heightValEl.textContent = `${this.p1HeightM.toFixed(2)} m`;

    const shoeWrap = this.root.querySelector("#lobby-shoe-seg");
    const shoeLabel = this.root.querySelector("#lobby-shoe-val");
    if (shoeWrap) {
      shoeWrap.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
        const on = b.dataset.shoe === this.p1ShoeColorway;
        b.classList.toggle("active", on);
        b.style.borderColor = on ? "#ffffff" : "rgba(255,255,255,0.28)";
      });
    }
    const spec = SHOE_COLORWAYS.find((c) => c.id === this.p1ShoeColorway);
    if (shoeLabel && spec) shoeLabel.textContent = spec.label;

    const opp = this.getSelectedOpponent();
    if (opp.weapon !== "all" && opp.weapon !== this.weapon) {
      const firstV13 = this.neuralOpponents.find((o) => o.weapon === this.weapon && o.gen === "v14.2");
      this.selectedOpponentId = firstV13 ? firstV13.id : "builtin:aggressive";
    }
    this.renderArchetypes();
    this.renderOpponents();
    this.renderControlReference(this.isEffectiveMirrored());
  }

  public getSelection(): BoutSetupSelection {
    return {
      weapon: this.weapon,
      scoreLimit: this.scoreLimit,
      boutDurationSecs: this.boutDurationSecs,
      cameraMode: this.cameraMode,
      p1ArchetypeId: this.p1ArchetypeId,
      p1HeightM: this.p1HeightM,
      p1LeftHanded: this.p1LeftHanded,
      p1FrenchGrip: this.p1FrenchGrip,
      p1Firmness: this.p1Firmness,
      p1Stats: [...this.p1Stats],
      p1ShoeColorway: this.p1ShoeColorway,
      p1WhiteMask: this.p1WhiteMask,
      opponent: this.getSelectedOpponent(),
    };
  }

  private emitPreview(): void {
    this.cb.onPreviewChange(this.getSelection());
  }

  public async triggerStart(): Promise<void> {
    if (this.starting || !this.visible) return;
    this.starting = true;
    this.startBtnEl.disabled = true;
    const sel = this.getSelection();
    if (sel.opponent.kind === "neural") {
      this.statusMsgEl.textContent = `Loading ${sel.opponent.label} (${sel.opponent.gen} ONNX weights)…`;
    }
    try {
      await this.cb.onStartBout(sel);
      this.hide();
    } catch (err) {
      this.statusMsgEl.textContent = `Failed to load bot: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      this.starting = false;
      this.startBtnEl.disabled = false;
    }
  }

  public updateGamepadPreview(gp: GamepadLiveState): void {
    if (!this.visible) return;
    if (gp.connected) {
      this.gpBannerEl.classList.add("connected");
      this.gpBannerEl.textContent = `CONNECTED: ${gp.name}${gp.mirrored ? " (LH Mirrored)" : ""}`;
    } else {
      this.gpBannerEl.classList.remove("connected");
      this.gpBannerEl.textContent = "Keyboard & Mouse Active — Connect a gamepad & press any button";
    }

    // Move reticle dot inside 72x72 circle (radius 30px)
    const dx = gp.wristYaw * 28;
    const dy = -gp.wristPitch * 28;
    this.gpDotEl.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
    this.gpDotEl.classList.toggle("locked", gp.angleLocked);

    // Move horizontal stick bar
    const pct = Math.abs(gp.moveX) * 50;
    this.gpMoveFillEl.style.width = `${pct.toFixed(1)}%`;
    this.gpMoveFillEl.style.left = gp.moveX >= 0 ? "50%" : `${(50 - pct).toFixed(1)}%`;

    this.gpLineValEl.textContent = LINE_NAMES[gp.activeLine] ?? "Sixte (6)";
    this.gpStanceValEl.textContent = STANCE_NAMES[gp.activeStance] ?? "Standard";

    this.gpPills.extend?.classList.toggle("lit", gp.extendActive);
    this.gpPills.retract?.classList.toggle("lit", gp.retractActive);
    this.gpPills.lunge?.classList.toggle("lit", gp.lungeActive);
    this.gpPills.parry?.classList.toggle("lit", gp.parryShiftActive);
    this.gpPills.micro?.classList.toggle("lit", gp.microStepDir !== 0);
    this.gpPills.leap?.classList.toggle("lit", gp.leapActive);
    this.gpPills.lock?.classList.toggle("lit", gp.angleLocked);

    this.syncSeg("#lobby-curve-seg", "curve", gp.curveMode);
  }

  public isVisible(): boolean {
    return this.visible;
  }

  public show(): void {
    this.visible = true;
    this.root.classList.remove("hidden");
    this.statusMsgEl.textContent = "Ready — adjust setup or press Start to fence.";
  }

  public hide(): void {
    this.visible = false;
    this.root.classList.add("hidden");
  }
}
