/**
 * Lazy client-side ONNX Runtime Web inference engine for v14.0 3-Tier Olympic Bots.
 *
 * Loads `onnxruntime-web/wasm` and the compact v14.0 ONNX weights strictly on demand
 * when a player starts a bout against a v14.0 opponent, keeping initial page load at 0 MB
 * of neural weights:
 *   - Shared Tier-1 Micro-Skill GRUs: `skills_{a,b,c}.onnx` (~4.9 MB, loaded once)
 *   - Per-Weapon Tier-2 Tactics Transformer: `tactics_{weapon}.onnx` (~2.5 MB, cached per weapon)
 *   - Per-Weapon Tier-3 Meta Transformer: `meta_{weapon}.onnx` (~1.1 MB, cached per weapon)
 */

import type * as OrtModule from "onnxruntime-web/wasm";
import type { WeaponMode } from "../input/gamepad";
import type { BladeFirmnessId } from "../ui/formSandbox";

export interface V14BotLoadout {
  weapon: WeaponMode;
  heightM: number;
  leftHanded: boolean;
  frenchGrip: boolean;
  firmness: BladeFirmnessId;
  restArcCm: number;
  stats: [number, number, number, number, number, number];
  gender: "male" | "female";
  shoeColor: [number, number, number] | null;
}

export interface V14RosterEntry {
  id: string;
  name: string;
  label: string;
  tag: string;
  weapon: WeaponMode;
  gen: "v14.2";
  primarySkillId: number;
  defensiveSkillId: number;
  perceptionDelayTicks: number;
  loadout: V14BotLoadout;
}

export interface V14Action {
  footwork: number;
  arm: number;
  line: number;
  wristPitch: number;
  wristYaw: number;
  stance: number;
}

interface OptionSpec {
  kind: "A" | "B" | "C" | "ATOM";
  local_id: number;
  goal: number[];
  label: string;
}

interface TacticsMeta {
  weapon: WeaponMode;
  in_dim: number;
  num_skills: number;
  num_options: number;
  hidden_dim: number;
  n_layers: number;
  seq_len: number;
  decision_every: number;
  num_a: number;
  num_b: number;
  num_c: number;
  micro_obs_dim: number;
  skills: Array<{ name: string; options: OptionSpec[] }>;
}

interface MetaTransformerMeta {
  weapon: WeaponMode;
  in_dim: number;
  num_modes: number;
  v9_mode: boolean;
  cache_layers: number;
  seq_len: number;
  d_model: number;
  seg_decs: number;
  mode_temps: number[];
  gate_levels: number[];
  mode_logit_bias: number[][][]; // [num_skills][num_modes][num_options]
}

interface SharedTier1Models {
  a: OrtModule.InferenceSession;
  b: OrtModule.InferenceSession;
  c: OrtModule.InferenceSession;
}

interface WeaponTierModels {
  tactics: OrtModule.InferenceSession;
  tacticsMeta: TacticsMeta;
  meta: OrtModule.InferenceSession;
  metaMeta: MetaTransformerMeta;
}

const WEAPON_TO_IDX: Record<WeaponMode, number> = { epee: 0, foil: 1, sabre: 2 };
const FIRMNESS_ORDER: readonly BladeFirmnessId[] = ["flexible", "medium", "firm", "extraFirm"];

const HID_A = 192;
const HID_B = 256;
const HID_C = 256;
const FRAME_SKIP = 4;

const SIDE_FLIP_B = new Set([0, 1, 2, 4, 5, 6, 9, 10, 11, 12]);
const SIDE_FLIP_C = new Set([0, 11, 13, 14]);

const FINISHING_LABELS = new Set([
  "LungeArm",
  "LungeFoot",
  "LungeTorso",
  "SabreCutFlank",
  "SabreCutMask",
  "V45AngledFlick",
  "V45AttackInPrep",
  "V45BoxLaunch",
  "V45CouleGlide",
  "V45CoupeCutOver",
  "V45EdgeCutArc",
  "V45EpeeHandPick",
  "V45FeintDisengage",
  "V45FlecheBurst",
  "V45InfightingPrimeQuinte",
  "V45InfightingRemise",
  "V45LimbStopHit",
  "V45LimbStopHitFoot",
  "V45PrecisionThrust",
  "V45SabreCenterlineThrust",
  "V45SabreWhipOver",
  "V45SkyhookCounter",
  "V45UnderGuardFlick",
  "V6AngledFlick",
  "V6AttackInPrep",
  "V6BoxLaunch",
  "V6CouleGlide",
  "V6CoupeCutOver",
  "V6EdgeCutArc",
  "V6EpeeHandPick",
  "V6FeintDisengage",
  "V6FlecheBurst",
  "V6InfightingRemise",
  "V6LimbStopHit",
  "V6LimbStopHitFoot",
  "V6PrecisionThrust",
  "V6SabreCenterlineThrust",
  "V6SabreWhipOver",
  "V6SkyhookCounter",
  "V6UnderGuardFlick",
  "V8BalestraBurst",
  "V8ForwardRepriseChain",
  "V8OverheadPrimeQuinteInfight",
  "V8OverheadQuinteInfight",
  "V8LowSeptimeDuckInfight",
  "V111FiloOppositionGlide",
  "V111MolinelloCompoundCut",
  "V112PatientLineSnipe",
  "V112AdvancingBeatEntry",
]);

function assetUrl(relPath: string): string {
  return new URL(relPath, window.location.href).href;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function norm3(a0: number, a1: number, a2: number): number {
  return Math.hypot(a0, a1, a2);
}

/** Deterministic Mulberry32 PRNG for reproducible stochastic sampling. */
class Rng {
  private state: number;
  constructor(seed: number) {
    this.state = seed >>> 0 || 42;
  }
  next(): number {
    this.state = (this.state + 0x6d2b79f5) | 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  choice(probs: Float64Array): number {
    const u = this.next();
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (u <= acc) return i;
    }
    return probs.length - 1;
  }
}

function computeKinematicSingle(obs: Float32Array, prev: Float32Array, obsDim: number, dt: number): Float32Array {
  const out = new Float32Array(obsDim + 9);
  for (let i = 0; i < obsDim; i++) out[i] = obs[i] ?? 0;

  const myVx = obs[3] * 5.0;
  const dArm = (obs[7] - prev[7]) / Math.max(dt, 1e-4);
  const hiltVx = myVx + dArm * 0.55;

  const handRel0 = (obs[55] * 15.0 - hiltVx) / 15.0;
  const handRel1 = obs[56];
  const handRel2 = obs[57];

  const threatRel0 = (obs[58] * 15.0 - myVx) / 15.0;
  const threatRel1 = obs[59];
  const threatRel2 = obs[60];

  const oppTipDist = norm3(obs[39], obs[40], obs[41]);
  const incomingSpd = -threatRel0;
  const bladeGap = norm3(obs[21] - obs[36], obs[22] - obs[37], obs[23] - obs[38]);

  out[obsDim] = handRel0;
  out[obsDim + 1] = handRel1;
  out[obsDim + 2] = handRel2;
  out[obsDim + 3] = threatRel0;
  out[obsDim + 4] = threatRel1;
  out[obsDim + 5] = threatRel2;
  out[obsDim + 6] = oppTipDist;
  out[obsDim + 7] = incomingSpd;
  out[obsDim + 8] = bladeGap;
  return out;
}

function encodeLoadoutFeatures(loadout: V14BotLoadout, sameHanded: boolean): Float32Array {
  const fIdx = Math.max(0, FIRMNESS_ORDER.indexOf(loadout.firmness));
  const fNorm = fIdx / 3.0;
  const effFrench = loadout.weapon === "epee" && loadout.frenchGrip ? 1.0 : 0.0;
  return new Float32Array([
    fNorm,
    loadout.restArcCm / 1.5,
    effFrench,
    sameHanded ? 1.0 : -1.0,
    loadout.stats[0],
    loadout.stats[1],
    loadout.stats[2],
    loadout.stats[3],
    loadout.stats[4],
    loadout.stats[5],
  ]);
}

function adjustGoalForHandedness(kind: string, localId: number, goal: number[], sameHanded: boolean): Float32Array {
  const g = new Float32Array(6);
  const n = Math.min(6, goal.length);
  for (let i = 0; i < n; i++) g[i] = goal[i];
  if (!sameHanded) {
    if (kind === "A" && localId === 3) g[2] = -g[2];
    else if (kind === "A" && localId === 6) g[1] = -g[1];
    else if (kind === "A" && localId === 7) g[0] = -g[0];
    else if (kind === "B" && localId === 5) g[1] = -g[1];
    else if (kind === "B" && SIDE_FLIP_B.has(localId)) g[0] = -g[0];
    else if (kind === "C" && SIDE_FLIP_C.has(localId)) g[0] = -g[0];
  }
  return g;
}

function stepAtomicSingle(
  obs: Float32Array,
  atomId: number,
  subTicks: number,
  sameHanded: boolean,
  isSabre: boolean,
): Float32Array {
  const act = new Float32Array(6);
  const dist = obs[0] * 7.0;
  const rearWall = 7.0 + obs[2] * 7.0;
  const myStam = obs[53];
  const prefLine = sameHanded ? 1.0 : 0.0;
  const sabLine = sameHanded ? 0.0 : 7.0;

  act[2] = isSabre ? sabLine : prefLine;
  act[5] = myStam > 0.4 ? 1.0 : 0.0;

  switch (atomId) {
    case 0: // ADVANCE_GUARD
      act[0] = dist > 1.85 ? 1.0 : 0.0;
      act[3] = isSabre ? 0.25 : 0.0;
      break;
    case 1: // RETREAT_GUARD
      act[0] = rearWall > 1.15 ? 2.0 : 0.0;
      act[3] = isSabre ? 0.25 : 0.0;
      if (myStam < 0.45 && dist > 2.35) act[5] = 2.0;
      break;
    case 2: // IDLE_FREEZE
      act[0] = 0.0;
      act[1] = 0.0;
      if (myStam < 0.45 && dist > 2.35) act[5] = 2.0;
      break;
    case 3: // CHECK_FWD
      act[0] = subTicks % 4 < 2 ? 1.0 : rearWall > 1.2 ? 2.0 : 0.0;
      break;
    case 4: // CHECK_BACK
      act[0] = subTicks % 4 < 2 && rearWall > 1.2 ? 2.0 : 1.0;
      break;
    case 5: // STAMINA_RECOVER
      act[0] = dist < 2.4 && rearWall > 1.25 ? 2.0 : 0.0;
      act[1] = 0.0;
      act[5] = 2.0;
      break;
    case 6: // LUNGE_TORSO
      act[0] = subTicks < 3 ? 3.0 : 4.0;
      act[1] = 1.0;
      act[3] = 0.0;
      act[5] = 1.0;
      break;
    case 7: // LUNGE_FOOT
      act[0] = subTicks < 3 ? 3.0 : 4.0;
      act[1] = 1.0;
      act[2] = sameHanded ? 3.0 : 2.0;
      act[3] = -0.78;
      act[5] = 1.0;
      break;
    case 8: // LUNGE_ARM
      act[0] = subTicks === 0 ? 3.0 : rearWall > 1.2 ? 2.0 : 4.0;
      act[1] = 1.0;
      act[3] = 0.05;
      act[5] = 1.0;
      break;
    case 9: // SABRE_CUT_MASK
      act[0] = dist > 1.65 ? (subTicks < 3 ? 3.0 : 4.0) : 1.0;
      act[1] = 1.0;
      act[2] = sabLine;
      act[3] = subTicks === 0 ? 0.35 : -0.85;
      act[5] = 1.0;
      break;
    case 10: // SABRE_CUT_FLANK
      act[0] = dist > 1.65 ? (subTicks < 3 ? 3.0 : 4.0) : 1.0;
      act[1] = 1.0;
      act[2] = subTicks === 0 ? 4.0 : 6.0;
      act[3] = subTicks === 0 ? 0.4 : -0.55;
      act[4] = 0.25;
      act[5] = 1.0;
      break;
    case 11: // DUCK_INVITE
      act[0] = dist < 2.15 && rearWall > 1.2 ? 2.0 : 0.0;
      act[1] = 0.0;
      act[2] = sameHanded ? 3.0 : 2.0;
      act[5] = 3.0;
      break;
    case 12: // RETRACT_CLOSE
      act[0] = dist < 1.32 && rearWall > 0.95 ? 2.0 : 1.0;
      act[1] = subTicks % 3 === 0 ? 2.0 : 1.0;
      act[2] = subTicks % 2 === 0 ? 0.0 : 2.0;
      act[5] = 3.0;
      break;
    case 13: { // ABSENCE_BOUNCE
      const fwd = subTicks % 6 < 3;
      act[0] = dist > 2.4 ? 1.0 : fwd ? 1.0 : rearWall > 1.2 ? 2.0 : 0.0;
      act[1] = 0.0;
      act[2] = sameHanded ? 3.0 : 6.0;
      act[3] = -0.25;
      act[5] = 1.0;
      break;
    }
    case 14: { // PATIENT_LINE_SNIPER
      const myBl = obs[49];
      const oppTipY = 1.24 + obs[40];
      const oppFw = Math.round(obs[10] * 7.0);
      const closingM = obs[1] * 5.0;
      const oppAdv = closingM > 0.2 || oppFw === 1 || oppFw === 2 || oppFw === 4 || oppFw === 5 || oppFw === 7;
      const bladeTaken = myBl > 0.08;
      const fireLunge = !bladeTaken && ((dist <= 2.48 && oppAdv) || dist <= 2.15);
      const tooClose = dist < 1.95 && rearWall > 0.9 && !fireLunge;
      const tooFar = dist > 2.85;
      act[0] = bladeTaken && rearWall > 0.9 ? 2.0 : fireLunge ? 3.0 : tooClose ? 2.0 : tooFar ? 1.0 : 0.0;
      act[1] = fireLunge || (dist < 3.1 && !bladeTaken) ? 1.0 : 0.0;
      const chosenLine = bladeTaken ? 0.0 : 1.0;
      act[2] = chosenLine;
      const wCode = Math.round(obs[42]);
      const epeePitch = oppTipY > 1.28 ? -0.36 : oppTipY < 1.0 ? -0.14 : -0.26;
      const foilPitch = oppTipY > 1.26 ? -0.28 : -0.22;
      const sabrePitch = oppTipY > 1.26 ? -0.2 : -0.12;
      act[3] = wCode === 0 ? epeePitch : wCode === 1 ? foilPitch : sabrePitch;
      act[4] = chosenLine > 0.5 ? -0.22 : 0.2;
      act[5] = 0.0;
      break;
    }
    case 15: { // DISTANCE_BIND_LOCK
      const bladeGap = norm3(obs[21] - obs[36], obs[22] - obs[37], obs[23] - obs[38]);
      const myBl = obs[49];
      const oppBl = obs[50];
      const oppLine = Math.round(obs[13] * 3.0);
      const oppInSixte = oppLine === 1 || oppLine === 3 || oppLine === 5;
      const matchMySixte = sameHanded ? oppInSixte : !oppInSixte;
      const bindLine = matchMySixte ? 1.0 : 0.0;
      const haveBind = oppBl > 0.03 || (bladeGap < 0.2 && myBl < 0.08);
      const fireLock = haveBind && dist <= 2.5;
      const needClose = !fireLock && dist > 2.15;
      const pullReset = !haveBind && dist < 1.95 && rearWall > 0.9;
      act[0] = fireLock ? 3.0 : pullReset ? 2.0 : needClose ? 1.0 : 0.0;
      act[1] = fireLock || dist < 2.9 ? 1.0 : 0.0;
      act[2] = bindLine;
      const wCode = Math.round(obs[42]);
      act[3] = wCode === 0 || wCode === 1 ? -0.24 : -0.14;
      act[4] = bindLine > 0.5 ? -0.22 : 0.2;
      act[5] = 0.0;
      break;
    }
    case 16: { // TEMPO_SNAP_PIL
      const oppFw = Math.round(obs[11] * 7.0);
      const myBl = obs[49];
      const oppTipY = obs[37];
      const closingM = obs[1] * 5.0;
      const oppAdv = closingM > 0.15 || oppFw === 1 || oppFw === 4 || oppFw === 5 || oppFw === 7;
      const bladeTaken = myBl > 0.08;
      const snapPil = !bladeTaken && ((dist <= 2.95 && oppAdv) || dist <= 2.35);
      const fireStopHit = !bladeTaken && dist <= 2.35 && oppAdv;
      const tooClose = dist < 1.95 && rearWall > 0.9 && !fireStopHit;
      const tooFar = dist > 2.75;
      act[0] = bladeTaken && rearWall > 0.9 ? 2.0 : fireStopHit ? 3.0 : tooClose ? 2.0 : tooFar ? 1.0 : 0.0;
      act[1] = snapPil ? 1.0 : 0.0;
      const chosenLine = bladeTaken ? 0.0 : 1.0;
      act[2] = chosenLine;
      const wCode = Math.round(obs[42]);
      const epeePitch = oppTipY > 1.28 ? -0.36 : oppTipY < 1.0 ? -0.14 : -0.26;
      const foilPitch = oppTipY > 1.26 ? -0.28 : -0.22;
      const sabrePitch = oppTipY > 1.26 ? -0.2 : -0.12;
      act[3] = wCode === 0 ? epeePitch : wCode === 1 ? foilPitch : sabrePitch;
      act[4] = chosenLine > 0.5 ? -0.22 : 0.2;
      act[5] = 0.0;
      break;
    }
    case 17: { // OPP_FLECHE_RUSH (in no-flèche engine, footwork 5 falls back cleanly to lunge 3)
      const myBl = obs[49];
      const oppTipY = obs[37];
      const heavyBeat = myBl > 0.25;
      const rushLine = sameHanded ? 0.0 : 1.0;
      const inRange = dist <= 3.1 && !heavyBeat;
      const inLungeRange = dist <= 2.3 && sameHanded && !heavyBeat;
      act[0] = heavyBeat && rearWall > 0.9 ? 2.0 : inLungeRange ? 3.0 : inRange ? 3.0 : 1.0;
      act[1] = heavyBeat ? 0.0 : 1.0;
      act[2] = rushLine;
      const wCode = Math.round(obs[42]);
      act[3] = wCode === 0 ? (oppTipY > 1.28 ? -0.34 : -0.24) : wCode === 1 ? (oppTipY > 1.26 ? -0.26 : -0.2) : (oppTipY > 1.26 ? -0.18 : -0.1);
      act[4] = sameHanded ? 0.2 : -0.3;
      act[5] = 0.0;
      break;
    }
    case 18: // IDLE_TARGET
      act[0] = 0.0;
      act[1] = 0.0;
      act[2] = 1.0;
      act[3] = -0.1;
      act[4] = 0.0;
      act[5] = 0.0;
      break;
  }
  return act;
}

class BoutSegmentTracker {
  private readonly weaponIdx: number;
  private readonly v9Mode: boolean;

  consecLosses = 0;
  consecWins = 0;
  lastTouchOutcome = 0;
  prevMode = 4;
  oppFatigueEst = 0;

  segSteps = 0;
  oppDistSum = 0;
  oppDistMin = 4.0;
  oppMomMax = 0;
  oppMomSum = 0;
  oppLungeSum = 0;
  oppParrySum = 0;
  bladeContactSum = 0;
  closingSum = 0;
  oppArmSum = 0;
  oppLowSum = 0;
  oppHiGearSum = 0;
  myMomMax = 0;
  myHiGearSum = 0;
  myDistSum = 0;

  constructor(weaponIdx: number, v9Mode: boolean) {
    this.weaponIdx = weaponIdx;
    this.v9Mode = v9Mode;
  }

  resetBout(): void {
    this.consecLosses = 0;
    this.consecWins = 0;
    this.lastTouchOutcome = 0;
    this.prevMode = 4;
    this.oppFatigueEst = 0;
    this.resetSegment();
  }

  resetSegment(): void {
    this.segSteps = 0;
    this.oppDistSum = 0;
    this.oppDistMin = 4.0;
    this.oppMomMax = 0;
    this.oppMomSum = 0;
    this.oppLungeSum = 0;
    this.oppParrySum = 0;
    this.bladeContactSum = 0;
    this.closingSum = 0;
    this.oppArmSum = 0;
    this.oppLowSum = 0;
    this.oppHiGearSum = 0;
    this.myMomMax = 0;
    this.myHiGearSum = 0;
    this.myDistSum = 0;
  }

  update(obs: Float32Array): void {
    const dist = obs[0] * 7.0;
    const closing = obs[1] * 5.0;
    const oppFw = Math.round(obs[10] * 7.0);
    const oppArm = obs[12];
    const bladeGap = norm3(obs[21] - obs[36], obs[22] - obs[37], obs[23] - obs[38]);
    const oppStVal = obs.length > 54 ? obs[54] : 0;
    const oppLow = oppStVal > 0.75 ? 1 : 0;
    const myMom = obs.length >= 71 ? obs[69] : 0;
    const oppMom = obs.length >= 71 ? obs[70] : 0;

    this.segSteps += 1;
    this.oppDistSum += dist;
    if (dist < this.oppDistMin) this.oppDistMin = dist;
    if (oppMom > this.oppMomMax) this.oppMomMax = oppMom;
    this.oppMomSum += oppMom;
    if (oppFw === 4 || oppFw === 5) this.oppLungeSum += 1;
    if (bladeGap < 0.25 && oppArm < 0.75) this.oppParrySum += 1;
    if (bladeGap < 0.22) this.bladeContactSum += 1;
    this.closingSum += closing;
    this.oppArmSum += oppArm;
    this.oppLowSum += oppLow;
    if (oppMom >= 0.5) this.oppHiGearSum += 1;
    if (myMom > this.myMomMax) this.myMomMax = myMom;
    if (myMom >= 0.5) this.myHiGearSum += 1;
    this.myDistSum += dist;

    if (this.v9Mode) {
      const oppEffort =
        (oppFw === 4 || oppFw === 5 ? 0.035 : 0) +
        (oppStVal > 0.25 ? 0.008 : 0) -
        (oppStVal < -0.5 ? 0.015 : 0) -
        (oppFw === 0 ? 0.004 : 0);
      this.oppFatigueEst = clamp(this.oppFatigueEst + oppEffort, 0, 1);
    }
  }

  recordTouchOutcome(scored: boolean, conceded: boolean): void {
    if (scored && !conceded) {
      this.lastTouchOutcome = 1;
      this.consecWins = Math.min(this.consecWins + 1, 5);
      this.consecLosses = 0;
    } else if (conceded && !scored) {
      this.lastTouchOutcome = -1;
      this.consecLosses = Math.min(this.consecLosses + 1, 5);
      this.consecWins = 0;
    } else if (scored && conceded) {
      this.lastTouchOutcome = 0;
    }
  }

  buildToken(obs: Float32Array, archIdx: number, sameHanded: boolean, stepDt: number): Float32Array {
    const out = new Float32Array(this.v9Mode ? 45 : 40);
    const denom = Math.max(this.segSteps, 1.0);
    const hasData = this.segSteps > 0.5;

    const mySc = obs.length >= 66 ? obs[64] : 0;
    const oppSc = obs.length >= 66 ? obs[65] : 0;
    out[0] = mySc;
    out[1] = oppSc;
    out[2] = mySc - oppSc;
    out[3] = obs[45];
    out[4] = this.lastTouchOutcome;
    out[5] = this.consecLosses / 5.0;
    out[6] = this.consecWins / 5.0;
    out[7] = clamp((this.segSteps * stepDt) / 5.0, 0, 1);

    const archC = clamp(archIdx, 0, 8);
    if (archC < 4) out[8 + archC] = 1.0;
    else if (archC === 4) out[34] = 1.0;
    else if (archC === 5) out[35] = 1.0;
    else if (archC === 6) {
      out[34] = 1.0;
      out[35] = 1.0;
    } else if (archC === 7) {
      out[34] = -1.0;
      out[35] = 1.0;
    } else if (archC === 8) {
      out[34] = 1.0;
      out[35] = -1.0;
    }
    out[12 + this.weaponIdx] = 1.0;
    out[15] = obs.length >= 69 ? obs[67] : 0;
    out[16] = obs.length >= 69 ? obs[68] : 0;
    out[17] = sameHanded ? 1.0 : 0.0;

    out[18] = hasData ? this.oppDistSum / denom / 4.0 : (obs[0] * 7.0) / 4.0;
    out[19] = hasData ? this.oppDistMin / 4.0 : (obs[0] * 7.0) / 4.0;
    out[20] = this.oppMomMax;
    out[21] = this.oppMomSum / denom;
    out[22] = this.oppLungeSum / denom;
    out[23] = this.oppParrySum / denom;
    out[24] = this.bladeContactSum / denom;
    out[25] = clamp(this.closingSum / denom / 3.0, -1, 1);
    out[26] = this.oppArmSum / denom;
    out[27] = this.oppLowSum / denom;
    out[28] = this.oppHiGearSum / denom;

    if (this.prevMode >= 0 && this.prevMode < 5) out[29 + this.prevMode] = 1.0;
    out[36] = this.myMomMax;
    out[37] = this.myHiGearSum / denom;
    out[38] = hasData ? this.myDistSum / denom / 4.0 : (obs[0] * 7.0) / 4.0;
    out[39] = obs[53];

    if (this.v9Mode) {
      const scoreLim = obs.length >= 67 ? obs[66] : 1.0;
      out[40] = scoreLim <= 0.4 ? 1.0 : 0.0;
      out[41] = clamp(scoreLim - Math.max(mySc, oppSc), 0, 1);
      out[42] = this.oppFatigueEst;
      out[43] = obs[53] - (1.0 - this.oppFatigueEst);
      out[44] = this.prevMode === 5 ? 1.0 : 0.0;
    }
    return out;
  }
}

export class V14OnnxBotEngine {
  private ort: typeof OrtModule | null = null;
  private rosterCache: V14RosterEntry[] | null = null;
  private tier1Promise: Promise<SharedTier1Models> | null = null;
  private tier1: SharedTier1Models | null = null;
  private weaponCache = new Map<WeaponMode, WeaponTierModels>();
  private weaponPromises = new Map<WeaponMode, Promise<WeaponTierModels>>();

  // Active bout state
  private activeBot: V14RosterEntry | null = null;
  private activeWeaponModels: WeaponTierModels | null = null;
  private rng = new Rng(42);
  private obsQueue: Float32Array[] = [];
  private prevRaw: Float32Array | null = null;

  private activeSkillId = 0;
  private skillTicks = 0;
  private curOptIdx = -1;
  private subTicks = 0;
  private step15HzCount = 0;
  private tickCounter = 0;

  private prevOppLunging = false;
  private prevOppRow = false;
  private prevOppRecovering = false;
  private prevOppExt = 0;

  // Neural caches
  private hA: Float32Array = new Float32Array(HID_A);
  private hB: Float32Array = new Float32Array(HID_B);
  private hC: Float32Array = new Float32Array(HID_C);
  private kvCache: Float32Array = new Float32Array(1);
  private kvMask: Float32Array = new Float32Array(1);
  private metaKCache: Float32Array = new Float32Array(1);
  private metaVCache: Float32Array = new Float32Array(1);
  private metaKvMask: Float32Array = new Float32Array(1);

  private tracker: BoutSegmentTracker | null = null;
  private activeMode = 4;
  private activeGate = 1.0;
  private decsSinceMeta = 999;
  private prevS1 = 0;
  private prevS2 = 0;
  private prevTimeRem = 1.0;

  private cachedAction: V14Action = {
    footwork: 0,
    arm: 0,
    line: 1,
    wristPitch: 0,
    wristYaw: 0,
    stance: 0,
  };

  async loadRoster(): Promise<V14RosterEntry[]> {
    if (this.rosterCache) return this.rosterCache;
    const resp = await fetch(assetUrl("./bots/v14/roster.json"), { cache: "no-cache" });
    if (!resp.ok) throw new Error(`Failed to load v14 roster (${resp.status})`);
    const data = (await resp.json()) as { bots: V14RosterEntry[] };
    this.rosterCache = data.bots;
    return this.rosterCache;
  }

  private async ensureOrt(): Promise<typeof OrtModule> {
    if (this.ort) return this.ort;
    const mod = await import("onnxruntime-web/wasm");
    mod.env.wasm.wasmPaths = assetUrl("./ort/");
    mod.env.wasm.numThreads = 1;
    mod.env.wasm.simd = true;
    this.ort = mod;
    return mod;
  }

  private async createSession(relPath: string): Promise<OrtModule.InferenceSession> {
    const ort = await this.ensureOrt();
    return ort.InferenceSession.create(assetUrl(relPath), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }

  private async ensureTier1(): Promise<SharedTier1Models> {
    if (this.tier1) return this.tier1;
    if (!this.tier1Promise) {
      this.tier1Promise = Promise.all([
        this.createSession("./bots/v14/skills_a.onnx"),
        this.createSession("./bots/v14/skills_b.onnx"),
        this.createSession("./bots/v14/skills_c.onnx"),
      ])
        .then(([a, b, c]) => {
          this.tier1 = { a, b, c };
          return this.tier1;
        })
        .catch((err) => {
          this.tier1Promise = null;
          throw err;
        });
    }
    return this.tier1Promise;
  }

  private async ensureWeaponModels(weapon: WeaponMode): Promise<WeaponTierModels> {
    const cached = this.weaponCache.get(weapon);
    if (cached) return cached;
    let pending = this.weaponPromises.get(weapon);
    if (!pending) {
      pending = Promise.all([
        this.createSession(`./bots/v14/tactics_${weapon}.onnx`),
        fetch(assetUrl(`./bots/v14/tactics_${weapon}_meta.json`)).then((r) => r.json() as Promise<TacticsMeta>),
        this.createSession(`./bots/v14/meta_${weapon}.onnx`),
        fetch(assetUrl(`./bots/v14/meta_${weapon}_meta.json`)).then((r) => r.json() as Promise<MetaTransformerMeta>),
      ])
        .then(([tactics, tacticsMeta, meta, metaMeta]) => {
          const entry: WeaponTierModels = { tactics, tacticsMeta, meta, metaMeta };
          this.weaponCache.set(weapon, entry);
          return entry;
        })
        .catch((err) => {
          this.weaponPromises.delete(weapon);
          throw err;
        });
      this.weaponPromises.set(weapon, pending);
    }
    return pending;
  }

  async selectBot(botId: string, seed = 42): Promise<V14RosterEntry> {
    const roster = await this.loadRoster();
    const bot = roster.find((b) => b.id === botId);
    if (!bot) throw new Error(`Unknown v14.2 bot: ${botId}`);

    const [, weaponModels] = await Promise.all([
      this.ensureTier1(),
      this.ensureWeaponModels(bot.weapon),
    ]);

    this.activeBot = bot;
    this.activeWeaponModels = weaponModels;
    this.reset(seed);
    return bot;
  }

  reset(seed = 42): void {
    this.rng = new Rng(seed);
    this.obsQueue = [];
    this.prevRaw = null;
    this.tickCounter = 0;

    if (!this.activeBot || !this.activeWeaponModels) return;
    const { tacticsMeta, metaMeta } = this.activeWeaponModels;
    const isSabre = this.activeBot.weapon === "sabre";

    this.activeSkillId = this.activeBot.primarySkillId;
    this.skillTicks = 0;
    this.curOptIdx = -1;
    this.subTicks = 0;
    this.step15HzCount = 0;
    this.prevOppLunging = false;
    this.prevOppRow = false;
    this.prevOppRecovering = false;
    this.prevOppExt = 0;

    this.hA = new Float32Array(HID_A);
    this.hB = new Float32Array(HID_B);
    this.hC = new Float32Array(HID_C);
    this.kvCache = new Float32Array(2 * tacticsMeta.n_layers * tacticsMeta.seq_len * tacticsMeta.hidden_dim);
    this.kvMask = new Float32Array(tacticsMeta.seq_len);

    this.metaKCache = new Float32Array(metaMeta.cache_layers * metaMeta.seq_len * metaMeta.d_model);
    this.metaVCache = new Float32Array(metaMeta.cache_layers * metaMeta.seq_len * metaMeta.d_model);
    this.metaKvMask = new Float32Array(metaMeta.seq_len);

    this.tracker = new BoutSegmentTracker(WEAPON_TO_IDX[this.activeBot.weapon], metaMeta.v9_mode);
    this.activeMode = Math.min(4, metaMeta.num_modes - 1);
    this.activeGate = 1.0;
    this.decsSinceMeta = 999;
    this.prevS1 = 0;
    this.prevS2 = 0;
    this.prevTimeRem = 1.0;

    this.cachedAction = {
      footwork: 0,
      arm: 0,
      line: isSabre ? 7 : 1,
      wristPitch: 0,
      wristYaw: 0,
      stance: 0,
    };
  }

  /** Push a 60 Hz observation into the perception delay buffer. */
  pushObservation(obs: Float32Array): void {
    const delay = this.activeBot?.perceptionDelayTicks ?? 8;
    const copy = new Float32Array(obs);
    this.obsQueue.push(copy);
    if (this.obsQueue.length > delay + 1) {
      this.obsQueue.shift();
    }
  }

  getLatestAction(): V14Action {
    return this.cachedAction;
  }

  private resetSkillState(newSkillId: number): void {
    if (!this.activeWeaponModels) return;
    const { tacticsMeta } = this.activeWeaponModels;
    this.activeSkillId = newSkillId;
    this.skillTicks = 0;
    this.curOptIdx = -1;
    this.subTicks = 0;
    this.step15HzCount = 0;
    this.hA.fill(0);
    this.hB.fill(0);
    this.hC.fill(0);
    this.kvCache = new Float32Array(2 * tacticsMeta.n_layers * tacticsMeta.seq_len * tacticsMeta.hidden_dim);
    this.kvMask = new Float32Array(tacticsMeta.seq_len);
  }

  private isFinishing(): boolean {
    if (!this.activeWeaponModels || this.curOptIdx < 0 || this.subTicks > 6) return false;
    const skill = this.activeWeaponModels.tacticsMeta.skills[this.activeSkillId];
    const opt = skill?.options[this.curOptIdx];
    return opt ? FINISHING_LABELS.has(opt.label) : false;
  }

  private sampleOption(logits: Float32Array, temperature: number): number {
    const n = logits.length;
    if (temperature <= 1e-4) {
      let best = 0;
      for (let i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
      return best;
    }
    const z = new Float64Array(n);
    for (let i = 0; i < n; i++) z[i] = logits[i] / temperature;

    // Top-3 filtering matching TacticalSkillV5._sample_option
    if (n > 3) {
      const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => z[b] - z[a]);
      const keep = new Set(idx.slice(0, 3));
      for (let i = 0; i < n; i++) if (!keep.has(i)) z[i] = -1e9;
    }
    let maxV = -Infinity;
    for (let i = 0; i < n; i++) if (z[i] > maxV) maxV = z[i];
    const probs = new Float64Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const e = Math.exp(z[i] - maxV);
      probs[i] = e;
      sum += e;
    }
    for (let i = 0; i < n; i++) probs[i] /= sum;
    return this.rng.choice(probs);
  }

  private async stepMeta(
    raw: Float32Array,
    localSkillId: number,
    sameHanded: boolean,
  ): Promise<{ bias: number[]; temp: number }> {
    const ort = this.ort!;
    const { meta, metaMeta } = this.activeWeaponModels!;
    const tracker = this.tracker!;
    const isSabre = this.activeBot!.weapon === "sabre";
    const stepDt = (4 * (isSabre ? 2 : 3)) / 60.0;

    const s1 = raw.length >= 66 ? Math.round(raw[64] * 15.0) : 0;
    const s2 = raw.length >= 66 ? Math.round(raw[65] * 15.0) : 0;
    const tRem = raw[45];
    if (s1 < this.prevS1 || s2 < this.prevS2 || (s1 === 0 && s2 === 0 && tRem > this.prevTimeRem + 0.05)) {
      this.metaKCache.fill(0);
      this.metaVCache.fill(0);
      this.metaKvMask.fill(0);
      tracker.resetBout();
      this.activeMode = Math.min(4, metaMeta.num_modes - 1);
      this.decsSinceMeta = 999;
      this.prevS1 = 0;
      this.prevS2 = 0;
      this.prevTimeRem = 1.0;
    }

    const touchHappened = s1 > this.prevS1 || s2 > this.prevS2;
    if (touchHappened) {
      tracker.recordTouchOutcome(s1 > this.prevS1, s2 > this.prevS2);
    }
    this.prevS1 = s1;
    this.prevS2 = s2;
    this.prevTimeRem = tRem;

    tracker.update(raw);
    this.decsSinceMeta += 1;

    if (touchHappened || this.decsSinceMeta >= metaMeta.seg_decs) {
      const archIdx = Math.floor(localSkillId / 2);
      const xM = tracker.buildToken(raw, archIdx, sameHanded, stepDt);

      const feeds: Record<string, OrtModule.Tensor> = {
        x: new ort.Tensor("float32", xM, [1, metaMeta.in_dim]),
        k_cache: new ort.Tensor("float32", this.metaKCache, [metaMeta.cache_layers, 1, metaMeta.seq_len, metaMeta.d_model]),
        v_cache: new ort.Tensor("float32", this.metaVCache, [metaMeta.cache_layers, 1, metaMeta.seq_len, metaMeta.d_model]),
        kv_mask: new ort.Tensor("float32", this.metaKvMask, [1, metaMeta.seq_len]),
      };
      const results = await meta.run(feeds);
      const logits = results.logits.data as Float32Array;
      const gate = results.gate.data as Float32Array;
      this.metaKCache = new Float32Array(results.k_cache_out.data as Float32Array);
      this.metaVCache = new Float32Array(results.v_cache_out.data as Float32Array);
      this.metaKvMask = new Float32Array(results.kv_mask_out.data as Float32Array);

      if (gate.length > 1) {
        let gMax = -Infinity;
        for (let i = 0; i < gate.length; i++) if (gate[i] > gMax) gMax = gate[i];
        const gp = new Float64Array(gate.length);
        let gSum = 0;
        for (let i = 0; i < gate.length; i++) {
          gp[i] = Math.exp(gate[i] - gMax);
          gSum += gp[i];
        }
        for (let i = 0; i < gate.length; i++) gp[i] /= gSum;
        const gIdx = this.rng.choice(gp);
        this.activeGate = metaMeta.gate_levels[gIdx] ?? 1.0;
      } else {
        this.activeGate = gate[0] ?? 1.0;
      }

      let mMax = -Infinity;
      for (let i = 0; i < logits.length; i++) if (logits[i] > mMax) mMax = logits[i];
      const mp = new Float64Array(logits.length);
      let mSum = 0;
      for (let i = 0; i < logits.length; i++) {
        mp[i] = Math.exp(logits[i] - mMax);
        mSum += mp[i];
      }
      for (let i = 0; i < logits.length; i++) mp[i] /= mSum;
      this.activeMode = this.rng.choice(mp);
      tracker.prevMode = this.activeMode;
      tracker.resetSegment();
      this.decsSinceMeta = 0;
    }

    const row = metaMeta.mode_logit_bias[localSkillId]?.[this.activeMode] ?? new Array(10).fill(0);
    const scaledBias = row.map((v) => v * this.activeGate);
    const temp = metaMeta.mode_temps[this.activeMode] ?? 1.0;
    return { bias: scaledBias, temp };
  }

  /** Step the bot at 15 Hz (call every 4 physics ticks; returns updated V14Action). */
  async step15Hz(): Promise<V14Action> {
    if (!this.activeBot || !this.activeWeaponModels || !this.tier1 || !this.ort) {
      return this.cachedAction;
    }
    const raw = this.obsQueue[0];
    if (!raw) return this.cachedAction;

    const bot = this.activeBot;
    const { tactics, tacticsMeta } = this.activeWeaponModels;
    const ort = this.ort;
    const isSabre = bot.weapon === "sabre";
    const weaponIdx = WEAPON_TO_IDX[bot.weapon];

    const dist = raw[0] * 7.0;
    const closing = raw[1] * 5.0;
    const oppFw = Math.round(raw[10] * 7.0);
    const oppLunging = oppFw === 4 || oppFw === 5;
    const oppRecovering = oppFw === 6;
    const oppArmExt = raw[12];
    const haveRow = raw[43] > 0.5;
    const oppHasRow = raw[44] > 0.5;
    const sameHanded = raw[46] > 0.5;

    // High-level defensive/primary tactical skill switching (matches v14.0 bot decide() structure)
    const defTrigger = isSabre
      ? oppHasRow || oppLunging
      : bot.weapon === "foil"
        ? oppHasRow || (oppLunging && dist < 2.55)
        : oppLunging || (oppArmExt > 0.52 && closing > 0.24 && dist < 2.45);

    if (!this.isFinishing()) {
      if (defTrigger && this.activeSkillId !== bot.defensiveSkillId) {
        this.resetSkillState(bot.defensiveSkillId);
      } else if (
        this.activeSkillId === bot.defensiveSkillId &&
        this.skillTicks >= 20 &&
        (haveRow || (!oppHasRow && !oppLunging && dist > 2.65))
      ) {
        this.resetSkillState(bot.primarySkillId);
      } else if (this.skillTicks >= 180) {
        this.resetSkillState(defTrigger ? bot.defensiveSkillId : bot.primarySkillId);
      }
    }

    const obsDim = tacticsMeta.in_dim - (29 + tacticsMeta.num_skills);
    const prev = this.prevRaw ?? raw;
    const aug = computeKinematicSingle(raw, prev, obsDim, FRAME_SKIP / 60.0);
    const augM =
      tacticsMeta.micro_obs_dim === obsDim
        ? aug
        : computeKinematicSingle(raw, prev, tacticsMeta.micro_obs_dim, FRAME_SKIP / 60.0);
    this.prevRaw = new Float32Array(raw);

    const flipNow =
      (oppLunging && !this.prevOppLunging) ||
      (oppHasRow && !this.prevOppRow) ||
      (oppRecovering && !this.prevOppRecovering);
    const rowOkForPil = weaponIdx === 0 || (!this.isFinishing() && !haveRow);
    const pilSnapFlip = rowOkForPil && oppArmExt > 0.65 && this.prevOppExt <= 0.65 && dist < 3.2;

    this.prevOppLunging = oppLunging;
    this.prevOppRow = oppHasRow;
    this.prevOppRecovering = oppRecovering;
    this.prevOppExt = oppArmExt;

    if (
      this.step15HzCount % tacticsMeta.decision_every === 0 ||
      this.curOptIdx < 0 ||
      (flipNow && !this.isFinishing()) ||
      pilSnapFlip
    ) {
      const sDiff = raw[47] - raw[48];
      const isTr = sDiff < -0.01 ? 1.0 : 0.0;
      const isLb = raw[47] >= 14.0 / 15.0 - 1e-3 && raw[48] >= 14.0 / 15.0 - 1e-3 ? 1.0 : 0.0;
      const loFeats = encodeLoadoutFeatures(bot.loadout, sameHanded);
      const rearWall = clamp((7.0 + raw[2] * 7.0) / 7.0, 0, 1);
      const bladeGap = clamp(norm3(raw[21] - raw[36], raw[22] - raw[37], raw[23] - raw[38]), 0, 2);

      const xTac = new Float32Array(tacticsMeta.in_dim);
      let off = 0;
      xTac.set(aug, off);
      off += aug.length;
      xTac[off + this.activeSkillId] = 1.0;
      off += tacticsMeta.num_skills;
      xTac[off++] = sDiff;
      xTac[off++] = isTr;
      xTac[off++] = isLb;
      xTac[off++] = raw[1];
      xTac.set(loFeats, off);
      off += 10;
      xTac[off++] = Math.max(this.curOptIdx, 0) / tacticsMeta.num_options;
      xTac[off++] = Math.min(this.subTicks / 18.0, 1.0);
      xTac[off++] = this.subTicks > 0 ? 1.0 : 0.0;
      xTac[off++] = raw[53];
      xTac[off++] = rearWall;
      xTac[off++] = bladeGap;

      const t2Out = await tactics.run({
        x: new ort.Tensor("float32", xTac, [1, tacticsMeta.in_dim]),
        kv_cache: new ort.Tensor("float32", this.kvCache, [2 * tacticsMeta.n_layers, 1, tacticsMeta.seq_len, tacticsMeta.hidden_dim]),
        kv_mask: new ort.Tensor("float32", this.kvMask, [1, tacticsMeta.seq_len]),
      });
      const rawLogits = new Float32Array(t2Out.logits.data as Float32Array);
      this.kvCache = new Float32Array(t2Out.kv_cache_out.data as Float32Array);
      this.kvMask = new Float32Array(t2Out.kv_mask_out.data as Float32Array);

      const { bias, temp: metaTemp } = await this.stepMeta(raw, this.activeSkillId, sameHanded);
      const denomTemp = Math.max(metaTemp, 0.25);
      for (let i = 0; i < rawLogits.length; i++) {
        rawLogits[i] = (rawLogits[i] + (bias[i] ?? 0)) / denomTemp;
      }

      const consecLosses = this.tracker?.consecLosses ?? 0;
      const sampleTemp = consecLosses >= 1 ? 0.35 : 0.42;
      const newOpt = this.sampleOption(rawLogits, sampleTemp);
      if (newOpt !== this.curOptIdx) {
        this.curOptIdx = newOpt;
        this.subTicks = 0;
        this.hA.fill(0);
        this.hB.fill(0);
        this.hC.fill(0);
      }
    }

    const optSpec = tacticsMeta.skills[this.activeSkillId].options[this.curOptIdx];
    let aArr: Float32Array;
    if (optSpec.kind === "ATOM") {
      aArr = stepAtomicSingle(raw, optSpec.local_id, this.subTicks, sameHanded, isSabre);
    } else {
      const g = adjustGoalForHandedness(optSpec.kind, optSpec.local_id, optSpec.goal, sameHanded);
      let sess: OrtModule.InferenceSession;
      let hBuf: Float32Array;
      let nSk: number;
      let hidDim: number;
      if (optSpec.kind === "A") {
        sess = this.tier1.a;
        hBuf = this.hA;
        nSk = tacticsMeta.num_a;
        hidDim = HID_A;
      } else if (optSpec.kind === "B") {
        sess = this.tier1.b;
        hBuf = this.hB;
        nSk = tacticsMeta.num_b;
        hidDim = HID_B;
      } else {
        sess = this.tier1.c;
        hBuf = this.hC;
        nSk = tacticsMeta.num_c;
        hidDim = HID_C;
      }

      const xM = new Float32Array(augM.length + 3 + nSk + 6);
      let p = 0;
      xM.set(augM, p);
      p += augM.length;
      xM[p + weaponIdx] = 1.0;
      p += 3;
      xM[p + optSpec.local_id] = 1.0;
      p += nSk;
      xM.set(g, p);

      const t1Out = await sess.run({
        x: new ort.Tensor("float32", xM, [1, xM.length]),
        h_in: new ort.Tensor("float32", hBuf, [1, 1, hidDim]),
        is_sabre: new ort.Tensor("bool", [isSabre], [1]),
      });
      aArr = new Float32Array(t1Out.act.data as Float32Array);
      const hNext = new Float32Array(t1Out.h_out.data as Float32Array);
      if (optSpec.kind === "A") this.hA = hNext;
      else if (optSpec.kind === "B") this.hB = hNext;
      else this.hC = hNext;

      if (isSabre && Math.round(aArr[0]) === 5) {
        aArr[0] = 3.0;
      }
    }

    this.subTicks += 1;
    this.step15HzCount += 1;
    this.skillTicks += FRAME_SKIP;
    this.tickCounter += FRAME_SKIP;

    this.cachedAction = {
      footwork: clamp(Math.round(aArr[0]), 0, 6),
      arm: clamp(Math.round(aArr[1]), 0, 2),
      line: clamp(Math.round(aArr[2]), 0, 7),
      wristPitch: clamp(aArr[3], -1.0, 1.0),
      wristYaw: clamp(aArr[4], -1.0, 1.0),
      stance: clamp(Math.round(aArr[5]), 0, 3),
    };
    return this.cachedAction;
  }
}
