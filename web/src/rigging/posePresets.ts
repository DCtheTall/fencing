/**
 * Synthetic `sim-core`-compatible skeleton & 16-segment blade pose generator
 * for the standalone Rigging & Pose Studio.
 *
 * Emits the exact flat Float32Array bone-capsule format (8 floats per bone,
 * 16 + N stride with N = 16 blade segments) expected by `Model3DRenderer`.
 */

export type Vec3 = [number, number, number];

export type PosePresetId =
  | "t_pose"
  | "en_garde"
  | "en_garde_high"
  | "en_garde_deep"
  | "en_garde_duck"
  | "full_lunge"
  | "ducking_lunge"
  | "fleche"
  | "lateral_leap"
  | "infight_prime"
  | "infight_quinte"
  | "infight_septime"
  | "parry_1"
  | "parry_2"
  | "parry_3"
  | "parry_4"
  | "parry_5"
  | "parry_6"
  | "parry_7"
  | "parry_8"
  | "wrist_rom_sweep";

export interface PosePresetInfo {
  id: PosePresetId;
  label: string;
  group: "calibration" | "footwork" | "infighting" | "parries" | "animated";
  description: string;
}

export const POSE_PRESETS: PosePresetInfo[] = [
  { id: "t_pose", label: "T-Pose (Rest)", group: "calibration", description: "Raw unposed bind mesh for 1.80 m & y=0 floor calibration" },
  { id: "en_garde", label: "En-Garde", group: "footwork", description: "Standard balanced fencing stance" },
  { id: "en_garde_high", label: "En-Garde High", group: "footwork", description: "Tall upright stance" },
  { id: "en_garde_deep", label: "En-Garde Deep", group: "footwork", description: "Low athletic crouch" },
  { id: "en_garde_duck", label: "Duck", group: "footwork", description: "Deep defensive duck under high line" },
  { id: "full_lunge", label: "Full Lunge", group: "footwork", description: "Explosive full-extension lunge" },
  { id: "ducking_lunge", label: "Ducking Lunge", group: "footwork", description: "160° hip abduction stress test (waist/pelvis/front-knee)" },
  { id: "fleche", label: "Flèche", group: "footwork", description: "Forward-driving running attack" },
  { id: "lateral_leap", label: "Lateral Leap", group: "footwork", description: "Mid-air airborne dodge" },
  { id: "infight_prime", label: "Infight: Prime (1)", group: "infighting", description: "Close-quarters high-elbow Prime retraction" },
  { id: "infight_quinte", label: "Infight: Quinte (5)", group: "infighting", description: "Overhead pronated Quinte guard" },
  { id: "infight_septime", label: "Infight: Duck Septime (7)", group: "infighting", description: "Low crouched Septime retraction" },
  { id: "parry_1", label: "Parry 1 (Prime)", group: "parries", description: "High-inside pronated blade down" },
  { id: "parry_2", label: "Parry 2 (Seconde)", group: "parries", description: "Low-outside pronated" },
  { id: "parry_3", label: "Parry 3 (Tierce)", group: "parries", description: "High-outside pronated (Sabre standard)" },
  { id: "parry_4", label: "Parry 4 (Quarte)", group: "parries", description: "High-inside supinated" },
  { id: "parry_5", label: "Parry 5 (Quinte)", group: "parries", description: "Overhead horizontal head guard" },
  { id: "parry_6", label: "Parry 6 (Sixte)", group: "parries", description: "High-outside supinated (Épée/Foil standard)" },
  { id: "parry_7", label: "Parry 7 (Septime)", group: "parries", description: "Low-inside semicircular" },
  { id: "parry_8", label: "Parry 8 (Octave)", group: "parries", description: "Low-outside supinated" },
  { id: "wrist_rom_sweep", label: "Wrist ROM Sweep", group: "animated", description: "Continuous pronation/supination/deviation/flexion stress sweep" },
];

export interface PoseBuildOptions {
  preset: PosePresetId;
  weapon: "epee" | "foil" | "sabre";
  heightM: number; // nominal 1.80
  leftHanded: boolean;
  bladeBend: number; // -1..+1 elastic curve intensity
  timeSec: number; // for animated presets (wrist_rom_sweep)
  bladeSegments?: number;
}

// Nominal 1.80 m sim-core reference dimensions (meters)
const REF_HEIGHT = 1.80;
const ANKLE_Y = 0.07;
const THIGH_LEN = 0.44;
const SHIN_LEN = 0.44;
const FOOT_LEN = 0.23;
const TORSO_LEN = 0.50;
const NECK_LEN = 0.09;
const MASK_LEN = 0.24;
const PELVIS_HALF_W = 0.11;
const SHOULDER_HALF_W = 0.20;
const UPPER_ARM_LEN = 0.31;
const FOREARM_LEN = 0.29;
const BLADE_LEN = 0.88;

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function norm(a: Vec3, fallback: Vec3 = [0, 1, 0]): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l < 1e-6) return fallback;
  return [a[0] / l, a[1] / l, a[2] / l];
}

/**
 * Exact 2-bone analytical IK solver: places `mid` at exact distances `len1` from `root`
 * and `len2` from `clampedEnd`, bending toward `poleDir`.
 */
function solveTwoBoneIK(
  root: Vec3,
  target: Vec3,
  len1: number,
  len2: number,
  poleDir: Vec3,
): { mid: Vec3; end: Vec3 } {
  const raw = sub(target, root);
  const rawDist = Math.hypot(raw[0], raw[1], raw[2]);
  const dir = rawDist > 1e-5 ? scale(raw, 1 / rawDist) : norm(poleDir, [0, -1, 0]);
  const minD = Math.abs(len1 - len2) + 0.005;
  const maxD = len1 + len2 - 0.002;
  const d = Math.max(minD, Math.min(maxD, rawDist));
  const end = add(root, scale(dir, d));

  // Law of cosines for distance along `dir` and perpendicular offset
  const a = (len1 * len1 - len2 * len2 + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, len1 * len1 - a * a));

  // Project poleDir perpendicular to `dir`
  const poleProj = sub(poleDir, scale(dir, dot(poleDir, dir)));
  let perp = norm(poleProj, [0, 0, 0]);
  if (Math.hypot(perp[0], perp[1], perp[2]) < 1e-4) {
    const fallback: Vec3 = Math.abs(dir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    perp = norm(cross(dir, fallback), [0, 0, 1]);
  }
  const mid = add(add(root, scale(dir, a)), scale(perp, h));
  return { mid, end };
}

interface StanceSpec {
  pelvis: Vec3;
  torsoLeanFwd: number; // +X tilt (radians)
  torsoLeanLat: number; // +Z tilt (radians)
  torsoYaw: number; // sim-core convention: shoulderAxis = fwd*sin(yaw) + right*cos(yaw) (~1.02 rad = 58° en garde)
  frontAnkle: Vec3;
  frontFootDir: Vec3;
  frontKneePole: Vec3;
  rearAnkle: Vec3;
  rearFootDir: Vec3;
  rearKneePole: Vec3;
  swordWristOffset: Vec3; // relative to swordShoulder (at 1.80 m scale)
  swordElbowPole: Vec3;
  offHandOffset: Vec3; // relative to offShoulder (at 1.80 m scale)
  offElbowPole: Vec3;
  bladeDir: Vec3;
}

function getStanceSpec(opts: PoseBuildOptions): StanceSpec {
  const { preset, weapon, timeSec } = opts;
  const isSabre = weapon === "sabre";

  // Default En-Garde baseline matching sim-core (`fencer.rs`: torso_yaw = 1.02 rad, fwd = +X, right = +Z)
  const base: StanceSpec = {
    pelvis: [0.0, 0.82, 0.0],
    torsoLeanFwd: 0.08,
    torsoLeanLat: 0.0,
    torsoYaw: 1.02,
    frontAnkle: [0.38, ANKLE_Y, 0.06],
    frontFootDir: [1.0, 0.0, 0.0],
    frontKneePole: [0.95, 0.0, 0.25],
    rearAnkle: [-0.34, ANKLE_Y, -0.06],
    rearFootDir: [0.18, 0.0, -0.92],
    rearKneePole: [-0.35, 0.0, -0.85],
    swordWristOffset: isSabre ? [0.36, -0.10, -0.04] : [0.38, -0.14, -0.04],
    swordElbowPole: [-0.20, -0.85, 0.45],
    offHandOffset: [-0.22, 0.22, -0.12],
    offElbowPole: [-0.55, -0.70, 0.25],
    bladeDir: isSabre ? [0.65, 0.72, -0.18] : [0.97, 0.20, -0.06],
  };

  switch (preset) {
    case "t_pose":
    case "en_garde":
      return base;

    case "en_garde_high":
      return {
        ...base,
        pelvis: [0.0, 0.90, 0.0],
        torsoLeanFwd: 0.03,
        frontAnkle: [0.26, ANKLE_Y, 0.05],
        rearAnkle: [-0.24, ANKLE_Y, -0.05],
        swordWristOffset: [0.38, -0.08, -0.04],
      };

    case "en_garde_deep":
      return {
        ...base,
        pelvis: [0.0, 0.68, 0.0],
        torsoLeanFwd: 0.14,
        frontAnkle: [0.46, ANKLE_Y, 0.06],
        rearAnkle: [-0.42, ANKLE_Y, -0.06],
        swordWristOffset: [0.40, -0.12, -0.04],
      };

    case "en_garde_duck":
      return {
        ...base,
        pelvis: [0.0, 0.56, 0.0],
        torsoLeanFwd: 0.42,
        frontAnkle: [0.48, ANKLE_Y, 0.06],
        rearAnkle: [-0.42, ANKLE_Y, -0.06],
        swordWristOffset: [0.46, 0.08, -0.04],
        offHandOffset: [-0.28, 0.06, -0.14],
        bladeDir: [0.92, 0.38, -0.05],
      };

    case "full_lunge":
      return {
        ...base,
        pelvis: [0.24, 0.62, 0.0],
        torsoLeanFwd: 0.26,
        torsoYaw: 1.08,
        frontAnkle: [0.80, ANKLE_Y, 0.06],
        frontFootDir: [1.0, 0.0, 0.0],
        rearAnkle: [-0.48, ANKLE_Y, -0.06],
        rearFootDir: [0.18, 0.0, -0.92],
        swordWristOffset: [0.57, -0.02, -0.02],
        swordElbowPole: [-0.15, -0.85, 0.40],
        offHandOffset: [-0.52, -0.16, -0.12],
        offElbowPole: [-0.35, -0.85, 0.25],
        bladeDir: isSabre ? [0.96, 0.12, -0.04] : [0.995, 0.04, -0.02],
      };

    case "ducking_lunge":
      return {
        ...base,
        pelvis: [0.28, 0.48, 0.0],
        torsoLeanFwd: 0.60,
        torsoYaw: 1.12,
        frontAnkle: [0.82, ANKLE_Y, 0.06],
        frontFootDir: [1.0, 0.0, 0.0],
        rearAnkle: [-0.46, ANKLE_Y, -0.06],
        rearFootDir: [0.18, 0.0, -0.92],
        swordWristOffset: [0.57, 0.06, -0.02],
        swordElbowPole: [-0.15, -0.85, 0.40],
        offHandOffset: [-0.48, -0.04, -0.14],
        offElbowPole: [-0.30, -0.85, 0.30],
        bladeDir: [0.96, 0.26, -0.04],
      };

    case "fleche":
      return {
        ...base,
        pelvis: [0.22, 0.80, 0.0],
        torsoLeanFwd: 0.56,
        torsoYaw: 0.86,
        frontAnkle: [0.34, ANKLE_Y, 0.06],
        frontFootDir: [1.0, 0.0, 0.0],
        rearAnkle: [-0.38, 0.26, -0.10],
        rearFootDir: [0.65, -0.35, -0.50],
        swordWristOffset: [0.58, 0.04, -0.02],
        offHandOffset: [-0.44, -0.22, -0.14],
        bladeDir: [0.99, 0.08, -0.03],
      };

    case "lateral_leap":
      return {
        ...base,
        pelvis: [0.0, 0.84, 0.10],
        torsoLeanFwd: 0.10,
        torsoLeanLat: -0.14,
        frontAnkle: [0.34, ANKLE_Y + 0.02, 0.16],
        frontFootDir: [1.0, 0.0, 0.0],
        rearAnkle: [-0.32, ANKLE_Y + 0.02, 0.04],
        rearFootDir: [0.18, 0.0, -0.92],
        swordWristOffset: [0.44, -0.08, -0.04],
        offHandOffset: [-0.28, 0.24, -0.16],
        bladeDir: [0.95, 0.22, -0.10],
      };

    case "infight_prime":
      return {
        ...base,
        pelvis: [0.0, 0.78, 0.0],
        torsoLeanFwd: 0.10,
        swordWristOffset: [0.14, 0.18, -0.18],
        swordElbowPole: [-0.45, 0.82, 0.65],
        bladeDir: [0.58, -0.78, -0.18],
      };

    case "infight_quinte":
      return {
        ...base,
        pelvis: [0.0, 0.76, 0.0],
        torsoLeanFwd: 0.12,
        swordWristOffset: [0.10, 0.36, 0.06],
        swordElbowPole: [0.32, -0.15, 0.88],
        bladeDir: [0.22, 0.14, -0.96],
      };

    case "infight_septime":
      return {
        ...base,
        pelvis: [0.0, 0.58, 0.0],
        torsoLeanFwd: 0.36,
        frontAnkle: [0.46, ANKLE_Y, 0.06],
        rearAnkle: [-0.42, ANKLE_Y, -0.06],
        swordWristOffset: [0.18, -0.18, -0.18],
        swordElbowPole: [0.15, -0.85, -0.40],
        bladeDir: [0.80, -0.52, -0.24],
      };

    case "parry_1":
      return {
        ...base,
        swordWristOffset: [0.24, 0.08, -0.18],
        swordElbowPole: [-0.30, 0.60, 0.70],
        bladeDir: [0.62, -0.74, -0.22],
      };
    case "parry_2":
      return {
        ...base,
        swordWristOffset: [0.36, -0.24, 0.10],
        swordElbowPole: [-0.15, -0.80, 0.60],
        bladeDir: [0.82, -0.52, 0.22],
      };
    case "parry_3":
      return {
        ...base,
        swordWristOffset: [0.36, -0.08, 0.08],
        swordElbowPole: [-0.20, -0.85, 0.45],
        bladeDir: [0.70, 0.68, 0.18],
      };
    case "parry_4":
      return {
        ...base,
        swordWristOffset: [0.30, -0.06, -0.18],
        swordElbowPole: [-0.15, -0.92, 0.30],
        bladeDir: [0.86, 0.42, -0.24],
      };
    case "parry_5":
      return {
        ...base,
        swordWristOffset: [0.26, 0.30, 0.04],
        swordElbowPole: [0.32, -0.15, 0.88],
        bladeDir: [0.18, 0.12, -0.97],
      };
    case "parry_6":
      return {
        ...base,
        swordWristOffset: [0.38, -0.08, 0.06],
        swordElbowPole: [-0.20, -0.85, 0.45],
        bladeDir: [0.92, 0.32, 0.18],
      };
    case "parry_7":
      return {
        ...base,
        swordWristOffset: [0.32, -0.22, -0.16],
        swordElbowPole: [-0.10, -0.92, 0.25],
        bladeDir: [0.80, -0.52, -0.26],
      };
    case "parry_8":
      return {
        ...base,
        swordWristOffset: [0.38, -0.24, 0.10],
        swordElbowPole: [-0.15, -0.85, 0.45],
        bladeDir: [0.84, -0.46, 0.24],
      };

    case "wrist_rom_sweep": {
      if (weapon === "sabre") {
        // Authentic Sabre line-change & cut drill:
        // Tierce (3) -> Quarte (4) -> Quinte (5) -> Head Cut -> Flank Cut -> Seconde (2) -> Prime (1) -> Tierce (3)
        const keys: Array<{ wrist: Vec3; pole: Vec3; blade: Vec3 }> = [
          // 0: Tierce (3) / En Garde (high outside)
          { wrist: [0.36, -0.08, 0.08], pole: [-0.20, -0.85, 0.45], blade: [0.70, 0.68, 0.18] },
          // 1: Quarte (4) (high inside)
          { wrist: [0.30, -0.06, -0.18], pole: [-0.15, -0.92, 0.30], blade: [0.80, 0.56, -0.22] },
          // 2: Quinte (5) (overhead head guard)
          { wrist: [0.26, 0.30, 0.04], pole: [0.32, -0.15, 0.88], blade: [0.18, 0.14, -0.97] },
          // 3: Head Cut (full forward extension)
          { wrist: [0.54, 0.06, 0.02], pole: [-0.10, -0.75, 0.45], blade: [0.96, 0.24, -0.06] },
          // 4: Flank Cut (outside horizontal cut)
          { wrist: [0.50, -0.02, 0.12], pole: [-0.15, -0.70, 0.60], blade: [0.84, 0.18, -0.50] },
          // 5: Seconde (2) (low outside parry, elbow lifted slightly to keep wrist natural)
          { wrist: [0.36, -0.16, 0.12], pole: [-0.20, -0.20, 0.85], blade: [0.82, -0.52, 0.22] },
          // 6: Prime (1) (low inside parry, high elbow, pronated — fingers facing down)
          { wrist: [0.24, 0.08, -0.18], pole: [-0.30, 0.60, 0.70], blade: [0.64, -0.74, -0.22] },
          // 7: Smooth pronated recovery (keeps fingers facing down as elbow drops, avoiding wrist twist)
          { wrist: [0.34, -0.06, -0.06], pole: [-0.20, -0.65, 0.65], blade: [0.88, -0.28, -0.36] },
          // 8: Sixte (6) (smoothly unrolls to neutral high-outside before looping back to Tierce 3)
          { wrist: [0.38, -0.08, 0.06], pole: [-0.20, -0.85, 0.45], blade: [0.92, 0.32, 0.18] },
        ];
        const segDur = 1.25;
        const n = keys.length;
        const cyc = ((timeSec / segDur) % n + n) % n;
        const i0 = Math.floor(cyc);
        const i1 = (i0 + 1) % n;
        const u = cyc - i0;
        const s = u * u * (3 - 2 * u);
        const lerp3 = (a: Vec3, b: Vec3, f: number): Vec3 => [
          a[0] + (b[0] - a[0]) * f,
          a[1] + (b[1] - a[1]) * f,
          a[2] + (b[2] - a[2]) * f,
        ];
        const k0 = keys[i0];
        const k1 = keys[i1];
        return {
          ...base,
          swordWristOffset: lerp3(k0.wrist, k1.wrist, s),
          swordElbowPole: norm(lerp3(k0.pole, k1.pole, s), [-0.2, -0.85, 0.45]),
          bladeDir: norm(lerp3(k0.blade, k1.blade, s), [0.7, 0.68, 0.18]),
        };
      }
      // Point weapons (Épée / Foil): continuous pronation/supination, ulnar/radial, flex/ext, and overhead Quinte
      const t = timeSec * 1.15;
      const elev = Math.sin(t * 0.7) * 0.26; // reaches overhead Quinte at peak
      const lat = Math.cos(t * 1.0) * 0.20;
      const bladePitch = Math.sin(t * 1.35) * 0.85;
      const bladeYaw = Math.cos(t * 0.95) * 0.90;
      const cp = Math.cos(bladePitch);
      const bladeDir: Vec3 = [
        Math.max(0.15, cp * Math.cos(bladeYaw)),
        Math.sin(bladePitch),
        cp * Math.sin(bladeYaw),
      ];
      return {
        ...base,
        swordWristOffset: [0.36 + Math.sin(t * 0.5) * 0.08, -0.02 + elev, -0.02 + lat],
        swordElbowPole: [-0.10 + Math.max(0, elev) * 0.8, -0.80 + Math.max(0, elev) * 1.6, 0.55],
        bladeDir: norm(bladeDir, [1, 0, 0]),
      };
    }
  }
}

function writeBone(
  out: Float32Array,
  idx: number,
  a: Vec3,
  b: Vec3,
  radius: number,
  style: number,
): void {
  const o = idx * 8;
  out[o + 0] = a[0];
  out[o + 1] = a[1];
  out[o + 2] = a[2];
  out[o + 3] = radius;
  out[o + 4] = b[0];
  out[o + 5] = b[1];
  out[o + 6] = b[2];
  out[o + 7] = style;
}

/**
 * Generates a single-fencer (P1) `Float32Array` bone buffer (`16 + bladeSegments` bones)
 * matching `sim-core`'s exact skeleton contract.
 */
export function buildSyntheticFencerBones(opts: PoseBuildOptions): {
  bones: Float32Array;
  boneCount: number;
} {
  const N = Math.max(4, Math.min(32, opts.bladeSegments ?? 16));
  const boneCount = 16 + N;
  const bones = new Float32Array(boneCount * 8);
  const s = Math.max(0.85, Math.min(1.20, opts.heightM / REF_HEIGHT));
  const spec = getStanceSpec(opts);

  const pelvis: Vec3 = [spec.pelvis[0] * s, spec.pelvis[1] * s, spec.pelvis[2] * s];

  // Torso frame matching sim-core (`fencer.rs:2660-2666`):
  // fwd = (+1, 0, 0), up = (0, 1, 0), right = (0, 0, +1).
  // shoulderAxis = fwd * sin(yaw) + right * cos(yaw), pointing from offShoulder -> swordShoulder.
  const cf = Math.cos(spec.torsoLeanFwd);
  const sf = Math.sin(spec.torsoLeanFwd);
  const cl = Math.cos(spec.torsoLeanLat);
  const sl = Math.sin(spec.torsoLeanLat);
  const torsoUp = norm([sf * cl, cf * cl, sl], [0, 1, 0]);

  const rawShoulder: Vec3 = [Math.sin(spec.torsoYaw), 0, Math.cos(spec.torsoYaw)];
  const torsoSide = norm(
    sub(rawShoulder, scale(torsoUp, dot(rawShoulder, torsoUp))),
    [1, 0, 0],
  );

  const chest = add(pelvis, scale(torsoUp, TORSO_LEN * s));
  // Head stays mostly upright even during deep torso lean
  const headUp = norm(add(scale([0, 1, 0], 0.72), scale(torsoUp, 0.28)), [0, 1, 0]);
  const neck = add(chest, scale(headUp, NECK_LEN * s));
  const headTop = add(neck, scale(headUp, MASK_LEN * s));

  // Hips & Shoulders (swordShoulder & frontHip along +torsoSide; offShoulder & rearHip along -torsoSide)
  const frontHip = add(pelvis, scale(torsoSide, PELVIS_HALF_W * s));
  const rearHip = add(pelvis, scale(torsoSide, -PELVIS_HALF_W * s));
  const swordShoulder = add(chest, scale(torsoSide, SHOULDER_HALF_W * s));
  const offShoulder = add(chest, scale(torsoSide, -SHOULDER_HALF_W * s));

  // Legs (2-bone IK preserving exact 0.44*s thigh & 0.44*s shin!)
  const fAnkleTarget: Vec3 = [
    spec.frontAnkle[0] * s,
    Math.max(ANKLE_Y * s, spec.frontAnkle[1] * s),
    spec.frontAnkle[2] * s,
  ];
  const fFootDir = norm(spec.frontFootDir, [1, 0, 0]);
  const fLeg = solveTwoBoneIK(frontHip, fAnkleTarget, THIGH_LEN * s, SHIN_LEN * s, spec.frontKneePole);
  const frontKnee = fLeg.mid;
  const frontAnkle = fLeg.end;
  const frontToe = add(frontAnkle, scale(fFootDir, FOOT_LEN * s));

  const rAnkleTarget: Vec3 = [
    spec.rearAnkle[0] * s,
    Math.max(ANKLE_Y * s, spec.rearAnkle[1] * s),
    spec.rearAnkle[2] * s,
  ];
  const rFootDir = norm(spec.rearFootDir, [0.18, 0, -0.92]);
  const rLeg = solveTwoBoneIK(rearHip, rAnkleTarget, THIGH_LEN * s, SHIN_LEN * s, spec.rearKneePole);
  const rearKnee = rLeg.mid;
  const rearAnkle = rLeg.end;
  const rearToe = add(rearAnkle, scale(rFootDir, FOOT_LEN * s));

  // Arms (2-bone IK preserving exact 0.31*s upper arm & 0.29*s forearm)
  const swordWristTarget = add(swordShoulder, scale(spec.swordWristOffset, s));
  const sArm = solveTwoBoneIK(
    swordShoulder,
    swordWristTarget,
    UPPER_ARM_LEN * s,
    FOREARM_LEN * s,
    spec.swordElbowPole,
  );
  const swordElbow = sArm.mid;
  const swordWrist = sArm.end;

  const offHandTarget = add(offShoulder, scale(spec.offHandOffset, s));
  const oArm = solveTwoBoneIK(
    offShoulder,
    offHandTarget,
    UPPER_ARM_LEN * s,
    FOREARM_LEN * s,
    spec.offElbowPole,
  );
  const offElbow = oArm.mid;
  const offHand = oArm.end;

  // Blade nodes (16 elastic segments starting at bell guard just ahead of swordWrist)
  const bladeDir = norm(spec.bladeDir, [1, 0, 0]);
  const guardPos = add(swordWrist, scale(bladeDir, 0.08 * s));
  const bendUp = norm(cross(bladeDir, [0, 0, 1]), [0, 1, 0]);
  const bendSide = norm(cross(bladeDir, bendUp), [0, 0, 1]);

  const bladeNodes: Vec3[] = [guardPos];
  const segLen = BLADE_LEN / N;
  let cur: Vec3 = guardPos;
  for (let i = 1; i <= N; i++) {
    const u = i / N;
    // Smooth quadratic bend + subtle S-flick near tip when bladeBend != 0
    const deflectY = opts.bladeBend * 0.22 * u * u;
    const deflectZ = opts.bladeBend * 0.04 * Math.sin(u * Math.PI);
    const targetPt = add(
      add(guardPos, scale(bladeDir, u * BLADE_LEN)),
      add(scale(bendUp, deflectY), scale(bendSide, deflectZ)),
    );
    const stepDir = norm(sub(targetPt, cur), bladeDir);
    cur = add(cur, scale(stepDir, segLen));
    bladeNodes.push(cur);
  }

  // Optional left-handed Z-reflection (exact same convention as sim-core left-handedness)
  const mz = (v: Vec3): Vec3 => (opts.leftHanded ? [v[0], v[1], -v[2]] : v);

  // Emit exact 16 + N bone layout (style = 0 body, 1 guard, 2 blade, 3 debug CoM/BoS)
  writeBone(bones, 0, mz(pelvis), mz(chest), 0.11 * s, 0);
  writeBone(bones, 1, mz(chest), mz(neck), 0.07 * s, 0);
  writeBone(bones, 2, mz(neck), mz(headTop), 0.11 * s, 0);
  writeBone(bones, 3, mz(frontHip), mz(frontKnee), 0.065 * s, 0);
  writeBone(bones, 4, mz(frontKnee), mz(frontAnkle), 0.05 * s, 0);
  writeBone(bones, 5, mz(frontAnkle), mz(frontToe), 0.04 * s, 0);
  writeBone(bones, 6, mz(rearHip), mz(rearKnee), 0.065 * s, 0);
  writeBone(bones, 7, mz(rearKnee), mz(rearAnkle), 0.05 * s, 0);
  writeBone(bones, 8, mz(rearAnkle), mz(rearToe), 0.04 * s, 0);
  writeBone(bones, 9, mz(offShoulder), mz(offElbow), 0.045 * s, 0);
  writeBone(bones, 10, mz(offElbow), mz(offHand), 0.038 * s, 0);
  writeBone(bones, 11, mz(swordShoulder), mz(swordElbow), 0.045 * s, 0);
  writeBone(bones, 12, mz(swordElbow), mz(swordWrist), 0.038 * s, 0);
  writeBone(bones, 13, mz(guardPos), mz(add(guardPos, scale(bladeDir, 0.02))), 0.075, 1);

  for (let i = 0; i < N; i++) {
    writeBone(bones, 14 + i, mz(bladeNodes[i]), mz(bladeNodes[i + 1]), 0.008, 2);
  }
  // 2 CoM/BoS debug bones (matching sim-core's 16 + N stride)
  writeBone(bones, 14 + N, mz(pelvis), mz([pelvis[0], 0, pelvis[2]]), 0.01, 3);
  writeBone(bones, 15 + N, mz([pelvis[0] - 0.1, 0, 0]), mz([pelvis[0] + 0.1, 0, 0]), 0.01, 3);

  return { bones, boneCount };
}
