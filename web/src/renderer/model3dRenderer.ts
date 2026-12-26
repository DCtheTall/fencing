import skinnedShaderCode from "./shaders/skinnedMesh.wgsl?raw";
import skinnedCelShaderCode from "./shaders/skinnedCel.wgsl?raw";
import celOutlineShaderCode from "./shaders/celOutline.wgsl?raw";
import shadowMapShaderCode from "./shaders/shadowMap.wgsl?raw";
import weightHeatmapShaderCode from "./shaders/weightHeatmap.wgsl?raw";
import arenaFloorShaderCode from "./shaders/arenaFloor.wgsl?raw";
import arenaPropsShaderCode from "./shaders/arenaProps.wgsl?raw";
import arenaBackdropShaderCode from "./shaders/arenaBackdrop.wgsl?raw";
import arenaVolumetricShaderCode from "./shaders/arenaVolumetric.wgsl?raw";
import arenaScoreFaceShaderCode from "./shaders/arenaScoreFace.wgsl?raw";
import cubeBlurShaderCode from "./shaders/cubeBlur.wgsl?raw";
import planarBlurShaderCode from "./shaders/planarBlur.wgsl?raw";
import {
  buildArenaPropsMesh,
  buildBackdropCylinderMesh,
  buildScoreMachineFaceMesh,
  buildVolumetricConesMesh,
} from "./arenaGeometry";
import { ScoreMachineDisplay, type ScoreMachineState } from "./scoreMachineDisplay";
import { type DynamicPointLight } from "./bladeTrailRenderer";
import { loadGlb, type ParsedGlbMesh } from "./glbLoader";

const MAX_JOINTS = 96;
const MAX_DYN_LIGHTS = 12;
import {
  SHOE_COLORWAY_BY_ID,
  isFullShellMaskFlag,
  resolveLegacyShoeRgbToColorway,
  type MaskFlagId,
  type ShoeColorwayId,
} from "./shoeColorways";

const OBJ_UNIFORM_BYTES = 144; // model (64) + tint (16) + flags (16) + shoeTint (16) + clothMotion (16) + shoeSecondary (16)
const CAMERA_UNIFORM_BYTES = 576; // viewProj(64) + lightViewProj(64) + eyePos(16) + p1Light(16) + p2Light(16) + envParams(16) + dynLightPos[12](192) + dynLightCol[12](192)
const SHADOW_MAP_SIZE = 1024;
const GUARD_CUBE_SIZE = 32; // Very-low-res reflective cube camera for weapon guards (32x32x6 + 5px Gaussian blur)
const PISTE_REFL_W = 160;   // Low-res planar reflection target for the metallic piste (+ 9px separable blur)
const PISTE_REFL_H = 90;

/** Standard WebGPU cubemap face bases (+X, -X, +Y, -Y, +Z, -Z): right = cross(fwd, up). */
const GUARD_CUBE_FACES: ReadonlyArray<{ fwd: Vec3; right: Vec3; up: Vec3 }> = [
  { fwd: [ 1,  0,  0], right: [ 0,  0, -1], up: [ 0,  1,  0] }, // 0: +X
  { fwd: [-1,  0,  0], right: [ 0,  0,  1], up: [ 0,  1,  0] }, // 1: -X
  { fwd: [ 0,  1,  0], right: [ 1,  0,  0], up: [ 0,  0, -1] }, // 2: +Y
  { fwd: [ 0, -1,  0], right: [ 1,  0,  0], up: [ 0,  0,  1] }, // 3: -Y
  { fwd: [ 0,  0,  1], right: [ 1,  0,  0], up: [ 0,  1,  0] }, // 4: +Z
  { fwd: [ 0,  0, -1], right: [-1,  0,  0], up: [ 0,  1,  0] }, // 5: -Z
];

/** Writes a column-major 90-deg FOV WebGPU [0, 1] perspective ViewProj for one cubemap face. */
function writeCubeFaceViewProj(
  out: Float32Array,
  eye: Vec3,
  face: { fwd: Vec3; right: Vec3; up: Vec3 },
  near = 0.08,
  far = 65.0,
): void {
  const rx = face.right;
  const ry = face.up;
  const rz: Vec3 = [-face.fwd[0], -face.fwd[1], -face.fwd[2]];
  const tx = -(rx[0] * eye[0] + rx[1] * eye[1] + rx[2] * eye[2]);
  const ty = -(ry[0] * eye[0] + ry[1] * eye[1] + ry[2] * eye[2]);
  const tz = -(rz[0] * eye[0] + rz[1] * eye[1] + rz[2] * eye[2]);
  const a = far / (near - far);
  const b = (far * near) / (near - far);

  out[0]  = rx[0];      out[1]  = ry[0];      out[2]  = rz[0] * a;        out[3]  = -rz[0];
  out[4]  = rx[1];      out[5]  = ry[1];      out[6]  = rz[1] * a;        out[7]  = -rz[1];
  out[8]  = rx[2];      out[9]  = ry[2];      out[10] = rz[2] * a;        out[11] = -rz[2];
  out[12] = tx;         out[13] = ty;         out[14] = tz * a + b;       out[15] = -tz;
}

export type FencerGender = "female" | "male";

export interface FingerJointAngles {
  curl: number;  // radians: positive = flex/curl toward palm
  splay: number; // radians: lateral spread in palm plane
  roll: number;  // radians: axial twist along phalanx
}

export type HandPoseOverrides = Record<string, FingerJointAngles>;

export interface RigJointWorldState {
  name: string;
  parent: number;
  restPos: [number, number, number];
  livePos: [number, number, number];
  axisX: [number, number, number];
  axisY: [number, number, number];
  axisZ: [number, number, number];
}

export interface RigSnapshot {
  vertexCount: number;
  triangleCount: number;
  jointCount: number;
  restHeightM: number;
  restMinY: number;
  restThighLenM: number;
  mirrored: boolean;
  bodyScale: number;
  palmPos: [number, number, number];
  lHandPos: [number, number, number];
  pelvisPos: [number, number, number];
  guardPos: [number, number, number];
  bladeTipPos: [number, number, number];
  weaponBasis: [[number, number, number], [number, number, number], [number, number, number]];
  joints: RigJointWorldState[];
}

type Vec3 = [number, number, number];

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
  return t * t * (3 - 2 * t);
}
function norm(a: Vec3, fallback: Vec3 = [0, 1, 0]): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l < 1e-6) return fallback;
  return [a[0] / l, a[1] / l, a[2] / l];
}
/** Rotates vector `v` around unit `axis` by `angle` radians (Rodrigues' formula). */
function rotateVecAroundAxis(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const kdv = dot3(axis, v);
  const kxv = cross(axis, v);
  return [
    v[0] * c + kxv[0] * s + axis[0] * kdv * (1 - c),
    v[1] * c + kxv[1] * s + axis[1] * kdv * (1 - c),
    v[2] * c + kxv[2] * s + axis[2] * kdv * (1 - c),
  ];
}
/**
 * Applies a minimum-twist swing rotation taking `fromDir` toward `toDir` (scaled by `fraction`,
 * clamped to `maxAngle` rad) to all three vectors of `basis`.
 */
function swingBasis(
  basis: [Vec3, Vec3, Vec3],
  fromDir: Vec3,
  toDir: Vec3,
  fraction = 1.0,
  maxAngle = Math.PI,
): [Vec3, Vec3, Vec3] {
  const f = norm(fromDir, [1, 0, 0]);
  const t = norm(toDir, f);
  const d = Math.max(-1, Math.min(1, dot3(f, t)));
  const rawAngle = Math.acos(d);
  if (rawAngle < 1e-4) return basis;
  let axis = cross(f, t);
  if (Math.hypot(axis[0], axis[1], axis[2]) < 1e-4) {
    const alt: Vec3 = Math.abs(f[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    axis = cross(f, alt);
  }
  axis = norm(axis, [0, 1, 0]);
  const ang = Math.min(maxAngle, rawAngle * fraction);
  return [
    norm(rotateVecAroundAxis(basis[0], axis, ang), basis[0]),
    norm(rotateVecAroundAxis(basis[1], axis, ang), basis[1]),
    norm(rotateVecAroundAxis(basis[2], axis, ang), basis[2]),
  ];
}

/**
 * Computes the Épée/Foil thumb-up (+by) reference hint:
 * - Normal lines: thumb up ([0, 1, 0]), back of hand outward.
 * - Line 5 (Quinte, wrist raised > +0.19m above shoulder): smoothly pronates 90 deg so the
 *   back of the hand (+bz = cross(bladeDir, upHint)) faces straight UP (+Y) with the weapon!
 */
function computePointWeaponUpHint(pose: ExtractedPose): Vec3 {
  const wristAboveShoulder = pose.swordWrist[1] - pose.swordShoulder[1];
  const quinteBlend = Math.max(0, Math.min(1, (wristAboveShoulder - 0.19) / 0.12));
  if (quinteBlend <= 0.001) return [0, 1, 0];
  // cross([0, 1, 0], bladeDir) makes cross(bladeDir, upHint) = [0, +1, 0] (back of hand UP!)
  const pronatedThumb = norm(cross([0, 1, 0], pose.bladeDir), [0, 0, -1]);
  return norm(
    add(scale([0, 1, 0], 1.0 - quinteBlend), scale(pronatedThumb, quinteBlend)),
    [0, 1, 0],
  );
}

/** Wraps an angle delta into `(-PI, PI]` for continuous roll unwrapping (prevents 180-deg branch flips). */
function wrapPi(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a <= -Math.PI) a += Math.PI * 2;
  return a;
}

/**
 * Biologically clamps sword-arm wrist pronation/supination, flexion/extension, and
 * radial/ulnar deviation for all 3 weapons (Épée, Foil, Sabre), distributing 55% of
 * forearm axial twist to `RightForeArm` (realistic radius-over-ulna rotation) so the
 * wrist mesh never candy-wrapper pinches or flips 180 degrees at joint stops.
 *
 * Forearm neutral basis (`rForeLive` before roll):
 * - `fx` = distal (forearm -> wrist)
 * - `fy` = dorsal (back of hand outward)
 * - `-fz` = radial (thumb up in neutral en-garde)
 */
function solveAnatomicalWrist(
  weapon: "epee" | "foil" | "sabre",
  pose: ExtractedPose,
  rForeLiveDir: Vec3,
  rArmUpLive: Vec3,
  prevRoll: number,
  frenchGrip = false,
): {
  foreProxLive: [Vec3, Vec3, Vec3];
  foreDistLive: [Vec3, Vec3, Vec3];
  handLive: [Vec3, Vec3, Vec3];
  roll: number;
} {
  const [fx, foreDorsal, foreUlnar] = makeBasis(rForeLiveDir, rArmUpLive);
  const foreRadial = scale(foreUlnar, -1);

  const MAX_PRONATION = 1.45;  // -83 deg (covers full Parry 5 / Quinte pronation)
  const MAX_SUPINATION = 1.35; // +77 deg (covers full Sixte / Quarte supination)

  let targetRoll = 0.0;
  if (weapon === "sabre") {
    // Project bladeDir onto the plane perpendicular to the forearm to determine natural cut/parry roll.
    // Smoothly fade toward neutral (0) when pointing straight along the forearm (thrust/point-in-line)
    // so crossing the forearm axis never triggers an atan2 180-deg singularity.
    const bRad =
      pose.bladeDir[0] * foreRadial[0] +
      pose.bladeDir[1] * foreRadial[1] +
      pose.bladeDir[2] * foreRadial[2];
    const bDors =
      pose.bladeDir[0] * foreDorsal[0] +
      pose.bladeDir[1] * foreDorsal[1] +
      pose.bladeDir[2] * foreDorsal[2];
    const perpLen = Math.hypot(bRad, bDors);
    const rollWeight = Math.max(0, Math.min(1, (perpLen - 0.14) / 0.32));
    const rawBladeRoll = perpLen > 1e-4 ? Math.atan2(bDors, bRad) : 0.0;
    // Unwrap relative to prevRoll BEFORE weighting/clamping so crossing +/-180 deg behind the wrist
    // smoothly obstructs at the biological pronation/supination stop instead of flipping 180 deg!
    const continuousBladeRoll = prevRoll + wrapPi(rawBladeRoll - prevRoll);
    targetRoll = continuousBladeRoll * rollWeight;

    // In overhead Parry 5 (Quinte), smoothly bias roll toward full pronation (finger-guard UP)
    const wristAboveShoulder = pose.swordWrist[1] - pose.swordShoulder[1];
    const quinteBlend = Math.max(0, Math.min(1, (wristAboveShoulder - 0.06) / 0.14));
    if (quinteBlend > 0.001) {
      targetRoll = targetRoll * (1.0 - quinteBlend) + -MAX_PRONATION * quinteBlend;
    }
  } else {
    const pointUpHint = computePointWeaponUpHint(pose);
    const radDot =
      pointUpHint[0] * foreRadial[0] +
      pointUpHint[1] * foreRadial[1] +
      pointUpHint[2] * foreRadial[2];
    const dorsDot =
      pointUpHint[0] * foreDorsal[0] +
      pointUpHint[1] * foreDorsal[1] +
      pointUpHint[2] * foreDorsal[2];
    const perpLen = Math.hypot(radDot, dorsDot);
    const rawRoll = perpLen > 1e-4 ? Math.atan2(dorsDot, radDot) : 0.0;
    targetRoll = prevRoll + wrapPi(rawRoll - prevRoll);
  }

  // Strictly obstruct at biological pronation/supination limits (never wrap to opposite side)
  const clampedRoll = Math.max(-MAX_PRONATION, Math.min(MAX_SUPINATION, targetRoll));

  // Pure anatomical elbow-to-wrist radius-over-ulna roll distribution:
  // - Proximal forearm (elbow end): 0% pronation roll -> pure 1-DOF hinge, zero elbow twist pinch
  // - Distal forearm (virtual RightForeArmRoll): 85% pronation roll (anatomical radius-over-ulna twist)
  // - Wrist / hand: 100% pronation roll (zero twist kink at the radiocarpal joint)
  const foreProxLive = makeBasis(fx, foreDorsal);
  const foreRoll = clampedRoll * 0.85;
  const cf = Math.cos(foreRoll);
  const sf = Math.sin(foreRoll);
  const foreDorsalRolled = norm(
    sub(scale(foreDorsal, cf), scale(foreRadial, sf)),
    foreDorsal,
  );
  const foreDistLive = makeBasis(fx, foreDorsalRolled);

  // Full clamped roll frame for the wrist joint's anatomical flexion/deviation axes
  const cr = Math.cos(clampedRoll);
  const sr = Math.sin(clampedRoll);
  const wRadial = norm(add(scale(foreRadial, cr), scale(foreDorsal, sr)), foreRadial);
  const wDorsal = norm(sub(scale(foreDorsal, cr), scale(foreRadial, sr)), foreDorsal);

  // 2. Anatomical wrist swing: radial/ulnar deviation + flexion/extension
  const bFwd =
    pose.bladeDir[0] * fx[0] +
    pose.bladeDir[1] * fx[1] +
    pose.bladeDir[2] * fx[2];
  const bWrad =
    pose.bladeDir[0] * wRadial[0] +
    pose.bladeDir[1] * wRadial[1] +
    pose.bladeDir[2] * wRadial[2];
  const bWdors =
    pose.bladeDir[0] * wDorsal[0] +
    pose.bladeDir[1] * wDorsal[1] +
    pose.bladeDir[2] * wDorsal[2];

  let dev: number;
  let flex: number;
  const MAX_RADIAL_DEV = 0.44; // +25 deg (thumb-ward)
  const MAX_ULNAR_DEV = weapon === "sabre" || frenchGrip ? 0.96 : 0.66; // -55 deg Sabre/French biological ulnar limit / -38 deg pistol
  const MAX_EXTENSION = 1.05;  // +60 deg (dorsal)
  const MAX_FLEXION = 1.05;    // -60 deg (palmar)

  if (weapon === "sabre") {
    // Sabre coffee-mug grip: neutral blade points along +wRadial (90 deg to forearm).
    // Tilting blade forward (+bFwd) = ulnar deviation (dev < 0); tilting back (-bFwd) = radial (dev > 0).
    dev = -Math.atan2(bFwd, Math.max(0.10, bWrad));
    flex = Math.atan2(bWdors, Math.max(0.20, Math.hypot(bFwd, Math.max(0, bWrad)))) * 0.65;
  } else if (frenchGrip) {
    // French grip Épée: Sabre-style wrapped grip with subtle forward tilt (-0.52 rad base ulnar angle)
    // subject to the exact same biological wrist ROM clamps ([-0.96, +0.44] dev, ±1.05 flex, [-1.45, +1.35] roll),
    // with 0.88x tracking leaving small fine compliance for finger control.
    const safeFwd = Math.max(0.15, bFwd);
    dev = -0.52 + Math.atan2(bWrad, safeFwd) * 0.88;
    flex = Math.atan2(bWdors, safeFwd) * 0.88;
  } else {
    // Pistol grip (Épée / Foil): neutral blade points along +fx (forearm axis).
    const safeFwd = Math.max(0.15, bFwd);
    dev = Math.atan2(bWrad, safeFwd);   // + radial (thumb), - ulnar (pinky)
    flex = Math.atan2(bWdors, safeFwd); // + extension (dorsal), - flexion (palmar)
  }

  // Elliptical anatomical envelope clamp so diagonal bends cannot exceed biological limits
  const devLimit = dev >= 0 ? MAX_RADIAL_DEV : MAX_ULNAR_DEV;
  const flexLimit = flex >= 0 ? MAX_EXTENSION : MAX_FLEXION;
  const uDev = dev / devLimit;
  const uFlex = flex / flexLimit;
  const normR = Math.hypot(uDev, uFlex);
  if (normR > 1.0) {
    dev /= normR;
    flex /= normR;
  }

  const clampedFwd = norm(
    add(add(fx, scale(wRadial, Math.tan(dev))), scale(wDorsal, Math.tan(flex))),
    fx,
  );
  const radialDotFwd =
    wRadial[0] * clampedFwd[0] + wRadial[1] * clampedFwd[1] + wRadial[2] * clampedFwd[2];
  const clampedRadial = norm(sub(wRadial, scale(clampedFwd, radialDotFwd)), wRadial);
  const handLive = makeBasis(clampedFwd, clampedRadial);

  return { foreProxLive, foreDistLive, handLive, roll: clampedRoll };
}

/** Writes a column-major WebGPU [0, 1] orthographic directional light ViewProj matrix into `out` at `offset`. */
function writeDirectionalLightViewProj(
  out: Float32Array,
  offset: number,
  centerX: number,
): void {
  const keyDir = norm([0.35, 0.78, 0.52], [0, 1, 0]);
  const target: Vec3 = [centerX, 0.85, 0.0];
  const eye: Vec3 = add(target, scale(keyDir, 8.0));

  // Right-handed lookAt basis (camera looks along -Z_view = fwd)
  const f = norm(sub(target, eye), [0, -1, 0]);
  const r = norm(cross(f, [0, 1, 0]), [1, 0, 0]);
  const u = cross(r, f);

  // Tight ortho frustum around active fencers for sharp ~8mm/texel shadows
  const halfW = 4.2;
  const halfH = 2.4;
  const near = 0.5;
  const far = 18.0;
  const sx = 1.0 / halfW;
  const sy = 1.0 / halfH;
  const sz = -1.0 / (far - near);
  const tz = -near / (far - near);

  const tx = -(r[0] * eye[0] + r[1] * eye[1] + r[2] * eye[2]);
  const ty = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
  const ez = f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2]; // -(-f . eye) = f . eye

  // P * V (column-major)
  out[offset + 0] = r[0] * sx;
  out[offset + 1] = u[0] * sy;
  out[offset + 2] = -f[0] * sz;
  out[offset + 3] = 0;

  out[offset + 4] = r[1] * sx;
  out[offset + 5] = u[1] * sy;
  out[offset + 6] = -f[1] * sz;
  out[offset + 7] = 0;

  out[offset + 8] = r[2] * sx;
  out[offset + 9] = u[2] * sy;
  out[offset + 10] = -f[2] * sz;
  out[offset + 11] = 0;

  out[offset + 12] = tx * sx;
  out[offset + 13] = ty * sy;
  out[offset + 14] = ez * sz + tz;
  out[offset + 15] = 1;
}

/** Builds a right-handed 3x3 basis [X=dir, Y=up, Z=right] from primary direction and hint up. */
function makeBasis(primary: Vec3, hintUp: Vec3): [Vec3, Vec3, Vec3] {
  const x = norm(primary, [1, 0, 0]);
  let z = cross(x, hintUp);
  if (Math.hypot(z[0], z[1], z[2]) < 1e-4) {
    const alt: Vec3 = Math.abs(x[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    z = cross(x, alt);
  }
  z = norm(z, [0, 0, 1]);
  const y = norm(cross(z, x), [0, 1, 0]);
  return [x, y, z];
}

/** Converts a proper 3x3 rotation matrix `R` (row-major elements `m00..m22`) to a unit quaternion `(x, y, z, w)`. */
function mat3ToQuat(
  m00: number, m01: number, m02: number,
  m10: number, m11: number, m12: number,
  m20: number, m21: number, m22: number,
): [number, number, number, number] {
  const trace = m00 + m11 + m22;
  let qx: number;
  let qy: number;
  let qz: number;
  let qw: number;
  if (trace > 0) {
    const s = 2.0 * Math.sqrt(trace + 1.0);
    qw = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  const invL = 1.0 / Math.max(1e-8, Math.hypot(qx, qy, qz, qw));
  return [qx * invL, qy * invL, qz * invL, qw * invL];
}

/**
 * Writes a volume-preserving Dual Quaternion + Scale `JointTransform` (16 floats = 64 bytes)
 * mapping rest frame `(pRest, bRest)` -> live frame `(pLive, bLive)` with uniform height scale
 * and optional `axialScale` along the primary bone axis (`rx0 -> lx0`).
 */
function writeFrameDeltaDQ(
  out: Float32Array,
  offset: number,
  pRest: Vec3,
  bRest: [Vec3, Vec3, Vec3],
  pLive: Vec3,
  bLive: [Vec3, Vec3, Vec3],
  axialScale = 1.0,
  uniformScale = 1.0,
): void {
  const [rx0, ry0, rz0] = bRest;
  const [lx0, ly0, lz0] = bLive;
  // Pure rigid rotation R = L * R0^T (det = +1)
  const r00 = lx0[0] * rx0[0] + ly0[0] * ry0[0] + lz0[0] * rz0[0];
  const r10 = lx0[1] * rx0[0] + ly0[1] * ry0[0] + lz0[1] * rz0[0];
  const r20 = lx0[2] * rx0[0] + ly0[2] * ry0[0] + lz0[2] * rz0[0];

  const r01 = lx0[0] * rx0[1] + ly0[0] * ry0[1] + lz0[0] * rz0[1];
  const r11 = lx0[1] * rx0[1] + ly0[1] * ry0[1] + lz0[1] * rz0[1];
  const r21 = lx0[2] * rx0[1] + ly0[2] * ry0[1] + lz0[2] * rz0[1];

  const r02 = lx0[0] * rx0[2] + ly0[0] * ry0[2] + lz0[0] * rz0[2];
  const r12 = lx0[1] * rx0[2] + ly0[1] * ry0[2] + lz0[1] * rz0[2];
  const r22 = lx0[2] * rx0[2] + ly0[2] * ry0[2] + lz0[2] * rz0[2];

  const [qx, qy, qz, qw] = mat3ToQuat(r00, r01, r02, r10, r11, r12, r20, r21, r22);

  // Rigid translation for uniformly scaled rest coordinates: t = pLive - R * (pRest * uniformScale)
  const psx = pRest[0] * uniformScale;
  const psy = pRest[1] * uniformScale;
  const psz = pRest[2] * uniformScale;
  const tx = pLive[0] - (r00 * psx + r01 * psy + r02 * psz);
  const ty = pLive[1] - (r10 * psx + r11 * psy + r12 * psz);
  const tz = pLive[2] - (r20 * psx + r21 * psy + r22 * psz);

  // Dual quaternion encoding: qDual = 0.5 * (tx, ty, tz, 0) * qReal
  const dx = 0.5 * (tx * qw + ty * qz - tz * qy);
  const dy = 0.5 * (-tx * qz + ty * qw + tz * qx);
  const dz = 0.5 * (tx * qy - ty * qx + tz * qw);
  const dw = 0.5 * (-tx * qx - ty * qy - tz * qz);

  // qReal (0..3)
  out[offset + 0] = qx;
  out[offset + 1] = qy;
  out[offset + 2] = qz;
  out[offset + 3] = qw;
  // qDual (4..7)
  out[offset + 4] = dx;
  out[offset + 5] = dy;
  out[offset + 6] = dz;
  out[offset + 7] = dw;
  // restAxisDs (8..11)
  out[offset + 8] = rx0[0];
  out[offset + 9] = rx0[1];
  out[offset + 10] = rx0[2];
  out[offset + 11] = axialScale - 1.0;
  // pivotScale (12..15)
  out[offset + 12] = psx;
  out[offset + 13] = psy;
  out[offset + 14] = psz;
  out[offset + 15] = uniformScale;
}

/** Transforms a rest-space point `p` by the rigid frame delta (pRest, bRest) -> (pLive, bLive). */
function transformPointByFrameDelta(
  p: Vec3,
  pRest: Vec3,
  bRest: [Vec3, Vec3, Vec3],
  pLive: Vec3,
  bLive: [Vec3, Vec3, Vec3],
  uniformScale = 1.0,
): Vec3 {
  const [rx0, ry0, rz0] = bRest;
  const [lx0, ly0, lz0] = bLive;
  const dx = p[0] - pRest[0];
  const dy = p[1] - pRest[1];
  const dz = p[2] - pRest[2];
  // Project delta onto rest basis, apply uniform height scale, then reconstruct in live basis
  const cx = (dx * rx0[0] + dy * rx0[1] + dz * rx0[2]) * uniformScale;
  const cy = (dx * ry0[0] + dy * ry0[1] + dz * ry0[2]) * uniformScale;
  const cz = (dx * rz0[0] + dy * rz0[1] + dz * rz0[2]) * uniformScale;
  return [
    pLive[0] + cx * lx0[0] + cy * ly0[0] + cz * lz0[0],
    pLive[1] + cx * lx0[1] + cy * ly0[1] + cz * lz0[1],
    pLive[2] + cx * lx0[2] + cy * ly0[2] + cz * lz0[2],
  ];
}

interface GpuGlbAsset {
  parsed: ParsedGlbMesh;
  posBuffer: GPUBuffer;
  celPosBuffer?: GPUBuffer;
  normBuffer: GPUBuffer;
  celNormBuffer: GPUBuffer;
  uvBuffer: GPUBuffer;
  jointBuffer: GPUBuffer;
  weightBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
  texture: GPUTexture;
  jointIndexByName: Map<string, number>;
  restPos: Vec3[];
}

interface DrawSlot {
  objUniformBuffer: GPUBuffer;
  jointStorageBuffer: GPUBuffer;
  bindGroup: GPUBindGroup;
  texture: GPUTexture;
  specularTexture: GPUTexture;
  customMapTexture: GPUTexture;
  flagBindGroups: Map<MaskFlagId, GPUBindGroup>;
  jointScratch: Float32Array;
  objScratch: Float32Array;
}

interface ExtractedPose {
  pelvis: Vec3;
  chest: Vec3;
  neck: Vec3;
  headTop: Vec3;
  frontHip: Vec3;
  frontKnee: Vec3;
  frontAnkle: Vec3;
  frontToe: Vec3;
  rearHip: Vec3;
  rearKnee: Vec3;
  rearAnkle: Vec3;
  rearToe: Vec3;
  offShoulder: Vec3;
  offElbow: Vec3;
  offHand: Vec3;
  swordShoulder: Vec3;
  swordElbow: Vec3;
  swordWrist: Vec3;
  bladeStart: Vec3;
  bladeDir: Vec3;
  bladeNodes: Vec3[];
}

function readBoneEnds(bones: Float32Array, idx: number): [Vec3, Vec3] {
  const o = idx * 8;
  return [
    [bones[o + 0], bones[o + 1], bones[o + 2]],
    [bones[o + 4], bones[o + 5], bones[o + 6]],
  ];
}

function extractFencerPose(bones: Float32Array, baseIdx: number, endIdx: number): ExtractedPose | null {
  if (baseIdx + 15 > endIdx) return null;
  const [pelvis, chest] = readBoneEnds(bones, baseIdx + 0);
  const [, neck] = readBoneEnds(bones, baseIdx + 1);
  const [, headTop] = readBoneEnds(bones, baseIdx + 2);
  const [frontHip, frontKnee] = readBoneEnds(bones, baseIdx + 3);
  const [, frontAnkle] = readBoneEnds(bones, baseIdx + 4);
  const [, frontToe] = readBoneEnds(bones, baseIdx + 5);
  const [rearHip, rearKnee] = readBoneEnds(bones, baseIdx + 6);
  const [, rearAnkle] = readBoneEnds(bones, baseIdx + 7);
  const [, rearToe] = readBoneEnds(bones, baseIdx + 8);
  const [offShoulder, offElbow] = readBoneEnds(bones, baseIdx + 9);
  const [, offHand] = readBoneEnds(bones, baseIdx + 10);
  const [swordShoulder, swordElbow] = readBoneEnds(bones, baseIdx + 11);
  const [, swordWrist] = readBoneEnds(bones, baseIdx + 12);
  // Bone 13 is bell guard disk; Bones 14..14+N-1 are the N elastic blade segments (style % 10 == 2.0)
  const [bladeStart, bladeN1] = readBoneEnds(bones, baseIdx + 14);
  const bladeDir = norm(sub(bladeN1, bladeStart), [1, 0, 0]);
  const bladeNodes: Vec3[] = [bladeStart];
  for (let i = baseIdx + 14; i < endIdx; i++) {
    const localStyle = bones[i * 8 + 7] % 10.0;
    if (localStyle < 1.5 || localStyle > 2.5) break;
    const [, segEnd] = readBoneEnds(bones, i);
    bladeNodes.push(segEnd);
  }

  return {
    pelvis,
    chest,
    neck,
    headTop,
    frontHip,
    frontKnee,
    frontAnkle,
    frontToe,
    rearHip,
    rearKnee,
    rearAnkle,
    rearToe,
    offShoulder,
    offElbow,
    offHand,
    swordShoulder,
    swordElbow,
    swordWrist,
    bladeStart,
    bladeDir,
    bladeNodes,
  };
}

/**
 * Computes welded, Laplacian-smoothed vertex normals for clean anime/cel shading.
 * Welds coincident vertices across UV seams (0.5 mm quantization) so shadow bands
 * and 1px crease lines flow smoothly across fabric wrinkles without seam cracks.
 */
function computeSmoothedNormals(
  positions: Float32Array,
  normals: Float32Array,
  indices: Uint32Array,
  iterations: number,
): Float32Array {
  const vertCount = positions.length / 3;
  const weldOf = new Int32Array(vertCount);
  const keyToWeld = new Map<string, number>();
  let weldCount = 0;

  for (let v = 0; v < vertCount; v++) {
    const qx = Math.round(positions[v * 3 + 0] * 2000);
    const qy = Math.round(positions[v * 3 + 1] * 2000);
    const qz = Math.round(positions[v * 3 + 2] * 2000);
    const key = `${qx},${qy},${qz}`;
    let w = keyToWeld.get(key);
    if (w === undefined) {
      w = weldCount++;
      keyToWeld.set(key, w);
    }
    weldOf[v] = w;
  }

  // Average initial normals per welded position
  let cur = new Float32Array(weldCount * 3);
  for (let v = 0; v < vertCount; v++) {
    const w3 = weldOf[v] * 3;
    cur[w3 + 0] += normals[v * 3 + 0];
    cur[w3 + 1] += normals[v * 3 + 1];
    cur[w3 + 2] += normals[v * 3 + 2];
  }
  for (let w = 0; w < weldCount; w++) {
    const o = w * 3;
    const l = Math.hypot(cur[o], cur[o + 1], cur[o + 2]);
    if (l > 1e-6) {
      cur[o] /= l;
      cur[o + 1] /= l;
      cur[o + 2] /= l;
    } else {
      cur[o + 1] = 1.0;
    }
  }

  // Iterative Laplacian normal smoothing over triangle edges
  let next = new Float32Array(weldCount * 3);
  const sum = new Float32Array(weldCount * 3);
  const cnt = new Uint32Array(weldCount);

  for (let iter = 0; iter < iterations; iter++) {
    sum.fill(0);
    cnt.fill(0);
    for (let t = 0; t + 2 < indices.length; t += 3) {
      const a = weldOf[indices[t]];
      const b = weldOf[indices[t + 1]];
      const c = weldOf[indices[t + 2]];
      const a3 = a * 3;
      const b3 = b * 3;
      const c3 = c * 3;

      sum[a3] += cur[b3] + cur[c3];
      sum[a3 + 1] += cur[b3 + 1] + cur[c3 + 1];
      sum[a3 + 2] += cur[b3 + 2] + cur[c3 + 2];
      cnt[a] += 2;

      sum[b3] += cur[a3] + cur[c3];
      sum[b3 + 1] += cur[a3 + 1] + cur[c3 + 1];
      sum[b3 + 2] += cur[a3 + 2] + cur[c3 + 2];
      cnt[b] += 2;

      sum[c3] += cur[a3] + cur[b3];
      sum[c3 + 1] += cur[a3 + 1] + cur[b3 + 1];
      sum[c3 + 2] += cur[a3 + 2] + cur[b3 + 2];
      cnt[c] += 2;
    }

    for (let w = 0; w < weldCount; w++) {
      const o = w * 3;
      const cCount = cnt[w];
      let nx = cur[o];
      let ny = cur[o + 1];
      let nz = cur[o + 2];
      if (cCount > 0) {
        const inv = 1.0 / cCount;
        nx = nx * 0.25 + sum[o] * inv * 0.75;
        ny = ny * 0.25 + sum[o + 1] * inv * 0.75;
        nz = nz * 0.25 + sum[o + 2] * inv * 0.75;
      }
      const l = Math.hypot(nx, ny, nz);
      if (l > 1e-6) {
        next[o] = nx / l;
        next[o + 1] = ny / l;
        next[o + 2] = nz / l;
      } else {
        next[o] = cur[o];
        next[o + 1] = cur[o + 1];
        next[o + 2] = cur[o + 2];
      }
    }
    const tmp = cur;
    cur = next;
    next = tmp;
  }

  const out = new Float32Array(normals.length);
  for (let v = 0; v < vertCount; v++) {
    const w3 = weldOf[v] * 3;
    out[v * 3 + 0] = cur[w3 + 0];
    out[v * 3 + 1] = cur[w3 + 1];
    out[v * 3 + 2] = cur[w3 + 2];
  }
  return out;
}

/**
 * Removes baked-in Tripo AI blade curvature from a weapon GLB's blade vertices (`x > rigidGuardEndX`,
 * `hypot(y, z) <= 0.026`) so the blade is laser-straight at `rest_arc_cm = 0.0` and arcs symmetrically
 * when FIE resting arc or elastic physics bending is applied.
 */
function straightenWeaponBlade(positions: Float32Array, rigidGuardEndX: number): void {
  const vertCount = positions.length / 3;
  const bladeEnd = 0.88;
  const bins = 24;
  const span = Math.max(0.05, bladeEnd - rigidGuardEndX);
  const sumY = new Float64Array(bins);
  const sumZ = new Float64Array(bins);
  const cnt = new Uint32Array(bins);

  for (let v = 0; v < vertCount; v++) {
    const x = positions[v * 3 + 0];
    const y = positions[v * 3 + 1];
    const z = positions[v * 3 + 2];
    if (x <= rigidGuardEndX || Math.hypot(y, z) > 0.026) continue;
    const b = Math.min(bins - 1, Math.max(0, Math.floor(((x - rigidGuardEndX) / span) * bins)));
    sumY[b] += y;
    sumZ[b] += z;
    cnt[b]++;
  }

  let cy = new Float64Array(bins);
  let cz = new Float64Array(bins);
  for (let b = 0; b < bins; b++) {
    if (cnt[b] > 0) {
      cy[b] = sumY[b] / cnt[b];
      cz[b] = sumZ[b] / cnt[b];
    } else if (b > 0) {
      cy[b] = cy[b - 1];
      cz[b] = cz[b - 1];
    }
  }
  // Light 3-pass smoothing on the sampled centerline so corrections are silky smooth
  for (let pass = 0; pass < 3; pass++) {
    const ny = new Float64Array(bins);
    const nz = new Float64Array(bins);
    for (let b = 0; b < bins; b++) {
      const b0 = Math.max(0, b - 1);
      const b2 = Math.min(bins - 1, b + 1);
      ny[b] = 0.25 * cy[b0] + 0.5 * cy[b] + 0.25 * cy[b2];
      nz[b] = 0.25 * cz[b0] + 0.5 * cz[b] + 0.25 * cz[b2];
    }
    cy = ny;
    cz = nz;
  }

  for (let v = 0; v < vertCount; v++) {
    const x = positions[v * 3 + 0];
    const y = positions[v * 3 + 1];
    const z = positions[v * 3 + 2];
    if (x <= rigidGuardEndX || Math.hypot(y, z) > 0.026) continue;
    const t = Math.min(bins - 1, Math.max(0, ((x - rigidGuardEndX) / span) * (bins - 1)));
    const i0 = Math.floor(t);
    const i1 = Math.min(bins - 1, i0 + 1);
    const f = t - i0;
    const offY = cy[i0] * (1 - f) + cy[i1] * f;
    const offZ = cz[i0] * (1 - f) + cz[i1] * f;
    // Smooth ramp from 0 at the bell guard to 1.0 over 5 cm so guard join stays seamless
    const u = Math.min(1, Math.max(0, (x - rigidGuardEndX) / 0.05));
    const blend = u * u * (3 - 2 * u);
    positions[v * 3 + 1] = y - offY * blend;
    positions[v * 3 + 2] = z - offZ * blend;
  }
}

/**
 * Scales a weapon GLB's blade cross-section (`Y` and `Z`) around its local centerline by
 * `crossSectionScale` while leaving blade length (`X`), bell guard, and grip untouched.
 */
const POINT_BLADE_CROSS_SECTION_SCALE = 1.15;
const CEL_EPEE_BLADE_CROSS_SECTION_SCALE = 1.20;
const CEL_FOIL_BLADE_CROSS_SECTION_SCALE = 1.25;

function thickenWeaponBlade(
  positions: Float32Array,
  rigidGuardEndX: number,
  crossSectionScale: number,
): void {
  if (Math.abs(crossSectionScale - 1.0) < 1e-4) return;
  const vertCount = positions.length / 3;
  const bladeEnd = 0.88;
  const bins = 24;
  const span = Math.max(0.05, bladeEnd - rigidGuardEndX);
  const sumY = new Float64Array(bins);
  const sumZ = new Float64Array(bins);
  const cnt = new Uint32Array(bins);

  for (let v = 0; v < vertCount; v++) {
    const x = positions[v * 3 + 0];
    const y = positions[v * 3 + 1];
    const z = positions[v * 3 + 2];
    if (x <= rigidGuardEndX || Math.hypot(y, z) > 0.026) continue;
    const b = Math.min(bins - 1, Math.max(0, Math.floor(((x - rigidGuardEndX) / span) * bins)));
    sumY[b] += y;
    sumZ[b] += z;
    cnt[b]++;
  }

  const cy = new Float64Array(bins);
  const cz = new Float64Array(bins);
  for (let b = 0; b < bins; b++) {
    if (cnt[b] > 0) {
      cy[b] = sumY[b] / cnt[b];
      cz[b] = sumZ[b] / cnt[b];
    } else if (b > 0) {
      cy[b] = cy[b - 1];
      cz[b] = cz[b - 1];
    }
  }

  const extra = crossSectionScale - 1.0;
  for (let v = 0; v < vertCount; v++) {
    const x = positions[v * 3 + 0];
    const y = positions[v * 3 + 1];
    const z = positions[v * 3 + 2];
    if (x <= rigidGuardEndX || Math.hypot(y, z) > 0.026) continue;
    const t = Math.min(bins - 1, Math.max(0, ((x - rigidGuardEndX) / span) * (bins - 1)));
    const i0 = Math.floor(t);
    const i1 = Math.min(bins - 1, i0 + 1);
    const f = t - i0;
    const cY = cy[i0] * (1 - f) + cy[i1] * f;
    const cZ = cz[i0] * (1 - f) + cz[i1] * f;
    // Smooth ramp from 1.0 at the bell guard to crossSectionScale over 3.5 cm so the guard join stays seamless
    const u = Math.min(1, Math.max(0, (x - rigidGuardEndX) / 0.035));
    const s = 1.0 + extra * (u * u * (3 - 2 * u));
    positions[v * 3 + 1] = cY + (y - cY) * s;
    positions[v * 3 + 2] = cZ + (z - cZ) * s;
  }
}

/** Detects whether an extracted `sim-core` pose is Z-reflected (left-handed). */
function isLeftHandedPose(pose: ExtractedPose, facing: number): boolean {
  const torsoUp = norm(sub(pose.chest, pose.pelvis), [0, 1, 0]);
  const shoulderL2R = norm(sub(pose.swordShoulder, pose.offShoulder), [-1, 0, 0]);
  const rawFwd = cross(torsoUp, shoulderL2R);
  return rawFwd[0] * facing < 0;
}

/** Reflects an `ExtractedPose` across the Z = 0 plane so the right-handed solver can run identically. */
function mirrorPoseZ(p: ExtractedPose): ExtractedPose {
  const mz = (v: Vec3): Vec3 => [v[0], v[1], -v[2]];
  return {
    pelvis: mz(p.pelvis),
    chest: mz(p.chest),
    neck: mz(p.neck),
    headTop: mz(p.headTop),
    frontHip: mz(p.frontHip),
    frontKnee: mz(p.frontKnee),
    frontAnkle: mz(p.frontAnkle),
    frontToe: mz(p.frontToe),
    rearHip: mz(p.rearHip),
    rearKnee: mz(p.rearKnee),
    rearAnkle: mz(p.rearAnkle),
    rearToe: mz(p.rearToe),
    offShoulder: mz(p.offShoulder),
    offElbow: mz(p.offElbow),
    offHand: mz(p.offHand),
    swordShoulder: mz(p.swordShoulder),
    swordElbow: mz(p.swordElbow),
    swordWrist: mz(p.swordWrist),
    bladeStart: mz(p.bladeStart),
    bladeDir: mz(p.bladeDir),
    bladeNodes: p.bladeNodes.map(mz),
  };
}

/**
 * Injects 3 runtime virtual arm-twist bones (`virtual:RightArmRoll`, `virtual:RightForeArmRoll`,
 * `virtual:LeftArmRoll`) into a standard 65-joint Mixamo fencer mesh by smoothly splitting upper-arm
 * and forearm skin weights along each bone's rest axis. This distributes humeral twist across the
 * bicep (keeping the deltoid smooth) and radius-over-ulna pronation across the forearm (keeping the
 * elbow a pure twist-free hinge).
 */
function injectVirtualArmTwistBones(
  parsed: ParsedGlbMesh,
  jointIndexByName: Map<string, number>,
  restPos: Vec3[],
): { joints: Uint16Array; weights: Float32Array } {
  const rArmIdx = jointIndexByName.get("mixamorig:RightArm");
  const rForeIdx = jointIndexByName.get("mixamorig:RightForeArm");
  const rHandIdx = jointIndexByName.get("mixamorig:RightHand");
  const lArmIdx = jointIndexByName.get("mixamorig:LeftArm");
  const lForeIdx = jointIndexByName.get("mixamorig:LeftForeArm");
  const hipsIdx = jointIndexByName.get("mixamorig:Hips");
  const rUpLegIdx = jointIndexByName.get("mixamorig:RightUpLeg");
  const lUpLegIdx = jointIndexByName.get("mixamorig:LeftUpLeg");

  if (
    rArmIdx === undefined ||
    rForeIdx === undefined ||
    rHandIdx === undefined ||
    lArmIdx === undefined ||
    lForeIdx === undefined ||
    parsed.jointNames.length + 3 > MAX_JOINTS
  ) {
    return { joints: parsed.joints, weights: parsed.weights };
  }

  const rArmRollIdx = parsed.jointNames.length;
  const rForeRollIdx = rArmRollIdx + 1;
  const lArmRollIdx = rArmRollIdx + 2;

  parsed.jointNames.push("virtual:RightArmRoll", "virtual:RightForeArmRoll", "virtual:LeftArmRoll");
  jointIndexByName.set("virtual:RightArmRoll", rArmRollIdx);
  jointIndexByName.set("virtual:RightForeArmRoll", rForeRollIdx);
  jointIndexByName.set("virtual:LeftArmRoll", lArmRollIdx);
  restPos.push(restPos[rArmIdx], restPos[rForeIdx], restPos[lArmIdx]);

  const splits: Array<{
    srcIdx: number;
    dstIdx: number;
    start: Vec3;
    axis: Vec3;
    len: number;
    e0: number;
    e1: number;
  }> = [
    {
      srcIdx: rArmIdx,
      dstIdx: rArmRollIdx,
      start: restPos[rArmIdx],
      axis: norm(sub(restPos[rForeIdx], restPos[rArmIdx]), [-1, 0, 0]),
      len: Math.max(1e-4, dist(restPos[rArmIdx], restPos[rForeIdx])),
      e0: 0.15,
      e1: 0.85,
    },
    {
      srcIdx: rForeIdx,
      dstIdx: rForeRollIdx,
      start: restPos[rForeIdx],
      axis: norm(sub(restPos[rHandIdx], restPos[rForeIdx]), [-1, 0, 0]),
      len: Math.max(1e-4, dist(restPos[rForeIdx], restPos[rHandIdx])),
      e0: 0.12,
      e1: 0.88,
    },
    {
      srcIdx: lArmIdx,
      dstIdx: lArmRollIdx,
      start: restPos[lArmIdx],
      axis: norm(sub(restPos[lForeIdx], restPos[lArmIdx]), [1, 0, 0]),
      len: Math.max(1e-4, dist(restPos[lArmIdx], restPos[lForeIdx])),
      e0: 0.15,
      e1: 0.85,
    },
  ];

  const joints = new Uint16Array(parsed.joints);
  const weights = new Float32Array(parsed.weights);
  const pos = parsed.positions;
  const vertCount = pos.length / 3;

  for (let v = 0; v < vertCount; v++) {
    const o = v * 4;
    const vx = pos[v * 3 + 0];
    const vy = pos[v * 3 + 1];
    const vz = pos[v * 3 + 2];

    for (const sp of splits) {
      let srcSlot = -1;
      for (let k = 0; k < 4; k++) {
        if (joints[o + k] === sp.srcIdx && weights[o + k] > 1e-4) {
          srcSlot = k;
          break;
        }
      }
      if (srcSlot < 0) continue;

      const t =
        ((vx - sp.start[0]) * sp.axis[0] +
          (vy - sp.start[1]) * sp.axis[1] +
          (vz - sp.start[2]) * sp.axis[2]) /
        sp.len;
      const u = smoothstep(sp.e0, sp.e1, t);
      if (u <= 0.005) continue;

      const wSrc = weights[o + srcSlot];
      if (u >= 0.995) {
        joints[o + srcSlot] = sp.dstIdx;
        continue;
      }

      // Find an empty slot (or replace the smallest non-src influence if smaller than split weight)
      let targetSlot = -1;
      let minOtherW = Infinity;
      let minOtherSlot = -1;
      for (let k = 0; k < 4; k++) {
        if (k === srcSlot) continue;
        if (weights[o + k] <= 1e-4) {
          targetSlot = k;
          break;
        }
        if (weights[o + k] < minOtherW) {
          minOtherW = weights[o + k];
          minOtherSlot = k;
        }
      }

      const wDist = wSrc * u;
      const wProx = wSrc * (1 - u);
      if (targetSlot >= 0) {
        weights[o + srcSlot] = wProx;
        joints[o + targetSlot] = sp.dstIdx;
        weights[o + targetSlot] = wDist;
      } else if (minOtherSlot >= 0 && minOtherW < Math.min(wProx, wDist)) {
        weights[o + srcSlot] = wProx;
        joints[o + minOtherSlot] = sp.dstIdx;
        weights[o + minOtherSlot] = wDist;
        const sum = weights[o] + weights[o + 1] + weights[o + 2] + weights[o + 3];
        if (sum > 1e-5) {
          weights[o] /= sum;
          weights[o + 1] /= sum;
          weights[o + 2] /= sum;
          weights[o + 3] /= sum;
        }
      } else if (u > 0.5) {
        joints[o + srcSlot] = sp.dstIdx;
      }
    }

    // Clean up Mixamo's broad thigh weight bleed into the waist (vy > hipY) and centerline
    // pelvis/crotch (|vx| < 0.085, vy > hipY - 0.17): during deep 160-deg lunge abductions,
    // thigh weight above the hip crushes the waist inward and thigh weight on the centerline
    // crotch swings the bottom of the pelvis ~10 cm downward into a hanging bulge.
    if (hipsIdx !== undefined && rUpLegIdx !== undefined && lUpLegIdx !== undefined) {
      const hipY = 0.5 * (restPos[rUpLegIdx][1] + restPos[lUpLegIdx][1]);
      const waistTransfer = smoothstep(hipY - 0.015, hipY + 0.055, vy);
      const crotchTransfer =
        (1.0 - smoothstep(0.02, 0.125, Math.abs(vx))) *
        (1.0 - smoothstep(0.04, 0.22, Math.max(0, hipY - vy))) *
        0.90;
      const transfer = Math.max(waistTransfer, crotchTransfer);
      if (transfer > 0.01) {
        let moved = 0;
        let hipsSlot = -1;
        let emptySlot = -1;
        let minSlot = 0;
        let minW = Infinity;
        for (let k = 0; k < 4; k++) {
          const j = joints[o + k];
          const w = weights[o + k];
          if (j === hipsIdx && w > 0) hipsSlot = k;
          if (w <= 1e-4 && emptySlot < 0) emptySlot = k;
          if (w < minW) {
            minW = w;
            minSlot = k;
          }
          if ((j === rUpLegIdx || j === lUpLegIdx) && w > 1e-4) {
            const delta = w * transfer;
            weights[o + k] = w - delta;
            moved += delta;
          }
        }
        if (moved > 1e-4) {
          if (hipsSlot >= 0) {
            weights[o + hipsSlot] += moved;
          } else if (emptySlot >= 0) {
            joints[o + emptySlot] = hipsIdx;
            weights[o + emptySlot] = moved;
          } else {
            joints[o + minSlot] = hipsIdx;
            weights[o + minSlot] = moved;
          }
          const sum = weights[o] + weights[o + 1] + weights[o + 2] + weights[o + 3];
          if (sum > 1e-5) {
            weights[o] /= sum;
            weights[o + 1] /= sum;
            weights[o + 2] /= sum;
            weights[o + 3] /= sum;
          }
        }
      }
    }
  }

  return { joints, weights };
}

export class Model3DRenderer {
  private device: GPUDevice;
  private pipeline: GPURenderPipeline;
  private celPipeline: GPURenderPipeline;
  private pixel3dPipeline: GPURenderPipeline;
  private weightHeatmapPipeline: GPURenderPipeline;
  private shadowPipeline: GPURenderPipeline;
  private floorPipeline: GPURenderPipeline;
  private arenaPropsPipeline: GPURenderPipeline;
  private arenaPropsBuffer: GPUBuffer;
  private arenaPropsVertCount: number;
  private volumetricPipeline: GPURenderPipeline;
  private volumetricBuffer: GPUBuffer;
  private volumetricVertCount: number;
  private scoreFacePipeline: GPURenderPipeline;
  private scoreFaceBuffer: GPUBuffer;
  private scoreFaceVertCount: number;
  private scoreFaceBindGroup: GPUBindGroup;
  private scoreDisplay: ScoreMachineDisplay;
  private backdropPipeline: GPURenderPipeline;
  private backdropBindGroupLayout: GPUBindGroupLayout;
  private backdropBindGroup: GPUBindGroup | null = null;
  private backdropBuffer: GPUBuffer;
  private backdropVertCount: number;
  private outlinePipeline: GPURenderPipeline;
  private pixelOutlinePipeline: GPURenderPipeline;
  private pixel3dOutlinePipeline: GPURenderPipeline;
  private outline3d1pxPipeline: GPURenderPipeline;
  private outlineBindGroupLayout: GPUBindGroupLayout;
  private p1TouchLight: [number, number, number, number] = [0.16, 0.38, 0.65, 0.0];
  private p2TouchLight: [number, number, number, number] = [0.16, 0.38, 0.65, 0.0];
  public overheadLightEnabled = true;
  public lightsaberModeEnabled = false;
  public hideP1Mask = false;
  private dynLights: DynamicPointLight[] = [];
  private cameraBuffer: GPUBuffer;
  private cameraBindGroup: GPUBindGroup;
  private shadowCameraBindGroup: GPUBindGroup;
  private shadowTex: GPUTexture;
  private shadowSampler: GPUSampler;

  // Very-low-resolution (32x32x6) reflective cube camera + 5px Gaussian blur for weapon guards
  private guardCubeRawTex: GPUTexture;
  private guardCubeBlurTex: GPUTexture;
  private guardCubeDepthTex: GPUTexture;
  private guardCubeSampler: GPUSampler;
  private guardCubeCameraBuffers: GPUBuffer[] = [];
  private guardCubeCameraBindGroups: GPUBindGroup[] = [];
  private guardCubeBlurPipeline: GPURenderPipeline;
  private guardCubeBlurBindGroups: GPUBindGroup[] = [];
  private guardCubeCameraScratch = new Float32Array(CAMERA_UNIFORM_BYTES / 4);
  private lastCubeGuardCenter: Vec3 = [0, 1.15, 0];
  private lastShadowFencers: Array<{ asset: GpuGlbAsset; slot: DrawSlot; useCelNormals: boolean }> = [];
  private lastShadowWeapons: Array<{ asset: GpuGlbAsset; slot: DrawSlot; useCel: boolean }> = [];

  // Low-resolution (160x90) planar reflection camera + 9px separable Gaussian blur for the piste
  private pisteReflRawTex: GPUTexture;
  private pisteReflTempTex: GPUTexture;
  private pisteReflBlurTex: GPUTexture;
  private pisteReflDepthTex: GPUTexture;
  private pisteReflCameraBuffer: GPUBuffer;
  private pisteReflCameraBindGroup: GPUBindGroup;
  private pisteReflBlurPipeline: GPURenderPipeline;
  private pisteReflBlurHBindGroup: GPUBindGroup;
  private pisteReflBlurVBindGroup: GPUBindGroup;
  private pisteReflCameraScratch = new Float32Array(CAMERA_UNIFORM_BYTES / 4);
  private cameraScratch = new Float32Array(CAMERA_UNIFORM_BYTES / 4);
  private objBindGroupLayout: GPUBindGroupLayout;
  private sampler: GPUSampler;

  private fencerAsset: GpuGlbAsset | null = null;
  private maleFencerAsset: GpuGlbAsset | null = null;
  private animeFencerAsset: GpuGlbAsset | null = null;
  private animeMaleFencerAsset: GpuGlbAsset | null = null;
  private epeeAsset: GpuGlbAsset | null = null;
  private epeeFrenchAsset: GpuGlbAsset | null = null;
  private foilAsset: GpuGlbAsset | null = null;
  private sabreAsset: GpuGlbAsset | null = null;
  private fencerSlots: [DrawSlot, DrawSlot] | null = null;
  private fencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private foilFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private foilFencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private sabreFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private maleFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private maleFencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private maleFoilFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private maleFoilFencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private maleSabreFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private animeFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private animeFencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private animeFoilFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private animeFoilFencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private animeSabreFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private animeMaleFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private animeMaleFencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private animeMaleFoilFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private animeMaleFoilFencerWhiteMaskSlots: [DrawSlot, DrawSlot] | null = null;
  private animeMaleSabreFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private fencerGenders: [FencerGender, FencerGender] = ["female", "female"];
  private maleLoadPromise: Promise<void> | null = null;
  private epeeSlots: [DrawSlot, DrawSlot] | null = null;
  private epeeFrenchSlots: [DrawSlot, DrawSlot] | null = null;
  private foilSlots: [DrawSlot, DrawSlot] | null = null;
  private sabreSlots: [DrawSlot, DrawSlot] | null = null;
  private activeWeapon: "epee" | "foil" | "sabre" = "epee";
  private frenchGrip: [boolean, boolean] = [false, false];
  private shoeColorways: [ShoeColorwayId, ShoeColorwayId] = ["classic_white", "classic_white"];
  private whiteMask: [boolean, boolean] = [false, false];
  private maskFlags: [MaskFlagId, MaskFlagId] = ["none", "none"];
  private maskFlagTextures = new Map<MaskFlagId, GPUTexture>();
  private bodyScaleOverrides: [number | null, number | null] = [null, null];
  private skinnedBladeSegCounts: Record<"epee" | "epee_french" | "foil" | "sabre", number> = {
    epee: -1,
    epee_french: -1,
    foil: -1,
    sabre: -1,
  };
  private weaponTipX: Record<"epee" | "epee_french" | "foil" | "sabre", number> = {
    epee: 0.88,
    epee_french: 0.88,
    foil: 0.88,
    sabre: 0.88,
  };
  public lastBladeTips: [Vec3 | null, Vec3 | null] = [null, null];
  private prevWristRoll: [number, number] = [0, 0];

  // Rigging Studio inspection & hot-reload hooks (inactive during live bouts)
  public captureRigSnapshot = false;
  private restPoseMode = false;
  private forceAnimeMesh = false;
  private weightHeatmapJoint: number | null = null;
  private gripOffsetOverride: Vec3 | null = null;
  private gripRotOverride: Vec3 | null = null;
  private offHandRotOverride: Vec3 | null = null;
  private offHandLungeRotOverride: Vec3 | null = null;
  private handPoseOverrides: HandPoseOverrides | null = null;
  private offHandLungeOverrides: HandPoseOverrides | null = null;
  private offHandLungeBlend: [number, number] = [0, 0];
  private offHandLungePrevMs: [number, number] = [0, 0];
  private offHandV2Enabled = false;
  private fingerIdleMotionEnabled = true;
  // Built-in per-model sculpted v2 hand poses (used automatically during bouting, drills & replay theatre)
  private v2HandPoses: Partial<
    Record<
      "male_3d" | "female_3d" | "male_cel" | "female_cel",
      {
        grips: Record<
          "epee_pistol" | "epee_french" | "foil_pistol" | "sabre_grip",
          { offset: Vec3; rotRad: Vec3; fingers: HandPoseOverrides }
        >;
        offHand: { rotRad: Vec3; fingers: HandPoseOverrides };
        offHandLunge: { rotRad: Vec3; fingers: HandPoseOverrides };
      }
    >
  > = {};
  private activeV2GripOffset: Vec3 | null = null;
  private activeV2GripRot: Vec3 | null = null;
  private activeV2OffHandRot: Vec3 | null = null;
  private activeV2OffHandLungeRot: Vec3 | null = null;
  private activeV2HandPose: HandPoseOverrides | null = null;
  private activeV2OffHandLunge: HandPoseOverrides | null = null;
  private customFencerAsset: GpuGlbAsset | null = null;
  private customFencerSlots: [DrawSlot, DrawSlot] | null = null;
  private customAlbedoTex: GPUTexture | null = null;
  private customSpecularTex: GPUTexture | null = null;
  private specularMapEnabled = true;
  private customTextureSlots: [DrawSlot, DrawSlot] | null = null;
  private defaultSpecularTex: GPUTexture;
  private defaultCustomMapTex: GPUTexture;
  private defaultMaskFlagTex: GPUTexture;
  private uploadedFencerCache = new WeakMap<
    ParsedGlbMesh,
    { asset: GpuGlbAsset; slots: [DrawSlot, DrawSlot] }
  >();
  private uploadedWeaponCache = new WeakMap<
    ParsedGlbMesh,
    { asset: GpuGlbAsset; specTex?: GPUTexture }
  >();
  private defaultWeaponsBackup: {
    epee: { asset: GpuGlbAsset; slots: [DrawSlot, DrawSlot] };
    epee_french: { asset: GpuGlbAsset; slots: [DrawSlot, DrawSlot] };
    foil: { asset: GpuGlbAsset; slots: [DrawSlot, DrawSlot] };
    sabre: { asset: GpuGlbAsset; slots: [DrawSlot, DrawSlot] };
  } | null = null;
  private lastRigSnapshot: RigSnapshot | null = null;

  private celColorTex: GPUTexture | null = null;
  private celNormDepthTex: GPUTexture | null = null;
  private celDepthTex: GPUTexture | null = null;
  private outlineBindGroup: GPUBindGroup | null = null;
  private celWidth = 0;
  private celHeight = 0;

  public ready = false;

  constructor(
    device: GPUDevice,
    format: GPUTextureFormat,
    fencerGender: FencerGender | [FencerGender, FencerGender] = "female",
  ) {
    this.device = device;
    this.fencerGenders = Array.isArray(fencerGender)
      ? [fencerGender[0], fencerGender[1]]
      : [fencerGender, fencerGender];
    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      mipmapFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    this.cameraBuffer = device.createBuffer({
      size: CAMERA_UNIFORM_BYTES, // viewProj (64) + lightViewProj (64) + eyePos (16)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.shadowTex = device.createTexture({
      size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE],
      format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowSampler = device.createSampler({
      compare: "less",
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    const shadowCameraBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
      ],
    });
    this.shadowCameraBindGroup = device.createBindGroup({
      layout: shadowCameraBindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: this.cameraBuffer } }],
    });

    this.guardCubeRawTex = device.createTexture({
      size: { width: GUARD_CUBE_SIZE, height: GUARD_CUBE_SIZE, depthOrArrayLayers: 6 },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.guardCubeBlurTex = device.createTexture({
      size: { width: GUARD_CUBE_SIZE, height: GUARD_CUBE_SIZE, depthOrArrayLayers: 6 },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.guardCubeDepthTex = device.createTexture({
      size: { width: GUARD_CUBE_SIZE, height: GUARD_CUBE_SIZE },
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.guardCubeSampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge",
    });

    const guardCubeBlurView = this.guardCubeBlurTex.createView({ dimension: "cube" });
    const guardCubeRawView = this.guardCubeRawTex.createView({ dimension: "cube" });

    this.pisteReflRawTex = device.createTexture({
      size: { width: PISTE_REFL_W, height: PISTE_REFL_H },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.pisteReflTempTex = device.createTexture({
      size: { width: PISTE_REFL_W, height: PISTE_REFL_H },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.pisteReflBlurTex = device.createTexture({
      size: { width: PISTE_REFL_W, height: PISTE_REFL_H },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.pisteReflDepthTex = device.createTexture({
      size: { width: PISTE_REFL_W, height: PISTE_REFL_H },
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.pisteReflCameraBuffer = device.createBuffer({
      size: CAMERA_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const pisteReflBlurView = this.pisteReflBlurTex.createView();

    const cameraBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "cube" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    this.cameraBindGroup = device.createBindGroup({
      layout: cameraBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: this.shadowTex.createView() },
        { binding: 2, resource: this.shadowSampler },
        { binding: 3, resource: guardCubeBlurView },
        { binding: 4, resource: this.guardCubeSampler },
        { binding: 5, resource: pisteReflBlurView },
      ],
    });
    this.pisteReflCameraBindGroup = device.createBindGroup({
      layout: cameraBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.pisteReflCameraBuffer } },
        { binding: 1, resource: this.shadowTex.createView() },
        { binding: 2, resource: this.shadowSampler },
        { binding: 3, resource: guardCubeBlurView },
        { binding: 4, resource: this.guardCubeSampler },
        { binding: 5, resource: pisteReflBlurView },
      ],
    });

    // Per-face camera uniforms & bind groups for the 6-face reflective cube camera
    for (let f = 0; f < 6; f++) {
      const buf = device.createBuffer({
        size: CAMERA_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.guardCubeCameraBuffers.push(buf);
      this.guardCubeCameraBindGroups.push(
        device.createBindGroup({
          layout: cameraBindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: buf } },
            { binding: 1, resource: this.shadowTex.createView() },
            { binding: 2, resource: this.shadowSampler },
            { binding: 3, resource: guardCubeBlurView },
            { binding: 4, resource: this.guardCubeSampler },
            { binding: 5, resource: pisteReflBlurView },
          ],
        }),
      );
    }

    // 9px separable Gaussian blur pipeline for the piste planar reflection (H + V passes)
    const planarBlurLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ],
    });
    const planarBlurShader = device.createShaderModule({ code: planarBlurShaderCode });
    this.pisteReflBlurPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [planarBlurLayout] }),
      vertex: { module: planarBlurShader, entryPoint: "vs_main" },
      fragment: { module: planarBlurShader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
    const blurHBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const blurVBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(blurHBuf, 0, new Float32Array([1.0 / PISTE_REFL_W, 0, 0, 0]).buffer as ArrayBuffer);
    device.queue.writeBuffer(blurVBuf, 0, new Float32Array([0, 1.0 / PISTE_REFL_H, 0, 0]).buffer as ArrayBuffer);
    this.pisteReflBlurHBindGroup = device.createBindGroup({
      layout: planarBlurLayout,
      entries: [
        { binding: 0, resource: this.pisteReflRawTex.createView() },
        { binding: 1, resource: this.guardCubeSampler },
        { binding: 2, resource: { buffer: blurHBuf } },
      ],
    });
    this.pisteReflBlurVBindGroup = device.createBindGroup({
      layout: planarBlurLayout,
      entries: [
        { binding: 0, resource: this.pisteReflTempTex.createView() },
        { binding: 1, resource: this.guardCubeSampler },
        { binding: 2, resource: { buffer: blurVBuf } },
      ],
    });

    // 5px Gaussian blur convolution pipeline (rawCubeTex -> blurCubeTex)
    const cubeBlurLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "cube" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ],
    });
    const cubeBlurShader = device.createShaderModule({ code: cubeBlurShaderCode });
    this.guardCubeBlurPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [cubeBlurLayout] }),
      vertex: { module: cubeBlurShader, entryPoint: "vs_main" },
      fragment: { module: cubeBlurShader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
    const texelStep = 2.0 / GUARD_CUBE_SIZE;
    for (let f = 0; f < 6; f++) {
      const face = GUARD_CUBE_FACES[f];
      const faceBuf = device.createBuffer({
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const faceData = new Float32Array([
        face.fwd[0], face.fwd[1], face.fwd[2], 0,
        face.right[0], face.right[1], face.right[2], 0,
        face.up[0], face.up[1], face.up[2], 0,
        texelStep, 0, 0, 0,
      ]);
      device.queue.writeBuffer(faceBuf, 0, faceData.buffer as ArrayBuffer);
      this.guardCubeBlurBindGroups.push(
        device.createBindGroup({
          layout: cubeBlurLayout,
          entries: [
            { binding: 0, resource: guardCubeRawView },
            { binding: 1, resource: this.guardCubeSampler },
            { binding: 2, resource: { buffer: faceBuf } },
          ],
        }),
      );
    }

    this.defaultSpecularTex = device.createTexture({
      size: { width: 1, height: 1 },
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    // Alpha = 0 signals "no specular map bound" so v1 models & weapons keep their existing specular model
    device.queue.writeTexture(
      { texture: this.defaultSpecularTex },
      new Uint8Array([255, 255, 255, 0]),
      { bytesPerRow: 4 },
      [1, 1],
    );

    this.defaultCustomMapTex = device.createTexture({
      size: { width: 1, height: 1 },
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.defaultCustomMapTex },
      new Uint8Array([0, 0, 0, 0]),
      { bytesPerRow: 4 },
      [1, 1],
    );

    this.defaultMaskFlagTex = device.createTexture({
      size: { width: 1, height: 1 },
      format: "rgba8unorm-srgb",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.defaultMaskFlagTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 },
      [1, 1],
    );

    this.objBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });

    const skinnedVertexBuffers: GPUVertexBufferLayout[] = [
      { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
      { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x3" }] },
      { arrayStride: 8, attributes: [{ shaderLocation: 2, offset: 0, format: "float32x2" }] },
      { arrayStride: 8, attributes: [{ shaderLocation: 3, offset: 0, format: "uint16x4" }] },
      { arrayStride: 16, attributes: [{ shaderLocation: 4, offset: 0, format: "float32x4" }] },
    ];
    const meshPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [cameraBindGroupLayout, this.objBindGroupLayout],
    });

    const shader = device.createShaderModule({ code: skinnedShaderCode });
    this.pipeline = device.createRenderPipeline({
      layout: meshPipelineLayout,
      vertex: { module: shader, entryPoint: "vs_main", buffers: skinnedVertexBuffers },
      fragment: { module: shader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });
    this.pixel3dPipeline = device.createRenderPipeline({
      layout: meshPipelineLayout,
      vertex: { module: shader, entryPoint: "vs_main", buffers: skinnedVertexBuffers },
      fragment: {
        module: shader,
        entryPoint: "fs_pixel_gbuf",
        targets: [{ format: "rgba8unorm" }, { format: "rgba16float" }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    const weightHeatmapShader = device.createShaderModule({ code: weightHeatmapShaderCode });
    this.weightHeatmapPipeline = device.createRenderPipeline({
      layout: meshPipelineLayout,
      vertex: { module: weightHeatmapShader, entryPoint: "vs_main", buffers: skinnedVertexBuffers },
      fragment: { module: weightHeatmapShader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    const celShader = device.createShaderModule({ code: skinnedCelShaderCode });
    this.celPipeline = device.createRenderPipeline({
      layout: meshPipelineLayout,
      vertex: { module: celShader, entryPoint: "vs_main", buffers: skinnedVertexBuffers },
      fragment: {
        module: celShader,
        entryPoint: "fs_main",
        targets: [{ format: "rgba8unorm" }, { format: "rgba16float" }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    const shadowShader = device.createShaderModule({ code: shadowMapShaderCode });
    this.shadowPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [shadowCameraBindGroupLayout, this.objBindGroupLayout],
      }),
      vertex: { module: shadowShader, entryPoint: "vs_main", buffers: skinnedVertexBuffers },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth32float",
        depthWriteEnabled: true,
        depthCompare: "less",
        depthBias: 2,
        depthBiasSlopeScale: 2.0,
      },
    });

    const floorShader = device.createShaderModule({ code: arenaFloorShaderCode });
    this.floorPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBindGroupLayout] }),
      vertex: { module: floorShader, entryPoint: "vs_main" },
      fragment: { module: floorShader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    // Procedural 3D arena props (raised podium skirting, split Left/Right LEDs, referee desk + repeater lamps)
    const propsMesh = buildArenaPropsMesh();
    this.arenaPropsVertCount = propsMesh.vertexCount;
    this.arenaPropsBuffer = device.createBuffer({
      size: propsMesh.data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.arenaPropsBuffer, 0, propsMesh.data.buffer as ArrayBuffer);

    const propsShader = device.createShaderModule({ code: arenaPropsShaderCode });
    this.arenaPropsPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBindGroupLayout] }),
      vertex: {
        module: propsShader,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 40,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x3" },
              { shaderLocation: 3, offset: 36, format: "float32" },
            ],
          },
        ],
      },
      fragment: { module: propsShader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    // Curved 360° Grand Palais architectural backdrop cylinder
    const backdropMesh = buildBackdropCylinderMesh();
    this.backdropVertCount = backdropMesh.vertexCount;
    this.backdropBuffer = device.createBuffer({
      size: backdropMesh.data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.backdropBuffer, 0, backdropMesh.data.buffer as ArrayBuffer);

    this.backdropBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });
    const backdropShader = device.createShaderModule({ code: arenaBackdropShaderCode });
    this.backdropPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [cameraBindGroupLayout, this.backdropBindGroupLayout],
      }),
      vertex: {
        module: backdropShader,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 20,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x2" },
            ],
          },
        ],
      },
      fragment: { module: backdropShader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    // Additive Fresnel-faded volumetric spotlight cones descending onto the 14m piste
    const volMesh = buildVolumetricConesMesh();
    this.volumetricVertCount = volMesh.vertexCount;
    this.volumetricBuffer = device.createBuffer({
      size: volMesh.data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.volumetricBuffer, 0, volMesh.data.buffer as ArrayBuffer);
    const volShader = device.createShaderModule({ code: arenaVolumetricShaderCode });
    this.volumetricPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBindGroupLayout] }),
      vertex: {
        module: volShader,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32" },
            ],
          },
        ],
      },
      fragment: {
        module: volShader,
        entryPoint: "fs_main",
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: "one", dstFactor: "one", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    // Live 3D Favero-style scoring machine faceplate (7-segment score, clock & Red/Green/White lamps)
    const scoreFaceMesh = buildScoreMachineFaceMesh();
    this.scoreFaceVertCount = scoreFaceMesh.vertexCount;
    this.scoreFaceBuffer = device.createBuffer({
      size: scoreFaceMesh.data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.scoreFaceBuffer, 0, scoreFaceMesh.data.buffer as ArrayBuffer);
    this.scoreDisplay = new ScoreMachineDisplay(device);
    const scoreFaceSampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
    });
    this.scoreFaceBindGroup = device.createBindGroup({
      layout: this.backdropBindGroupLayout,
      entries: [
        { binding: 0, resource: this.scoreDisplay.texture.createView() },
        { binding: 1, resource: scoreFaceSampler },
      ],
    });
    const scoreFaceShader = device.createShaderModule({ code: arenaScoreFaceShaderCode });
    this.scoreFacePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [cameraBindGroupLayout, this.backdropBindGroupLayout],
      }),
      vertex: {
        module: scoreFaceShader,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 20,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x2" },
            ],
          },
        ],
      },
      fragment: { module: scoreFaceShader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    this.outlineBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
      ],
    });
    const outlineShader = device.createShaderModule({ code: celOutlineShaderCode });
    this.outlinePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.outlineBindGroupLayout] }),
      vertex: { module: outlineShader, entryPoint: "vs_main" },
      fragment: {
        module: outlineShader,
        entryPoint: "fs_main",
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });
    this.pixelOutlinePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.outlineBindGroupLayout] }),
      vertex: { module: outlineShader, entryPoint: "vs_main" },
      fragment: {
        module: outlineShader,
        entryPoint: "fs_pixel",
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });
    this.pixel3dOutlinePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.outlineBindGroupLayout] }),
      vertex: { module: outlineShader, entryPoint: "vs_main" },
      fragment: {
        module: outlineShader,
        entryPoint: "fs_pixel_3d",
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });
    this.outline3d1pxPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.outlineBindGroupLayout] }),
      vertex: { module: outlineShader, entryPoint: "vs_main" },
      fragment: {
        module: outlineShader,
        entryPoint: "fs_outline_3d_1px",
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });
  }

  public setWeapon(weapon: "epee" | "foil" | "sabre"): void {
    this.activeWeapon = weapon;
  }

  public getFencerGender(): FencerGender {
    return this.fencerGenders[0];
  }

  public getFencerGenders(): [FencerGender, FencerGender] {
    return [this.fencerGenders[0], this.fencerGenders[1]];
  }

  public setFencerGender(gender: FencerGender): void {
    this.fencerGenders = [gender, gender];
    if (gender === "male" && !this.maleFencerAsset) {
      void this.ensureMaleAssets();
    }
  }

  public setFencerGenderFor(idx: 0 | 1, gender: FencerGender): void {
    this.fencerGenders[idx] = gender;
    if (gender === "male" && !this.maleFencerAsset) {
      void this.ensureMaleAssets();
    }
  }

  public async ensureGenderAssetsLoaded(): Promise<void> {
    if (this.fencerGenders[0] === "male" || this.fencerGenders[1] === "male") {
      await this.ensureMaleAssets();
    }
  }

  private async loadHandPosesJson(url: string): Promise<{
    grips: Record<
      "epee_pistol" | "epee_french" | "foil_pistol" | "sabre_grip",
      { offset: Vec3; rotRad: Vec3; fingers: HandPoseOverrides }
    >;
    offHand: { rotRad: Vec3; fingers: HandPoseOverrides };
    offHandLunge: { rotRad: Vec3; fingers: HandPoseOverrides };
  } | null> {
    try {
      const resp = await fetch(url);
      if (!resp.ok) return null;
      const data = await resp.json();
      const D2R = Math.PI / 180;
      const parseFingers = (obj: Record<string, { curlDeg?: number; splayDeg?: number; rollDeg?: number }> | undefined): HandPoseOverrides => {
        const out: HandPoseOverrides = {};
        if (!obj) return out;
        for (const [k, v] of Object.entries(obj)) {
          out[k] = {
            curl: (v.curlDeg ?? 0) * D2R,
            splay: (v.splayDeg ?? 0) * D2R,
            roll: (v.rollDeg ?? 0) * D2R,
          };
        }
        return out;
      };
      const parseVec3 = (arr: number[] | undefined, scaleFactor = 1): Vec3 =>
        arr && arr.length >= 3
          ? [arr[0] * scaleFactor, arr[1] * scaleFactor, arr[2] * scaleFactor]
          : [0, 0, 0];
      const parseGrip = (key: "epee_pistol" | "epee_french" | "foil_pistol" | "sabre_grip") => {
        const g = data?.grips?.[key];
        return {
          offset: parseVec3(g?.palmToGuardOffset, 1),
          rotRad: parseVec3(g?.gripRotDeg, D2R),
          fingers: parseFingers(g?.fingers),
        };
      };
      return {
        grips: {
          epee_pistol: parseGrip("epee_pistol"),
          epee_french: parseGrip("epee_french"),
          foil_pistol: parseGrip("foil_pistol"),
          sabre_grip: parseGrip("sabre_grip"),
        },
        offHand: {
          rotRad: parseVec3(data?.off_hand?.wristRotDeg, D2R),
          fingers: parseFingers(data?.off_hand?.fingers),
        },
        offHandLunge: {
          rotRad: parseVec3(data?.off_hand_lunge?.wristRotDeg, D2R),
          fingers: parseFingers(data?.off_hand_lunge?.fingers),
        },
      };
    } catch {
      return null;
    }
  }

  private ensureMaleAssets(): Promise<void> {
    if (this.maleFencerAsset && this.animeMaleFencerAsset) return Promise.resolve();
    if (!this.maleLoadPromise) {
      this.maleLoadPromise = Promise.all([
        loadGlb("./models/v2/fencer_male_3d_v2.glb?v=20"),
        loadGlb("./models/v2/fencer_male_cel_v2.glb?v=13"),
        this.loadImageTexture("./models/v2/fencer_male_3d_v2_albedo_foil.jpg?v=1"),
        this.loadImageTexture("./models/v2/fencer_male_3d_v2_albedo_sabre.jpg?v=1"),
        this.loadLinearImageTexture("./models/v2/fencer_male_3d_v2_spec_epee.jpg?v=1"),
        this.loadLinearImageTexture("./models/v2/fencer_male_3d_v2_spec_foil.jpg?v=1"),
        this.loadLinearImageTexture("./models/v2/fencer_male_3d_v2_spec_sabre.jpg?v=1"),
        this.loadImageTexture("./models/v2/fencer_male_cel_v2_albedo_foil.jpg?v=2"),
        this.loadImageTexture("./models/v2/fencer_male_cel_v2_albedo_sabre.jpg?v=2"),
        this.loadLinearImageTexture("./models/v2/fencer_male_cel_v2_spec_epee.jpg?v=1"),
        this.loadLinearImageTexture("./models/v2/fencer_male_cel_v2_spec_foil.jpg?v=1"),
        this.loadLinearImageTexture("./models/v2/fencer_male_cel_v2_spec_sabre.jpg?v=1"),
        this.loadLinearImageTexture("./models/v2/fencer_male_3d_v2_custom_map.png?v=6"),
        this.loadLinearImageTexture("./models/v2/fencer_male_cel_v2_custom_map.png?v=6"),
        this.loadImageTexture("./models/v2/fencer_male_3d_v2_albedo_whitemask.jpg?v=1"),
        this.loadImageTexture("./models/v2/fencer_male_3d_v2_albedo_foil_whitemask.jpg?v=1"),
        this.loadImageTexture("./models/v2/fencer_male_cel_v2_albedo_whitemask.jpg?v=1"),
        this.loadImageTexture("./models/v2/fencer_male_cel_v2_albedo_foil_whitemask.jpg?v=1"),
        this.loadHandPosesJson("./models/v2/hand_poses.json?v=3"),
        this.loadHandPosesJson("./models/v2/hand_poses_male_cel_v2.json?v=4"),
      ])
        .then(([
          maleParsed,
          maleCelParsed,
          maleFoilTex,
          maleSabreTex,
          maleSpecEpee,
          maleSpecFoil,
          maleSpecSabre,
          maleCelFoilTex,
          maleCelSabreTex,
          maleCelSpecEpee,
          maleCelSpecFoil,
          maleCelSpecSabre,
          maleCustomMap,
          maleCelCustomMap,
          maleWhiteMaskTex,
          maleFoilWhiteMaskTex,
          maleCelWhiteMaskTex,
          maleCelFoilWhiteMaskTex,
          male3dHandPoses,
          maleCelHandPoses,
        ]) => {
          this.maleFencerAsset = this.uploadGlb(maleParsed, 0);
          this.animeMaleFencerAsset = this.uploadGlb(maleCelParsed, 0);
          this.maleFencerSlots = [
            this.createDrawSlot(this.maleFencerAsset.texture, maleSpecEpee, maleCustomMap),
            this.createDrawSlot(this.maleFencerAsset.texture, maleSpecEpee, maleCustomMap),
          ];
          this.maleFencerWhiteMaskSlots = [
            this.createDrawSlot(maleWhiteMaskTex, maleSpecEpee, maleCustomMap),
            this.createDrawSlot(maleWhiteMaskTex, maleSpecEpee, maleCustomMap),
          ];
          this.maleFoilFencerSlots = [
            this.createDrawSlot(maleFoilTex, maleSpecFoil, maleCustomMap),
            this.createDrawSlot(maleFoilTex, maleSpecFoil, maleCustomMap),
          ];
          this.maleFoilFencerWhiteMaskSlots = [
            this.createDrawSlot(maleFoilWhiteMaskTex, maleSpecFoil, maleCustomMap),
            this.createDrawSlot(maleFoilWhiteMaskTex, maleSpecFoil, maleCustomMap),
          ];
          this.maleSabreFencerSlots = [
            this.createDrawSlot(maleSabreTex, maleSpecSabre, maleCustomMap),
            this.createDrawSlot(maleSabreTex, maleSpecSabre, maleCustomMap),
          ];
          this.animeMaleFencerSlots = [
            this.createDrawSlot(this.animeMaleFencerAsset.texture, maleCelSpecEpee, maleCelCustomMap),
            this.createDrawSlot(this.animeMaleFencerAsset.texture, maleCelSpecEpee, maleCelCustomMap),
          ];
          this.animeMaleFencerWhiteMaskSlots = [
            this.createDrawSlot(maleCelWhiteMaskTex, maleCelSpecEpee, maleCelCustomMap),
            this.createDrawSlot(maleCelWhiteMaskTex, maleCelSpecEpee, maleCelCustomMap),
          ];
          this.animeMaleFoilFencerSlots = [
            this.createDrawSlot(maleCelFoilTex, maleCelSpecFoil, maleCelCustomMap),
            this.createDrawSlot(maleCelFoilTex, maleCelSpecFoil, maleCelCustomMap),
          ];
          this.animeMaleFoilFencerWhiteMaskSlots = [
            this.createDrawSlot(maleCelFoilWhiteMaskTex, maleCelSpecFoil, maleCelCustomMap),
            this.createDrawSlot(maleCelFoilWhiteMaskTex, maleCelSpecFoil, maleCelCustomMap),
          ];
          this.animeMaleSabreFencerSlots = [
            this.createDrawSlot(maleCelSabreTex, maleCelSpecSabre, maleCelCustomMap),
            this.createDrawSlot(maleCelSabreTex, maleCelSpecSabre, maleCelCustomMap),
          ];
          if (male3dHandPoses) this.v2HandPoses.male_3d = male3dHandPoses;
          if (maleCelHandPoses) this.v2HandPoses.male_cel = maleCelHandPoses;
        })
        .catch((err) => {
          this.maleLoadPromise = null;
          console.error("[Model3DRenderer] Failed to load male v2 fencer assets:", err);
        });
    }
    return this.maleLoadPromise;
  }

  public setFrenchGrip(idx: 0 | 1, enabled: boolean): void {
    this.frenchGrip[idx] = enabled;
  }

  /**
   * Computes exact rigid per-fencer linear height scales (`THIGH_LEN = 0.44 m` at 1.80 m) from
   * unsmoothed `sim-core` bone data so between-touches pose lerping never shrinks the 3D model.
   */
  public setBodyScaleFromRawBones(bones: Float32Array, boneCount: number): void {
    const readScale = (baseIdx: number): number | null => {
      const idx = baseIdx + 3; // Bone 3 is frontHip -> frontKnee (rigid thigh)
      if (idx >= boneCount) return null;
      const o = idx * 8;
      const len = Math.hypot(
        bones[o + 4] - bones[o + 0],
        bones[o + 5] - bones[o + 1],
        bones[o + 6] - bones[o + 2],
      );
      if (!Number.isFinite(len) || len < 0.1) return null;
      return Math.max(0.85, Math.min(1.20, len / 0.44));
    };
    let p2Start = -1;
    for (let i = 0; i < boneCount; i++) {
      if (bones[i * 8 + 7] >= 9.5) {
        p2Start = i;
        break;
      }
    }
    this.bodyScaleOverrides[0] = readScale(0);
    this.bodyScaleOverrides[1] = p2Start > 0 ? readScale(p2Start) : null;
  }

  public setShoeColorway(idx: 0 | 1, id: ShoeColorwayId): void {
    this.shoeColorways[idx] = id;
  }

  public setWhiteMask(idx: 0 | 1, enabled: boolean): void {
    this.whiteMask[idx] = enabled;
  }

  public setMaskFlag(idx: 0 | 1, id: MaskFlagId): void {
    this.maskFlags[idx] = id;
  }

  public setShoeColor(idx: 0 | 1, rgb: Vec3 | null): void {
    this.shoeColorways[idx] = resolveLegacyShoeRgbToColorway(rgb);
  }

  /**
   * Updates live Olympic touch indicator lights (Left = Red, Right = Green, Off-Target = White)
   * which drive the podium edge LEDs, referee desk repeater lamps, reflective floor bounce,
   * and reactive rim/under-light on the fencers.
   */
  public setScoreMachineState(state: ScoreMachineState): void {
    this.scoreDisplay.update(state);
  }

  public setTouchLights(p1Valid: boolean, p2Valid: boolean, p1Off: boolean, p2Off: boolean): void {
    if (p1Valid) {
      this.p1TouchLight = [1.0, 0.16, 0.16, 1.0];
    } else if (p1Off) {
      this.p1TouchLight = [0.95, 0.97, 1.0, 0.85];
    } else {
      this.p1TouchLight = [0.16, 0.38, 0.65, 0.0];
    }

    if (p2Valid) {
      this.p2TouchLight = [0.12, 0.94, 0.48, 1.0];
    } else if (p2Off) {
      this.p2TouchLight = [0.95, 0.97, 1.0, 0.85];
    } else {
      this.p2TouchLight = [0.16, 0.38, 0.65, 0.0];
    }
  }

  public setDynamicLights(lights: DynamicPointLight[]): void {
    this.dynLights = lights;
  }

  public setRestPoseMode(enabled: boolean): void {
    this.restPoseMode = enabled;
  }

  public setForceAnimeMesh(enabled: boolean): void {
    this.forceAnimeMesh = enabled;
  }

  public setWeightHeatmapJoint(jointIndex: number | null): void {
    this.weightHeatmapJoint = jointIndex;
  }

  public setGripOffsetOverride(offset: [number, number, number] | null): void {
    this.gripOffsetOverride = offset ? [offset[0], offset[1], offset[2]] : null;
  }

  public setGripRotOverride(rotRad: [number, number, number] | null): void {
    this.gripRotOverride = rotRad ? [rotRad[0], rotRad[1], rotRad[2]] : null;
  }

  public setOffHandRotOverride(rotRad: [number, number, number] | null): void {
    this.offHandRotOverride = rotRad ? [rotRad[0], rotRad[1], rotRad[2]] : null;
  }

  public setHandPoseOverrides(overrides: HandPoseOverrides | null): void {
    this.handPoseOverrides = overrides;
  }

  public setOffHandLungeOverrides(
    overrides: HandPoseOverrides | null,
    rotRad?: [number, number, number] | null,
  ): void {
    this.offHandLungeOverrides = overrides;
    if (rotRad !== undefined) {
      this.offHandLungeRotOverride = rotRad ? [rotRad[0], rotRad[1], rotRad[2]] : null;
    }
  }

  public setFingerIdleMotionEnabled(enabled: boolean): void {
    this.fingerIdleMotionEnabled = enabled;
  }

  public setOffHandV2Enabled(enabled: boolean): void {
    this.offHandV2Enabled = enabled;
  }

  public getDefaultGripOffset(
    weapon: "epee" | "foil" | "sabre",
    frenchGrip = false,
  ): [number, number, number] {
    if (weapon === "epee" && frenchGrip) return [0.088, 0.008, 0.024];
    if (weapon === "foil") return [0.055, 0.004, 0.001];
    if (weapon === "sabre") return [0.072, 0.008, 0.026];
    return [0.055, 0.020, -0.013];
  }

  private rebuildCustomSlots(): void {
    const specTex = this.specularMapEnabled && this.customSpecularTex
      ? this.customSpecularTex
      : this.defaultSpecularTex;
    if (this.customFencerAsset) {
      this.customFencerSlots = [
        this.createDrawSlot(this.customFencerAsset.texture, specTex),
        this.createDrawSlot(this.customFencerAsset.texture, specTex),
      ];
    }
    if (this.customAlbedoTex) {
      this.customTextureSlots = [
        this.createDrawSlot(this.customAlbedoTex, specTex),
        this.createDrawSlot(this.customAlbedoTex, specTex),
      ];
    } else {
      this.customTextureSlots = null;
    }
  }

  public overrideFencerGlb(parsed: ParsedGlbMesh): void {
    const cached = this.uploadedFencerCache.get(parsed);
    if (cached) {
      this.customFencerAsset = cached.asset;
      this.rebuildCustomSlots();
      return;
    }
    const asset = this.uploadGlb(parsed, 0);
    const specTex = this.specularMapEnabled && this.customSpecularTex
      ? this.customSpecularTex
      : this.defaultSpecularTex;
    const slots: [DrawSlot, DrawSlot] = [
      this.createDrawSlot(asset.texture, specTex),
      this.createDrawSlot(asset.texture, specTex),
    ];
    this.uploadedFencerCache.set(parsed, { asset, slots });
    this.customFencerAsset = asset;
    this.customFencerSlots = slots;
  }

  public clearFencerGlbOverride(): void {
    this.customFencerAsset = null;
    this.customFencerSlots = null;
  }

  private cachedAlbedoTexMap = new WeakMap<ImageBitmap, GPUTexture>();
  private cachedSpecularTexMap = new WeakMap<ImageBitmap, GPUTexture>();

  // Per-fencer 2nd-order damped harmonic oscillator for subtle (2-4.5mm) jacket/lamé/knickers cloth inertia
  private clothState: Array<{
    initialized: boolean;
    lastTimeMs: number;
    prevPelvis: Vec3;
    prevVel: Vec3;
    disp: Vec3;
    vel: Vec3;
    phase: number;
    speedEma: number;
  }> = [0, 1].map(() => ({
    initialized: false,
    lastTimeMs: 0,
    prevPelvis: [0, 0, 0],
    prevVel: [0, 0, 0],
    disp: [0, 0, 0],
    vel: [0, 0, 0],
    phase: 0,
    speedEma: 0,
  }));

  private stepClothOscillator(team: 0 | 1, pelvis: Vec3): [number, number, number, number] {
    const s = this.clothState[team];
    const nowMs = performance.now();
    if (!s.initialized) {
      s.initialized = true;
      s.lastTimeMs = nowMs;
      s.prevPelvis = [pelvis[0], pelvis[1], pelvis[2]];
      s.prevVel = [0, 0, 0];
      s.disp = [0, 0, 0];
      s.vel = [0, 0, 0];
      s.speedEma = 0;
      return [0, 0, 0, s.phase];
    }
    const rawDt = (nowMs - s.lastTimeMs) * 0.001;
    // Avoid double-stepping when shadow pass + main pass render in the same frame
    if (rawDt < 0.002) {
      return [s.disp[0], s.disp[1], s.disp[2], s.phase];
    }
    s.lastTimeMs = nowMs;
    if (rawDt > 0.25) {
      s.prevPelvis = [pelvis[0], pelvis[1], pelvis[2]];
      s.prevVel = [0, 0, 0];
      s.disp = [0, 0, 0];
      s.vel = [0, 0, 0];
      s.speedEma = 0;
      return [0, 0, 0, s.phase];
    }
    const dt = Math.min(rawDt, 0.04);
    const dx = pelvis[0] - s.prevPelvis[0];
    const dy = pelvis[1] - s.prevPelvis[1];
    const dz = pelvis[2] - s.prevPelvis[2];
    const stepDist = Math.hypot(dx, dy, dz);
    s.prevPelvis = [pelvis[0], pelvis[1], pelvis[2]];
    // Reset cleanly on bout reset / teleport
    if (stepDist > 0.6) {
      s.prevVel = [0, 0, 0];
      s.disp = [0, 0, 0];
      s.vel = [0, 0, 0];
      s.speedEma = 0;
      return [0, 0, 0, s.phase];
    }
    const ivx = dx / dt;
    const ivy = dy / dt;
    const ivz = dz / dt;
    const vx = s.prevVel[0] * 0.55 + ivx * 0.45;
    const vy = s.prevVel[1] * 0.55 + ivy * 0.45;
    const vz = s.prevVel[2] * 0.55 + ivz * 0.45;
    let ax = (vx - s.prevVel[0]) / dt;
    let ay = (vy - s.prevVel[1]) / dt;
    let az = (vz - s.prevVel[2]) / dt;
    const accMag = Math.hypot(ax, ay, az);
    if (accMag > 16.0) {
      const sc = 16.0 / accMag;
      ax *= sc;
      ay *= sc;
      az *= sc;
    }
    s.prevVel = [vx, vy, vz];
    const spd = Math.hypot(vx, vy, vz);
    s.speedEma = s.speedEma * 0.85 + spd * 0.15;

    // Crisp 800N fabric spring-damper: omega = 17.5 rad/s, zeta ~= 0.39
    const k = 306.25;
    const c = 13.5;
    // Trailing inertial lag from acceleration + gentle drag during fast footwork
    const tx = -ax * 0.00042 - vx * 0.00055;
    const ty = -ay * 0.00035 - vy * 0.00040;
    const tz = -az * 0.00042 - vz * 0.00055;

    s.vel[0] += ((tx - s.disp[0]) * k - s.vel[0] * c) * dt;
    s.vel[1] += ((ty - s.disp[1]) * k - s.vel[1] * c) * dt;
    s.vel[2] += ((tz - s.disp[2]) * k - s.vel[2] * c) * dt;
    s.disp[0] += s.vel[0] * dt;
    s.disp[1] += s.vel[1] * dt;
    s.disp[2] += s.vel[2] * dt;

    // Hard safety cap at 4.5 mm so oscillation stays strictly subtle
    const dMag = Math.hypot(s.disp[0], s.disp[1], s.disp[2]);
    if (dMag > 0.0045) {
      const sc = 0.0045 / dMag;
      s.disp[0] *= sc;
      s.disp[1] *= sc;
      s.disp[2] *= sc;
    }
    s.phase = (s.phase + dt * (4.5 + s.speedEma * 4.2)) % (Math.PI * 200.0);
    return [s.disp[0], s.disp[1], s.disp[2], s.phase];
  }

  public overrideFencerTexture(bitmap: ImageBitmap | null): void {
    if (!bitmap) {
      if (this.customAlbedoTex !== null) {
        this.customAlbedoTex = null;
        this.rebuildCustomSlots();
      }
      return;
    }
    let texture = this.cachedAlbedoTexMap.get(bitmap);
    if (!texture) {
      texture = this.device.createTexture({
        size: { width: bitmap.width, height: bitmap.height },
        format: "rgba8unorm-srgb",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.device.queue.copyExternalImageToTexture({ source: bitmap }, { texture }, [bitmap.width, bitmap.height]);
      this.cachedAlbedoTexMap.set(bitmap, texture);
    }
    if (this.customAlbedoTex !== texture) {
      this.customAlbedoTex = texture;
      this.rebuildCustomSlots();
    }
  }

  public setFencerSpecularTexture(bitmap: ImageBitmap | null): void {
    if (!bitmap) {
      if (this.customSpecularTex !== null) {
        this.customSpecularTex = null;
        this.rebuildCustomSlots();
      }
      return;
    }
    let texture = this.cachedSpecularTexMap.get(bitmap);
    if (!texture) {
      // Linear rgba8unorm (alpha = 255 -> shader detects hasSpecMap = true)
      texture = this.device.createTexture({
        size: { width: bitmap.width, height: bitmap.height },
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.device.queue.copyExternalImageToTexture({ source: bitmap }, { texture }, [bitmap.width, bitmap.height]);
      this.cachedSpecularTexMap.set(bitmap, texture);
    }
    if (this.customSpecularTex !== texture) {
      this.customSpecularTex = texture;
      this.rebuildCustomSlots();
    }
  }

  public setSpecularMapEnabled(enabled: boolean): void {
    if (this.specularMapEnabled === enabled) return;
    this.specularMapEnabled = enabled;
    this.rebuildCustomSlots();
  }

  public overrideWeaponGlb(
    weaponKey: "epee" | "epee_french" | "foil" | "sabre",
    parsed: ParsedGlbMesh,
    specularBitmap?: ImageBitmap | null,
    skipStraighten = false,
  ): void {
    // Snapshot original v1 weapon assets once so callers can toggle back cleanly
    if (
      !this.defaultWeaponsBackup &&
      this.epeeAsset && this.epeeSlots &&
      this.epeeFrenchAsset && this.epeeFrenchSlots &&
      this.foilAsset && this.foilSlots &&
      this.sabreAsset && this.sabreSlots
    ) {
      this.defaultWeaponsBackup = {
        epee: { asset: this.epeeAsset, slots: this.epeeSlots },
        epee_french: { asset: this.epeeFrenchAsset, slots: this.epeeFrenchSlots },
        foil: { asset: this.foilAsset, slots: this.foilSlots },
        sabre: { asset: this.sabreAsset, slots: this.sabreSlots },
      };
    }

    let cached = this.uploadedWeaponCache.get(parsed);
    if (!cached) {
      const cutoff = weaponKey === "foil" ? 0.088 : weaponKey === "sabre" ? 0.056 : 0.078;
      if (!skipStraighten) {
        straightenWeaponBlade(parsed.positions, cutoff);
      }
      const rawPositions = weaponKey !== "sabre" ? new Float32Array(parsed.positions) : null;
      if (weaponKey !== "sabre") {
        thickenWeaponBlade(parsed.positions, cutoff, POINT_BLADE_CROSS_SECTION_SCALE);
      }
      const asset = this.uploadGlb(parsed);
      if (rawPositions) {
        const celScale = weaponKey === "foil" ? CEL_FOIL_BLADE_CROSS_SECTION_SCALE : CEL_EPEE_BLADE_CROSS_SECTION_SCALE;
        this.attachCelBladeBuffer(asset, rawPositions, cutoff, celScale);
      }
      let specTex: GPUTexture | undefined;
      if (specularBitmap && specularBitmap.width > 0 && specularBitmap.height > 0) {
        specTex = this.device.createTexture({
          size: { width: specularBitmap.width, height: specularBitmap.height },
          format: "rgba8unorm",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.device.queue.copyExternalImageToTexture(
          { source: specularBitmap },
          { texture: specTex },
          [specularBitmap.width, specularBitmap.height],
        );
      }
      cached = { asset, specTex };
      this.uploadedWeaponCache.set(parsed, cached);
    }

    const activeSpec = this.specularMapEnabled ? cached.specTex : undefined;
    const slots: [DrawSlot, DrawSlot] = [
      this.createDrawSlot(cached.asset.texture, activeSpec),
      this.createDrawSlot(cached.asset.texture, activeSpec),
    ];
    this.skinnedBladeSegCounts[weaponKey] = -1;
    if (weaponKey === "epee") {
      this.epeeAsset = cached.asset;
      this.epeeSlots = slots;
    } else if (weaponKey === "epee_french") {
      this.epeeFrenchAsset = cached.asset;
      this.epeeFrenchSlots = slots;
    } else if (weaponKey === "foil") {
      this.foilAsset = cached.asset;
      this.foilSlots = slots;
    } else {
      this.sabreAsset = cached.asset;
      this.sabreSlots = slots;
    }
  }

  public restoreDefaultWeapons(): void {
    if (!this.defaultWeaponsBackup) return;
    this.epeeAsset = this.defaultWeaponsBackup.epee.asset;
    this.epeeSlots = this.defaultWeaponsBackup.epee.slots;
    this.epeeFrenchAsset = this.defaultWeaponsBackup.epee_french.asset;
    this.epeeFrenchSlots = this.defaultWeaponsBackup.epee_french.slots;
    this.foilAsset = this.defaultWeaponsBackup.foil.asset;
    this.foilSlots = this.defaultWeaponsBackup.foil.slots;
    this.sabreAsset = this.defaultWeaponsBackup.sabre.asset;
    this.sabreSlots = this.defaultWeaponsBackup.sabre.slots;
    this.skinnedBladeSegCounts.epee = -1;
    this.skinnedBladeSegCounts.epee_french = -1;
    this.skinnedBladeSegCounts.foil = -1;
    this.skinnedBladeSegCounts.sabre = -1;
  }

  public clearCustomOverrides(): void {
    this.customFencerAsset = null;
    this.customFencerSlots = null;
    this.customAlbedoTex = null;
    this.customTextureSlots = null;
    this.gripOffsetOverride = null;
  }

  public getLastRigSnapshot(): RigSnapshot | null {
    return this.lastRigSnapshot;
  }

  private async loadImageTexture(url: string): Promise<GPUTexture> {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch texture ${url}: HTTP ${resp.status}`);
    }
    const blob = await resp.blob();
    const img = await createImageBitmap(blob);
    const texture = this.device.createTexture({
      size: { width: img.width, height: img.height },
      format: "rgba8unorm-srgb",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.device.queue.copyExternalImageToTexture({ source: img }, { texture }, [img.width, img.height]);
    img.close();
    return texture;
  }

  private async loadLinearImageTexture(url: string): Promise<GPUTexture> {
    const resp = await fetch(url);
    if (!resp.ok) {
      return this.defaultSpecularTex;
    }
    const blob = await resp.blob();
    const img = await createImageBitmap(blob);
    const texture = this.device.createTexture({
      size: { width: img.width, height: img.height },
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.device.queue.copyExternalImageToTexture({ source: img }, { texture }, [img.width, img.height]);
    img.close();
    return texture;
  }

  public async loadAssets(): Promise<void> {
    const [
      fencerParsed,
      animeParsed,
      epeeParsed,
      epeeFrenchParsed,
      foilRedParsed,
      foilGreenParsed,
      sabreParsed,
      foilFencerTex,
      sabreFencerTex,
      femSpecEpee,
      femSpecFoil,
      femSpecSabre,
      animeFoilTex,
      animeSabreTex,
      animeSpecEpee,
      animeSpecFoil,
      animeSpecSabre,
      epeeSpecTex,
      epeeFrenchSpecTex,
      foilSpecTex,
      sabreSpecTex,
      femCustomMap,
      animeCustomMap,
      femWhiteMaskTex,
      femFoilWhiteMaskTex,
      animeWhiteMaskTex,
      animeFoilWhiteMaskTex,
      fem3dHandPoses,
      femCelHandPoses,
      usaFlagTex,
      fraFlagTex,
      itaFlagTex,
      jpnFlagTex,
      korFlagTex,
      hunFlagTex,
      czeFlagTex,
      geoFlagTex,
      ukrFlagTex,
      venFlagTex,
      backdropTex,
    ] = await Promise.all([
      loadGlb("./models/v2/fencer_female_3d_v2.glb?v=10"),
      loadGlb("./models/v2/fencer_female_cel_v2.glb?v=13"),
      loadGlb("./models/v2/weapon_epee_v2.glb?v=1"),
      loadGlb("./models/v2/weapon_epee_french_v2.glb?v=1"),
      loadGlb("./models/v2/weapon_foil_red_v2.glb?v=1"),
      loadGlb("./models/v2/weapon_foil_green_v2.glb?v=1"),
      loadGlb("./models/v2/weapon_sabre_v2.glb?v=1"),
      this.loadImageTexture("./models/v2/fencer_female_3d_v2_albedo_foil.jpg?v=1"),
      this.loadImageTexture("./models/v2/fencer_female_3d_v2_albedo_sabre.jpg?v=2"),
      this.loadLinearImageTexture("./models/v2/fencer_female_3d_v2_spec_epee.jpg?v=1"),
      this.loadLinearImageTexture("./models/v2/fencer_female_3d_v2_spec_foil.jpg?v=1"),
      this.loadLinearImageTexture("./models/v2/fencer_female_3d_v2_spec_sabre.jpg?v=2"),
      this.loadImageTexture("./models/v2/fencer_female_cel_v2_albedo_foil.jpg?v=2"),
      this.loadImageTexture("./models/v2/fencer_female_cel_v2_albedo_sabre.jpg?v=3"),
      this.loadLinearImageTexture("./models/v2/fencer_female_cel_v2_spec_epee.jpg?v=2"),
      this.loadLinearImageTexture("./models/v2/fencer_female_cel_v2_spec_foil.jpg?v=2"),
      this.loadLinearImageTexture("./models/v2/fencer_female_cel_v2_spec_sabre.jpg?v=2"),
      this.loadLinearImageTexture("./models/v2/weapon_epee_v2_spec.jpg?v=1"),
      this.loadLinearImageTexture("./models/v2/weapon_epee_french_v2_spec.jpg?v=1"),
      this.loadLinearImageTexture("./models/v2/weapon_foil_v2_spec.jpg?v=1"),
      this.loadLinearImageTexture("./models/v2/weapon_sabre_v2_spec.jpg?v=1"),
      this.loadLinearImageTexture("./models/v2/fencer_female_3d_v2_custom_map.png?v=6"),
      this.loadLinearImageTexture("./models/v2/fencer_female_cel_v2_custom_map.png?v=7"),
      this.loadImageTexture("./models/v2/fencer_female_3d_v2_albedo_whitemask.jpg?v=1"),
      this.loadImageTexture("./models/v2/fencer_female_3d_v2_albedo_foil_whitemask.jpg?v=1"),
      this.loadImageTexture("./models/v2/fencer_female_cel_v2_albedo_whitemask.jpg?v=1"),
      this.loadImageTexture("./models/v2/fencer_female_cel_v2_albedo_foil_whitemask.jpg?v=1"),
      this.loadHandPosesJson("./models/v2/hand_poses_female_3d_v2.json?v=2"),
      this.loadHandPosesJson("./models/v2/hand_poses_female_cel_v2.json?v=6"),
      this.loadImageTexture("./models/v2/masks/flag_usa.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_fra.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_ita.png?v=1"),
      this.loadImageTexture("./models/v2/masks/flag_jpn.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_kor.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_hun.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_cze.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_geo.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_ukr.png?v=2"),
      this.loadImageTexture("./models/v2/masks/flag_ven.png?v=2"),
      this.loadImageTexture("./textures/grand_palais_backdrop.jpg?v=2"),
    ]);
    this.maskFlagTextures.set("usa", usaFlagTex);
    this.maskFlagTextures.set("fra", fraFlagTex);
    this.maskFlagTextures.set("ita", itaFlagTex);
    this.maskFlagTextures.set("jpn", jpnFlagTex);
    this.maskFlagTextures.set("kor", korFlagTex);
    this.maskFlagTextures.set("hun", hunFlagTex);
    this.maskFlagTextures.set("cze", czeFlagTex);
    this.maskFlagTextures.set("geo", geoFlagTex);
    this.maskFlagTextures.set("ukr", ukrFlagTex);
    this.maskFlagTextures.set("ven", venFlagTex);
    this.backdropBindGroup = this.device.createBindGroup({
      layout: this.backdropBindGroupLayout,
      entries: [
        { binding: 0, resource: backdropTex.createView() },
        { binding: 1, resource: this.sampler },
      ],
    });
    this.fencerAsset = this.uploadGlb(fencerParsed, 0);
    this.animeFencerAsset = this.uploadGlb(animeParsed, 0);
    const epeeRawPos = new Float32Array(epeeParsed.positions);
    const epeeFrenchRawPos = new Float32Array(epeeFrenchParsed.positions);
    const foilRedRawPos = new Float32Array(foilRedParsed.positions);
    thickenWeaponBlade(epeeParsed.positions, 0.078, POINT_BLADE_CROSS_SECTION_SCALE);
    thickenWeaponBlade(epeeFrenchParsed.positions, 0.078, POINT_BLADE_CROSS_SECTION_SCALE);
    thickenWeaponBlade(foilRedParsed.positions, 0.088, POINT_BLADE_CROSS_SECTION_SCALE);
    this.epeeAsset = this.uploadGlb(epeeParsed);
    this.epeeFrenchAsset = this.uploadGlb(epeeFrenchParsed);
    this.foilAsset = this.uploadGlb(foilRedParsed);
    const foilGreenAsset = this.uploadGlb(foilGreenParsed);
    this.attachCelBladeBuffer(this.epeeAsset, epeeRawPos, 0.078, CEL_EPEE_BLADE_CROSS_SECTION_SCALE);
    this.attachCelBladeBuffer(this.epeeFrenchAsset, epeeFrenchRawPos, 0.078, CEL_EPEE_BLADE_CROSS_SECTION_SCALE);
    this.attachCelBladeBuffer(this.foilAsset, foilRedRawPos, 0.088, CEL_FOIL_BLADE_CROSS_SECTION_SCALE);
    this.sabreAsset = this.uploadGlb(sabreParsed);
    if (fem3dHandPoses) this.v2HandPoses.female_3d = fem3dHandPoses;
    if (femCelHandPoses) this.v2HandPoses.female_cel = femCelHandPoses;
    this.fencerSlots = [
      this.createDrawSlot(this.fencerAsset.texture, femSpecEpee, femCustomMap),
      this.createDrawSlot(this.fencerAsset.texture, femSpecEpee, femCustomMap),
    ];
    this.fencerWhiteMaskSlots = [
      this.createDrawSlot(femWhiteMaskTex, femSpecEpee, femCustomMap),
      this.createDrawSlot(femWhiteMaskTex, femSpecEpee, femCustomMap),
    ];
    this.foilFencerSlots = [
      this.createDrawSlot(foilFencerTex, femSpecFoil, femCustomMap),
      this.createDrawSlot(foilFencerTex, femSpecFoil, femCustomMap),
    ];
    this.foilFencerWhiteMaskSlots = [
      this.createDrawSlot(femFoilWhiteMaskTex, femSpecFoil, femCustomMap),
      this.createDrawSlot(femFoilWhiteMaskTex, femSpecFoil, femCustomMap),
    ];
    this.sabreFencerSlots = [
      this.createDrawSlot(sabreFencerTex, femSpecSabre, femCustomMap),
      this.createDrawSlot(sabreFencerTex, femSpecSabre, femCustomMap),
    ];
    this.animeFencerSlots = [
      this.createDrawSlot(this.animeFencerAsset.texture, animeSpecEpee, animeCustomMap),
      this.createDrawSlot(this.animeFencerAsset.texture, animeSpecEpee, animeCustomMap),
    ];
    this.animeFencerWhiteMaskSlots = [
      this.createDrawSlot(animeWhiteMaskTex, animeSpecEpee, animeCustomMap),
      this.createDrawSlot(animeWhiteMaskTex, animeSpecEpee, animeCustomMap),
    ];
    this.animeFoilFencerSlots = [
      this.createDrawSlot(animeFoilTex, animeSpecFoil, animeCustomMap),
      this.createDrawSlot(animeFoilTex, animeSpecFoil, animeCustomMap),
    ];
    this.animeFoilFencerWhiteMaskSlots = [
      this.createDrawSlot(animeFoilWhiteMaskTex, animeSpecFoil, animeCustomMap),
      this.createDrawSlot(animeFoilWhiteMaskTex, animeSpecFoil, animeCustomMap),
    ];
    this.animeSabreFencerSlots = [
      this.createDrawSlot(animeSabreTex, animeSpecSabre, animeCustomMap),
      this.createDrawSlot(animeSabreTex, animeSpecSabre, animeCustomMap),
    ];
    this.epeeSlots = [
      this.createDrawSlot(this.epeeAsset.texture, epeeSpecTex),
      this.createDrawSlot(this.epeeAsset.texture, epeeSpecTex),
    ];
    this.epeeFrenchSlots = [
      this.createDrawSlot(this.epeeFrenchAsset.texture, epeeFrenchSpecTex),
      this.createDrawSlot(this.epeeFrenchAsset.texture, epeeFrenchSpecTex),
    ];
    this.foilSlots = [
      this.createDrawSlot(this.foilAsset.texture, foilSpecTex),
      this.createDrawSlot(foilGreenAsset.texture, foilSpecTex),
    ];
    this.sabreSlots = [
      this.createDrawSlot(this.sabreAsset.texture, sabreSpecTex),
      this.createDrawSlot(this.sabreAsset.texture, sabreSpecTex),
    ];
    if (this.fencerGenders[0] === "male" || this.fencerGenders[1] === "male") {
      await this.ensureMaleAssets();
    }
    this.ready = true;
  }

  private attachCelBladeBuffer(
    asset: GpuGlbAsset,
    rawPositions: Float32Array,
    cutoff: number,
    celScale: number,
  ): void {
    const celPositions = new Float32Array(rawPositions);
    thickenWeaponBlade(celPositions, cutoff, celScale);
    const byteLength = Math.ceil(celPositions.byteLength / 4) * 4;
    const buf = this.device.createBuffer({
      size: Math.max(4, byteLength),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, celPositions.buffer, celPositions.byteOffset, celPositions.byteLength);
    asset.celPosBuffer = buf;
  }

  private uploadGlb(parsed: ParsedGlbMesh, celSmoothIterations = 0): GpuGlbAsset {
    const mkBuf = (data: ArrayBufferView, usage: GPUBufferUsageFlags) => {
      const byteLength = Math.ceil(data.byteLength / 4) * 4;
      const buf = this.device.createBuffer({ size: Math.max(16, byteLength), usage });
      this.device.queue.writeBuffer(buf, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
      return buf;
    };

    const jointIndexByName = new Map<string, number>();
    const restPos: Vec3[] = [];
    for (let i = 0; i < parsed.jointNames.length; i++) {
      jointIndexByName.set(parsed.jointNames[i], i);
      restPos.push([
        parsed.restWorldPositions[i * 3 + 0],
        parsed.restWorldPositions[i * 3 + 1],
        parsed.restWorldPositions[i * 3 + 2],
      ]);
    }
    const { joints: finalJoints, weights: finalWeights } = injectVirtualArmTwistBones(
      parsed,
      jointIndexByName,
      restPos,
    );

    const posBuffer = mkBuf(parsed.positions, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const normBuffer = mkBuf(parsed.normals, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const celNormBuffer =
      celSmoothIterations > 0
        ? mkBuf(
            computeSmoothedNormals(parsed.positions, parsed.normals, parsed.indices, celSmoothIterations),
            GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
          )
        : normBuffer;
    const uvBuffer = mkBuf(parsed.uvs, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const jointBuffer = mkBuf(finalJoints, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const weightBuffer = mkBuf(finalWeights, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const indexBuffer = mkBuf(parsed.indices, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);

    let texture: GPUTexture;
    if (parsed.baseColorImage && parsed.baseColorImage.width > 0 && parsed.baseColorImage.height > 0) {
      const img = parsed.baseColorImage;
      texture = this.device.createTexture({
        size: { width: img.width, height: img.height },
        format: "rgba8unorm-srgb",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.device.queue.copyExternalImageToTexture({ source: img }, { texture }, [img.width, img.height]);
      img.close();
    } else {
      texture = this.device.createTexture({
        size: { width: 1, height: 1 },
        format: "rgba8unorm-srgb",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.device.queue.writeTexture({ texture }, new Uint8Array([235, 238, 242, 255]), { bytesPerRow: 4 }, [1, 1]);
    }

    return {
      parsed,
      posBuffer,
      normBuffer,
      celNormBuffer,
      uvBuffer,
      jointBuffer,
      weightBuffer,
      indexBuffer,
      indexCount: parsed.indices.length,
      texture,
      jointIndexByName,
      restPos,
    };
  }

  private createDrawSlot(
    texture: GPUTexture,
    specularTexture?: GPUTexture,
    customMapTexture?: GPUTexture,
  ): DrawSlot {
    const objUniformBuffer = this.device.createBuffer({
      size: OBJ_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const jointStorageBuffer = this.device.createBuffer({
      size: MAX_JOINTS * 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const specTex = specularTexture ?? this.defaultSpecularTex;
    const cmTex = customMapTexture ?? this.defaultCustomMapTex;
    const bindGroup = this.device.createBindGroup({
      layout: this.objBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: objUniformBuffer } },
        { binding: 1, resource: { buffer: jointStorageBuffer } },
        { binding: 2, resource: texture.createView() },
        { binding: 3, resource: this.sampler },
        { binding: 4, resource: specTex.createView() },
        { binding: 5, resource: cmTex.createView() },
        { binding: 6, resource: this.defaultMaskFlagTex.createView() },
      ],
    });
    const flagBindGroups = new Map<MaskFlagId, GPUBindGroup>([["none", bindGroup]]);
    const jointScratch = new Float32Array(MAX_JOINTS * 16);
    for (let i = 0; i < MAX_JOINTS; i++) {
      // Identity JointTransform: qReal=(0,0,0,1), qDual=(0,0,0,0), restAxisDs=(1,0,0,0), pivotScale=(0,0,0,1)
      jointScratch[i * 16 + 3] = 1;
      jointScratch[i * 16 + 8] = 1;
      jointScratch[i * 16 + 15] = 1;
    }
    return {
      objUniformBuffer,
      jointStorageBuffer,
      bindGroup,
      texture,
      specularTexture: specTex,
      customMapTexture: cmTex,
      flagBindGroups,
      jointScratch,
      objScratch: new Float32Array(OBJ_UNIFORM_BYTES / 4),
    };
  }

  private getSlotBindGroup(slot: DrawSlot, flagId: MaskFlagId): GPUBindGroup {
    const cached = slot.flagBindGroups.get(flagId);
    if (cached) return cached;
    const flagTex = this.maskFlagTextures.get(flagId);
    if (!flagTex) return slot.bindGroup;
    const bg = this.device.createBindGroup({
      layout: this.objBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: slot.objUniformBuffer } },
        { binding: 1, resource: { buffer: slot.jointStorageBuffer } },
        { binding: 2, resource: slot.texture.createView() },
        { binding: 3, resource: this.sampler },
        { binding: 4, resource: slot.specularTexture.createView() },
        { binding: 5, resource: slot.customMapTexture.createView() },
        { binding: 6, resource: flagTex.createView() },
      ],
    });
    slot.flagBindGroups.set(flagId, bg);
    return bg;
  }

  private solveFencerJoints(
    asset: GpuGlbAsset,
    pose: ExtractedPose,
    team: 0 | 1,
    out: Float32Array,
  ): { palmPos: Vec3; handBasis: [Vec3, Vec3, Vec3]; weaponBasis: [Vec3, Vec3, Vec3] } {
    const getRest = (name: string): Vec3 => {
      const idx = asset.jointIndexByName.get(name);
      return idx !== undefined ? asset.restPos[idx] : [0, 0, 0];
    };

    // Rest-pose reference axes in glTF Y-up space (face = +Z, up = +Y, right = -X, left = +X)
    const restUp: Vec3 = [0, 1, 0];
    const restFwd: Vec3 = [0, 0, 1];

    // Live torso coordinate frame:
    // Right-hand rule: torsoUp (+Y) x leftToRight (-X in rest) = +Z (chest forward!)
    const torsoUp = norm(sub(pose.chest, pose.pelvis), [0, 1, 0]);
    const shoulderLeftToRight = norm(sub(pose.swordShoulder, pose.offShoulder), [-1, 0, 0]);
    const torsoFwd = norm(cross(torsoUp, shoulderLeftToRight), [0, 0, 1]);

    const torsoBasisRest = makeBasis(restUp, restFwd);
    const torsoBasisLive = makeBasis(torsoUp, torsoFwd);

    // Split forward torso lean anatomically across Hips (upright pelvis, 35% lean) -> Spine -> Spine1 -> Spine2
    // so deep ducking lunges bend naturally at the waist instead of kinking the pelvis/thigh boundary.
    const pelvisUp = norm(add(scale([0, 1, 0], 0.65), scale(torsoUp, 0.35)), torsoUp);
    const spineUp = norm(add(scale([0, 1, 0], 0.35), scale(torsoUp, 0.65)), torsoUp);
    const spine1Up = norm(add(scale([0, 1, 0], 0.12), scale(torsoUp, 0.88)), torsoUp);
    const hipsBasisLive = makeBasis(pelvisUp, torsoFwd);
    const spineBasisLive = makeBasis(spineUp, torsoFwd);
    const spine1BasisLive = makeBasis(spine1Up, torsoFwd);

    // Key rest joint positions
    const hipsRestPos = getRest("mixamorig:Hips");
    const spineRestPos = getRest("mixamorig:Spine");
    const spine1RestPos = getRest("mixamorig:Spine1");
    const spine2RestPos = getRest("mixamorig:Spine2");
    const neckRestPos = getRest("mixamorig:Neck");
    const headRestPos = getRest("mixamorig:Head");
    const rShRestPos = getRest("mixamorig:RightShoulder");
    const rArmRestPos = getRest("mixamorig:RightArm");
    const rForeRestPos = getRest("mixamorig:RightForeArm");
    const rHandRestPos = getRest("mixamorig:RightHand");
    const rThumb1RestPos = getRest("mixamorig:RightHandThumb1");
    const rThumb4RestPos = getRest("mixamorig:RightHandThumb4");
    const lShRestPos = getRest("mixamorig:LeftShoulder");
    const lArmRestPos = getRest("mixamorig:LeftArm");
    const lForeRestPos = getRest("mixamorig:LeftForeArm");
    const lHandRestPos = getRest("mixamorig:LeftHand");
    const rUpLegRestPos = getRest("mixamorig:RightUpLeg");
    const rLegRestPos = getRest("mixamorig:RightLeg");
    const rFootRestPos = getRest("mixamorig:RightFoot");
    const lUpLegRestPos = getRest("mixamorig:LeftUpLeg");
    const lLegRestPos = getRest("mixamorig:LeftLeg");
    const lFootRestPos = getRest("mixamorig:LeftFoot");

    // Uniform linear height scale derived from rigid unsmoothed thigh bone length (`THIGH_LEN = 0.44 m` at 1.80 m;
    // immune to both chest breathing lift and between-touches chord shortening).
    const bodyScale =
      this.bodyScaleOverrides[team] ??
      Math.max(0.85, Math.min(1.20, dist(pose.frontHip, pose.frontKnee) / 0.44));

    if (this.restPoseMode) {
      const names = asset.parsed.jointNames;
      for (let j = 0; j < names.length && j < MAX_JOINTS; j++) {
        const off = j * 16;
        out[off + 0] = 0; out[off + 1] = 0; out[off + 2] = 0; out[off + 3] = 1;
        out[off + 4] = 0; out[off + 5] = 0; out[off + 6] = 0; out[off + 7] = 0;
        out[off + 8] = 1; out[off + 9] = 0; out[off + 10] = 0; out[off + 11] = 0;
        out[off + 12] = 0; out[off + 13] = 0; out[off + 14] = 0; out[off + 15] = bodyScale;
      }
      if (this.handPoseOverrides || this.activeV2HandPose || (this.fingerIdleMotionEnabled && !this.restPoseMode)) {
        const rHandRestBasis = makeBasis([-1, 0, 0], restFwd);
        const lHandRestBasis = makeBasis([1, 0, 0], [0, -1, 0]);
        this.applyFingerFK(
          asset,
          "Right",
          rHandRestPos,
          rHandRestBasis,
          scale(rHandRestPos, bodyScale),
          rHandRestBasis,
          bodyScale,
          out,
        );
        this.applyFingerFK(
          asset,
          "Left",
          lHandRestPos,
          lHandRestBasis,
          scale(lHandRestPos, bodyScale),
          lHandRestBasis,
          bodyScale,
          out,
        );
      }
      const rPalmRest: Vec3 = [
        (rHandRestPos[0] - 0.073) * bodyScale,
        (rHandRestPos[1] - 0.015) * bodyScale,
        rHandRestPos[2] * bodyScale,
      ];
      return {
        palmPos: rPalmRest,
        handBasis: makeBasis([-1, 0, 0], restFwd),
        weaponBasis: makeBasis([1, 0, 0], [0, 1, 0]),
      };
    }

    // Connected articulated spine chain (Hips -> Spine -> Spine1 -> Spine2) with zero stretching
    const xformHips = (p: Vec3): Vec3 =>
      transformPointByFrameDelta(p, hipsRestPos, torsoBasisRest, pose.pelvis, hipsBasisLive, bodyScale);
    const spineLivePos = xformHips(spineRestPos);
    const spine1LivePos = transformPointByFrameDelta(
      spine1RestPos,
      spineRestPos,
      torsoBasisRest,
      spineLivePos,
      spineBasisLive,
      bodyScale,
    );
    const spine2LivePos = transformPointByFrameDelta(
      spine2RestPos,
      spine1RestPos,
      torsoBasisRest,
      spine1LivePos,
      spine1BasisLive,
      bodyScale,
    );
    const xformUpperTorso = (p: Vec3): Vec3 =>
      transformPointByFrameDelta(p, spine2RestPos, torsoBasisRest, spine2LivePos, torsoBasisLive, bodyScale);

    const neckLivePos = xformUpperTorso(neckRestPos);
    const rShLivePos = xformUpperTorso(rShRestPos);
    const lShLivePos = xformUpperTorso(lShRestPos);
    const rArmBasePos = xformUpperTorso(rArmRestPos);
    const lArmBasePos = xformUpperTorso(lArmRestPos);
    const rUpLegLivePos = xformHips(rUpLegRestPos);
    const lUpLegLivePos = xformHips(lUpLegRestPos);

    // Scapulohumeral clavicle follow: RightShoulder / LeftShoulder naturally elevate and protract
    // ~30% toward the upper arm, splitting extreme shoulder bends across two joints so the deltoid
    // and armpit fabric stay smooth instead of pinching.
    const rClavRestLiveDir = norm(sub(rArmBasePos, rShLivePos), shoulderLeftToRight);
    const rUpperApproxDir = norm(sub(pose.swordElbow, rArmBasePos), rClavRestLiveDir);
    const rShBasisLive = swingBasis(torsoBasisLive, rClavRestLiveDir, rUpperApproxDir, 0.30, 0.42);
    const rArmLivePos = transformPointByFrameDelta(
      rArmRestPos,
      rShRestPos,
      torsoBasisRest,
      rShLivePos,
      rShBasisLive,
      bodyScale,
    );

    const lClavRestLiveDir = norm(sub(lArmBasePos, lShLivePos), scale(shoulderLeftToRight, -1));
    const lUpperApproxDir = norm(sub(pose.offElbow, lArmBasePos), lClavRestLiveDir);
    const lShBasisLive = swingBasis(torsoBasisLive, lClavRestLiveDir, lUpperApproxDir, 0.28, 0.38);
    const lArmLivePos = transformPointByFrameDelta(
      lArmRestPos,
      lShRestPos,
      torsoBasisRest,
      lShLivePos,
      lShBasisLive,
      bodyScale,
    );

    // Head looks toward the opponent (along sword-shoulder direction), with smooth neck half-turn
    const opponentDir = norm(
      [pose.swordShoulder[0] - pose.offShoulder[0], 0, pose.swordShoulder[2] - pose.offShoulder[2]],
      shoulderLeftToRight,
    );
    const headFwd = norm(add(scale(opponentDir, 0.9), scale(torsoFwd, 0.1)), opponentDir);
    const neckFwd = norm(add(scale(torsoFwd, 0.45), scale(headFwd, 0.55)), headFwd);
    const neckDirLive = norm(sub(pose.headTop, pose.neck), torsoUp);
    const neckBasisLive = makeBasis(neckDirLive, neckFwd);
    const headBasisLive = makeBasis(neckDirLive, headFwd);
    const headLivePos = add(neckLivePos, scale(neckDirLive, dist(neckRestPos, headRestPos) * bodyScale));

    // --- Sword Arm (RIGHT arm in Mixamo, rest dir -X, elbow flex hinge = cross(upper, fore) -> +Y in rest) ---
    // Pin the 3D weapon's bell guard to the EXACT real-world `sim-core` `pose.bladeNodes[0]` so
    // world 3D coordinates and graphics 3D coordinates match 1:1 throughout the entire range of motion!
    const rForeLivePos = add(pose.swordElbow, scale(sub(rArmLivePos, pose.swordShoulder), 0.5));
    const rUpperLiveDir = norm(sub(rForeLivePos, rArmLivePos), opponentDir);
    const rForeApproxDir = norm(sub(pose.swordWrist, rForeLivePos), rUpperLiveDir);
    // Minimum-twist shoulder reference up (parallel-transported from clavicle frame)
    const rClavLiveDir = norm(sub(rArmLivePos, rShLivePos), rClavRestLiveDir);
    const rArmRefUp = swingBasis(rShBasisLive, rClavLiveDir, rUpperLiveDir, 1.0, Math.PI)[0];
    const rHingeRaw = cross(rUpperLiveDir, rForeApproxDir);
    const rHingeLen = Math.hypot(rHingeRaw[0], rHingeRaw[1], rHingeRaw[2]);
    const rHingeBlend = smoothstep(0.08, 0.30, rHingeLen);
    const rHingeDir =
      rHingeLen > 1e-4 ? norm(add(rHingeRaw, scale(rArmRefUp, 0.14)), rArmRefUp) : rArmRefUp;
    const rArmUpLive = norm(
      add(scale(rArmRefUp, 1.0 - rHingeBlend), scale(rHingeDir, rHingeBlend)),
      rArmRefUp,
    );

    const rArmRest = makeBasis(sub(rForeRestPos, rArmRestPos), restUp);
    const rArmLive = makeBasis(rUpperLiveDir, rArmUpLive);
    // Split humeral axial twist: proximal RightArm takes 35% (keeps deltoid smooth), distal RightArmRoll takes 100%
    const [, rRefY, rRefZ] = makeBasis(rUpperLiveDir, rArmRefUp);
    const rHumeralTwist = Math.atan2(dot3(rArmUpLive, rRefZ), dot3(rArmUpLive, rRefY));
    const rArmProxUp = norm(
      add(scale(rRefY, Math.cos(rHumeralTwist * 0.35)), scale(rRefZ, Math.sin(rHumeralTwist * 0.35))),
      rRefY,
    );
    const rArmProxLive = makeBasis(rUpperLiveDir, rArmProxUp);
    const rForeRest = makeBasis(sub(rHandRestPos, rForeRestPos), restUp);

    // Unified right-hand rest basis (fingertips = -X, thumb/radial = +Z, dorsal = +Y)
    // with continuous biological pronation/supination, flexion/extension, and radial/ulnar
    // deviation clamps across all 3 weapons (obstructs smoothly at limits without 180-deg flips).
    const useFrench = this.activeWeapon === "epee" && this.frenchGrip[team];
    const rHandRest = makeBasis([-1, 0, 0], restFwd);
    const {
      foreProxLive: rForeProxRaw,
      foreDistLive: rForeDistRaw,
      handLive: rHandLiveBase,
      roll: solvedRoll,
    } = solveAnatomicalWrist(
      this.activeWeapon,
      pose,
      rForeApproxDir,
      rArmUpLive,
      this.prevWristRoll[team],
      useFrench,
    );
    this.prevWristRoll[team] = solvedRoll;

    // Exact real-world weapon guard basis at `pose.bladeNodes[0]` (blade centerline = exact `pose.bladeDir`,
    // roll around blade axis = flip-free biological roll from `rHandLiveBase` — kept stationary during wrist edits).
    const [hx, hy] = rHandLiveBase;
    const weaponRollHint = this.activeWeapon === "sabre" ? scale(hx, -1) : hy;
    const [wbx, wby, wbz] = makeBasis(pose.bladeDir, weaponRollHint);

    // Optional studio wrist rotation offset relative to the stationary weapon (pitch, yaw, roll in rad)
    const rotB = (m: [Vec3, Vec3, Vec3], axis: Vec3, ang: number): [Vec3, Vec3, Vec3] =>
      Math.abs(ang) < 1e-5
        ? m
        : [
            norm(rotateVecAroundAxis(m[0], axis, ang), m[0]),
            norm(rotateVecAroundAxis(m[1], axis, ang), m[1]),
            norm(rotateVecAroundAxis(m[2], axis, ang), m[2]),
          ];
    const effectiveGripRot = this.gripRotOverride ?? this.activeV2GripRot;
    const applyGripRot = (b: [Vec3, Vec3, Vec3]): [Vec3, Vec3, Vec3] => {
      if (!effectiveGripRot) return b;
      const [gPitch, gYaw, gRoll] = effectiveGripRot;
      let outB = rotB(b, b[1], gPitch);
      outB = rotB(outB, outB[2], gYaw);
      outB = rotB(outB, outB[0], gRoll);
      return outB;
    };
    const rHandLive: [Vec3, Vec3, Vec3] = applyGripRot(rHandLiveBase);
    // Weapon-locked finger frames (+ studio `gripRotDeg`) so sculpted fingers stay glued to the handle
    const rSabreFingerBasis: [Vec3, Vec3, Vec3] = applyGripRot([scale(wby, -1), wbx, wbz]);
    const rFrenchFingerBasis: [Vec3, Vec3, Vec3] = applyGripRot(rotB([wbx, wby, wbz], wbz, -0.52));

    let fwdBx = 0.055;
    let upBy = 0.020;
    let latBz = -0.013;
    const effectiveGripOffset = this.gripOffsetOverride ?? this.activeV2GripOffset;
    if (effectiveGripOffset) {
      fwdBx = effectiveGripOffset[0];
      upBy = effectiveGripOffset[1];
      latBz = effectiveGripOffset[2];
    } else if (useFrench) {
      // Sabre-like palm wrap centered on the French grip handle with subtle forward tilt
      fwdBx = 0.088;
      upBy = 0.008;
      latBz = 0.024;
    } else if (this.activeWeapon === "foil") {
      fwdBx = 0.055;
      upBy = 0.004;
      latBz = 0.001;
    } else if (this.activeWeapon === "sabre") {
      fwdBx = 0.072;
      upBy = 0.008;
      latBz = 0.026;
    }
    const guardWorld = pose.bladeNodes[0];
    // Seat the gloved palm center directly on the handle behind the exact real-world guard position
    const palmTarget = sub(
      sub(guardWorld, scale(wbx, fwdBx)),
      add(scale(wby, upBy), scale(wbz, latBz)),
    );
    // Invert scaled rest palm offset `[-0.073 * s, -0.015 * s, 0]` to get exact wrist position
    const rHandLivePos = add(
      sub(palmTarget, scale(rHandLive[0], 0.073 * bodyScale)),
      scale(rHandLive[2], 0.015 * bodyScale),
    );
    const rForeLiveDir = norm(sub(rHandLivePos, rForeLivePos), rForeApproxDir);
    const rForeProxLive = makeBasis(rForeLiveDir, rForeProxRaw[1]);
    const rForeDistLive = makeBasis(rForeLiveDir, rForeDistRaw[1]);
    const rUpperScale = Math.max(
      0.80,
      Math.min(1.25, dist(rArmLivePos, rForeLivePos) / Math.max(1e-4, dist(rArmRestPos, rForeRestPos) * bodyScale)),
    );
    // For pistol-grip weapons (Épée / Foil), align the right thumb straight forward along the blade
    // resting on top of the grip, while keeping the thumb base seamlessly anchored to the hand.
    const rThumbRestDir = norm(sub(rThumb4RestPos, rThumb1RestPos), restFwd);
    const rThumbRest = makeBasis(rThumbRestDir, restUp);
    const rThumb1LivePos = transformPointByFrameDelta(
      rThumb1RestPos,
      rHandRestPos,
      rHandRest,
      rHandLivePos,
      rHandLive,
      bodyScale,
    );
    const rThumbLiveDir = norm(add(wbx, scale(wby, 0.08)), wbx);
    const rThumbLive = makeBasis(rThumbLiveDir, rHandLive[2]);

    const rForeScale = Math.max(
      0.80,
      Math.min(1.25, dist(rForeLivePos, rHandLivePos) / Math.max(1e-4, dist(rForeRestPos, rHandRestPos) * bodyScale)),
    );

    // --- Off Arm (LEFT arm in Mixamo, rest dir +X, elbow flex hinge = cross(fore, upper) -> +Y in rest) ---
    const lUpperLiveDir = norm(sub(pose.offElbow, pose.offShoulder), scale(opponentDir, -1));
    const lForeLiveDir = norm(sub(pose.offHand, pose.offElbow), lUpperLiveDir);
    const lClavLiveDir = norm(sub(lArmLivePos, lShLivePos), lClavRestLiveDir);
    const lArmRefUp = swingBasis(lShBasisLive, lClavLiveDir, lUpperLiveDir, 1.0, Math.PI)[0];
    const lHingeRaw = cross(lForeLiveDir, lUpperLiveDir);
    const lHingeLen = Math.hypot(lHingeRaw[0], lHingeRaw[1], lHingeRaw[2]);
    const lHingeBlend = smoothstep(0.08, 0.30, lHingeLen);
    const lHingeDir =
      lHingeLen > 1e-4 ? norm(add(lHingeRaw, scale(lArmRefUp, 0.14)), lArmRefUp) : lArmRefUp;
    const lArmUpLive = norm(
      add(scale(lArmRefUp, 1.0 - lHingeBlend), scale(lHingeDir, lHingeBlend)),
      lArmRefUp,
    );

    const lArmRest = makeBasis(sub(lForeRestPos, lArmRestPos), restUp);
    const lArmLive = makeBasis(lUpperLiveDir, lArmUpLive);
    const [, lRefY, lRefZ] = makeBasis(lUpperLiveDir, lArmRefUp);
    const lHumeralTwist = Math.atan2(dot3(lArmUpLive, lRefZ), dot3(lArmUpLive, lRefY));
    const lArmProxUp = norm(
      add(scale(lRefY, Math.cos(lHumeralTwist * 0.35)), scale(lRefZ, Math.sin(lHumeralTwist * 0.35))),
      lRefY,
    );
    const lArmProxLive = makeBasis(lUpperLiveDir, lArmProxUp);
    const lForeRest = makeBasis(sub(lHandRestPos, lForeRestPos), restUp);
    const lForeLive = makeBasis(lForeLiveDir, lArmUpLive);

    // Off-hand (LEFT hand): oriented parallel to the torso (palm facing same direction as chest `torsoFwd`,
    // across-the-palm parallel to across the chest) so the wrist has ~0 deg twist in en-garde.
    // Smoothly blend between neutral `off_hand` and dynamic `off_hand_lunge` during lunge & recovery!
    const lArmStraight = smoothstep(0.45, 0.88, dot3(lUpperLiveDir, lForeLiveDir));
    const stanceSpan = Math.hypot(
      pose.frontAnkle[0] - pose.rearAnkle[0],
      pose.frontAnkle[2] - pose.rearAnkle[2],
    );
    const wideStance = smoothstep(0.92 * bodyScale, 1.25 * bodyScale, stanceSpan);
    const lungeTarget =
      this.fingerIdleMotionEnabled && !this.restPoseMode
        ? Math.max(
            lArmStraight * smoothstep(0.78 * bodyScale, 1.05 * bodyScale, stanceSpan),
            wideStance * 0.85,
          )
        : 0;
    const nowLungeMs = performance.now();
    const lungeDt =
      this.offHandLungePrevMs[team] > 0
        ? Math.min(0.05, Math.max(0.001, (nowLungeMs - this.offHandLungePrevMs[team]) * 0.001))
        : 0;
    this.offHandLungePrevMs[team] = nowLungeMs;
    const lungeBlend =
      lungeDt > 0
        ? this.offHandLungeBlend[team] +
          (lungeTarget - this.offHandLungeBlend[team]) * (1.0 - Math.exp(-lungeDt / 0.095))
        : lungeTarget;
    this.offHandLungeBlend[team] = lungeBlend;

    // In rest pose (glTF Y-up): left fingers = +X, left palm normal = -Y, thumb/index = +Z.
    const lHandRest = makeBasis([1, 0, 0], [0, -1, 0]);
    let lHandLive: [Vec3, Vec3, Vec3] = makeBasis(lForeLiveDir, torsoFwd);
    const effectiveOffRot = this.offHandRotOverride ?? this.activeV2OffHandRot;
    const effectiveOffLungeRot = this.offHandLungeRotOverride ?? this.activeV2OffHandLungeRot;
    if (effectiveOffRot || (effectiveOffLungeRot && lungeBlend > 0.001)) {
      const baseR: Vec3 = effectiveOffRot ?? [0, 0, 0];
      const lungeR: Vec3 = effectiveOffLungeRot ?? baseR;
      const oPitch = baseR[0] + (lungeR[0] - baseR[0]) * lungeBlend;
      const oYaw = baseR[1] + (lungeR[1] - baseR[1]) * lungeBlend;
      const oRoll = baseR[2] + (lungeR[2] - baseR[2]) * lungeBlend;
      lHandLive = rotB(lHandLive, lHandLive[2], oPitch); // Flex/extend across thumb-pinky axis
      lHandLive = rotB(lHandLive, lHandLive[1], oYaw);   // Radial/ulnar deviation across palm normal
      lHandLive = rotB(lHandLive, lHandLive[0], oRoll);  // Pronation/supination along forearm axis
    }

    const lForeLivePos = add(lArmLivePos, scale(lUpperLiveDir, dist(lArmRestPos, lForeRestPos) * bodyScale));
    const lHandLivePos = add(lForeLivePos, scale(lForeLiveDir, dist(lForeRestPos, lHandRestPos) * bodyScale));

    // --- Front Leg (RIGHT leg in Mixamo) ---
    // Derive the front-of-thigh / front-of-shin normal from the anatomical knee hinge axis
    // `rKneeAxis = cross(frontFootFwd, +Y)` instead of passing `frontFootFwd` directly into `makeBasis`.
    // In deep ducking lunges the front thigh becomes horizontal or slightly upward (nearly collinear with
    // `frontFootFwd`), which previously caused `makeBasis(rThighLiveDir, frontFootFwd)` to flip 180 deg,
    // pinching the front knee & waist and inverting the pelvis mesh underneath!
    const frontFootFwd = norm(
      [pose.frontToe[0] - pose.frontAnkle[0], 0, pose.frontToe[2] - pose.frontAnkle[2]],
      opponentDir,
    );
    const rThighLiveDir = norm(sub(pose.frontKnee, pose.frontHip), [0, -1, 0]);
    const rShinLiveDir = norm(sub(pose.frontAnkle, pose.frontKnee), [0, -1, 0]);
    const rKneeAxis = norm(cross(frontFootFwd, [0, 1, 0]), [0, 0, -1]);
    const rThighFwd = norm(cross(rKneeAxis, rThighLiveDir), [0, 1, 0]);
    const rShinFwd = norm(cross(rKneeAxis, rShinLiveDir), frontFootFwd);

    const rUpLegRest = makeBasis(sub(rLegRestPos, rUpLegRestPos), restFwd);
    const rUpLegLive = makeBasis(rThighLiveDir, rThighFwd);
    const rLegRest = makeBasis(sub(rFootRestPos, rLegRestPos), restFwd);
    const rLegLive = makeBasis(rShinLiveDir, rShinFwd);
    // Keep front shoe sole parallel to the piste when grounded; smoothly dorsiflex toe-up (up to +14 deg)
    // when the front ankle lifts during advances and lunge flight for natural heel-first landing.
    const rFootLift = smoothstep(0.105, 0.21, pose.frontAnkle[1]);
    const rToePitch = rFootLift * 0.24; // ~14 deg dorsiflexion when airborne
    const rFootFwdPitched = norm(
      add(scale(frontFootFwd, Math.cos(rToePitch)), scale([0, 1, 0], Math.sin(rToePitch))),
      frontFootFwd,
    );
    const rFootUpPitched = norm(
      add(scale([0, 1, 0], Math.cos(rToePitch)), scale(frontFootFwd, -Math.sin(rToePitch))),
      [0, 1, 0],
    );
    const rFootRest = makeBasis(restFwd, restUp);
    const rFootLive = makeBasis(rFootFwdPitched, rFootUpPitched);

    const rLegLivePos = add(rUpLegLivePos, scale(rThighLiveDir, dist(rUpLegRestPos, rLegRestPos) * bodyScale));
    const rFootLivePos = add(rLegLivePos, scale(rShinLiveDir, dist(rLegRestPos, rFootRestPos) * bodyScale));

    // --- Rear Leg (LEFT leg in Mixamo) aligned with rear foot forward direction (zero knee/ankle twist) ---
    const rearFootFwd = norm(
      [pose.rearToe[0] - pose.rearAnkle[0], 0, pose.rearToe[2] - pose.rearAnkle[2]],
      torsoFwd,
    );
    const lThighLiveDir = norm(sub(pose.rearKnee, pose.rearHip), [0, -1, 0]);
    const lShinLiveDir = norm(sub(pose.rearAnkle, pose.rearKnee), [0, -1, 0]);

    const lUpLegRest = makeBasis(sub(lLegRestPos, lUpLegRestPos), restFwd);
    const lUpLegLive = makeBasis(lThighLiveDir, rearFootFwd);
    const lLegRest = makeBasis(sub(lFootRestPos, lLegRestPos), restFwd);
    const lLegLive = makeBasis(lShinLiveDir, rearFootFwd);
    // Keep rear shoe sole level when grounded; smoothly plantarflex (up to -11 deg) when airborne during steps/retreats
    const lFootLift = smoothstep(0.105, 0.21, pose.rearAnkle[1]);
    const lToePitch = -lFootLift * 0.19; // ~11 deg plantarflexion when lifted
    const lFootFwdPitched = norm(
      add(scale(rearFootFwd, Math.cos(lToePitch)), scale([0, 1, 0], Math.sin(lToePitch))),
      rearFootFwd,
    );
    const lFootUpPitched = norm(
      add(scale([0, 1, 0], Math.cos(lToePitch)), scale(rearFootFwd, -Math.sin(lToePitch))),
      [0, 1, 0],
    );
    const lFootRest = makeBasis(restFwd, restUp);
    const lFootLive = makeBasis(lFootFwdPitched, lFootUpPitched);

    const lLegLivePos = add(lUpLegLivePos, scale(lThighLiveDir, dist(lUpLegRestPos, lLegRestPos) * bodyScale));
    const lFootLivePos = add(lLegLivePos, scale(lShinLiveDir, dist(lLegRestPos, lFootRestPos) * bodyScale));

    // In deep wide-split lunges, compress Hips strictly BELOW hipsRestPos (-torsoBasisRest[0] = downward)
    // so the lower pelvis / crotch knickers tuck cleanly upward between the horizontal front & rear thighs
    // instead of hanging down below the thigh line. Vertices above hipsRestPos (waist/torso) are untouched.
    const thighSplit = smoothstep(0.0, 1.0, (0.35 - dot3(rThighLiveDir, lThighLiveDir)) / 0.85);
    const pelvisTuck = thighSplit * 0.42;

    const names = asset.parsed.jointNames;
    for (let j = 0; j < names.length && j < MAX_JOINTS; j++) {
      const name = names[j];
      const off = j * 16;

      if (name === "mixamorig:Hips") {
        writeFrameDeltaDQ(out, off, hipsRestPos, torsoBasisRest, pose.pelvis, hipsBasisLive, 1.0, bodyScale);
        if (pelvisTuck > 1e-4) {
          out[off + 8] = -torsoBasisRest[0][0];
          out[off + 9] = -torsoBasisRest[0][1];
          out[off + 10] = -torsoBasisRest[0][2];
          out[off + 11] = -pelvisTuck;
        }
      } else if (name === "mixamorig:Spine") {
        writeFrameDeltaDQ(out, off, spineRestPos, torsoBasisRest, spineLivePos, spineBasisLive, 1.0, bodyScale);
      } else if (name === "mixamorig:Spine1") {
        writeFrameDeltaDQ(out, off, spine1RestPos, torsoBasisRest, spine1LivePos, spine1BasisLive, 1.0, bodyScale);
      } else if (name === "mixamorig:Spine2") {
        writeFrameDeltaDQ(out, off, spine2RestPos, torsoBasisRest, spine2LivePos, torsoBasisLive, 1.0, bodyScale);
      } else if (name === "mixamorig:RightShoulder") {
        writeFrameDeltaDQ(out, off, rShRestPos, torsoBasisRest, rShLivePos, rShBasisLive, 1.0, bodyScale);
      } else if (name === "mixamorig:LeftShoulder") {
        writeFrameDeltaDQ(out, off, lShRestPos, torsoBasisRest, lShLivePos, lShBasisLive, 1.0, bodyScale);
      } else if (name === "mixamorig:Neck") {
        writeFrameDeltaDQ(out, off, neckRestPos, torsoBasisRest, neckLivePos, neckBasisLive, 1.0, bodyScale);
      } else if (name === "mixamorig:Head" || name === "mixamorig:HeadTop_End") {
        writeFrameDeltaDQ(out, off, headRestPos, torsoBasisRest, headLivePos, headBasisLive, 1.0, bodyScale);
      } else if (name === "mixamorig:RightArm") {
        writeFrameDeltaDQ(out, off, rArmRestPos, rArmRest, rArmLivePos, rArmProxLive, rUpperScale, bodyScale);
      } else if (name === "virtual:RightArmRoll") {
        writeFrameDeltaDQ(out, off, rArmRestPos, rArmRest, rArmLivePos, rArmLive, rUpperScale, bodyScale);
      } else if (name === "mixamorig:RightForeArm") {
        writeFrameDeltaDQ(out, off, rForeRestPos, rForeRest, rForeLivePos, rForeProxLive, rForeScale, bodyScale);
      } else if (name === "virtual:RightForeArmRoll") {
        writeFrameDeltaDQ(out, off, rForeRestPos, rForeRest, rForeLivePos, rForeDistLive, rForeScale, bodyScale);
      } else if (
        (this.activeWeapon === "epee" || this.activeWeapon === "foil") &&
        !useFrench &&
        name.startsWith("mixamorig:RightHandThumb")
      ) {
        writeFrameDeltaDQ(out, off, rThumb1RestPos, rThumbRest, rThumb1LivePos, rThumbLive, 1.0, bodyScale);
      } else if (name.startsWith("mixamorig:RightHand")) {
        writeFrameDeltaDQ(out, off, rHandRestPos, rHandRest, rHandLivePos, rHandLive, 1.0, bodyScale);
      } else if (name === "mixamorig:LeftArm") {
        writeFrameDeltaDQ(out, off, lArmRestPos, lArmRest, lArmLivePos, lArmProxLive, 1.0, bodyScale);
      } else if (name === "virtual:LeftArmRoll") {
        writeFrameDeltaDQ(out, off, lArmRestPos, lArmRest, lArmLivePos, lArmLive, 1.0, bodyScale);
      } else if (name === "mixamorig:LeftForeArm") {
        writeFrameDeltaDQ(out, off, lForeRestPos, lForeRest, lForeLivePos, lForeLive, 1.0, bodyScale);
      } else if (name.startsWith("mixamorig:LeftHand")) {
        writeFrameDeltaDQ(out, off, lHandRestPos, lHandRest, lHandLivePos, lHandLive, 1.0, bodyScale);
      } else if (name === "mixamorig:RightUpLeg") {
        writeFrameDeltaDQ(out, off, rUpLegRestPos, rUpLegRest, rUpLegLivePos, rUpLegLive, 1.0, bodyScale);
      } else if (name === "mixamorig:RightLeg") {
        writeFrameDeltaDQ(out, off, rLegRestPos, rLegRest, rLegLivePos, rLegLive, 1.0, bodyScale);
      } else if (name.startsWith("mixamorig:RightFoot") || name.startsWith("mixamorig:RightToe")) {
        writeFrameDeltaDQ(out, off, rFootRestPos, rFootRest, rFootLivePos, rFootLive, 1.0, bodyScale);
      } else if (name === "mixamorig:LeftUpLeg") {
        writeFrameDeltaDQ(out, off, lUpLegRestPos, lUpLegRest, lUpLegLivePos, lUpLegLive, 1.0, bodyScale);
      } else if (name === "mixamorig:LeftLeg") {
        writeFrameDeltaDQ(out, off, lLegRestPos, lLegRest, lLegLivePos, lLegLive, 1.0, bodyScale);
      } else if (name.startsWith("mixamorig:LeftFoot") || name.startsWith("mixamorig:LeftToe")) {
        writeFrameDeltaDQ(out, off, lFootRestPos, lFootRest, lFootLivePos, lFootLive, 1.0, bodyScale);
      } else {
        writeFrameDeltaDQ(out, off, hipsRestPos, torsoBasisRest, pose.pelvis, torsoBasisLive, 1.0, bodyScale);
      }
    }

    if (this.handPoseOverrides || (this.fingerIdleMotionEnabled && !this.restPoseMode)) {
      // Keep sculpted fingers tightly locked to the weapon handle pivoted around `palmTarget`:
      // - Pistol-grip (Épée / Foil): swing `rHandLive` onto `wbx` (blade axis)
      // - French grip (Épée French): lock directly to `rFrenchFingerBasis` (`-0.52 rad` ulnar + `gripRotDeg`)
      // - Sabre: lock directly to `rSabreFingerBasis` (`[-wby, wbx, wbz]` + `gripRotDeg`)
      const isPistol = (this.activeWeapon === "epee" || this.activeWeapon === "foil") && !useFrench;
      const isSabre = this.activeWeapon === "sabre";
      const rFingerLiveBasis: [Vec3, Vec3, Vec3] = isSabre
        ? rSabreFingerBasis
        : useFrench
          ? rFrenchFingerBasis
          : isPistol
            ? swingBasis(rHandLive, rHandLive[0], wbx, 0.96, 1.05)
            : rHandLive;
      const rFingerRootLivePos: Vec3 =
        isSabre || useFrench || isPistol
          ? add(
              sub(palmTarget, scale(rFingerLiveBasis[0], 0.073 * bodyScale)),
              scale(rFingerLiveBasis[2], 0.015 * bodyScale),
            )
          : rHandLivePos;
      this.applyFingerFK(
        asset,
        "Right",
        rHandRestPos,
        rHandRest,
        rFingerRootLivePos,
        rFingerLiveBasis,
        bodyScale,
        out,
        team,
      );
      this.applyFingerFK(asset, "Left", lHandRestPos, lHandRest, lHandLivePos, lHandLive, bodyScale, out, team);
    }

    // Exact live world position of the gloved palm center (7.3 cm past wrist, 1.5 cm into palm in rest pose)
    // so the weapon pivots around the palm center and NEVER separates from the hand even when the wrist clamps!
    const rPalmRestPos: Vec3 = [
      rHandRestPos[0] - 0.073,
      rHandRestPos[1] - 0.015,
      rHandRestPos[2],
    ];
    const rPalmCenterLive = transformPointByFrameDelta(
      rPalmRestPos,
      rHandRestPos,
      rHandRest,
      rHandLivePos,
      rHandLive,
      bodyScale,
    );

    return { palmPos: rPalmCenterLive, handBasis: rHandLiveBase, weaponBasis: [wbx, wby, wbz] as [Vec3, Vec3, Vec3] };
  }

  /**
   * Forward-kinematics solver for all 5 finger chains (`Thumb`, `Index`, `Middle`, `Ring`, `Pinky`,
   * segments 1..4) on `Right` or `Left` hand driven by `handPoseOverrides`.
   */
  private applyFingerFK(
    asset: GpuGlbAsset,
    side: "Right" | "Left",
    handRestPos: Vec3,
    handRestBasis: [Vec3, Vec3, Vec3],
    handLivePos: Vec3,
    handLiveBasis: [Vec3, Vec3, Vec3],
    bodyScale: number,
    out: Float32Array,
    team: 0 | 1 = 0,
  ): void {
    const overrides = this.handPoseOverrides ?? this.activeV2HandPose;
    const lungeOverrides = this.offHandLungeOverrides ?? this.activeV2OffHandLunge;
    const useOffIdle = side === "Left" && this.fingerIdleMotionEnabled && !this.restPoseMode;
    if (!overrides && !useOffIdle) return;

    const idleTime = useOffIdle ? performance.now() * 0.001 + team * 3.7 : 0;

    const rotateBasis = (
      b: [Vec3, Vec3, Vec3],
      axis: Vec3,
      angle: number,
    ): [Vec3, Vec3, Vec3] => {
      if (Math.abs(angle) < 1e-5) return b;
      return [
        norm(rotateVecAroundAxis(b[0], axis, angle), b[0]),
        norm(rotateVecAroundAxis(b[1], axis, angle), b[1]),
        norm(rotateVecAroundAxis(b[2], axis, angle), b[2]),
      ];
    };

    const fingers = ["Thumb", "Index", "Middle", "Ring", "Pinky"] as const;
    // Slight per-finger expressiveness (ring & pinky breathe slightly more than thumb/index)
    const idleCurlAmp = [0.032, 0.042, 0.056, 0.068, 0.078];
    for (let fIdx = 0; fIdx < fingers.length; fIdx++) {
      const finger = fingers[fIdx];
      let hasAny = useOffIdle;
      if (!hasAny && overrides) {
        for (let seg = 1; seg <= 4; seg++) {
          const a = overrides[`mixamorig:${side}Hand${finger}${seg}`];
          if (a && (Math.abs(a.curl) > 1e-4 || Math.abs(a.splay) > 1e-4 || Math.abs(a.roll) > 1e-4)) {
            hasAny = true;
            break;
          }
        }
      }
      if (!hasAny) continue;

      let pRestPos = handRestPos;
      let pLivePos = handLivePos;
      let pLiveBasis: [Vec3, Vec3, Vec3] = handLiveBasis;

      for (let seg = 1; seg <= 4; seg++) {
        const bName = `mixamorig:${side}Hand${finger}${seg}`;
        const jIdx = asset.jointIndexByName.get(bName);
        if (jIdx === undefined || jIdx >= MAX_JOINTS) continue;
        const jRestPos = asset.restPos[jIdx];

        const jLivePos = transformPointByFrameDelta(
          jRestPos,
          pRestPos,
          handRestBasis,
          pLivePos,
          pLiveBasis,
          bodyScale,
        );

        const ang = overrides ? overrides[bName] : undefined;
        let curl = ang ? ang.curl : 0;
        let splay = ang ? ang.splay : 0;
        let roll = ang ? ang.roll : 0;
        // Smoothly interpolate off-hand fingers into the dynamic lunge hand pose during lunge & recovery
        const lungeW = side === "Left" && lungeOverrides ? this.offHandLungeBlend[team] : 0;
        if (lungeW > 0.001 && lungeOverrides) {
          const lAng = lungeOverrides[bName];
          const lCurl = lAng ? lAng.curl : 0;
          const lSplay = lAng ? lAng.splay : 0;
          const lRoll = lAng ? lAng.roll : 0;
          curl += (lCurl - curl) * lungeW;
          splay += (lSplay - splay) * lungeW;
          roll += (lRoll - roll) * lungeW;
        }
        // Under offhand_v2_enabled, extend the off-hand fingers slightly straighter during lunge
        // while keeping the neutral off-hand pose untouched.
        if (this.offHandV2Enabled && side === "Left") {
          const v2LungeW = this.offHandLungeBlend[team];
          if (v2LungeW > 0.001) {
            const straighten = finger === "Thumb" ? 0.22 : 0.40;
            curl *= 1.0 - straighten * v2LungeW;
          }
        }
        if (useOffIdle && seg <= 3) {
          // Subtle non-repeating multi-harmonic organic finger micro-motion during footwork
          const phase = fIdx * 1.17 + seg * 0.42 + team * 2.3;
          const wave =
            0.55 * Math.sin(idleTime * 1.35 + phase) +
            0.30 * Math.sin(idleTime * 2.18 + phase * 1.7 + 1.1) +
            0.15 * Math.sin(idleTime * 3.68 + phase * 2.3 + 2.4);
          const segScale = seg === 1 ? 1.0 : seg === 2 ? 0.82 : 0.55;
          curl += wave * idleCurlAmp[fIdx] * segScale;
          if (seg === 1) {
            const splayWave =
              0.65 * Math.sin(idleTime * 0.92 + fIdx * 1.63 + team * 1.9) +
              0.35 * Math.sin(idleTime * 1.74 + fIdx * 0.85);
            splay += splayWave * 0.022;
          }
        }

        let jLiveBasis: [Vec3, Vec3, Vec3] = pLiveBasis;
        if (Math.abs(curl) > 1e-5 || Math.abs(splay) > 1e-5 || Math.abs(roll) > 1e-5) {
          // RightHand basis: b[0]=distal(-X), b[1]=radial(+Z), b[2]=dorsal(+Y)
          // LeftHand basis:  b[0]=distal(+X), b[1]=palmar(-Y), b[2]=ulnar(-Z)
          const distalAxis = jLiveBasis[0];
          const curlAxis =
            side === "Right"
              ? finger === "Thumb"
                ? norm(add(scale(jLiveBasis[1], 0.65), scale(jLiveBasis[2], -0.76)), jLiveBasis[1])
                : jLiveBasis[1]
              : finger === "Thumb"
                ? norm(add(scale(jLiveBasis[2], 0.65), scale(jLiveBasis[1], 0.76)), jLiveBasis[2])
                : jLiveBasis[2];
          const splayAxis = side === "Right" ? jLiveBasis[2] : scale(jLiveBasis[1], -1);

          jLiveBasis = rotateBasis(jLiveBasis, splayAxis, splay);
          jLiveBasis = rotateBasis(jLiveBasis, curlAxis, curl);
          jLiveBasis = rotateBasis(jLiveBasis, distalAxis, roll);
        }

        writeFrameDeltaDQ(
          out,
          jIdx * 16,
          jRestPos,
          handRestBasis,
          jLivePos,
          jLiveBasis,
          1.0,
          bodyScale,
        );

        pRestPos = jRestPos;
        pLivePos = jLivePos;
        pLiveBasis = jLiveBasis;
      }
    }
  }

  /**
   * Dynamically skins the Épée blade vertices (X > 0) across `1 + segCount` joints:
   * - Joint 0: rigid bell guard + Visconti pistol grip (X <= 0)
   * - Joints 1..segCount: the `segCount` elastic physics blade segments from `sim-core`
   * Re-runs automatically whenever the physics blade-segments flag changes.
   */
  private ensureWeaponBladeWeights(weaponKey: "epee" | "epee_french" | "foil" | "sabre", wa: GpuGlbAsset, segCount: number): void {
    const clampedSegs = Math.max(1, Math.min(MAX_JOINTS - 1, segCount));
    if (this.skinnedBladeSegCounts[weaponKey] === clampedSegs) return;
    this.skinnedBladeSegCounts[weaponKey] = clampedSegs;

    const pos = wa.parsed.positions;
    const vertCount = pos.length / 3;
    const joints = new Uint16Array(vertCount * 4);
    const weights = new Float32Array(vertCount * 4);
    const bladeLen = 0.88;
    // Exact front-of-guard cutoff per weapon so the entire bell guard dome + pistol grip stay 100% rigid
    const rigidGuardEndX = weaponKey === "foil" ? 0.088 : weaponKey === "sabre" ? 0.056 : 0.078;

    let maxX = 0.0;
    for (let v = 0; v < vertCount; v++) {
      const x = pos[v * 3 + 0];
      if (x > maxX) maxX = x;
      const y = pos[v * 3 + 1];
      const z = pos[v * 3 + 2];
      const o = v * 4;
      if (x <= rigidGuardEndX || Math.hypot(y, z) > 0.026) {
        // Entire bell guard dome & grip: 100% rigidly bound to joint 0 (zero warping or splitting)
        joints[o] = 0;
        weights[o] = 1.0;
      } else {
        // Smoothly interpolate blade vertices across adjacent elastic segment joints 1..clampedSegs
        const u = Math.min(1.0, Math.max(0.0, x / bladeLen)) * clampedSegs - 0.5;
        if (u <= 0.0) {
          const w1 = Math.min(1.0, Math.max(0.0, u + 0.5));
          joints[o] = 0;
          joints[o + 1] = 1;
          weights[o] = 1.0 - w1;
          weights[o + 1] = w1;
        } else {
          const k = Math.min(clampedSegs - 1, Math.floor(u));
          const kNext = Math.min(clampedSegs - 1, k + 1);
          const frac = u - k;
          joints[o] = 1 + k;
          joints[o + 1] = 1 + kNext;
          weights[o] = 1.0 - frac;
          weights[o + 1] = frac;
        }
      }
    }

    if (maxX > 0.2) {
      this.weaponTipX[weaponKey] = maxX;
    }

    this.device.queue.writeBuffer(wa.jointBuffer, 0, joints.buffer as ArrayBuffer, 0, joints.byteLength);
    this.device.queue.writeBuffer(wa.weightBuffer, 0, weights.buffer as ArrayBuffer, 0, weights.byteLength);
  }

  private solveWeaponJoints(
    pose: ExtractedPose,
    hand: { palmPos: Vec3; handBasis: [Vec3, Vec3, Vec3] },
    out: Float32Array,
  ): Vec3 {
    const nodes = pose.bladeNodes;
    const segCount = Math.max(1, Math.min(MAX_JOINTS - 1, nodes.length - 1));
    const bladeLen = 0.88;
    const segLen = bladeLen / segCount;

    const weaponRestBasis = makeBasis([1, 0, 0], [0, 1, 0]);

    // Pin the 3D weapon directly to the EXACT real-world `sim-core` blade coordinates (`nodes[0..segCount]`)
    // and direction (`pose.bladeDir`), using only the flip-free biological roll hint from `hand.handBasis`
    // so graphics 3D coordinates and world 3D physics coordinates match 1:1 throughout the entire ROM.
    const [hx, hy] = hand.handBasis;
    const weaponRollHint = this.activeWeapon === "sabre" ? scale(hx, -1) : hy;
    const guardLiveBasis = makeBasis(pose.bladeDir, weaponRollHint);
    const [bx, by] = guardLiveBasis;
    const guardOrigin = nodes[0];

    // Joint 0: Rigid bell guard + grip pinned exactly at real-world `nodes[0]`
    writeFrameDeltaDQ(out, 0, [0, 0, 0], weaponRestBasis, guardOrigin, guardLiveBasis);

    const tipX = this.weaponTipX[this.activeWeapon];
    let tipWorld: Vec3 = nodes[segCount];

    for (let s = 0; s < segCount; s++) {
      const p0 = nodes[s];
      const p1 = nodes[s + 1];
      const segDir = norm(sub(p1, p0), bx);
      const segLiveBasis = makeBasis(segDir, by);
      const pRestMid: Vec3 = [(s + 0.5) * segLen, 0, 0];
      const pLiveMid: Vec3 = [
        (p0[0] + p1[0]) * 0.5,
        (p0[1] + p1[1]) * 0.5,
        (p0[2] + p1[2]) * 0.5,
      ];
      writeFrameDeltaDQ(out, (1 + s) * 16, pRestMid, weaponRestBasis, pLiveMid, segLiveBasis);
      if (s === segCount - 1) {
        // Exact world-space position of the rendered 3D blade mesh tip
        tipWorld = add(pLiveMid, scale(segDir, tipX - pRestMid[0]));
      }
    }
    return tipWorld;
  }

  private ensureCelTargets(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (this.celWidth === w && this.celHeight === h && this.celColorTex && this.celNormDepthTex && this.celDepthTex) {
      return;
    }
    this.celColorTex?.destroy();
    this.celNormDepthTex?.destroy();
    this.celDepthTex?.destroy();

    this.celWidth = w;
    this.celHeight = h;
    this.celColorTex = this.device.createTexture({
      size: [w, h],
      format: "rgba8unorm",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.celNormDepthTex = this.device.createTexture({
      size: [w, h],
      format: "rgba16float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.celDepthTex = this.device.createTexture({
      size: [w, h],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.outlineBindGroup = this.device.createBindGroup({
      layout: this.outlineBindGroupLayout,
      entries: [
        { binding: 0, resource: this.celColorTex.createView() },
        { binding: 1, resource: this.celNormDepthTex.createView() },
      ],
    });
  }

  private drawGeometry(
    pass: GPURenderPassEncoder,
    pipeline: GPURenderPipeline,
    cameraGroup: GPUBindGroup,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
    useCelNormals = false,
  ): void {
    if (
      !this.ready ||
      !this.fencerAsset ||
      !this.epeeAsset ||
      !this.epeeFrenchAsset ||
      !this.foilAsset ||
      !this.sabreAsset ||
      !this.fencerSlots ||
      !this.foilFencerSlots ||
      !this.sabreFencerSlots ||
      !this.epeeSlots ||
      !this.epeeFrenchSlots ||
      !this.foilSlots ||
      !this.sabreSlots
    ) {
      return;
    }

    // Locate P2's starting bone index (first bone with style >= 9.5)
    let p2Start = -1;
    for (let i = 0; i < boneCount; i++) {
      if (bones[i * 8 + 7] >= 9.5) {
        p2Start = i;
        break;
      }
    }

    const poses: Array<{ pose: ExtractedPose; team: number }> = [];
    const p1End = p2Start > 0 ? p2Start : boneCount;
    const p1 = extractFencerPose(bones, 0, p1End);
    if (p1) poses.push({ pose: p1, team: 0 });
    if (p2Start > 0) {
      const p2 = extractFencerPose(bones, p2Start, boneCount);
      if (p2) poses.push({ pose: p2, team: 1 });
    }

    // Center shadow orthographic frustum on midpoint between active fencers
    let midX = 0.0;
    if (poses.length === 2) {
      midX = 0.5 * (poses[0].pose.pelvis[0] + poses[1].pose.pelvis[0]);
    } else if (poses.length === 1) {
      midX = poses[0].pose.pelvis[0];
    }

    this.cameraScratch.set(viewProj.subarray(0, 16), 0);
    writeDirectionalLightViewProj(this.cameraScratch, 16, midX);
    this.cameraScratch[32] = midX;
    this.cameraScratch[33] = 2.0;
    this.cameraScratch[34] = 5.5;
    this.cameraScratch[35] = useCelNormals ? 1.0 : 0.0;
    this.cameraScratch[36] = this.p1TouchLight[0];
    this.cameraScratch[37] = this.p1TouchLight[1];
    this.cameraScratch[38] = this.p1TouchLight[2];
    this.cameraScratch[39] = this.p1TouchLight[3];
    this.cameraScratch[40] = this.p2TouchLight[0];
    this.cameraScratch[41] = this.p2TouchLight[1];
    this.cameraScratch[42] = this.p2TouchLight[2];
    this.cameraScratch[43] = this.p2TouchLight[3];
    const p1X = poses.length >= 1 ? poses[0].pose.pelvis[0] : -2.0;
    const p2X = poses.length >= 2 ? poses[1].pose.pelvis[0] : p1X + 4.0;
    const saberActive = !this.overheadLightEnabled && this.lightsaberModeEnabled;
    const combinedLights: DynamicPointLight[] = [];
    if (saberActive) {
      // Sample 3 glowing plasma light sources along each live 3D blade (forte, mid, tip)
      for (const { pose, team } of poses) {
        const nodes = pose.bladeNodes;
        const last = nodes.length - 1;
        if (last < 1) continue;
        const [sr, sg, sb] = team === 0 ? [1.0, 0.14, 0.12] : [0.12, 0.96, 0.48];
        for (const frac of [0.28, 0.62, 1.0]) {
          const pt = nodes[Math.min(last, Math.round(last * frac))];
          combinedLights.push({
            x: pt[0],
            y: pt[1],
            z: pt[2],
            r: sr,
            g: sg,
            b: sb,
            intensity: 1.15,
            radius: 2.55,
          });
        }
      }
    }
    for (const l of this.dynLights) {
      if (combinedLights.length >= MAX_DYN_LIGHTS) break;
      combinedLights.push(l);
    }
    const dynCount = Math.min(MAX_DYN_LIGHTS, combinedLights.length);
    this.cameraScratch[44] = this.overheadLightEnabled ? 1.0 : 0.0;
    this.cameraScratch[45] = dynCount;
    this.cameraScratch[46] = p1X;
    this.cameraScratch[47] = p2X;
    for (let i = 0; i < MAX_DYN_LIGHTS; i++) {
      const posOff = 48 + i * 4;
      const colOff = 96 + i * 4;
      if (i < dynCount) {
        const l = combinedLights[i];
        const rad = Math.max(0.25, l.radius);
        this.cameraScratch[posOff + 0] = l.x;
        this.cameraScratch[posOff + 1] = l.y;
        this.cameraScratch[posOff + 2] = l.z;
        this.cameraScratch[posOff + 3] = l.intensity;
        this.cameraScratch[colOff + 0] = l.r;
        this.cameraScratch[colOff + 1] = l.g;
        this.cameraScratch[colOff + 2] = l.b;
        this.cameraScratch[colOff + 3] = 1.0 / (rad * rad);
      } else {
        this.cameraScratch[posOff + 3] = 0.0;
        this.cameraScratch[colOff + 3] = 1.0;
      }
    }
    this.device.queue.writeBuffer(
      this.cameraBuffer,
      0,
      this.cameraScratch.buffer as ArrayBuffer,
      0,
      CAMERA_UNIFORM_BYTES,
    );

    pass.setPipeline(pipeline);
    pass.setBindGroup(0, cameraGroup);

    // 1. Draw Skinned Fencers (per-team 3D gender selection):
    //    - cel-shaded (`useCelNormals`) or `forceAnimeMesh` uses the androgynous anime fencer model
    //    - realistic 3D selects male or female model independently for P1 (team 0) and P2 (team 1)
    const isHeatmapPass = pipeline === this.weightHeatmapPipeline;
    const useAnime =
      (useCelNormals || this.forceAnimeMesh) &&
      this.animeFencerAsset !== null &&
      this.animeFencerSlots !== null &&
      this.animeFoilFencerSlots !== null &&
      this.animeSabreFencerSlots !== null;
    const maleReady =
      this.maleFencerAsset !== null &&
      this.maleFencerSlots !== null &&
      this.maleFoilFencerSlots !== null &&
      this.maleSabreFencerSlots !== null;
    const maleCelReady =
      this.animeMaleFencerAsset !== null &&
      this.animeMaleFencerSlots !== null &&
      this.animeMaleFoilFencerSlots !== null &&
      this.animeMaleSabreFencerSlots !== null;
    if (pipeline === this.shadowPipeline) {
      this.lastShadowFencers = [];
      this.lastShadowWeapons = [];
      let gx = 0;
      let gy = 0;
      let gz = 0;
      for (const { pose } of poses) {
        const g = pose.bladeNodes.length > 0 ? pose.bladeNodes[0] : pose.bladeStart;
        // Offset probe 14 cm in front of the guard along bladeDir so the fencer's own hand/arm behind
        // the guard never occludes forward-facing reflections
        gx += g[0] + pose.bladeDir[0] * 0.14;
        gy += g[1] + pose.bladeDir[1] * 0.14;
        gz += g[2] + pose.bladeDir[2] * 0.14;
      }
      if (poses.length > 0) {
        this.lastCubeGuardCenter = [gx / poses.length, gy / poses.length, gz / poses.length];
      }
    }
    const solvedHands: Array<{
      palmPos: Vec3;
      handBasis: [Vec3, Vec3, Vec3];
      mirrored: boolean;
      poseForSolver: ExtractedPose;
    }> = [];
    for (const { pose, team } of poses) {
      const tIdx: 0 | 1 = team === 1 ? 1 : 0;
      const isMale = this.fencerGenders[tIdx] === "male";
      const useMale3d = !useAnime && isMale && maleReady;
      const useMaleCel = useAnime && isMale && maleCelReady;
      const fa = this.customFencerAsset
        ? this.customFencerAsset
        : useMaleCel
          ? this.animeMaleFencerAsset!
          : useAnime
            ? this.animeFencerAsset!
            : useMale3d
              ? this.maleFencerAsset!
              : this.fencerAsset;
      const useWhiteMask = this.whiteMask[tIdx] && this.activeWeapon !== "sabre";
      const activeFencerSlots = this.customTextureSlots
        ? this.customTextureSlots
        : this.customFencerSlots
          ? this.customFencerSlots
          : useMaleCel
            ? this.activeWeapon === "foil"
              ? (useWhiteMask && this.animeMaleFoilFencerWhiteMaskSlots) || this.animeMaleFoilFencerSlots!
              : this.activeWeapon === "sabre"
                ? this.animeMaleSabreFencerSlots!
                : (useWhiteMask && this.animeMaleFencerWhiteMaskSlots) || this.animeMaleFencerSlots!
            : useAnime
              ? this.activeWeapon === "foil"
                ? (useWhiteMask && this.animeFoilFencerWhiteMaskSlots) || this.animeFoilFencerSlots!
                : this.activeWeapon === "sabre"
                  ? this.animeSabreFencerSlots!
                  : (useWhiteMask && this.animeFencerWhiteMaskSlots) || this.animeFencerSlots!
              : useMale3d
                ? this.activeWeapon === "foil"
                  ? (useWhiteMask && this.maleFoilFencerWhiteMaskSlots) || this.maleFoilFencerSlots!
                  : this.activeWeapon === "sabre"
                    ? this.maleSabreFencerSlots!
                    : (useWhiteMask && this.maleFencerWhiteMaskSlots) || this.maleFencerSlots!
                : this.activeWeapon === "foil"
                  ? (useWhiteMask && this.foilFencerWhiteMaskSlots) || this.foilFencerSlots
                  : this.activeWeapon === "sabre"
                    ? this.sabreFencerSlots
                    : (useWhiteMask && this.fencerWhiteMaskSlots) || this.fencerSlots;

      // Bind per-model sculpted v2 hand pose for live bouts, drills & replay theatre
      const modelPoseKey: "male_3d" | "female_3d" | "male_cel" | "female_cel" = useMaleCel
        ? "male_cel"
        : useAnime
          ? "female_cel"
          : useMale3d
            ? "male_3d"
            : "female_3d";
      const v2PoseSet = this.v2HandPoses[modelPoseKey];
      if (v2PoseSet) {
        const gKey: "epee_pistol" | "epee_french" | "foil_pistol" | "sabre_grip" =
          this.activeWeapon === "sabre"
            ? "sabre_grip"
            : this.activeWeapon === "foil"
              ? "foil_pistol"
              : this.frenchGrip[tIdx]
                ? "epee_french"
                : "epee_pistol";
        const g = v2PoseSet.grips[gKey];
        this.activeV2GripOffset = g.offset;
        this.activeV2GripRot = g.rotRad;
        this.activeV2OffHandRot = v2PoseSet.offHand.rotRad;
        this.activeV2OffHandLungeRot = v2PoseSet.offHandLunge.rotRad;
        this.activeV2HandPose = { ...g.fingers, ...v2PoseSet.offHand.fingers };
        this.activeV2OffHandLunge = v2PoseSet.offHandLunge.fingers;
      } else {
        this.activeV2GripOffset = null;
        this.activeV2GripRot = null;
        this.activeV2OffHandRot = null;
        this.activeV2OffHandLungeRot = null;
        this.activeV2HandPose = null;
        this.activeV2OffHandLunge = null;
      }
      pass.setVertexBuffer(0, fa.posBuffer);
      pass.setVertexBuffer(1, useCelNormals ? fa.celNormBuffer : fa.normBuffer);
      pass.setVertexBuffer(2, fa.uvBuffer);
      pass.setVertexBuffer(3, fa.jointBuffer);
      pass.setVertexBuffer(4, fa.weightBuffer);
      pass.setIndexBuffer(fa.indexBuffer, "uint32");

      const slot = activeFencerSlots[team];
      const mirrored = isLeftHandedPose(pose, team === 0 ? 1 : -1);
      const poseForSolver = mirrored ? mirrorPoseZ(pose) : pose;
      const solvedHand = this.solveFencerJoints(fa, poseForSolver, team === 1 ? 1 : 0, slot.jointScratch);
      solvedHands.push({ ...solvedHand, mirrored, poseForSolver });
      this.device.queue.writeBuffer(slot.jointStorageBuffer, 0, slot.jointScratch.buffer as ArrayBuffer, 0, MAX_JOINTS * 64);

      if (this.captureRigSnapshot && team === 0 && pipeline !== this.shadowPipeline) {
        this.captureRigTelemetry(fa, slot.jointScratch, pose, solvedHand.palmPos, solvedHand.weaponBasis, mirrored);
      }

      // Identity model matrix (or Z-mirror for left-handed fencers so dual quaternions stay proper det=+1 rotations)
      const u = slot.objScratch;
      u.fill(0);
      u[0] = 1; u[5] = 1; u[10] = mirrored ? -1 : 1; u[15] = 1;
      // Subtle tint to distinguish P1 (crisp warm white) vs P2 (cool ice white)
      if (team === 0) {
        u[16] = 1.02; u[17] = 1.01; u[18] = 0.99; u[19] = 0.22;
      } else {
        u[16] = 0.94; u[17] = 0.98; u[18] = 1.05; u[19] = 0.22;
      }
      const hideMask = this.hideP1Mask && team === 0 && pipeline !== this.shadowPipeline;
      u[20] = hideMask ? 2.0 : 1.0; // useSkin = true (2.0 = hide head/mask in 1P view)
      u[21] = 0.22; // rimStrength
      u[22] = 0.15; // metallicHint (fabric)
      if (isHeatmapPass) {
        u[23] = this.weightHeatmapJoint !== null ? this.weightHeatmapJoint : -1.0;
      } else if (this.activeWeapon === "sabre" && this.maskFlags[tIdx] !== "none") {
        // Lift Sabre front wire-mesh oval to painted-white brightness for crisp country flag while keeping rest of mask silver
        u[23] = 1.0;
      } else if (this.activeWeapon !== "sabre" && isFullShellMaskFlag(this.maskFlags[tIdx])) {
        // Full-shell painted white wire-mesh (e.g. Italy Azzurri blue across front + side white meshes)
        u[23] = 2.0;
      }
      const shoeSpec = SHOE_COLORWAY_BY_ID[this.shoeColorways[tIdx]] ?? SHOE_COLORWAY_BY_ID.classic_white;
      u[24] = shoeSpec.primary[0];
      u[25] = shoeSpec.primary[1];
      u[26] = shoeSpec.primary[2];
      u[27] = shoeSpec.primaryMetallic ? 1.0 : 0.0;
      u[32] = shoeSpec.secondary[0];
      u[33] = shoeSpec.secondary[1];
      u[34] = shoeSpec.secondary[2];
      u[35] = shoeSpec.secondaryMetallic ? 1.0 : 0.0;
      if (!this.restPoseMode) {
        const cm = this.stepClothOscillator(tIdx, pose.pelvis);
        u[28] = cm[0];
        u[29] = cm[1];
        u[30] = cm[2];
        u[31] = cm[3];
      }
      this.device.queue.writeBuffer(slot.objUniformBuffer, 0, u.buffer as ArrayBuffer, 0, OBJ_UNIFORM_BYTES);

      pass.setBindGroup(1, this.getSlotBindGroup(slot, this.maskFlags[tIdx]));
      pass.drawIndexed(fa.indexCount);
      if (pipeline === this.shadowPipeline) {
        this.lastShadowFencers.push({ asset: fa, slot, useCelNormals });
      }
    }

    if (this.restPoseMode) {
      this.lastBladeTips = [null, null];
      return;
    }

    // 2. Draw Elastic Skinned 3D Weapon (Épée Pistol/French, Foil, or Sabre; each blade segment pinned to sim-core physics nodes)
    this.lastBladeTips = [null, null];
    for (let idx = 0; idx < poses.length; idx++) {
      const { team } = poses[idx];
      const useFrench = this.activeWeapon === "epee" && this.frenchGrip[team];
      const weaponKey: "epee" | "epee_french" | "foil" | "sabre" =
        useFrench ? "epee_french" : this.activeWeapon;
      const wa =
        weaponKey === "epee_french"
          ? this.epeeFrenchAsset
          : weaponKey === "foil"
            ? this.foilAsset
            : weaponKey === "sabre"
              ? this.sabreAsset
              : this.epeeAsset;
      const wSlots =
        weaponKey === "epee_french"
          ? this.epeeFrenchSlots
          : weaponKey === "foil"
            ? this.foilSlots
            : weaponKey === "sabre"
              ? this.sabreSlots
              : this.epeeSlots;
      const segCount = Math.max(1, poses[idx].pose.bladeNodes.length - 1);
      this.ensureWeaponBladeWeights(weaponKey, wa, segCount);

      pass.setVertexBuffer(0, useCelNormals && wa.celPosBuffer ? wa.celPosBuffer : wa.posBuffer);
      pass.setVertexBuffer(1, wa.normBuffer);
      pass.setVertexBuffer(2, wa.uvBuffer);
      pass.setVertexBuffer(3, wa.jointBuffer);
      pass.setVertexBuffer(4, wa.weightBuffer);
      pass.setIndexBuffer(wa.indexBuffer, "uint32");

      const slot = wSlots[team];
      const sh = solvedHands[idx];
      const tip = this.solveWeaponJoints(sh.poseForSolver, sh, slot.jointScratch);
      if (sh.mirrored) {
        this.lastBladeTips[team] = [tip[0], tip[1], -tip[2]];
      } else {
        this.lastBladeTips[team] = tip;
      }
      this.device.queue.writeBuffer(slot.jointStorageBuffer, 0, slot.jointScratch.buffer as ArrayBuffer, 0, MAX_JOINTS * 64);

      const u = slot.objScratch;
      u.fill(0);
      u[0] = 1; u[5] = 1; u[10] = sh.mirrored ? -1 : 1; u[15] = 1; // Identity (or Z-mirror for left-handed)
      u[16] = 1.0; u[17] = 1.0; u[18] = 1.0; u[19] = 0.65; // shiny steel specular
      u[20] = 1.0; // useSkin = true (elastic N-segment blade!)
      u[21] = 0.30; // rimStrength
      u[22] = 0.85; // metallicHint (steel)
      u[23] = isHeatmapPass ? -1.0 : (useCelNormals && weaponKey === "foil") ? (team === 0 ? 1.0 : -1.0) : 0.0; // Cel Foil tip tape color (3D uses baked red/green tape textures)
      const bladeStartX = weaponKey === "foil" ? 0.094 : weaponKey === "sabre" ? 0.062 : 0.084;
      if (saberActive) {
        // Encode per-weapon blade-start X cutoff in u[27] (past the rigid bell guard dome) so guards stay metallic steel
        if (team === 0) {
          u[24] = 1.0; u[25] = 0.14; u[26] = 0.12; u[27] = bladeStartX; // Left (P1) Red lightsaber glow
        } else {
          u[24] = 0.12; u[25] = 0.96; u[26] = 0.48; u[27] = bladeStartX; // Right (P2) Green lightsaber glow
        }
      } else {
        // Negative blade-start X cutoff tags regular weapon blades for celOutline stroke suppression
        // without triggering lightsaber mode (which checks obj.shoeTint.a > 0.01).
        u[27] = -bladeStartX;
      }
      this.device.queue.writeBuffer(slot.objUniformBuffer, 0, u.buffer as ArrayBuffer, 0, OBJ_UNIFORM_BYTES);

      pass.setBindGroup(1, slot.bindGroup);
      pass.drawIndexed(wa.indexCount);
      if (pipeline === this.shadowPipeline) {
        this.lastShadowWeapons.push({ asset: wa, slot, useCel: useCelNormals });
      }
    }
  }

  public renderShadowMap(
    encoder: GPUCommandEncoder,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
    useCelMode = false,
  ): void {
    if (!this.ready) return;
    const shadowPass = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.shadowTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    this.drawGeometry(
      shadowPass,
      this.shadowPipeline,
      this.shadowCameraBindGroup,
      viewProj,
      bones,
      boneCount,
      useCelMode,
    );
    shadowPass.end();
    this.renderGuardEnvCube(encoder, useCelMode);
    this.renderPistePlanarReflection(encoder, viewProj);
  }

  /**
   * Renders a low-resolution (160x90) planar reflection mirrored across the piste plane (Y = 0.0 m)
   * capturing the fencers, weapons, LEDs, and arena hall, followed by an exact 9px separable
   * Gaussian blur (`pisteReflBlurTex`).
   */
  private renderPistePlanarReflection(encoder: GPUCommandEncoder, viewProj: Float32Array): void {
    if (!this.ready) return;
    this.pisteReflCameraScratch.set(this.cameraScratch);
    // Mirror the world across Y = 0 by negating column 1 of viewProj and eyePos.y
    for (let i = 0; i < 16; i++) {
      this.pisteReflCameraScratch[i] = viewProj[i];
    }
    this.pisteReflCameraScratch[4] = -viewProj[4];
    this.pisteReflCameraScratch[5] = -viewProj[5];
    this.pisteReflCameraScratch[6] = -viewProj[6];
    this.pisteReflCameraScratch[7] = -viewProj[7];
    this.pisteReflCameraScratch[33] = -this.pisteReflCameraScratch[33];
    this.device.queue.writeBuffer(
      this.pisteReflCameraBuffer,
      0,
      this.pisteReflCameraScratch.buffer as ArrayBuffer,
      0,
      CAMERA_UNIFORM_BYTES,
    );

    const clearCol = this.overheadLightEnabled
      ? { r: 0.04, g: 0.06, b: 0.11, a: 1.0 }
      : { r: 0.01, g: 0.02, b: 0.04, a: 1.0 };

    // Pass 1: Render mirrored scene into `pisteReflRawTex`
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.pisteReflRawTex.createView(),
          clearValue: clearCol,
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.pisteReflDepthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    if (this.backdropBindGroup) {
      pass.setPipeline(this.backdropPipeline);
      pass.setBindGroup(0, this.pisteReflCameraBindGroup);
      pass.setBindGroup(1, this.backdropBindGroup);
      pass.setVertexBuffer(0, this.backdropBuffer);
      pass.draw(this.backdropVertCount);
    }
    pass.setPipeline(this.arenaPropsPipeline);
    pass.setBindGroup(0, this.pisteReflCameraBindGroup);
    pass.setVertexBuffer(0, this.arenaPropsBuffer);
    pass.draw(this.arenaPropsVertCount);

    if (this.lastShadowFencers.length > 0 || this.lastShadowWeapons.length > 0) {
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.pisteReflCameraBindGroup);
      for (const item of this.lastShadowFencers) {
        pass.setVertexBuffer(0, item.asset.posBuffer);
        pass.setVertexBuffer(1, item.useCelNormals ? item.asset.celNormBuffer : item.asset.normBuffer);
        pass.setVertexBuffer(2, item.asset.uvBuffer);
        pass.setVertexBuffer(3, item.asset.jointBuffer);
        pass.setVertexBuffer(4, item.asset.weightBuffer);
        pass.setIndexBuffer(item.asset.indexBuffer, "uint32");
        pass.setBindGroup(1, item.slot.bindGroup);
        pass.drawIndexed(item.asset.indexCount);
      }
      for (const item of this.lastShadowWeapons) {
        pass.setVertexBuffer(0, item.useCel && item.asset.celPosBuffer ? item.asset.celPosBuffer : item.asset.posBuffer);
        pass.setVertexBuffer(1, item.asset.normBuffer);
        pass.setVertexBuffer(2, item.asset.uvBuffer);
        pass.setVertexBuffer(3, item.asset.jointBuffer);
        pass.setVertexBuffer(4, item.asset.weightBuffer);
        pass.setIndexBuffer(item.asset.indexBuffer, "uint32");
        pass.setBindGroup(1, item.slot.bindGroup);
        pass.drawIndexed(item.asset.indexCount);
      }
    }
    pass.end();

    // Pass 2: 9px Horizontal Gaussian Blur (`pisteReflRawTex` -> `pisteReflTempTex`)
    const blurH = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.pisteReflTempTex.createView(),
          loadOp: "clear",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          storeOp: "store",
        },
      ],
    });
    blurH.setPipeline(this.pisteReflBlurPipeline);
    blurH.setBindGroup(0, this.pisteReflBlurHBindGroup);
    blurH.draw(3);
    blurH.end();

    // Pass 3: 9px Vertical Gaussian Blur (`pisteReflTempTex` -> `pisteReflBlurTex`)
    const blurV = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.pisteReflBlurTex.createView(),
          loadOp: "clear",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          storeOp: "store",
        },
      ],
    });
    blurV.setPipeline(this.pisteReflBlurPipeline);
    blurV.setBindGroup(0, this.pisteReflBlurVBindGroup);
    blurV.draw(3);
    blurV.end();
  }

  /**
   * Renders the very-low-resolution (32x32x6) reflective cube camera at the live weapon guard
   * position (arena backdrop + floor/piste + props/LEDs + fencers, excluding weapons) and runs
   * a seamless 5px Gaussian blur convolution into `guardCubeBlurTex`.
   */
  private renderGuardEnvCube(encoder: GPUCommandEncoder, useCelMode: boolean): void {
    if (!this.ready) return;
    const eye = this.lastCubeGuardCenter;
    const clearCol = this.overheadLightEnabled
      ? { r: 0.04, g: 0.06, b: 0.11, a: 1.0 }
      : { r: 0.01, g: 0.02, b: 0.04, a: 1.0 };

    // Pass 1: Render 6 faces of the scene into `guardCubeRawTex`
    // In cel mode, eyePos.w = 2.0 tells reflected objects (fencers, floor, props) to render unlit flat colors.
    for (let f = 0; f < 6; f++) {
      this.guardCubeCameraScratch.set(this.cameraScratch);
      writeCubeFaceViewProj(this.guardCubeCameraScratch, eye, GUARD_CUBE_FACES[f]);
      this.guardCubeCameraScratch[32] = eye[0];
      this.guardCubeCameraScratch[33] = eye[1];
      this.guardCubeCameraScratch[34] = eye[2];
      this.guardCubeCameraScratch[35] = useCelMode ? 2.0 : 0.0;
      this.device.queue.writeBuffer(
        this.guardCubeCameraBuffers[f],
        0,
        this.guardCubeCameraScratch.buffer as ArrayBuffer,
        0,
        CAMERA_UNIFORM_BYTES,
      );

      const faceBindGroup = this.guardCubeCameraBindGroups[f];
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: this.guardCubeRawTex.createView({
              dimension: "2d",
              baseArrayLayer: f,
              arrayLayerCount: 1,
            }),
            clearValue: clearCol,
            loadOp: "clear",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: this.guardCubeDepthTex.createView(),
          depthClearValue: 1.0,
          depthLoadOp: "clear",
          depthStoreOp: "discard",
        },
      });

      if (this.backdropBindGroup) {
        pass.setPipeline(this.backdropPipeline);
        pass.setBindGroup(0, faceBindGroup);
        pass.setBindGroup(1, this.backdropBindGroup);
        pass.setVertexBuffer(0, this.backdropBuffer);
        pass.draw(this.backdropVertCount);
      }
      pass.setPipeline(this.floorPipeline);
      pass.setBindGroup(0, faceBindGroup);
      pass.draw(12);
      pass.setPipeline(this.arenaPropsPipeline);
      pass.setBindGroup(0, faceBindGroup);
      pass.setVertexBuffer(0, this.arenaPropsBuffer);
      pass.draw(this.arenaPropsVertCount);

      // Reflect the fencers (reusing joint & object uniforms already uploaded in the shadow pass)
      if (this.lastShadowFencers.length > 0) {
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, faceBindGroup);
        for (const item of this.lastShadowFencers) {
          pass.setVertexBuffer(0, item.asset.posBuffer);
          pass.setVertexBuffer(1, item.useCelNormals ? item.asset.celNormBuffer : item.asset.normBuffer);
          pass.setVertexBuffer(2, item.asset.uvBuffer);
          pass.setVertexBuffer(3, item.asset.jointBuffer);
          pass.setVertexBuffer(4, item.asset.weightBuffer);
          pass.setIndexBuffer(item.asset.indexBuffer, "uint32");
          pass.setBindGroup(1, item.slot.bindGroup);
          pass.drawIndexed(item.asset.indexCount);
        }
      }
      pass.end();
    }

    // Pass 2: Seamless 5x5 Gaussian blur convolution (5px kernel) -> `guardCubeBlurTex`
    for (let f = 0; f < 6; f++) {
      const blurPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: this.guardCubeBlurTex.createView({
              dimension: "2d",
              baseArrayLayer: f,
              arrayLayerCount: 1,
            }),
            loadOp: "clear",
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            storeOp: "store",
          },
        ],
      });
      blurPass.setPipeline(this.guardCubeBlurPipeline);
      blurPass.setBindGroup(0, this.guardCubeBlurBindGroups[f]);
      blurPass.draw(3);
      blurPass.end();
    }
  }

  public drawArenaFloor(pass: GPURenderPassEncoder): void {
    if (!this.ready) return;
    // 1. Curved Grand Palais architectural backdrop
    if (this.backdropBindGroup) {
      pass.setPipeline(this.backdropPipeline);
      pass.setBindGroup(0, this.cameraBindGroup);
      pass.setBindGroup(1, this.backdropBindGroup);
      pass.setVertexBuffer(0, this.backdropBuffer);
      pass.draw(this.backdropVertCount);
    }
    // 2. Reflective navy arena floor (Y = -0.28) + raised podium top & brushed metallic piste (Y = 0.0)
    pass.setPipeline(this.floorPipeline);
    pass.setBindGroup(0, this.cameraBindGroup);
    pass.draw(12);
    // 3. Raised podium skirting, reactive Left/Right LED strips, referee/video desk, repeaters & truss
    pass.setPipeline(this.arenaPropsPipeline);
    pass.setBindGroup(0, this.cameraBindGroup);
    pass.setVertexBuffer(0, this.arenaPropsBuffer);
    pass.draw(this.arenaPropsVertCount);
    // 4. Live 3D Favero-style scoring machine faceplate (7-segment score, clock & touch lamps)
    pass.setPipeline(this.scoreFacePipeline);
    pass.setBindGroup(0, this.cameraBindGroup);
    pass.setBindGroup(1, this.scoreFaceBindGroup);
    pass.setVertexBuffer(0, this.scoreFaceBuffer);
    pass.draw(this.scoreFaceVertCount);
    // 5. Soft additive volumetric spotlight cones descending onto the 14m strip
    pass.setPipeline(this.volumetricPipeline);
    pass.setBindGroup(0, this.cameraBindGroup);
    pass.setVertexBuffer(0, this.volumetricBuffer);
    pass.draw(this.volumetricVertCount);
  }

  private captureRigTelemetry(
    fa: GpuGlbAsset,
    jointScratch: Float32Array,
    pose: ExtractedPose,
    palmPosUnmirrored: Vec3,
    weaponBasisUnmirrored: [Vec3, Vec3, Vec3],
    mirrored: boolean,
  ): void {
    const pos = fa.parsed.positions;
    const vertCount = pos.length / 3;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < vertCount; i++) {
      const y = pos[i * 3 + 1];
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    if (!Number.isFinite(minY)) {
      minY = 0;
      maxY = 0;
    }
    const rUpIdx = fa.jointIndexByName.get("mixamorig:RightUpLeg");
    const rLegIdx = fa.jointIndexByName.get("mixamorig:RightLeg");
    const restThighLenM =
      rUpIdx !== undefined && rLegIdx !== undefined
        ? dist(fa.restPos[rUpIdx], fa.restPos[rLegIdx])
        : 0;

    const qRot = (qx: number, qy: number, qz: number, qw: number, v: Vec3): Vec3 => {
      const tx = 2 * (qy * v[2] - qz * v[1]);
      const ty = 2 * (qz * v[0] - qx * v[2]);
      const tz = 2 * (qx * v[1] - qy * v[0]);
      return [
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
      ];
    };
    const zSign = mirrored ? -1 : 1;
    const joints: RigJointWorldState[] = [];
    const names = fa.parsed.jointNames;
    let bodyScale = 1.0;
    for (let j = 0; j < names.length && j < MAX_JOINTS; j++) {
      const off = j * 16;
      const qx = jointScratch[off + 0];
      const qy = jointScratch[off + 1];
      const qz = jointScratch[off + 2];
      const qw = jointScratch[off + 3];
      const dx = jointScratch[off + 4];
      const dy = jointScratch[off + 5];
      const dz = jointScratch[off + 6];
      const dw = jointScratch[off + 7];
      const uScale = jointScratch[off + 15] || 1.0;
      if (j === 0) bodyScale = uScale;

      const rp = fa.restPos[j] ?? [0, 0, 0];
      const pScaled: Vec3 = [rp[0] * uScale, rp[1] * uScale, rp[2] * uScale];
      const rotP = qRot(qx, qy, qz, qw, pScaled);
      const transX = 2 * (qw * dx - dw * qx + (qy * dz - qz * dy));
      const transY = 2 * (qw * dy - dw * qy + (qz * dx - qx * dz));
      const transZ = 2 * (qw * dz - dw * qz + (qx * dy - qy * dx));
      const livePos: Vec3 = [rotP[0] + transX, rotP[1] + transY, (rotP[2] + transZ) * zSign];
      const ax = qRot(qx, qy, qz, qw, [1, 0, 0]);
      const ay = qRot(qx, qy, qz, qw, [0, 1, 0]);
      const az = qRot(qx, qy, qz, qw, [0, 0, 1]);
      const parent = j < fa.parsed.jointParents.length ? fa.parsed.jointParents[j] : -1;
      joints.push({
        name: names[j],
        parent,
        restPos: [rp[0], rp[1], rp[2]],
        livePos,
        axisX: [ax[0], ax[1], ax[2] * zSign],
        axisY: [ay[0], ay[1], ay[2] * zSign],
        axisZ: [az[0], az[1], az[2] * zSign],
      });
    }

    const lHandIdx = fa.jointIndexByName.get("mixamorig:LeftHand");
    const hipsIdx = fa.jointIndexByName.get("mixamorig:Hips");
    const lHandPos: Vec3 = lHandIdx !== undefined && joints[lHandIdx] ? joints[lHandIdx].livePos : pose.offHand;
    const pelvisPos: Vec3 = hipsIdx !== undefined && joints[hipsIdx] ? joints[hipsIdx].livePos : pose.pelvis;
    const palmPos: Vec3 = [palmPosUnmirrored[0], palmPosUnmirrored[1], palmPosUnmirrored[2] * zSign];
    const bladeNodes = pose.bladeNodes;
    const guardPos: Vec3 = bladeNodes.length > 0 ? bladeNodes[0] : pose.bladeStart;
    const bladeTipPos: Vec3 =
      bladeNodes.length > 1 ? bladeNodes[bladeNodes.length - 1] : add(guardPos, scale(pose.bladeDir, 0.88));

    this.lastRigSnapshot = {
      vertexCount: vertCount,
      triangleCount: Math.floor(fa.indexCount / 3),
      jointCount: names.length,
      restHeightM: maxY - minY,
      restMinY: minY,
      restThighLenM,
      mirrored,
      bodyScale,
      palmPos,
      lHandPos,
      pelvisPos,
      guardPos,
      bladeTipPos,
      weaponBasis: [
        [weaponBasisUnmirrored[0][0], weaponBasisUnmirrored[0][1], weaponBasisUnmirrored[0][2] * zSign],
        [weaponBasisUnmirrored[1][0], weaponBasisUnmirrored[1][1], weaponBasisUnmirrored[1][2] * zSign],
        [weaponBasisUnmirrored[2][0], weaponBasisUnmirrored[2][1], weaponBasisUnmirrored[2][2] * zSign],
      ],
      joints,
    };
  }

  public draw(
    pass: GPURenderPassEncoder,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
  ): void {
    this.drawGeometry(pass, this.pipeline, this.cameraBindGroup, viewProj, bones, boneCount);
  }

  public drawWeightHeatmap(
    pass: GPURenderPassEncoder,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
  ): void {
    this.drawGeometry(pass, this.weightHeatmapPipeline, this.cameraBindGroup, viewProj, bones, boneCount);
  }

  public renderCelGbuffer(
    encoder: GPUCommandEncoder,
    width: number,
    height: number,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
    useCelMode = true,
  ): void {
    if (!this.ready) return;
    this.ensureCelTargets(width, height);
    if (!this.celColorTex || !this.celNormDepthTex || !this.celDepthTex) return;

    const celPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.celColorTex.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: "clear",
          storeOp: "store",
        },
        {
          view: this.celNormDepthTex.createView(),
          clearValue: { r: 0, g: 0, b: 100.0, a: 0.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.celDepthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    this.drawGeometry(
      celPass,
      useCelMode ? this.celPipeline : this.pixel3dPipeline,
      this.cameraBindGroup,
      viewProj,
      bones,
      boneCount,
      useCelMode,
    );
    celPass.end();
  }

  public drawCelComposite(
    pass: GPURenderPassEncoder,
    mode: "cel" | "pixel_cel" | "pixel_3d" | "outline_3d_1px" = "cel",
  ): void {
    if (!this.ready || !this.outlineBindGroup) return;
    const pipe =
      mode === "outline_3d_1px"
        ? this.outline3d1pxPipeline
        : mode === "pixel_3d"
          ? this.pixel3dOutlinePipeline
          : mode === "pixel_cel"
            ? this.pixelOutlinePipeline
            : this.outlinePipeline;
    pass.setPipeline(pipe);
    pass.setBindGroup(0, this.outlineBindGroup);
    pass.draw(3);
  }
}
