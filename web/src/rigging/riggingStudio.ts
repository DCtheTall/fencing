import "./riggingStudio.css";
import { ArenaCamera } from "../renderer/camera";
import { loadGlb, parseGlbBuffer, type ParsedGlbMesh } from "../renderer/glbLoader";
import {
  Model3DRenderer,
  type FencerGender,
  type HandPoseOverrides,
  type RigSnapshot,
} from "../renderer/model3dRenderer";
import {
  POSE_PRESETS,
  buildSyntheticFencerBones,
  type PosePresetId,
  type Vec3,
} from "./posePresets";

type RenderStyleMode =
  | "model3d"
  | "cel3d"
  | "outline_3d_1px"
  | "pixel_3d"
  | "pixel_cel"
  | "heatmap";

type ModelVariant = "male_v2" | "female_3d_v2" | "male_cel_v2" | "female_cel_v2" | "female" | "male" | "anime";
type WeaponOption = "epee_pistol" | "epee_french" | "foil" | "sabre";
type HandEditSide = "Right" | "Left";

const FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"] as const;
const FINGER_COLORS: Record<string, string> = {
  Thumb: "#f59e0b",
  Index: "#22d3ee",
  Middle: "#4ade80",
  Ring: "#a78bfa",
  Pinky: "#fb7185",
};
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
type CameraPreset =
  | "full34"
  | "side"
  | "front"
  | "sword_hand"
  | "off_hand"
  | "pelvis"
  | "feet";

const HOTSPOT_JOINTS = [
  "mixamorig:Hips",
  "mixamorig:RightUpLeg",
  "mixamorig:LeftUpLeg",
  "mixamorig:RightArm",
  "virtual:RightArmRoll",
  "mixamorig:RightForeArm",
  "virtual:RightForeArmRoll",
  "mixamorig:RightHand",
];

function projectPoint(
  p: Vec3,
  viewProj: Float32Array,
  width: number,
  height: number,
): [number, number, number] | null {
  const x = p[0];
  const y = p[1];
  const z = p[2];
  const cx = viewProj[0] * x + viewProj[4] * y + viewProj[8] * z + viewProj[12];
  const cy = viewProj[1] * x + viewProj[5] * y + viewProj[9] * z + viewProj[13];
  const cz = viewProj[2] * x + viewProj[6] * y + viewProj[10] * z + viewProj[14];
  const cw = viewProj[3] * x + viewProj[7] * y + viewProj[11] * z + viewProj[15];
  if (cw <= 0.001) return null;
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;
  if (ndcZ < 0 || ndcZ > 1) return null;
  return [(ndcX * 0.5 + 0.5) * width, (0.5 - ndcY * 0.5) * height, ndcZ];
}

export async function launchRiggingStudio(
  canvas: HTMLCanvasElement,
  hudRoot: HTMLElement,
): Promise<void> {
  document.title = "Fencing Sim v2 — Rigging & Pose Studio";

  if (!navigator.gpu) {
    hudRoot.innerHTML = `<div class="error-banner"><h2>WebGPU Not Supported</h2><p>Please open in Chrome, Edge, or Safari with WebGPU enabled.</p></div>`;
    return;
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    hudRoot.innerHTML = `<div class="error-banner"><h2>No WebGPU Adapter</h2><p>Could not acquire a WebGPU adapter.</p></div>`;
    return;
  }

  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu");
  if (!context) {
    hudRoot.innerHTML = `<div class="error-banner"><h2>WebGPU Context Failed</h2></div>`;
    return;
  }
  const gpuContext: GPUCanvasContext = context;

  const format = navigator.gpu.getPreferredCanvasFormat();
  gpuContext.configure({ device, format, alphaMode: "opaque" });

  let depthTex = device.createTexture({
    size: [Math.max(1, canvas.width), Math.max(1, canvas.height)],
    format: "depth24plus",
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  const model3d = new Model3DRenderer(device, format, "female");
  model3d.captureRigSnapshot = true;

  // Overlay canvas for skeleton lines, joint axes, calibration ruler
  const overlayCanvas = document.createElement("canvas");
  overlayCanvas.id = "rig-overlay-canvas";
  document.body.appendChild(overlayCanvas);
  const overlayCtx = overlayCanvas.getContext("2d")!;

  const camera = new ArenaCamera();
  camera.mode = "orbit";
  camera.targetX = 0.0;
  camera.targetY = 0.96;
  camera.targetZ = 0.0;
  camera.orbitYaw = 0.52;
  camera.orbitPitch = 0.18;
  camera.orbitDistance = 2.8;

  // Custom studio pointer controls:
  // - In Edit Hand Pose mode:
  //     * Dragging the bright white/teal WRIST diamond moves the hand/wrist smoothly on the stationary weapon
  //       (Shift+Drag rotates the wrist Pitch/Yaw on the stationary weapon)
  //     * Dragging any colored finger dot adjusts Curl (Y) / Splay (X) / Shift=Roll
  // - Otherwise left-drag orbit, right/shift-drag pan, wheel zoom down to 0.22m
  let dragMode: "none" | "orbit" | "pan" | "finger" | "wrist" = "none";
  let dragFingerName: string | null = null;
  let lastX = 0;
  let lastY = 0;
  let screenWristHandle: { x: number; y: number } | null = null;
  let screenFingerHandles: Array<{ name: string; finger: string; x: number; y: number }> = [];

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button === 0 && handEditMode) {
      const rect = canvas.getBoundingClientRect();
      const dpr = canvas.width / Math.max(1, rect.width);
      const px = (e.clientX - rect.left) * dpr;
      const py = (e.clientY - rect.top) * dpr;
      const hitRadius = 18 * dpr;
      // Check Wrist handle first (Sword Hand or Off Hand)
      if (screenWristHandle) {
        const dw = Math.hypot(screenWristHandle.x - px, screenWristHandle.y - py);
        if (dw <= hitRadius * 1.2) {
          dragMode = "wrist";
          lastX = e.clientX;
          lastY = e.clientY;
          canvas.setPointerCapture(e.pointerId);
          return;
        }
      }
      if (!e.shiftKey && screenFingerHandles.length > 0) {
        let best: { name: string; d: number } | null = null;
        for (const h of screenFingerHandles) {
          const d = Math.hypot(h.x - px, h.y - py);
          if (d <= hitRadius && (!best || d < best.d)) {
            best = { name: h.name, d };
          }
        }
        if (best) {
          dragMode = "finger";
          dragFingerName = best.name;
          selectedFingerJoint = best.name;
          syncFingerSliders();
          lastX = e.clientX;
          lastY = e.clientY;
          canvas.setPointerCapture(e.pointerId);
          return;
        }
      }
    }
    if (e.button === 0 && !e.shiftKey) {
      dragMode = "orbit";
    } else if (e.button === 2 || (e.button === 0 && e.shiftKey) || e.button === 1) {
      dragMode = "pan";
    } else {
      return;
    }
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (dragMode === "none") return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragMode === "wrist") {
      if (handEditSide === "Left") {
        // Off-hand wrist diamond: Drag = Pitch / Yaw, Shift+Drag = Roll
        if (e.shiftKey) {
          offHandRotDeg[2] = Math.max(-180, Math.min(180, offHandRotDeg[2] + dx * 0.65));
        } else {
          offHandRotDeg[0] = Math.max(-85, Math.min(85, offHandRotDeg[0] + dy * 0.45));
          offHandRotDeg[1] = Math.max(-75, Math.min(75, offHandRotDeg[1] + dx * 0.45));
        }
        syncGripSliders();
        model3d.setOffHandRotOverride([
          offHandRotDeg[0] * DEG2RAD,
          offHandRotDeg[1] * DEG2RAD,
          offHandRotDeg[2] * DEG2RAD,
        ]);
        return;
      }
      if (e.shiftKey) {
        // Shift+Drag rotates wrist Pitch / Yaw relative to stationary weapon
        const rot = gripRotDegs[weaponOption];
        rot[0] = Math.max(-75, Math.min(75, rot[0] + dy * 0.45));
        rot[1] = Math.max(-75, Math.min(75, rot[1] + dx * 0.45));
        syncGripSliders();
        model3d.setGripRotOverride([rot[0] * DEG2RAD, rot[1] * DEG2RAD, rot[2] * DEG2RAD]);
      } else {
        // Drag translates wrist/hand smoothly in camera screen plane while weapon stays stationary
        const snap = model3d.getLastRigSnapshot();
        if (snap) {
          const [wbx, wby, wbz] = snap.weaponBasis;
          const moveScale = camera.orbitDistance * 0.0014;
          const cy = Math.cos(camera.orbitYaw);
          const sy = Math.sin(camera.orbitYaw);
          const cp = Math.cos(camera.orbitPitch);
          const sp = Math.sin(camera.orbitPitch);
          const camRight: Vec3 = [cy, 0, -sy];
          const camUp: Vec3 = [-sy * sp, cp, -cy * sp];
          const dWorld: Vec3 = [
            camRight[0] * dx * moveScale - camUp[0] * dy * moveScale,
            camRight[1] * dx * moveScale - camUp[1] * dy * moveScale,
            camRight[2] * dx * moveScale - camUp[2] * dy * moveScale,
          ];
          const dot3 = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
          const off = gripOffsets[weaponOption];
          // palmTarget = guardWorld - wbx*fwdBx - wby*upBy - wbz*latBz
          off[0] = Math.max(-0.04, Math.min(0.20, off[0] - dot3(dWorld, wbx)));
          off[1] = Math.max(-0.08, Math.min(0.08, off[1] - dot3(dWorld, wby)));
          off[2] = Math.max(-0.08, Math.min(0.08, off[2] - dot3(dWorld, wbz)));
          syncGripSliders();
          model3d.setGripOffsetOverride(off);
        }
      }
      return;
    }
    if (dragMode === "finger" && dragFingerName) {
      const store = getFingerStoreForJoint(dragFingerName);
      const cur = store[dragFingerName] ?? { curl: 0, splay: 0, roll: 0 };
      if (e.shiftKey) {
        cur.roll = Math.max(-1.57, Math.min(1.57, cur.roll + dx * 0.012));
      } else {
        cur.curl = Math.max(-0.85, Math.min(2.1, cur.curl + dy * 0.012));
        cur.splay = Math.max(-0.85, Math.min(0.85, cur.splay + dx * 0.010));
      }
      store[dragFingerName] = cur;
      model3d.setHandPoseOverrides(getActiveHandPoseMap());
      syncFingerSliders();
      return;
    }
    if (dragMode === "orbit") {
      camera.orbitYaw -= dx * 0.008;
      camera.orbitPitch = Math.max(-0.85, Math.min(1.45, camera.orbitPitch + dy * 0.006));
    } else if (dragMode === "pan") {
      const panScale = camera.orbitDistance * 0.0014;
      const cosY = Math.cos(camera.orbitYaw);
      const sinY = Math.sin(camera.orbitYaw);
      camera.targetX -= dx * cosY * panScale;
      camera.targetZ += dx * sinY * panScale;
      camera.targetY += dy * panScale;
      cameraPresetLock = null;
    }
  });
  const endDrag = (e: PointerEvent) => {
    if (dragMode === "none") return;
    dragMode = "none";
    dragFingerName = null;
    if (canvas.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = Math.exp(e.deltaY * 0.0012);
      camera.orbitDistance = Math.max(0.22, Math.min(9.0, camera.orbitDistance * factor));
    },
    { passive: false },
  );

  // Studio State
  let modelVariant: ModelVariant = "male_v2";
  let uploadedModelVariant: ModelVariant | null = null;
  let maleV2Parsed: ParsedGlbMesh | null = null;
  let femaleV2Parsed: ParsedGlbMesh | null = null;
  let maleCelV2Parsed: ParsedGlbMesh | null = null;
  let femaleCelV2Parsed: ParsedGlbMesh | null = null;
  const epeeSpecByModel: Partial<Record<ModelVariant, ImageBitmap | null>> = {};
  const foilSpecByModel: Partial<Record<ModelVariant, ImageBitmap | null>> = {};
  const sabreSpecByModel: Partial<Record<ModelVariant, ImageBitmap | null>> = {};
  const foilAlbedoByModel: Partial<Record<ModelVariant, ImageBitmap | null>> = {};
  const sabreAlbedoByModel: Partial<Record<ModelVariant, ImageBitmap | null>> = {};
  const savedHandPosesByModel: Partial<Record<ModelVariant, any>> = {};
  let useV2Weapons = true;
  let foilTapeColor: "red" | "green" = "red";
  let v2Weapons: {
    epee: { parsed: ParsedGlbMesh; spec: ImageBitmap | null } | null;
    epee_french: { parsed: ParsedGlbMesh; spec: ImageBitmap | null } | null;
    foil_red: { parsed: ParsedGlbMesh; spec: ImageBitmap | null } | null;
    foil_green: { parsed: ParsedGlbMesh; spec: ImageBitmap | null } | null;
    sabre: { parsed: ParsedGlbMesh; spec: ImageBitmap | null } | null;
  } = { epee: null, epee_french: null, foil_red: null, foil_green: null, sabre: null };
  let weaponOption: WeaponOption = "epee_pistol";
  let renderStyle: RenderStyleMode = "model3d";
  let posePreset: PosePresetId = "en_garde";
  let heightM = 1.80;
  let bladeBend = 0.0;
  let leftHanded = false;
  let showFloor = true;
  let overheadLight = true;
  let specularMapEnabled = true;
  let showSkeleton = false;
  let showJointAxes = true;
  let showRuler = false;
  let autoHeatmapOnSelect = false;
  let animPlaying = true;
  let animSpeed = 1.0;
  let animTime = 0.0;
  let selectedJointName = "mixamorig:RightUpLeg";
  let jointFilter = "";
  let cameraPresetLock: CameraPreset | null = "full34";
  let customGlbLabel: string | null = null;
  let customTexLabel: string | null = null;

  // Interactive Edit Hand Pose state (per-weapon sword hand poses + shared off-hand pose)
  let handEditMode = false;
  let handEditSide: HandEditSide = "Right";
  let selectedFingerJoint = "mixamorig:RightHandIndex1";
  const gripFingerPoses: Record<WeaponOption, HandPoseOverrides> = {
    epee_pistol: {},
    epee_french: {},
    foil: {},
    sabre: {},
  };
  const offHandFingerPose: HandPoseOverrides = {};
  const offHandLungeFingerPose: HandPoseOverrides = {};
  const offHandLungeRotDeg: [number, number, number] = [0, 0, 0];

  function getActiveHandPoseMap(): HandPoseOverrides {
    return { ...gripFingerPoses[weaponOption], ...offHandFingerPose };
  }

  function getFingerStoreForJoint(jointName: string): HandPoseOverrides {
    return jointName.startsWith("mixamorig:LeftHand")
      ? offHandFingerPose
      : gripFingerPoses[weaponOption];
  }

  // Per-weapon editable grip offsets + wrist rotation offsets (degrees: [pitch, yaw, roll])
  const gripOffsets: Record<WeaponOption, [number, number, number]> = {
    epee_pistol: model3d.getDefaultGripOffset("epee", false),
    epee_french: model3d.getDefaultGripOffset("epee", true),
    foil: model3d.getDefaultGripOffset("foil", false),
    sabre: model3d.getDefaultGripOffset("sabre", false),
  };
  const gripRotDegs: Record<WeaponOption, [number, number, number]> = {
    epee_pistol: [0, 0, 0],
    epee_french: [0, 0, 0],
    foil: [0, 0, 0],
    sabre: [0, 0, 0],
  };
  const offHandRotDeg: [number, number, number] = [0, 0, 0];

  function getWeaponBase(): "epee" | "foil" | "sabre" {
    if (weaponOption === "foil") return "foil";
    if (weaponOption === "sabre") return "sabre";
    return "epee";
  }

  function syncWeaponModels(): void {
    if (!useV2Weapons) {
      model3d.restoreDefaultWeapons();
      return;
    }
    if (v2Weapons.epee) {
      model3d.overrideWeaponGlb("epee", v2Weapons.epee.parsed, v2Weapons.epee.spec, true);
    }
    if (v2Weapons.epee_french) {
      model3d.overrideWeaponGlb("epee_french", v2Weapons.epee_french.parsed, v2Weapons.epee_french.spec, true);
    }
    const activeFoil = foilTapeColor === "green" ? v2Weapons.foil_green : v2Weapons.foil_red;
    if (activeFoil) {
      model3d.overrideWeaponGlb("foil", activeFoil.parsed, activeFoil.spec, true);
    }
    if (v2Weapons.sabre) {
      model3d.overrideWeaponGlb("sabre", v2Weapons.sabre.parsed, v2Weapons.sabre.spec, true);
    }
  }

  function applyRendererConfig(): void {
    const baseWeapon = getWeaponBase();
    const isFrench = weaponOption === "epee_french";
    model3d.setWeapon(baseWeapon);
    model3d.setFrenchGrip(0, isFrench);
    model3d.setRestPoseMode(posePreset === "t_pose");
    model3d.overheadLightEnabled = overheadLight;
    model3d.setSpecularMapEnabled(specularMapEnabled);
    syncWeaponModels();
    if (!customGlbLabel && uploadedModelVariant !== modelVariant) {
      uploadedModelVariant = modelVariant;
      if (modelVariant === "male_v2" && maleV2Parsed) {
        model3d.overrideFencerGlb(maleV2Parsed);
      } else if (modelVariant === "female_3d_v2" && femaleV2Parsed) {
        model3d.overrideFencerGlb(femaleV2Parsed);
      } else if (modelVariant === "male_cel_v2" && maleCelV2Parsed) {
        model3d.overrideFencerGlb(maleCelV2Parsed);
      } else if (modelVariant === "female_cel_v2" && femaleCelV2Parsed) {
        model3d.overrideFencerGlb(femaleCelV2Parsed);
      } else {
        model3d.clearFencerGlbOverride();
      }
    }
    if (!customGlbLabel) {
      const weaponAlbedo = weaponOption === "foil"
        ? (foilAlbedoByModel[modelVariant] ?? null)
        : weaponOption === "sabre"
          ? (sabreAlbedoByModel[modelVariant] ?? null)
          : null;
      const weaponSpec = weaponOption === "foil"
        ? (foilSpecByModel[modelVariant] ?? epeeSpecByModel[modelVariant] ?? null)
        : weaponOption === "sabre"
          ? (sabreSpecByModel[modelVariant] ?? epeeSpecByModel[modelVariant] ?? null)
          : (epeeSpecByModel[modelVariant] ?? null);
      model3d.overrideFencerTexture(weaponAlbedo);
      model3d.setFencerSpecularTexture(weaponSpec);
    }
    model3d.setForceAnimeMesh(modelVariant === "anime");
    if (modelVariant === "male" || modelVariant === "female") {
      model3d.setFencerGender(modelVariant as FencerGender);
    }
    model3d.setGripOffsetOverride(gripOffsets[weaponOption]);
    const gr = gripRotDegs[weaponOption];
    model3d.setGripRotOverride([gr[0] * DEG2RAD, gr[1] * DEG2RAD, gr[2] * DEG2RAD]);
    model3d.setOffHandRotOverride([
      offHandRotDeg[0] * DEG2RAD,
      offHandRotDeg[1] * DEG2RAD,
      offHandRotDeg[2] * DEG2RAD,
    ]);
    model3d.setHandPoseOverrides(getActiveHandPoseMap());
    model3d.setOffHandLungeOverrides(offHandLungeFingerPose, [
      offHandLungeRotDeg[0] * DEG2RAD,
      offHandLungeRotDeg[1] * DEG2RAD,
      offHandLungeRotDeg[2] * DEG2RAD,
    ]);
  }

  // Toast helper
  let toastTimer = 0;
  function showToast(msg: string): void {
    const el = document.getElementById("rig-toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("visible");
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => el.classList.remove("visible"), 2600);
  }

  // Build Studio HUD
  hudRoot.innerHTML = `
    <div class="rig-studio-shell">
      <div class="rig-topbar">
        <span class="rig-topbar-title">Rigging &amp; Pose Studio</span>
        <div class="rig-cam-bar" id="rig-cam-bar">
          <button class="rig-btn active" data-cam="full34">Full 3/4</button>
          <button class="rig-btn" data-cam="side">Side</button>
          <button class="rig-btn" data-cam="front">Front</button>
          <button class="rig-btn" data-cam="sword_hand">Sword Hand</button>
          <button class="rig-btn" data-cam="off_hand">Off Hand</button>
          <button class="rig-btn" data-cam="pelvis">Pelvis/Waist</button>
          <button class="rig-btn" data-cam="feet">Feet / y=0</button>
          <button class="rig-btn accent" id="rig-hand-edit-topbtn" style="margin-left:4px;">Edit Hand Pose</button>
        </div>
        <a class="rig-back-link" href="./">Back to Game</a>
      </div>

      <aside class="rig-panel rig-panel-left">
        <div class="rig-section">
          <div class="rig-section-title">
            <span>Base Model</span>
            <span id="rig-custom-badge" style="color:#4ade80;font-weight:600;"></span>
          </div>
          <div class="rig-btn-grid" id="rig-model-btns">
            <button class="rig-btn active" data-model="male_v2">Male 3D v2</button>
            <button class="rig-btn" data-model="female_3d_v2">Female 3D v2</button>
            <button class="rig-btn" data-model="male_cel_v2">Male Cel v2</button>
            <button class="rig-btn" data-model="female_cel_v2">Female Cel v2</button>
            <button class="rig-btn" data-model="female">Female v1</button>
            <button class="rig-btn" data-model="male">Male v1</button>
            <button class="rig-btn" data-model="anime">Anime v1</button>
          </div>
        </div>

        <div class="rig-section">
          <div class="rig-section-title"><span>Weapon &amp; Grip</span></div>
          <div class="rig-btn-grid" id="rig-weapon-btns">
            <button class="rig-btn active" data-weapon="epee_pistol">Épée Pistol</button>
            <button class="rig-btn" data-weapon="epee_french">Épée French</button>
            <button class="rig-btn" data-weapon="foil">Foil Pistol</button>
            <button class="rig-btn" data-weapon="sabre">Sabre</button>
          </div>
          <div class="rig-btn-grid" style="margin-top:6px;">
            <button class="rig-btn active" id="rig-v2-weapons-btn">v2 Weapons</button>
            <button class="rig-btn" id="rig-foil-tape-btn">Foil Tape: Red</button>
          </div>
        </div>

        <div class="rig-section">
          <div class="rig-section-title"><span>Render Mode</span></div>
          <div class="rig-btn-grid rig-btn-grid-3" id="rig-style-btns">
            <button class="rig-btn active" data-style="model3d">3D Model</button>
            <button class="rig-btn" data-style="cel3d">Cel 3D</button>
            <button class="rig-btn" data-style="outline_3d_1px">3D 1px</button>
            <button class="rig-btn" data-style="pixel_3d">Pixel 3D</button>
            <button class="rig-btn" data-style="pixel_cel">Pixel Cel</button>
            <button class="rig-btn" data-style="heatmap">Heatmap</button>
          </div>
          <div class="rig-heatmap-legend" id="rig-heatmap-legend" style="display:none;">
            <span>0.0</span>
            <div class="rig-heatmap-bar"></div>
            <span>1.0</span>
          </div>
        </div>

        <div class="rig-section">
          <div class="rig-section-title"><span>Proportions &amp; Blade</span></div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>Fencer Height</span>
              <span class="rig-slider-val" id="rig-height-val">1.80 m (1.00x)</span>
            </div>
            <input class="rig-slider" id="rig-height-slider" type="range" min="1.55" max="2.10" step="0.01" value="1.80" />
          </div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>Elastic Blade Bend (16-seg)</span>
              <span class="rig-slider-val" id="rig-bend-val">0.00</span>
            </div>
            <input class="rig-slider" id="rig-bend-slider" type="range" min="-1.0" max="1.0" step="0.02" value="0.00" />
          </div>
          <label class="rig-check"><input type="checkbox" id="rig-lefty-chk" /> Left-Handed Z-Mirror</label>
          <label class="rig-check"><input type="checkbox" id="rig-floor-chk" checked /> Arena Floor &amp; Backdrop</label>
          <label class="rig-check"><input type="checkbox" id="rig-light-chk" checked /> Overhead Arena Lighting</label>
          <label class="rig-check"><input type="checkbox" id="rig-spec-chk" checked /> Specular Highlight Map</label>
        </div>

        <div class="rig-section">
          <div class="rig-section-title"><span>Hot-Reload (.glb / Skin / JSON)</span></div>
          <div class="rig-dropzone" id="rig-dropzone">
            Drop <strong>.glb</strong> (fencer or weapon),<br/>
            <strong>.jpg/.png</strong> (skin texture), or <strong>hand_poses.json</strong><br/>
            <span style="opacity:0.75;">or click to browse</span>
            <input type="file" id="rig-file-input" accept=".glb,.jpg,.jpeg,.png,.webp,.json" multiple style="display:none;" />
          </div>
          <button class="rig-btn danger" id="rig-reset-overrides-btn" style="display:none;">Reset Custom Overrides</button>
        </div>

        <div class="rig-section">
          <div class="rig-section-title"><span>Mesh &amp; Calibration Telemetry</span></div>
          <div class="rig-telemetry" id="rig-telemetry">
            <span class="rig-stat-label">Vertices</span><span class="rig-stat-val" id="stat-verts">—</span>
            <span class="rig-stat-label">Triangles</span><span class="rig-stat-val" id="stat-tris">—</span>
            <span class="rig-stat-label">Joints</span><span class="rig-stat-val" id="stat-joints">—</span>
            <span class="rig-stat-label">Rest Height</span><span class="rig-stat-val" id="stat-height">—</span>
            <span class="rig-stat-label">Foot Min Y</span><span class="rig-stat-val" id="stat-miny">—</span>
            <span class="rig-stat-label">Rest Thigh</span><span class="rig-stat-val" id="stat-thigh">—</span>
          </div>
        </div>
      </aside>

      <aside class="rig-panel rig-panel-right">
        <div class="rig-section">
          <div class="rig-section-title"><span>Pose &amp; Footwork Stress Tests</span></div>
          <div class="rig-btn-grid" id="rig-pose-footwork"></div>
          <div class="rig-section-title" style="margin-top:4px;"><span>Infighting &amp; Wrist ROM</span></div>
          <div class="rig-btn-grid" id="rig-pose-infight"></div>
          <div class="rig-row" id="rig-anim-controls" style="display:none;margin-top:4px;">
            <button class="rig-btn" id="rig-anim-toggle" style="flex:1;">Pause Sweep</button>
            <input class="rig-slider" id="rig-anim-speed" type="range" min="0.2" max="2.5" step="0.1" value="1.0" style="flex:1.4;" />
          </div>
          <div class="rig-section-title" style="margin-top:4px;"><span>Parries 1–8</span></div>
          <div class="rig-btn-grid rig-btn-grid-4" id="rig-pose-parries"></div>
        </div>

        <div class="rig-section">
          <div class="rig-section-title">
            <span>Edit Hand Pose (Click &amp; Drag)</span>
            <button class="rig-btn" id="rig-hand-edit-toggle" style="padding:2px 7px;font-size:10px;">OFF</button>
          </div>
          <div class="rig-btn-grid" id="rig-hand-side-btns">
            <button class="rig-btn active" data-hand-side="Right">Sword Hand (R)</button>
            <button class="rig-btn" data-hand-side="Left">Off Hand (L)</button>
          </div>
          <div id="rig-hand-editor-body" style="display:none;flex-direction:column;gap:6px;">
            <div style="font-size:10px;color:#93c5fd;line-height:1.35;">
              <strong>White Diamond (Wrist):</strong> Sword Hand: Drag = slide, <strong>Shift+Drag</strong> = rotate. Off Hand: Drag = pitch/yaw, <strong>Shift+Drag</strong> = roll.<br/>
              <strong>Colored Dots (Fingers):</strong> Drag <strong>Up/Down = Curl</strong>, <strong>Left/Right = Splay</strong>, <strong>Shift+Drag = Roll</strong>.
            </div>
            <div class="rig-row">
              <span style="font-size:10.5px;color:#facc15;font-family:ui-monospace,monospace;" id="rig-sel-finger-lbl">RightHandIndex1</span>
              <button class="rig-btn" id="rig-reset-finger-btn" style="padding:2px 6px;font-size:10px;">Reset Joint</button>
            </div>
            <div class="rig-slider-row">
              <div class="rig-slider-header"><span>Curl (Flex)</span><span class="rig-slider-val" id="rig-fcurl-val">0°</span></div>
              <input class="rig-slider" id="rig-fcurl-slider" type="range" min="-45" max="120" step="1" value="0" />
            </div>
            <div class="rig-slider-row">
              <div class="rig-slider-header"><span>Splay (Spread)</span><span class="rig-slider-val" id="rig-fsplay-val">0°</span></div>
              <input class="rig-slider" id="rig-fsplay-slider" type="range" min="-45" max="45" step="1" value="0" />
            </div>
            <div class="rig-slider-row">
              <div class="rig-slider-header"><span>Roll (Twist)</span><span class="rig-slider-val" id="rig-froll-val">0°</span></div>
              <input class="rig-slider" id="rig-froll-slider" type="range" min="-90" max="90" step="1" value="0" />
            </div>
            <div class="rig-btn-grid" id="rig-hand-presets">
              <button class="rig-btn" data-hpreset="pistol">Pistol Curl</button>
              <button class="rig-btn" data-hpreset="french">French Curl</button>
              <button class="rig-btn" data-hpreset="sabre">Sabre Curl</button>
              <button class="rig-btn" data-hpreset="relaxed">Relaxed Off</button>
              <button class="rig-btn danger" data-hpreset="flat" style="grid-column:span 2;">Reset Active Hand Flat</button>
            </div>
          </div>
        </div>

        <div class="rig-section">
          <div class="rig-section-title">
            <span>Palm-to-Guard Grip Calibrator</span>
            <button class="rig-btn" id="rig-grip-reset" style="padding:2px 6px;font-size:10px;">Reset</button>
          </div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>fwdBx (Guard Forward)</span>
              <span class="rig-slider-val" id="rig-fwd-val">0.055 m</span>
            </div>
            <input class="rig-slider" id="rig-fwd-slider" type="range" min="0.000" max="0.210" step="0.001" value="0.055" />
          </div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>upBy (Vertical Offset)</span>
              <span class="rig-slider-val" id="rig-up-val">0.020 m</span>
            </div>
            <input class="rig-slider" id="rig-up-slider" type="range" min="-0.060" max="0.060" step="0.001" value="0.020" />
          </div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>latBz (Lateral Offset)</span>
              <span class="rig-slider-val" id="rig-lat-val">-0.013 m</span>
            </div>
            <input class="rig-slider" id="rig-lat-slider" type="range" min="-0.060" max="0.060" step="0.001" value="-0.013" />
          </div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>Wrist Pitch (Up/Down)</span>
              <span class="rig-slider-val" id="rig-wpitch-val">0°</span>
            </div>
            <input class="rig-slider" id="rig-wpitch-slider" type="range" min="-75" max="75" step="1" value="0" />
          </div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>Wrist Yaw (Left/Right)</span>
              <span class="rig-slider-val" id="rig-wyaw-val">0°</span>
            </div>
            <input class="rig-slider" id="rig-wyaw-slider" type="range" min="-75" max="75" step="1" value="0" />
          </div>
          <div class="rig-slider-row">
            <div class="rig-slider-header">
              <span>Wrist Roll (Pronation)</span>
              <span class="rig-slider-val" id="rig-wroll-val">0°</span>
            </div>
            <input class="rig-slider" id="rig-wroll-slider" type="range" min="-180" max="180" step="1" value="0" />
          </div>
          <button class="rig-btn accent" id="rig-export-json-btn">Export hand_poses.json</button>
        </div>

        <div class="rig-section">
          <div class="rig-section-title"><span>Diagnostics &amp; Joint Weights</span></div>
          <div class="rig-row">
            <label class="rig-check"><input type="checkbox" id="rig-skel-chk" /> Skeleton</label>
            <label class="rig-check"><input type="checkbox" id="rig-axes-chk" checked /> Joint Axes</label>
            <label class="rig-check"><input type="checkbox" id="rig-ruler-chk" /> 1.80m Ruler</label>
          </div>
          <label class="rig-check"><input type="checkbox" id="rig-auto-heat-chk" /> Switch to Heatmap on Joint Click</label>
          <div class="rig-btn-grid" id="rig-hotspot-btns"></div>
          <input class="rig-input" id="rig-joint-search" type="text" placeholder="Filter joints (e.g. RightForeArm, Hips)..." />
          <div class="rig-joint-list" id="rig-joint-list"></div>
        </div>
      </aside>

      <div class="rig-toast" id="rig-toast"></div>
    </div>
  `;

  // Populate pose preset buttons
  const footworkContainer = document.getElementById("rig-pose-footwork")!;
  const infightContainer = document.getElementById("rig-pose-infight")!;
  const parryContainer = document.getElementById("rig-pose-parries")!;

  for (const p of POSE_PRESETS) {
    const btn = document.createElement("button");
    btn.className = `rig-btn${p.id === posePreset ? " active" : ""}`;
    btn.dataset.pose = p.id;
    btn.title = p.description;
    btn.textContent = p.group === "parries" ? p.id.replace("parry_", "P") : p.label;
    if (p.group === "calibration" || p.group === "footwork") {
      footworkContainer.appendChild(btn);
    } else if (p.group === "infighting" || p.group === "animated") {
      infightContainer.appendChild(btn);
    } else {
      parryContainer.appendChild(btn);
    }
  }

  // Populate hotspot joint quick buttons
  const hotspotContainer = document.getElementById("rig-hotspot-btns")!;
  for (const jName of HOTSPOT_JOINTS) {
    const btn = document.createElement("button");
    btn.className = `rig-btn${jName === selectedJointName ? " active" : ""}`;
    btn.dataset.hotspot = jName;
    btn.textContent = jName.replace("mixamorig:", "").replace("virtual:", "v:");
    btn.addEventListener("click", () => selectJointByName(jName));
    hotspotContainer.appendChild(btn);
  }

  // Sync grip sliders to active weapon
  const fwdSlider = document.getElementById("rig-fwd-slider") as HTMLInputElement;
  const upSlider = document.getElementById("rig-up-slider") as HTMLInputElement;
  const latSlider = document.getElementById("rig-lat-slider") as HTMLInputElement;
  const wPitchSlider = document.getElementById("rig-wpitch-slider") as HTMLInputElement;
  const wYawSlider = document.getElementById("rig-wyaw-slider") as HTMLInputElement;
  const wRollSlider = document.getElementById("rig-wroll-slider") as HTMLInputElement;
  const fwdVal = document.getElementById("rig-fwd-val")!;
  const upVal = document.getElementById("rig-up-val")!;
  const latVal = document.getElementById("rig-lat-val")!;
  const wPitchVal = document.getElementById("rig-wpitch-val")!;
  const wYawVal = document.getElementById("rig-wyaw-val")!;
  const wRollVal = document.getElementById("rig-wroll-val")!;

  function syncGripSliders(): void {
    const [fx, uy, lz] = gripOffsets[weaponOption];
    const [rp, ry, rr] = handEditSide === "Left" ? offHandRotDeg : gripRotDegs[weaponOption];
    fwdSlider.value = fx.toFixed(3);
    upSlider.value = uy.toFixed(3);
    latSlider.value = lz.toFixed(3);
    wPitchSlider.value = String(Math.round(rp));
    wYawSlider.value = String(Math.round(ry));
    wRollSlider.value = String(Math.round(rr));
    fwdVal.textContent = `${fx.toFixed(3)} m (${Math.round(fx * 1000)} mm)`;
    upVal.textContent = `${uy.toFixed(3)} m (${Math.round(uy * 1000)} mm)`;
    latVal.textContent = `${lz.toFixed(3)} m (${Math.round(lz * 1000)} mm)`;
    wPitchVal.textContent = `${Math.round(rp)}°`;
    wYawVal.textContent = `${Math.round(ry)}°`;
    wRollVal.textContent = `${Math.round(rr)}°`;
  }
  syncGripSliders();

  const onGripSliderInput = () => {
    gripOffsets[weaponOption] = [
      parseFloat(fwdSlider.value),
      parseFloat(upSlider.value),
      parseFloat(latSlider.value),
    ];
    if (handEditSide === "Left") {
      offHandRotDeg[0] = parseFloat(wPitchSlider.value);
      offHandRotDeg[1] = parseFloat(wYawSlider.value);
      offHandRotDeg[2] = parseFloat(wRollSlider.value);
    } else {
      gripRotDegs[weaponOption] = [
        parseFloat(wPitchSlider.value),
        parseFloat(wYawSlider.value),
        parseFloat(wRollSlider.value),
      ];
    }
    syncGripSliders();
    applyRendererConfig();
  };
  fwdSlider.addEventListener("input", onGripSliderInput);
  upSlider.addEventListener("input", onGripSliderInput);
  latSlider.addEventListener("input", onGripSliderInput);
  wPitchSlider.addEventListener("input", onGripSliderInput);
  wYawSlider.addEventListener("input", onGripSliderInput);
  wRollSlider.addEventListener("input", onGripSliderInput);

  document.getElementById("rig-grip-reset")!.addEventListener("click", () => {
    if (handEditSide === "Left") {
      offHandRotDeg[0] = 0;
      offHandRotDeg[1] = 0;
      offHandRotDeg[2] = 0;
      syncGripSliders();
      applyRendererConfig();
      showToast("Reset Off Hand (L) wrist rotation to default");
      return;
    }
    const def = model3d.getDefaultGripOffset(getWeaponBase(), weaponOption === "epee_french");
    gripOffsets[weaponOption] = [def[0], def[1], def[2]];
    gripRotDegs[weaponOption] = [0, 0, 0];
    syncGripSliders();
    applyRendererConfig();
    showToast(`Reset ${weaponOption} wrist position & rotation to default`);
  });

  // Finger Pose Editor Controls
  const fCurlSlider = document.getElementById("rig-fcurl-slider") as HTMLInputElement;
  const fSplaySlider = document.getElementById("rig-fsplay-slider") as HTMLInputElement;
  const fRollSlider = document.getElementById("rig-froll-slider") as HTMLInputElement;
  const fCurlVal = document.getElementById("rig-fcurl-val")!;
  const fSplayVal = document.getElementById("rig-fsplay-val")!;
  const fRollVal = document.getElementById("rig-froll-val")!;
  const selFingerLbl = document.getElementById("rig-sel-finger-lbl")!;
  const handEditToggleBtn = document.getElementById("rig-hand-edit-toggle")!;
  const handEditTopBtn = document.getElementById("rig-hand-edit-topbtn")!;
  const handEditorBody = document.getElementById("rig-hand-editor-body")!;

  function syncFingerSliders(): void {
    selFingerLbl.textContent = selectedFingerJoint.replace("mixamorig:", "");
    const store = getFingerStoreForJoint(selectedFingerJoint);
    const a = store[selectedFingerJoint] ?? { curl: 0, splay: 0, roll: 0 };
    const cDeg = Math.round(a.curl * RAD2DEG);
    const sDeg = Math.round(a.splay * RAD2DEG);
    const rDeg = Math.round(a.roll * RAD2DEG);
    fCurlSlider.value = String(cDeg);
    fSplaySlider.value = String(sDeg);
    fRollSlider.value = String(rDeg);
    fCurlVal.textContent = `${cDeg}°`;
    fSplayVal.textContent = `${sDeg}°`;
    fRollVal.textContent = `${rDeg}°`;
  }
  syncFingerSliders();

  const onFingerSliderInput = () => {
    const store = getFingerStoreForJoint(selectedFingerJoint);
    store[selectedFingerJoint] = {
      curl: parseFloat(fCurlSlider.value) * DEG2RAD,
      splay: parseFloat(fSplaySlider.value) * DEG2RAD,
      roll: parseFloat(fRollSlider.value) * DEG2RAD,
    };
    syncFingerSliders();
    model3d.setHandPoseOverrides(getActiveHandPoseMap());
  };
  fCurlSlider.addEventListener("input", onFingerSliderInput);
  fSplaySlider.addEventListener("input", onFingerSliderInput);
  fRollSlider.addEventListener("input", onFingerSliderInput);

  function setHandEditMode(enabled: boolean): void {
    handEditMode = enabled;
    model3d.setFingerIdleMotionEnabled(!enabled);
    handEditToggleBtn.textContent = enabled ? "ON" : "OFF";
    handEditToggleBtn.classList.toggle("active", enabled);
    handEditTopBtn.classList.toggle("active", enabled);
    handEditorBody.style.display = enabled ? "flex" : "none";
    if (enabled) {
      applyCameraPreset(handEditSide === "Right" ? "sword_hand" : "off_hand", model3d.getLastRigSnapshot());
      showToast(`Edit Hand Pose ON (${handEditSide === "Right" ? "Sword Hand" : "Off Hand"}) — click & drag finger dots`);
    }
  }
  handEditToggleBtn.addEventListener("click", () => setHandEditMode(!handEditMode));
  handEditTopBtn.addEventListener("click", () => setHandEditMode(!handEditMode));

  document.getElementById("rig-hand-side-btns")!.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-hand-side]");
    if (!btn) return;
    handEditSide = btn.dataset.handSide as HandEditSide;
    document.querySelectorAll<HTMLButtonElement>("#rig-hand-side-btns .rig-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.handSide === handEditSide);
    });
    selectedFingerJoint = `mixamorig:${handEditSide}HandIndex1`;
    syncGripSliders();
    syncFingerSliders();
    if (!handEditMode) {
      setHandEditMode(true);
    } else {
      applyCameraPreset(handEditSide === "Right" ? "sword_hand" : "off_hand", model3d.getLastRigSnapshot());
    }
  });

  document.getElementById("rig-reset-finger-btn")!.addEventListener("click", () => {
    const store = getFingerStoreForJoint(selectedFingerJoint);
    delete store[selectedFingerJoint];
    syncFingerSliders();
    model3d.setHandPoseOverrides(getActiveHandPoseMap());
  });

  document.getElementById("rig-hand-presets")!.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-hpreset]");
    if (!btn) return;
    const preset = btn.dataset.hpreset!;
    const side = handEditSide;
    const store = side === "Left" ? offHandFingerPose : gripFingerPoses[weaponOption];
    const setChain = (finger: string, curlsDeg: [number, number, number], splay0Deg = 0, roll0Deg = 0) => {
      for (let i = 0; i < 3; i++) {
        store[`mixamorig:${side}Hand${finger}${i + 1}`] = {
          curl: curlsDeg[i] * DEG2RAD,
          splay: i === 0 ? splay0Deg * DEG2RAD : 0,
          roll: i === 0 ? roll0Deg * DEG2RAD : 0,
        };
      }
    };
    if (preset === "flat") {
      for (const f of FINGER_NAMES) {
        for (let i = 1; i <= 4; i++) delete store[`mixamorig:${side}Hand${f}${i}`];
      }
      showToast(`Reset ${side} hand to flat rest pose`);
    } else if (preset === "pistol") {
      setChain("Thumb", [18, 12, 8], -10, 0);
      setChain("Index", [52, 68, 42], 6, 0);
      setChain("Middle", [68, 82, 52], 0, 0);
      setChain("Ring", [74, 86, 54], -3, 0);
      setChain("Pinky", [76, 86, 54], -6, 0);
      showToast(`Applied Pistol Grip curl to ${side} hand`);
    } else if (preset === "french") {
      setChain("Thumb", [22, 18, 10], -8, 0);
      setChain("Index", [42, 52, 34], 4, 0);
      setChain("Middle", [58, 72, 46], 0, 0);
      setChain("Ring", [66, 78, 50], -3, 0);
      setChain("Pinky", [70, 80, 52], -6, 0);
      showToast(`Applied French Grip curl to ${side} hand`);
    } else if (preset === "sabre") {
      setChain("Thumb", [16, 10, 6], -14, 0);
      setChain("Index", [62, 74, 48], 4, 0);
      setChain("Middle", [68, 80, 52], 0, 0);
      setChain("Ring", [72, 84, 54], -2, 0);
      setChain("Pinky", [74, 84, 54], -5, 0);
      showToast(`Applied Sabre Grip curl to ${side} hand`);
    } else if (preset === "relaxed") {
      setChain("Thumb", [16, 14, 10], -6, 0);
      setChain("Index", [18, 22, 16], 5, 0);
      setChain("Middle", [24, 28, 18], 1, 0);
      setChain("Ring", [30, 34, 22], -3, 0);
      setChain("Pinky", [36, 38, 26], -7, 0);
      showToast(`Applied Relaxed curve to ${side} hand`);
    }
    syncFingerSliders();
    model3d.setHandPoseOverrides(getActiveHandPoseMap());
  });

  function serializeFingerStore(store: HandPoseOverrides) {
    const out: Record<string, { curlDeg: number; splayDeg: number; rollDeg: number }> = {};
    for (const [k, v] of Object.entries(store)) {
      if (Math.abs(v.curl) < 1e-4 && Math.abs(v.splay) < 1e-4 && Math.abs(v.roll) < 1e-4) continue;
      out[k] = {
        curlDeg: Number((v.curl * RAD2DEG).toFixed(1)),
        splayDeg: Number((v.splay * RAD2DEG).toFixed(1)),
        rollDeg: Number((v.roll * RAD2DEG).toFixed(1)),
      };
    }
    return out;
  }

  function applyHandPosesJson(data: any): boolean {
    const g = data?.grips;
    if (!g) return false;
    const loadMap: Array<[WeaponOption, string]> = [
      ["epee_pistol", "epee_pistol"],
      ["epee_french", "epee_french"],
      ["foil", "foil_pistol"],
      ["sabre", "sabre_grip"],
    ];
    const fillStore = (target: HandPoseOverrides, fObj: Record<string, any> | undefined) => {
      if (!fObj || typeof fObj !== "object") return;
      for (const key of Object.keys(target)) delete target[key];
      for (const [k, v] of Object.entries(fObj)) {
        if (v && typeof v === "object") {
          target[k] = {
            curl: (Number(v.curlDeg) || 0) * DEG2RAD,
            splay: (Number(v.splayDeg) || 0) * DEG2RAD,
            roll: (Number(v.rollDeg) || 0) * DEG2RAD,
          };
        }
      }
    };
    for (const [opt, jsonKey] of loadMap) {
      const entry = g[jsonKey];
      if (!entry) continue;
      if (Array.isArray(entry.palmToGuardOffset)) {
        gripOffsets[opt] = entry.palmToGuardOffset.slice(0, 3) as [number, number, number];
      }
      if (Array.isArray(entry.gripRotDeg)) {
        gripRotDegs[opt] = entry.gripRotDeg.slice(0, 3) as [number, number, number];
      }
      fillStore(gripFingerPoses[opt], entry.fingers);
    }
    if (Array.isArray(data?.off_hand?.wristRotDeg)) {
      const r = data.off_hand.wristRotDeg;
      offHandRotDeg[0] = Number(r[0]) || 0;
      offHandRotDeg[1] = Number(r[1]) || 0;
      offHandRotDeg[2] = Number(r[2]) || 0;
    }
    fillStore(offHandFingerPose, data?.off_hand?.fingers);
    if (Array.isArray(data?.off_hand_lunge?.wristRotDeg)) {
      const r = data.off_hand_lunge.wristRotDeg;
      offHandLungeRotDeg[0] = Number(r[0]) || 0;
      offHandLungeRotDeg[1] = Number(r[1]) || 0;
      offHandLungeRotDeg[2] = Number(r[2]) || 0;
    }
    fillStore(offHandLungeFingerPose, data?.off_hand_lunge?.fingers);
    syncGripSliders();
    syncFingerSliders();
    applyRendererConfig();
    return true;
  }

  function buildHandPosesPayload() {
    return {
      schema_version: "2.0.0",
      exported_at: new Date().toISOString(),
      model_variant: customGlbLabel ?? modelVariant,
      grips: {
        epee_pistol: { palmToGuardOffset: [...gripOffsets.epee_pistol], gripRotDeg: [...gripRotDegs.epee_pistol], fingers: serializeFingerStore(gripFingerPoses.epee_pistol) },
        epee_french: { palmToGuardOffset: [...gripOffsets.epee_french], gripRotDeg: [...gripRotDegs.epee_french], fingers: serializeFingerStore(gripFingerPoses.epee_french) },
        foil_pistol: { palmToGuardOffset: [...gripOffsets.foil], gripRotDeg: [...gripRotDegs.foil], fingers: serializeFingerStore(gripFingerPoses.foil) },
        sabre_grip: { palmToGuardOffset: [...gripOffsets.sabre], gripRotDeg: [...gripRotDegs.sabre], fingers: serializeFingerStore(gripFingerPoses.sabre) },
      },
      off_hand: {
        wristRotDeg: [...offHandRotDeg],
        fingers: serializeFingerStore(offHandFingerPose),
      },
      off_hand_lunge: {
        wristRotDeg: [...offHandLungeRotDeg],
        fingers: serializeFingerStore(offHandLungeFingerPose),
      },
    };
  }

  // Export hand_poses.json (preserves ALL 4 weapon grips + off-hand + lunge off-hand!)
  document.getElementById("rig-export-json-btn")!.addEventListener("click", async () => {
    const payload = buildHandPosesPayload();
    const json = JSON.stringify(payload, null, 2);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = modelVariant === "male_v2" ? "hand_poses.json" : `hand_poses_${modelVariant}.json`;
    a.click();
    URL.revokeObjectURL(url);
    try {
      await navigator.clipboard.writeText(json);
      showToast("Downloaded hand_poses.json (grip + fingers) & copied to clipboard");
    } catch {
      showToast("Downloaded hand_poses.json (grip + fingers)");
    }
  });

  // Camera preset helper
  function applyCameraPreset(preset: CameraPreset, snap: RigSnapshot | null): void {
    cameraPresetLock = preset;
    document.querySelectorAll<HTMLButtonElement>("#rig-cam-bar .rig-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.cam === preset);
    });
    const pelvis = snap?.pelvisPos ?? [0, 0.9, 0];
    const palm = snap?.palmPos ?? [0.45, 1.15, 0];
    const lHand = snap?.lHandPos ?? [-0.35, 1.35, 0];
    if (preset === "full34") {
      camera.targetX = pelvis[0];
      camera.targetY = 0.95;
      camera.targetZ = pelvis[2];
      camera.orbitYaw = 0.52;
      camera.orbitPitch = 0.18;
      camera.orbitDistance = 2.8;
    } else if (preset === "side") {
      camera.targetX = pelvis[0];
      camera.targetY = 0.95;
      camera.targetZ = pelvis[2];
      camera.orbitYaw = 0.0;
      camera.orbitPitch = 0.10;
      camera.orbitDistance = 2.9;
    } else if (preset === "front") {
      camera.targetX = pelvis[0];
      camera.targetY = 0.95;
      camera.targetZ = pelvis[2];
      camera.orbitYaw = Math.PI * 0.5;
      camera.orbitPitch = 0.10;
      camera.orbitDistance = 2.7;
    } else if (preset === "sword_hand") {
      camera.targetX = palm[0];
      camera.targetY = palm[1];
      camera.targetZ = palm[2];
      camera.orbitYaw = 0.35;
      camera.orbitPitch = 0.22;
      camera.orbitDistance = 0.52;
    } else if (preset === "off_hand") {
      camera.targetX = lHand[0];
      camera.targetY = lHand[1];
      camera.targetZ = lHand[2];
      camera.orbitYaw = -0.45;
      camera.orbitPitch = 0.18;
      camera.orbitDistance = 0.52;
    } else if (preset === "pelvis") {
      camera.targetX = pelvis[0];
      camera.targetY = pelvis[1];
      camera.targetZ = pelvis[2];
      camera.orbitYaw = 0.35;
      camera.orbitPitch = 0.14;
      camera.orbitDistance = 1.05;
    } else if (preset === "feet") {
      camera.targetX = pelvis[0];
      camera.targetY = 0.14;
      camera.targetZ = pelvis[2];
      camera.orbitYaw = 0.28;
      camera.orbitPitch = 0.12;
      camera.orbitDistance = 1.25;
    }
  }

  document.getElementById("rig-cam-bar")!.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-cam]");
    if (!btn) return;
    applyCameraPreset(btn.dataset.cam as CameraPreset, model3d.getLastRigSnapshot());
  });

  // Model variant buttons
  document.getElementById("rig-model-btns")!.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-model]");
    if (!btn) return;
    const nextVariant = btn.dataset.model as ModelVariant;
    if (nextVariant === modelVariant) return;
    savedHandPosesByModel[modelVariant] = buildHandPosesPayload();
    modelVariant = nextVariant;
    document.querySelectorAll<HTMLButtonElement>("#rig-model-btns .rig-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.model === modelVariant);
    });
    if (savedHandPosesByModel[modelVariant]) {
      applyHandPosesJson(savedHandPosesByModel[modelVariant]);
    }
    if ((modelVariant === "male_cel_v2" || modelVariant === "female_cel_v2") && renderStyle === "model3d") {
      setRenderStyle("cel3d");
    } else if ((modelVariant === "male_v2" || modelVariant === "female_3d_v2") && renderStyle === "cel3d") {
      setRenderStyle("model3d");
    }
    applyRendererConfig();
  });

  // Weapon buttons
  document.getElementById("rig-weapon-btns")!.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-weapon]");
    if (!btn) return;
    weaponOption = btn.dataset.weapon as WeaponOption;
    document.querySelectorAll<HTMLButtonElement>("#rig-weapon-btns .rig-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.weapon === weaponOption);
    });
    syncGripSliders();
    syncFingerSliders();
    applyRendererConfig();
  });

  // Render style buttons
  function setRenderStyle(style: RenderStyleMode): void {
    renderStyle = style;
    document.querySelectorAll<HTMLButtonElement>("#rig-style-btns .rig-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.style === style);
    });
    document.getElementById("rig-heatmap-legend")!.style.display =
      style === "heatmap" ? "flex" : "none";
  }

  document.getElementById("rig-style-btns")!.addEventListener("click", (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-style]");
    if (!btn) return;
    setRenderStyle(btn.dataset.style as RenderStyleMode);
  });

  // Pose preset buttons
  const onPoseClick = (e: Event) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-pose]");
    if (!btn) return;
    posePreset = btn.dataset.pose as PosePresetId;
    document.querySelectorAll<HTMLButtonElement>("button[data-pose]").forEach((b) => {
      b.classList.toggle("active", b.dataset.pose === posePreset);
    });
    document.getElementById("rig-anim-controls")!.style.display =
      posePreset === "wrist_rom_sweep" ? "flex" : "none";
    if (posePreset === "t_pose") {
      showRuler = true;
      (document.getElementById("rig-ruler-chk") as HTMLInputElement).checked = true;
    }
    applyRendererConfig();
  };
  footworkContainer.addEventListener("click", onPoseClick);
  infightContainer.addEventListener("click", onPoseClick);
  parryContainer.addEventListener("click", onPoseClick);

  document.getElementById("rig-anim-toggle")!.addEventListener("click", (e) => {
    animPlaying = !animPlaying;
    (e.target as HTMLButtonElement).textContent = animPlaying ? "Pause Sweep" : "Resume Sweep";
  });
  document.getElementById("rig-anim-speed")!.addEventListener("input", (e) => {
    animSpeed = parseFloat((e.target as HTMLInputElement).value);
  });

  // Sliders & Checkboxes
  const heightSlider = document.getElementById("rig-height-slider") as HTMLInputElement;
  const heightVal = document.getElementById("rig-height-val")!;
  heightSlider.addEventListener("input", () => {
    heightM = parseFloat(heightSlider.value);
    heightVal.textContent = `${heightM.toFixed(2)} m (${(heightM / 1.8).toFixed(2)}x)`;
  });

  const bendSlider = document.getElementById("rig-bend-slider") as HTMLInputElement;
  const bendVal = document.getElementById("rig-bend-val")!;
  bendSlider.addEventListener("input", () => {
    bladeBend = parseFloat(bendSlider.value);
    bendVal.textContent = bladeBend.toFixed(2);
  });

  document.getElementById("rig-lefty-chk")!.addEventListener("change", (e) => {
    leftHanded = (e.target as HTMLInputElement).checked;
  });
  document.getElementById("rig-floor-chk")!.addEventListener("change", (e) => {
    showFloor = (e.target as HTMLInputElement).checked;
  });
  document.getElementById("rig-light-chk")!.addEventListener("change", (e) => {
    overheadLight = (e.target as HTMLInputElement).checked;
    applyRendererConfig();
  });
  document.getElementById("rig-spec-chk")!.addEventListener("change", (e) => {
    specularMapEnabled = (e.target as HTMLInputElement).checked;
    applyRendererConfig();
  });
  document.getElementById("rig-skel-chk")!.addEventListener("change", (e) => {
    showSkeleton = (e.target as HTMLInputElement).checked;
  });
  document.getElementById("rig-axes-chk")!.addEventListener("change", (e) => {
    showJointAxes = (e.target as HTMLInputElement).checked;
  });
  document.getElementById("rig-ruler-chk")!.addEventListener("change", (e) => {
    showRuler = (e.target as HTMLInputElement).checked;
  });
  document.getElementById("rig-auto-heat-chk")!.addEventListener("change", (e) => {
    autoHeatmapOnSelect = (e.target as HTMLInputElement).checked;
  });

  // Joint list & selection
  const jointListEl = document.getElementById("rig-joint-list")!;
  const jointSearchEl = document.getElementById("rig-joint-search") as HTMLInputElement;
  let lastJointListSig = "";

  function selectJointByName(name: string): void {
    selectedJointName = name;
    const snap = model3d.getLastRigSnapshot();
    const idx = snap ? snap.joints.findIndex((j) => j.name === name) : -1;
    model3d.setWeightHeatmapJoint(idx >= 0 ? idx : null);
    if (autoHeatmapOnSelect && idx >= 0) {
      setRenderStyle("heatmap");
    }
    document.querySelectorAll<HTMLButtonElement>("#rig-hotspot-btns .rig-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.hotspot === name);
    });
    renderJointList(snap, true);
  }

  function renderJointList(snap: RigSnapshot | null, force = false): void {
    if (!snap) return;
    const sig = `${snap.jointCount}:${snap.joints[0]?.name ?? ""}:${jointFilter}:${selectedJointName}`;
    if (!force && sig === lastJointListSig) return;
    lastJointListSig = sig;

    const q = jointFilter.trim().toLowerCase();
    jointListEl.innerHTML = "";
    snap.joints.forEach((j, idx) => {
      if (q && !j.name.toLowerCase().includes(q)) return;
      const item = document.createElement("button");
      item.className = `rig-joint-item${j.name === selectedJointName ? " active" : ""}`;
      item.innerHTML = `<span>${j.name.replace("mixamorig:", "")}</span><span style="opacity:0.55;">#${idx}</span>`;
      item.addEventListener("click", () => selectJointByName(j.name));
      jointListEl.appendChild(item);
    });

    const activeIdx = snap.joints.findIndex((j) => j.name === selectedJointName);
    model3d.setWeightHeatmapJoint(activeIdx >= 0 ? activeIdx : null);
  }

  jointSearchEl.addEventListener("input", () => {
    jointFilter = jointSearchEl.value;
    renderJointList(model3d.getLastRigSnapshot(), true);
  });

  // Drag-and-drop & file picker hot-reload
  const dropzone = document.getElementById("rig-dropzone")!;
  const fileInput = document.getElementById("rig-file-input") as HTMLInputElement;
  const resetOverridesBtn = document.getElementById("rig-reset-overrides-btn")!;
  const customBadge = document.getElementById("rig-custom-badge")!;

  function updateCustomBadge(): void {
    const parts: string[] = [];
    if (customGlbLabel) parts.push(customGlbLabel);
    if (customTexLabel) parts.push(`tex:${customTexLabel}`);
    customBadge.textContent = parts.length > 0 ? "CUSTOM" : "";
    customBadge.title = parts.join(" | ");
    resetOverridesBtn.style.display = parts.length > 0 ? "block" : "none";
  }

  async function handleDroppedFiles(files: FileList | File[]): Promise<void> {
    for (const file of Array.from(files)) {
      const lower = file.name.toLowerCase();
      try {
        if (lower.endsWith(".glb")) {
          const buf = await file.arrayBuffer();
          const parsed = await parseGlbBuffer(buf, file.name);
          if (parsed.isSkinned && parsed.jointNames.length >= 10) {
            model3d.overrideFencerGlb(parsed);
            customGlbLabel = file.name;
            updateCustomBadge();
            showToast(`Loaded custom fencer GLB: ${file.name} (${parsed.jointNames.length} joints)`);
          } else {
            const wKey: "epee" | "epee_french" | "foil" | "sabre" =
              weaponOption === "epee_french"
                ? "epee_french"
                : weaponOption === "foil"
                  ? "foil"
                  : weaponOption === "sabre"
                    ? "sabre"
                    : "epee";
            model3d.overrideWeaponGlb(wKey, parsed);
            showToast(`Loaded custom weapon GLB into ${wKey}: ${file.name}`);
          }
        } else if (/\.(jpg|jpeg|png|webp)$/.test(lower)) {
          const bitmap = await createImageBitmap(file);
          if (lower.includes("spec")) {
            model3d.setFencerSpecularTexture(bitmap);
            bitmap.close();
            showToast(`Applied specular highlight map: ${file.name}`);
          } else {
            model3d.overrideFencerTexture(bitmap);
            bitmap.close();
            customTexLabel = file.name;
            updateCustomBadge();
            showToast(`Applied skin texture: ${file.name}`);
          }
        } else if (lower.endsWith(".json")) {
          const data = JSON.parse(await file.text());
          if (applyHandPosesJson(data)) {
            showToast(`Imported grip & finger poses from ${file.name}`);
          } else {
            showToast(`JSON loaded (${file.name}), no "grips" key found`);
          }
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast(`Load error (${file.name}): ${msg}`);
      }
    }
  }

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      void handleDroppedFiles(fileInput.files);
      fileInput.value = "";
    }
  });
  for (const target of [dropzone, document.body]) {
    target.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    target.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    target.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) {
        void handleDroppedFiles(e.dataTransfer.files);
      }
    });
  }

  resetOverridesBtn.addEventListener("click", () => {
    model3d.clearCustomOverrides();
    customGlbLabel = null;
    customTexLabel = null;
    uploadedModelVariant = null;
    updateCustomBadge();
    applyRendererConfig();
    showToast("Cleared custom GLB/texture overrides");
  });

  // Wire v2 Weapons toggle + Foil Red/Green tape toggle
  document.getElementById("rig-v2-weapons-btn")?.addEventListener("click", (e) => {
    useV2Weapons = !useV2Weapons;
    const btn = e.currentTarget as HTMLButtonElement;
    btn.classList.toggle("active", useV2Weapons);
    btn.textContent = useV2Weapons ? "v2 Weapons" : "v1 Weapons";
    applyRendererConfig();
    showToast(useV2Weapons ? "Switched to v2 modular weapons" : "Switched to v1 reference weapons");
  });
  document.getElementById("rig-foil-tape-btn")?.addEventListener("click", (e) => {
    foilTapeColor = foilTapeColor === "red" ? "green" : "red";
    const btn = e.currentTarget as HTMLButtonElement;
    btn.textContent = foilTapeColor === "red" ? "Foil Tape: Red" : "Foil Tape: Green";
    applyRendererConfig();
    showToast(`Foil tip tape: Olympic ${foilTapeColor === "red" ? "Red" : "Green"}`);
  });

  // Load initial v1 + v2 assets + saved hand_poses.json
  showToast("Loading 3D fencer & v2 weapon assets...");
  await model3d.loadAssets();
  const loadSpecBitmap = async (url: string): Promise<ImageBitmap | null> => {
    try {
      const resp = await fetch(url);
      if (!resp.ok) return null;
      return await createImageBitmap(await resp.blob());
    } catch {
      return null;
    }
  };
  try {
    const [
      mV2,
      fV2,
      mCelV2,
      fCelV2,
      epeeV2,
      epeeFrenchV2,
      foilRedV2,
      foilGreenV2,
      sabreV2,
      epeeSpec,
      epeeFrenchSpec,
      foilSpec,
      sabreSpec,
    ] = await Promise.all([
      loadGlb("./models/v2/fencer_male_3d_v2.glb?v=18"),
      loadGlb("./models/v2/fencer_female_3d_v2.glb?v=9").catch(() => null),
      loadGlb("./models/v2/fencer_male_cel_v2.glb?v=12").catch(() => null),
      loadGlb("./models/v2/fencer_female_cel_v2.glb?v=12").catch(() => null),
      loadGlb("./models/v2/weapon_epee_v2.glb?v=1").catch(() => null),
      loadGlb("./models/v2/weapon_epee_french_v2.glb?v=1").catch(() => null),
      loadGlb("./models/v2/weapon_foil_red_v2.glb?v=1").catch(() => null),
      loadGlb("./models/v2/weapon_foil_green_v2.glb?v=1").catch(() => null),
      loadGlb("./models/v2/weapon_sabre_v2.glb?v=1").catch(() => null),
      loadSpecBitmap("./models/v2/weapon_epee_v2_spec.jpg?v=1"),
      loadSpecBitmap("./models/v2/weapon_epee_french_v2_spec.jpg?v=1"),
      loadSpecBitmap("./models/v2/weapon_foil_v2_spec.jpg?v=1"),
      loadSpecBitmap("./models/v2/weapon_sabre_v2_spec.jpg?v=1"),
    ]);
    maleV2Parsed = mV2;
    femaleV2Parsed = fV2;
    maleCelV2Parsed = mCelV2;
    femaleCelV2Parsed = fCelV2;
    if (epeeV2) v2Weapons.epee = { parsed: epeeV2, spec: epeeSpec };
    if (epeeFrenchV2) v2Weapons.epee_french = { parsed: epeeFrenchV2, spec: epeeFrenchSpec };
    if (foilRedV2) v2Weapons.foil_red = { parsed: foilRedV2, spec: foilSpec };
    if (foilGreenV2) v2Weapons.foil_green = { parsed: foilGreenV2, spec: foilSpec };
    if (sabreV2) v2Weapons.sabre = { parsed: sabreV2, spec: sabreSpec };
    try {
      const [
        mSpec, fSpec, mCelSpec, fCelSpec,
        mFoilAlb, fFoilAlb, mCelFoilAlb, fCelFoilAlb,
        mFoilSpec, fFoilSpec, mCelFoilSpec, fCelFoilSpec,
        mSabreAlb, fSabreAlb, mCelSabreAlb, fCelSabreAlb,
        mSabreSpec, fSabreSpec, mCelSabreSpec, fCelSabreSpec,
      ] = await Promise.all([
        loadSpecBitmap("./models/v2/fencer_male_3d_v2_spec_epee.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_3d_v2_spec_epee.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_male_cel_v2_spec_epee.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_cel_v2_spec_epee.jpg?v=2"),
        loadSpecBitmap("./models/v2/fencer_male_3d_v2_albedo_foil.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_3d_v2_albedo_foil.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_male_cel_v2_albedo_foil.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_cel_v2_albedo_foil.jpg?v=2"),
        loadSpecBitmap("./models/v2/fencer_male_3d_v2_spec_foil.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_3d_v2_spec_foil.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_male_cel_v2_spec_foil.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_cel_v2_spec_foil.jpg?v=2"),
        loadSpecBitmap("./models/v2/fencer_male_3d_v2_albedo_sabre.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_3d_v2_albedo_sabre.jpg?v=2"),
        loadSpecBitmap("./models/v2/fencer_male_cel_v2_albedo_sabre.jpg?v=2"),
        loadSpecBitmap("./models/v2/fencer_female_cel_v2_albedo_sabre.jpg?v=3"),
        loadSpecBitmap("./models/v2/fencer_male_3d_v2_spec_sabre.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_3d_v2_spec_sabre.jpg?v=2"),
        loadSpecBitmap("./models/v2/fencer_male_cel_v2_spec_sabre.jpg?v=1"),
        loadSpecBitmap("./models/v2/fencer_female_cel_v2_spec_sabre.jpg?v=2"),
      ]);
      epeeSpecByModel.male_v2 = mSpec;
      epeeSpecByModel.female_3d_v2 = fSpec;
      epeeSpecByModel.male_cel_v2 = mCelSpec;
      epeeSpecByModel.female_cel_v2 = fCelSpec;
      foilAlbedoByModel.male_v2 = mFoilAlb;
      foilAlbedoByModel.female_3d_v2 = fFoilAlb;
      foilAlbedoByModel.male_cel_v2 = mCelFoilAlb;
      foilAlbedoByModel.female_cel_v2 = fCelFoilAlb;
      foilSpecByModel.male_v2 = mFoilSpec;
      foilSpecByModel.female_3d_v2 = fFoilSpec;
      foilSpecByModel.male_cel_v2 = mCelFoilSpec;
      foilSpecByModel.female_cel_v2 = fCelFoilSpec;
      sabreAlbedoByModel.male_v2 = mSabreAlb;
      sabreAlbedoByModel.female_3d_v2 = fSabreAlb;
      sabreAlbedoByModel.male_cel_v2 = mCelSabreAlb;
      sabreAlbedoByModel.female_cel_v2 = fCelSabreAlb;
      sabreSpecByModel.male_v2 = mSabreSpec;
      sabreSpecByModel.female_3d_v2 = fSabreSpec;
      sabreSpecByModel.male_cel_v2 = mCelSabreSpec;
      sabreSpecByModel.female_cel_v2 = fCelSabreSpec;
      if (mSpec) {
        model3d.setFencerSpecularTexture(mSpec);
      }
    } catch {
      // Optional specular highlight & weapon albedo maps
    }
    try {
      const [hpResp, hpFemResp, hpCelResp, hpFemCelResp] = await Promise.all([
        fetch("./models/v2/hand_poses.json", { cache: "no-store" }),
        fetch("./models/v2/hand_poses_female_3d_v2.json", { cache: "no-store" }).catch(() => null),
        fetch("./models/v2/hand_poses_male_cel_v2.json", { cache: "no-store" }).catch(() => null),
        fetch("./models/v2/hand_poses_female_cel_v2.json", { cache: "no-store" }).catch(() => null),
      ]);
      if (hpResp.ok) {
        const data = await hpResp.json();
        savedHandPosesByModel.male_v2 = data;
        applyHandPosesJson(data);
      }
      if (hpFemResp && hpFemResp.ok) {
        savedHandPosesByModel.female_3d_v2 = await hpFemResp.json();
      }
      if (hpCelResp && hpCelResp.ok) {
        savedHandPosesByModel.male_cel_v2 = await hpCelResp.json();
      }
      if (hpFemCelResp && hpFemCelResp.ok) {
        savedHandPosesByModel.female_cel_v2 = await hpFemCelResp.json();
      }
    } catch {
      // Optional hand_poses.json
    }
    showToast("Loaded Male 3D v2 + all 5 v2 Weapons + Specular Maps!");
  } catch (err) {
    console.warn("[RiggingStudio] Could not load Male 3D v2:", err);
    modelVariant = "female";
    showToast("Rigging & Pose Studio ready (v1 fallback)");
  }
  applyRendererConfig();

  // Resize management
  let curW = 1;
  let curH = 1;
  function syncCanvasSize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (w !== curW || h !== curH) {
      curW = w;
      curH = h;
      canvas.width = w;
      canvas.height = h;
      overlayCanvas.width = w;
      overlayCanvas.height = h;
      depthTex.destroy();
      depthTex = device.createTexture({
        size: [w, h],
        format: "depth24plus",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
  }

  // Draw 2D projected diagnostic overlay (skeleton, joint RGB axes, 1.80m calibration ruler)
  function drawDiagnosticsOverlay(
    snap: RigSnapshot | null,
    viewProj: Float32Array,
  ): void {
    const w = overlayCanvas.width;
    const h = overlayCanvas.height;
    overlayCtx.clearRect(0, 0, w, h);
    if (!snap) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    // 1. Calibration ruler (y = 0, 0.95, 1.45, 1.80 m)
    if (showRuler) {
      const levels: Array<{ y: number; label: string; color: string }> = [
        { y: 0.0, label: "y = 0.00m (Floor)", color: "rgba(74, 222, 128, 0.85)" },
        { y: 0.95 * snap.bodyScale, label: `Hip ${(0.95 * snap.bodyScale).toFixed(2)}m`, color: "rgba(147, 197, 253, 0.55)" },
        { y: 1.45 * snap.bodyScale, label: `Shoulder ${(1.45 * snap.bodyScale).toFixed(2)}m`, color: "rgba(147, 197, 253, 0.55)" },
        { y: 1.80 * snap.bodyScale, label: `Top ${(1.80 * snap.bodyScale).toFixed(2)}m`, color: "rgba(251, 191, 36, 0.85)" },
      ];
      overlayCtx.lineWidth = 1.2 * dpr;
      overlayCtx.font = `${11 * dpr}px ui-monospace, monospace`;
      for (const lv of levels) {
        const a = projectPoint([-0.85, lv.y, 0], viewProj, w, h);
        const b = projectPoint([0.85, lv.y, 0], viewProj, w, h);
        if (!a || !b) continue;
        overlayCtx.strokeStyle = lv.color;
        overlayCtx.beginPath();
        overlayCtx.moveTo(a[0], a[1]);
        overlayCtx.lineTo(b[0], b[1]);
        overlayCtx.stroke();
        overlayCtx.fillStyle = lv.color;
        overlayCtx.fillText(lv.label, b[0] + 6 * dpr, b[1] + 4 * dpr);
      }
    }

    // 2. 3D Skeleton lines & joint dots
    if (showSkeleton) {
      overlayCtx.strokeStyle = "rgba(96, 165, 250, 0.78)";
      overlayCtx.lineWidth = 1.6 * dpr;
      for (const j of snap.joints) {
        if (j.parent < 0 || j.parent >= snap.joints.length) continue;
        const pA = projectPoint(snap.joints[j.parent].livePos, viewProj, w, h);
        const pB = projectPoint(j.livePos, viewProj, w, h);
        if (!pA || !pB) continue;
        overlayCtx.beginPath();
        overlayCtx.moveTo(pA[0], pA[1]);
        overlayCtx.lineTo(pB[0], pB[1]);
        overlayCtx.stroke();
      }
      for (const j of snap.joints) {
        const pt = projectPoint(j.livePos, viewProj, w, h);
        if (!pt) continue;
        const isSel = j.name === selectedJointName;
        overlayCtx.fillStyle = isSel ? "#facc15" : j.name.startsWith("virtual:") ? "#c084fc" : "#e2e8f0";
        overlayCtx.beginPath();
        overlayCtx.arc(pt[0], pt[1], (isSel ? 4.5 : 2.3) * dpr, 0, Math.PI * 2);
        overlayCtx.fill();
      }

      // Palm & Guard anchors
      const palmPt = projectPoint(snap.palmPos, viewProj, w, h);
      if (palmPt) {
        overlayCtx.strokeStyle = "#22d3ee";
        overlayCtx.lineWidth = 2 * dpr;
        overlayCtx.beginPath();
        overlayCtx.arc(palmPt[0], palmPt[1], 6 * dpr, 0, Math.PI * 2);
        overlayCtx.stroke();
      }
      const guardPt = projectPoint(snap.guardPos, viewProj, w, h);
      if (guardPt && posePreset !== "t_pose") {
        overlayCtx.strokeStyle = "#f59e0b";
        overlayCtx.lineWidth = 2 * dpr;
        const r = 6 * dpr;
        overlayCtx.beginPath();
        overlayCtx.moveTo(guardPt[0] - r, guardPt[1]);
        overlayCtx.lineTo(guardPt[0] + r, guardPt[1]);
        overlayCtx.moveTo(guardPt[0], guardPt[1] - r);
        overlayCtx.lineTo(guardPt[0], guardPt[1] + r);
        overlayCtx.stroke();
      }
    }

    // 3. Selected Joint RGB Local Axes
    if (showJointAxes) {
      const sel = snap.joints.find((j) => j.name === selectedJointName);
      if (sel) {
        const o = projectPoint(sel.livePos, viewProj, w, h);
        const axisLen = 0.11;
        const axes: Array<{ dir: Vec3; color: string; label: string }> = [
          { dir: sel.axisX, color: "#ef4444", label: "X" },
          { dir: sel.axisY, color: "#22c55e", label: "Y" },
          { dir: sel.axisZ, color: "#3b82f6", label: "Z" },
        ];
        if (o) {
          overlayCtx.lineWidth = 2.4 * dpr;
          overlayCtx.font = `bold ${10 * dpr}px ui-monospace, monospace`;
          for (const ax of axes) {
            const tipWorld: Vec3 = [
              sel.livePos[0] + ax.dir[0] * axisLen,
              sel.livePos[1] + ax.dir[1] * axisLen,
              sel.livePos[2] + ax.dir[2] * axisLen,
            ];
            const tip = projectPoint(tipWorld, viewProj, w, h);
            if (!tip) continue;
            overlayCtx.strokeStyle = ax.color;
            overlayCtx.beginPath();
            overlayCtx.moveTo(o[0], o[1]);
            overlayCtx.lineTo(tip[0], tip[1]);
            overlayCtx.stroke();
            overlayCtx.fillStyle = ax.color;
            overlayCtx.fillText(ax.label, tip[0] + 3 * dpr, tip[1] + 3 * dpr);
          }
        }
      }
    }

    // 4. Interactive Edit Hand Pose clickable/draggable wrist + finger joint handles
    screenWristHandle = null;
    screenFingerHandles = [];
    if (handEditMode) {
      const prefix = `mixamorig:${handEditSide}Hand`;
      // Draw draggable Wrist Anchor diamond on the active hand (Sword Hand slides/rotates; Off Hand rotates!)
      const wristJ = snap.joints.find((x) => x.name === prefix);
      if (wristJ) {
        const wpt = projectPoint(wristJ.livePos, viewProj, w, h);
        if (wpt) {
          screenWristHandle = { x: wpt[0], y: wpt[1] };
          const r = (dragMode === "wrist" ? 10.5 : 8.5) * dpr;
          overlayCtx.fillStyle = dragMode === "wrist" ? "#38bdf8" : "#ffffff";
          overlayCtx.strokeStyle = "#0284c7";
          overlayCtx.lineWidth = 2.4 * dpr;
          overlayCtx.beginPath();
          overlayCtx.moveTo(wpt[0], wpt[1] - r);
          overlayCtx.lineTo(wpt[0] + r, wpt[1]);
          overlayCtx.lineTo(wpt[0], wpt[1] + r);
          overlayCtx.lineTo(wpt[0] - r, wpt[1]);
          overlayCtx.closePath();
          overlayCtx.fill();
          overlayCtx.stroke();
          overlayCtx.font = `bold ${10 * dpr}px ui-monospace, monospace`;
          overlayCtx.fillStyle = "#e0f2fe";
          overlayCtx.fillText(handEditSide === "Left" ? "OFF WRIST" : "WRIST", wpt[0] + 12 * dpr, wpt[1] + 4 * dpr);
        }
      }
      overlayCtx.lineWidth = 2.0 * dpr;
      for (const j of snap.joints) {
        if (!j.name.startsWith(prefix) || j.name === prefix) continue;
        if (j.parent >= 0 && j.parent < snap.joints.length) {
          const pA = projectPoint(snap.joints[j.parent].livePos, viewProj, w, h);
          const pB = projectPoint(j.livePos, viewProj, w, h);
          if (pA && pB) {
            const finger = FINGER_NAMES.find((f) => j.name.includes(f)) ?? "Index";
            overlayCtx.strokeStyle = FINGER_COLORS[finger] ?? "#60a5fa";
            overlayCtx.beginPath();
            overlayCtx.moveTo(pA[0], pA[1]);
            overlayCtx.lineTo(pB[0], pB[1]);
            overlayCtx.stroke();
          }
        }
      }
      overlayCtx.font = `bold ${10 * dpr}px ui-monospace, monospace`;
      for (const finger of FINGER_NAMES) {
        const col = FINGER_COLORS[finger];
        for (let seg = 1; seg <= 3; seg++) {
          const jName = `${prefix}${finger}${seg}`;
          const j = snap.joints.find((x) => x.name === jName);
          if (!j) continue;
          const pt = projectPoint(j.livePos, viewProj, w, h);
          if (!pt) continue;
          screenFingerHandles.push({ name: jName, finger, x: pt[0], y: pt[1] });
          const isSel = jName === selectedFingerJoint;
          const r = (isSel ? 7.5 : 5.2) * dpr;
          overlayCtx.fillStyle = isSel ? "#facc15" : col;
          overlayCtx.beginPath();
          overlayCtx.arc(pt[0], pt[1], r, 0, Math.PI * 2);
          overlayCtx.fill();
          overlayCtx.strokeStyle = isSel ? "#ffffff" : "rgba(10, 15, 25, 0.9)";
          overlayCtx.lineWidth = (isSel ? 2.4 : 1.5) * dpr;
          overlayCtx.stroke();
          if (isSel) {
            overlayCtx.fillStyle = "#fef08a";
            overlayCtx.fillText(`${finger[0]}${seg}`, pt[0] + 10 * dpr, pt[1] + 4 * dpr);
          }
        }
      }
    }
  }

  // Telemetry DOM updater (throttled to ~6 Hz)
  let lastTelemetryMs = 0;
  function updateTelemetry(snap: RigSnapshot | null, nowMs: number): void {
    if (!snap || nowMs - lastTelemetryMs < 160) return;
    lastTelemetryMs = nowMs;
    document.getElementById("stat-verts")!.textContent = snap.vertexCount.toLocaleString();
    document.getElementById("stat-tris")!.textContent = snap.triangleCount.toLocaleString();
    document.getElementById("stat-joints")!.textContent = `${snap.jointCount} / 96`;

    const hEl = document.getElementById("stat-height")!;
    hEl.textContent = `${snap.restHeightM.toFixed(3)} m`;
    hEl.className = `rig-stat-val ${Math.abs(snap.restHeightM - 1.8) < 0.06 ? "ok" : "warn"}`;

    const yEl = document.getElementById("stat-miny")!;
    yEl.textContent = `${(snap.restMinY * 1000).toFixed(1)} mm`;
    yEl.className = `rig-stat-val ${Math.abs(snap.restMinY) < 0.015 ? "ok" : "warn"}`;

    const tEl = document.getElementById("stat-thigh")!;
    tEl.textContent = `${snap.restThighLenM.toFixed(3)} m`;
    tEl.className = `rig-stat-val ${Math.abs(snap.restThighLenM - 0.44) < 0.03 ? "ok" : "warn"}`;

    renderJointList(snap, false);
  }

  // Main render loop
  let prevMs = performance.now();
  function frame(nowMs: number): void {
    const dt = Math.min(0.05, (nowMs - prevMs) * 0.001);
    prevMs = nowMs;
    if (posePreset === "wrist_rom_sweep" && animPlaying) {
      animTime += dt * animSpeed;
    }

    syncCanvasSize();

    const { bones, boneCount } = buildSyntheticFencerBones({
      preset: posePreset,
      weapon: getWeaponBase(),
      heightM,
      leftHanded,
      bladeBend,
      timeSec: animTime,
      bladeSegments: 16,
    });
    model3d.setBodyScaleFromRawBones(bones, boneCount);

    // Smoothly track locked close-up camera targets (Sword Hand locks onto stationary weapon guard while editing!)
    const snapBefore = model3d.getLastRigSnapshot();
    if (snapBefore && cameraPresetLock && dragMode !== "wrist") {
      let desired: Vec3 | null = null;
      if (cameraPresetLock === "sword_hand") {
        desired = posePreset === "t_pose" ? snapBefore.palmPos : snapBefore.guardPos;
      } else if (cameraPresetLock === "off_hand") {
        desired = snapBefore.lHandPos;
      } else if (cameraPresetLock === "pelvis") {
        desired = snapBefore.pelvisPos;
      }
      if (desired) {
        camera.targetX += (desired[0] - camera.targetX) * 0.22;
        camera.targetY += (desired[1] - camera.targetY) * 0.22;
        camera.targetZ += (desired[2] - camera.targetZ) * 0.22;
      }
    }

    const viewProj = camera.computeViewProj(curW / curH);
    const encoder = device.createCommandEncoder();

    const isCel = renderStyle === "cel3d" || renderStyle === "pixel_cel";
    const needsGbuffer =
      renderStyle === "cel3d" ||
      renderStyle === "outline_3d_1px" ||
      renderStyle === "pixel_3d" ||
      renderStyle === "pixel_cel";

    // Shadow map pass
    if (renderStyle !== "heatmap") {
      model3d.renderShadowMap(encoder, viewProj, bones, boneCount, isCel);
    }

    // Optional G-buffer pass for Cel / 1px Outline / Pixel modes
    if (needsGbuffer) {
      model3d.renderCelGbuffer(encoder, curW, curH, viewProj, bones, boneCount, isCel);
    }

    const swapView = gpuContext.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: swapView,
          clearValue: { r: 0.045, g: 0.06, b: 0.092, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    if (showFloor) {
      model3d.drawArenaFloor(pass);
    }

    if (renderStyle === "heatmap") {
      model3d.drawWeightHeatmap(pass, viewProj, bones, boneCount);
    } else if (renderStyle === "cel3d") {
      model3d.drawCelComposite(pass, "cel");
    } else if (renderStyle === "pixel_cel") {
      model3d.drawCelComposite(pass, "pixel_cel");
    } else if (renderStyle === "pixel_3d") {
      model3d.drawCelComposite(pass, "pixel_3d");
    } else if (renderStyle === "outline_3d_1px") {
      model3d.drawCelComposite(pass, "outline_3d_1px");
    } else {
      model3d.draw(pass, viewProj, bones, boneCount);
    }

    pass.end();
    device.queue.submit([encoder.finish()]);

    const snap = model3d.getLastRigSnapshot();
    drawDiagnosticsOverlay(snap, viewProj);
    updateTelemetry(snap, nowMs);

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}
