import type { ContactMarker } from "./wireframePipeline";

export type WeaponKind2D = "epee" | "foil" | "sabre";

export type BodyPartId =
  | "torso"
  | "neck"
  | "mask"
  | "front_thigh"
  | "front_shin"
  | "front_shoe"
  | "rear_thigh"
  | "rear_shin"
  | "rear_shoe"
  | "off_upper_arm"
  | "off_forearm"
  | "sword_upper_arm"
  | "sword_forearm";

export type WeaponPartId =
  | "guard_handle_epee"
  | "guard_handle_foil"
  | "guard_handle_sabre"
  | "sword_fingers"
  | "blade_segment";

export type AssetPartId =
  | BodyPartId
  | WeaponPartId
  | "torso_back"
  | "shin_sock_front"
  | "shoe_front"
  | "torso_lame"
  | "torso_back_lame"
  | "upper_arm_lame"
  | "forearm_glove_lame"
  | "off_forearm_hand_lame";

/**
 * Optional 2D sprite asset that can be registered for any body segment or weapon part.
 * Drawn through the exact same 2D affine transform as the procedural placeholder.
 */
export interface SpriteAsset2D {
  image: CanvasImageSource;
  /** Pivot X inside the image in pixels (e.g. joint origin or wrist/guard center). */
  pivotX: number;
  /** Pivot Y inside the image in pixels. */
  pivotY: number;
  /** Reference length along the local +X bone axis in image pixels. */
  refLengthPx: number;
  /** Reference half-width along the local ±Y axis in image pixels. */
  refHalfWidthPx: number;
  /** True when the sprite image is drawn upright (bottom = joint A, top = joint B, facing +X). */
  upright?: boolean;
  /** Fraction of bone length extended behind start joint for seamless overlap. */
  overlapStartFrac?: number;
  /** Fraction of bone length extended past end joint for seamless overlap. */
  overlapEndFrac?: number;
  /** Visual width multiplier relative to `sim-core` bone diameter. */
  widthScale?: number;
  /** Natural image pixel width. */
  widthPx?: number;
  /** Natural image pixel height. */
  heightPx?: number;
}

interface AssetSpecPartJson {
  file: string;
  enginePartId: AssetPartId;
  alsoUsedBy?: AssetPartId[];
  overlapStartFrac?: number;
  overlapEndFrac?: number;
  pivotFracX?: number;
  pivotFracY?: number;
  widthScale?: number;
  widthPx?: number;
  heightPx?: number;
  upright?: boolean;
}

interface AssetSpecJson {
  style?: {
    outlineColor?: string;
    outlineWidthPx?: number;
  };
  parts: Record<string, AssetSpecPartJson>;
}

/** 2D affine matrix `[a, b, c, d, tx, ty]` matching `CanvasRenderingContext2D.transform`. */
export interface Affine2D {
  a: number;
  b: number;
  c: number;
  d: number;
  tx: number;
  ty: number;
}

export interface ProjectedPoint2D {
  sx: number;
  sy: number;
  /** Homogeneous clip `w` (camera-space depth; larger = farther from camera). */
  w: number;
  /** World-space Z coordinate (used for subtle depth shading and tie-breaking). */
  wz: number;
  visible: boolean;
}

export interface Bone3D {
  ax: number;
  ay: number;
  az: number;
  radius: number;
  bx: number;
  by: number;
  bz: number;
  style: number;
}

export interface FencerRigBones {
  team: 0 | 1;
  facing: 1 | -1;
  body: Record<BodyPartId, Bone3D>;
  guard: Bone3D;
  bladeSegments: Bone3D[];
  /** Optional extra weapon guard bone (Épée flared base ring or Sabre knuckle-bow). */
  extraGuard: Bone3D | null;
  comPlumb: Bone3D;
  bosBracket: Bone3D;
}

const BODY_PART_ORDER: readonly BodyPartId[] = [
  "torso",
  "neck",
  "mask",
  "front_thigh",
  "front_shin",
  "front_shoe",
  "rear_thigh",
  "rear_shin",
  "rear_shoe",
  "off_upper_arm",
  "off_forearm",
  "sword_upper_arm",
  "sword_forearm",
] as const;

const FLOATS_PER_BONE = 8;
const BODY_BONES_PER_FENCER = 13;
const FOOTER_BONES_PER_FENCER = 2; // CoM plumb + BoS bracket

/** Projects a 3D world point `(x, y, z)` through a column-major 4×4 `viewProj` matrix to 2D canvas pixels. */
export function projectPoint3D(
  viewProj: Float32Array,
  x: number,
  y: number,
  z: number,
  width: number,
  height: number,
): ProjectedPoint2D {
  const cx = viewProj[0] * x + viewProj[4] * y + viewProj[8] * z + viewProj[12];
  const cy = viewProj[1] * x + viewProj[5] * y + viewProj[9] * z + viewProj[13];
  const cw = viewProj[3] * x + viewProj[7] * y + viewProj[11] * z + viewProj[15];
  if (cw <= 0.05) {
    return { sx: 0, sy: 0, w: cw, wz: z, visible: false };
  }
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  return {
    sx: (ndcX * 0.5 + 0.5) * width,
    sy: (0.5 - ndcY * 0.5) * height,
    w: cw,
    wz: z,
    visible: true,
  };
}

/** Computes pixels-per-meter scale at a given world point using vertical screen projection. */
export function pixelsPerMeterAt(
  viewProj: Float32Array,
  x: number,
  y: number,
  z: number,
  width: number,
  height: number,
): number {
  const p0 = projectPoint3D(viewProj, x, y, z, width, height);
  const p1 = projectPoint3D(viewProj, x, y + 0.5, z, width, height);
  if (!p0.visible || !p1.visible) return 140;
  return Math.max(20, Math.hypot(p1.sx - p0.sx, p1.sy - p0.sy) * 2.0);
}

/**
 * Builds a 2D affine transform mapping local unit coordinates:
 * - `x in [0, 1]` along the bone from `start -> end` (`lengthPx`)
 * - `y in [-1, 1]` perpendicular to the bone (`halfWidthPx`, optionally mirrored by `flipY`)
 */
export function computeSegmentAffine2D(
  sx0: number,
  sy0: number,
  sx1: number,
  sy1: number,
  halfWidthPx: number,
  flipY: 1 | -1 = 1,
): Affine2D {
  const dx = sx1 - sx0;
  const dy = sy1 - sy0;
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) {
    return {
      a: 1,
      b: 0,
      c: 0,
      d: halfWidthPx * flipY,
      tx: sx0,
      ty: sy0,
    };
  }
  const nx = (-dy / len) * halfWidthPx * flipY;
  const ny = (dx / len) * halfWidthPx * flipY;
  return {
    a: dx,
    b: dy,
    c: nx,
    d: ny,
    tx: sx0,
    ty: sy0,
  };
}

/**
 * Computes a 2D affine transform for the **Guard & Handle** asset slot anchored at the wrist/guard
 * origin, oriented along the 2D screen-projected blade root angle, with 3D foreshortening on `scaleX`
 * when the blade angles toward or away from the camera.
 */
export function computeGuardHandleAffine2D(
  guardStart2D: ProjectedPoint2D,
  guardDirTarget2D: ProjectedPoint2D,
  bladeDir3D: { x: number; y: number; z: number },
  ppm: number,
  facing: 1 | -1,
): { affine: Affine2D; foreshorten: number; angle: number } {
  const dx = guardDirTarget2D.sx - guardStart2D.sx;
  const dy = guardDirTarget2D.sy - guardStart2D.sy;
  const angle = Math.hypot(dx, dy) > 1e-4 ? Math.atan2(dy, dx) : facing > 0 ? 0 : Math.PI;

  const len3d = Math.hypot(bladeDir3D.x, bladeDir3D.y, bladeDir3D.z);
  const inPlane = Math.hypot(bladeDir3D.x, bladeDir3D.y);
  const foreshorten = len3d > 1e-5 ? Math.max(0.38, Math.min(1.0, inPlane / len3d)) : 1.0;

  const cosA = Math.cos(angle);
  const sinA = Math.sin(angle);
  const scaleX = ppm * foreshorten;
  const scaleY = ppm * facing;

  // Matrix = Translate(tx, ty) * Rotate(angle) * Scale(scaleX, scaleY)
  return {
    affine: {
      a: cosA * scaleX,
      b: sinA * scaleX,
      c: -sinA * scaleY,
      d: cosA * scaleY,
      tx: guardStart2D.sx,
      ty: guardStart2D.sy,
    },
    foreshorten,
    angle,
  };
}

/**
 * Computes a 2D affine transform for an individual elastic blade segment (`i = 0..N-1`),
 * capturing 3D foreshortening (screen-space length) and perspective depth thickness scaling.
 */
export function computeBladeSegmentAffine2D(
  p0: ProjectedPoint2D,
  p1: ProjectedPoint2D,
  worldRadius: number,
  ppm: number,
): { affine: Affine2D; lengthPx: number; halfWidthPx: number } {
  const lengthPx = Math.hypot(p1.sx - p0.sx, p1.sy - p0.sy);
  const halfWidthPx = Math.max(1.25, worldRadius * ppm * 0.9);
  return {
    affine: computeSegmentAffine2D(p0.sx, p0.sy, p1.sx, p1.sy, halfWidthPx, 1),
    lengthPx,
    halfWidthPx,
  };
}

/**
 * Computes a uniform pixel-space 2D rigid+mirror transform (`translate -> rotate -> scale(1, flipY)`)
 * so local coordinates `(x, y)` are in actual screen pixels (`x in [0, lengthPx]`, `y in [-rPx, rPx]`)
 * with zero non-uniform arc distortion.
 */
function computePixelRigidAffine2D(
  sx0: number,
  sy0: number,
  sx1: number,
  sy1: number,
  flipY: 1 | -1 = 1,
): { affine: Affine2D; lengthPx: number } {
  const dx = sx1 - sx0;
  const dy = sy1 - sy0;
  const lengthPx = Math.hypot(dx, dy);
  const cosA = lengthPx > 1e-4 ? dx / lengthPx : flipY;
  const sinA = lengthPx > 1e-4 ? dy / lengthPx : 0;
  return {
    affine: {
      a: cosA,
      b: sinA,
      c: -sinA * flipY,
      d: cosA * flipY,
      tx: sx0,
      ty: sy0,
    },
    lengthPx,
  };
}

function readBone(bones: Float32Array, idx: number): Bone3D {
  const o = idx * FLOATS_PER_BONE;
  return {
    ax: bones[o],
    ay: bones[o + 1],
    az: bones[o + 2],
    radius: bones[o + 3],
    bx: bones[o + 4],
    by: bones[o + 5],
    bz: bones[o + 6],
    style: bones[o + 7],
  };
}

/**
 * Extracts structured, named body + two-part weapon rigs for P1 and P2 directly from `sim-core`'s
 * flat `BoneInstance` buffer (`MatchState::write_bones`).
 */
export function extractFencerRigs(
  bones: Float32Array,
  boneCount: number,
  bladeSegments: number,
): [FencerRigBones, FencerRigBones] | null {
  const perFencer = BODY_BONES_PER_FENCER + 1 + bladeSegments + FOOTER_BONES_PER_FENCER;
  if (boneCount < perFencer * 2 || bones.length < perFencer * 2 * FLOATS_PER_BONE) {
    return null;
  }

  const hasExtraGuards = boneCount >= perFencer * 2 + 2;

  const parseOne = (team: 0 | 1): FencerRigBones => {
    const base = team * perFencer;
    const body = {} as Record<BodyPartId, Bone3D>;
    for (let i = 0; i < BODY_PART_ORDER.length; i++) {
      body[BODY_PART_ORDER[i]] = readBone(bones, base + i);
    }
    const guard = readBone(bones, base + BODY_BONES_PER_FENCER);
    const bladeSegs: Bone3D[] = [];
    for (let i = 0; i < bladeSegments; i++) {
      bladeSegs.push(readBone(bones, base + BODY_BONES_PER_FENCER + 1 + i));
    }
    const comPlumb = readBone(bones, base + BODY_BONES_PER_FENCER + 1 + bladeSegments);
    const bosBracket = readBone(bones, base + BODY_BONES_PER_FENCER + 2 + bladeSegments);
    const extraGuard = hasExtraGuards ? readBone(bones, perFencer * 2 + team) : null;

    return {
      team,
      facing: team === 0 ? 1 : -1,
      body,
      guard,
      bladeSegments: bladeSegs,
      extraGuard,
      comPlumb,
      bosBracket,
    };
  };

  return [parseOne(0), parseOne(1)];
}

interface DrawItem {
  /** Camera depth (`w`): larger = farther away, drawn first (painter's algorithm). */
  depth: number;
  /** Deterministic tie-breaker when two parts share nearly identical depth. */
  orderBias: number;
  draw: (ctx: CanvasRenderingContext2D) => void;
}

interface TeamPalette {
  jacket: string;
  jacketShade: string;
  jacketStroke: string;
  lame: string;
  lameStroke: string;
  maskShell: string;
  maskMesh: string;
  trim: string;
  glove: string;
  shoe: string;
  guardMetal: string;
  guardHighlight: string;
  grip: string;
}

const PALETTES: [TeamPalette, TeamPalette] = [
  {
    jacket: "#eef4fb",
    jacketShade: "#c8d7e8",
    jacketStroke: "#3b5878",
    lame: "#b8cde3",
    lameStroke: "#4d78a6",
    maskShell: "#23364d",
    maskMesh: "#4e76a3",
    trim: "#38a3ff",
    glove: "#dce7f3",
    shoe: "#28415c",
    guardMetal: "#b8c7d9",
    guardHighlight: "#f4f9ff",
    grip: "#244c78",
  },
  {
    jacket: "#fbf1ee",
    jacketShade: "#e7cfc8",
    jacketStroke: "#7a443b",
    lame: "#e0beb8",
    lameStroke: "#a85649",
    maskShell: "#4a2723",
    maskMesh: "#a35b50",
    trim: "#ff6647",
    glove: "#f3dfd9",
    shoe: "#5a2d27",
    guardMetal: "#d4c3be",
    guardHighlight: "#fff6f2",
    grip: "#7a2c22",
  },
];

/**
 * Modular 2D Canvas renderer for the fencing engine.
 *
 * - Consumes the exact same `viewProj` camera matrix and zero-copy `BoneInstance` buffer as the
 *   3D WebGPU renderer (usable in live play, sandboxes, and Replay Theater).
 * - Divides each fencer into 13 movable body segments + a 2-part weapon (affine-transformed
 *   guard/handle + per-segment affine-transformed elastic blade).
 * - Supports dropping in generated 2D sprites per part via `registerSprite()`.
 */
export const ANATOMY_DEBUG_COLORS: Record<BodyPartId, string> = {
  mask: "#e040fb", // Magenta
  neck: "#ce93d8", // Light Purple
  torso: "#42a5f5", // Blue
  sword_upper_arm: "#ef5350", // Red
  sword_forearm: "#ffa726", // Orange
  off_upper_arm: "#ad1457", // Maroon
  off_forearm: "#ffee58", // Yellow
  front_thigh: "#66bb6a", // Bright Green
  front_shin: "#26c6da", // Cyan
  front_shoe: "#cddc39", // Lime
  rear_thigh: "#2e7d32", // Forest Green
  rear_shin: "#00838f", // Deep Teal
  rear_shoe: "#9e9d24", // Olive
};

export class Canvas2DRenderer {
  private ctx: CanvasRenderingContext2D;
  private width = 1280;
  private height = 720;
  private sprites = new Map<string, SpriteAsset2D>();
  private bodyCanvas: HTMLCanvasElement;
  private bodyCtx: CanvasRenderingContext2D;
  private silhouetteCanvas: HTMLCanvasElement;
  private silhouetteCtx: CanvasRenderingContext2D;
  private tintCanvas: HTMLCanvasElement;
  private tintCtx: CanvasRenderingContext2D;
  public outlineColor = "#0d1118";
  public outlineWidthPx = 4.5;
  public showDiagnostics = false;
  public anatomyDebugMode = false;

  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Could not acquire 2D canvas rendering context.");
    }
    this.ctx = ctx;

    this.bodyCanvas = document.createElement("canvas");
    this.bodyCtx = this.bodyCanvas.getContext("2d")!;
    this.silhouetteCanvas = document.createElement("canvas");
    this.silhouetteCtx = this.silhouetteCanvas.getContext("2d")!;
    this.tintCanvas = document.createElement("canvas");
    this.tintCanvas.width = 256;
    this.tintCanvas.height = 256;
    this.tintCtx = this.tintCanvas.getContext("2d")!;
  }

  /**
   * Loads `fencer_2d_spec.json` and registers all high-res downscaled 2D sprites automatically.
   */
  public async loadSpecAssets(specUrl: string = "/assets/fencer_2d_spec.json"): Promise<void> {
    const resp = await fetch(specUrl);
    if (!resp.ok) return;
    const spec = (await resp.json()) as AssetSpecJson;
    if (spec.style?.outlineColor) this.outlineColor = spec.style.outlineColor;
    if (spec.style?.outlineWidthPx) this.outlineWidthPx = spec.style.outlineWidthPx;

    const loadImg = (url: string): Promise<HTMLImageElement> =>
      new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = url;
      });

    await Promise.all(
      Object.values(spec.parts).map(async (p) => {
        try {
          const img = await loadImg(`/${p.file.replace(/^\/+/, "")}`);
          const w = p.widthPx ?? img.naturalWidth;
          const h = p.heightPx ?? img.naturalHeight;
          const asset: SpriteAsset2D = {
            image: img,
            pivotX: (p.pivotFracX ?? 0.16) * w,
            pivotY: (p.pivotFracY ?? 0.5) * h,
            refLengthPx: w,
            refHalfWidthPx: h * 0.5,
            upright: Boolean(p.upright),
            overlapStartFrac: p.overlapStartFrac ?? 0.18,
            overlapEndFrac: p.overlapEndFrac ?? 0.16,
            widthScale: p.widthScale ?? 1.12,
            widthPx: w,
            heightPx: h,
          };
          this.registerSprite(p.enginePartId, asset);
          if (p.alsoUsedBy) {
            for (const alias of p.alsoUsedBy) {
              this.registerSprite(alias, asset);
            }
          }
        } catch {
          // Keep placeholder fallback for any missing image
        }
      }),
    );
  }

  /**
   * Registers a 2D sprite asset for a body segment or weapon part.
   * Pass `team` (`0` or `1`) for team-specific artwork, or omit for a shared sprite.
   */
  public registerSprite(part: AssetPartId, sprite: SpriteAsset2D, team?: 0 | 1): void {
    const key = team === undefined ? part : `${team}:${part}`;
    this.sprites.set(key, sprite);
  }

  public clearSprite(part: AssetPartId, team?: 0 | 1): void {
    const key = team === undefined ? part : `${team}:${part}`;
    this.sprites.delete(key);
  }

  private getSprite(part: AssetPartId, team: 0 | 1): SpriteAsset2D | undefined {
    return this.sprites.get(`${team}:${part}`) ?? this.sprites.get(part);
  }

  public resize(width: number, height: number): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    if (this.canvas.width !== this.width || this.canvas.height !== this.height) {
      this.canvas.width = this.width;
      this.canvas.height = this.height;
    }
    if (this.bodyCanvas.width !== this.width || this.bodyCanvas.height !== this.height) {
      this.bodyCanvas.width = this.width;
      this.bodyCanvas.height = this.height;
      this.silhouetteCanvas.width = this.width;
      this.silhouetteCanvas.height = this.height;
    }
  }

  public render(
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
    bladeSegments: number,
    weapon: WeaponKind2D,
    markers: ContactMarker[],
  ): void {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;

    // 1. Arena backdrop
    this.drawBackdrop(ctx, w, h);

    // 2. Regulation 14 m metallic piste strip
    this.drawPiste(ctx, viewProj, w, h);

    // 3. Extract fencer rigs
    const rigs = extractFencerRigs(bones, boneCount, bladeSegments);
    if (rigs) {
      // Ground shadows first
      for (const rig of rigs) {
        this.drawGroundShadow(ctx, viewProj, rig, w, h);
      }

      // Sort fencers back-to-front by torso camera depth
      const fencerOrder = [...rigs].sort((a, b) => {
        const da = projectPoint3D(viewProj, a.body.torso.ax, a.body.torso.ay, a.body.torso.az, w, h).w;
        const db = projectPoint3D(viewProj, b.body.torso.ax, b.body.torso.ay, b.body.torso.az, w, h).w;
        return db - da;
      });

      // Render each fencer's unified body onto offscreen canvas -> stamp ONE thick black outer
      // silhouette outline around the whole body (NO internal joint strokes, NO weapon outline!).
      const weaponItems: DrawItem[] = [];
      for (const rig of fencerOrder) {
        this.renderUnifiedFencerBody(ctx, viewProj, rig, weapon, w, h);
        this.collectWeaponItems(weaponItems, viewProj, rig, weapon, w, h);
      }

      // Render weapons (guard+handle, blade segments, and sword_fingers layered over handle)
      // WITHOUT thick black outer body outlines.
      weaponItems.sort((a, b) => {
        const dd = b.depth - a.depth;
        if (Math.abs(dd) > 0.015) return dd;
        return a.orderBias - b.orderBias;
      });
      for (const item of weaponItems) {
        ctx.save();
        item.draw(ctx);
        ctx.restore();
      }
    }

    // 4. Impact / clash / hit bursts
    this.drawMarkers(ctx, viewProj, markers, w, h);
  }

  /**
   * Renders all 13 movable body segments of one fencer into `bodyCanvas`, stamps a single
   * unified thick black silhouette outline around the combined body alpha, and composites
   * the flat-lit body cleanly on top (zero internal seam outlines).
   */
  private renderUnifiedFencerBody(
    mainCtx: CanvasRenderingContext2D,
    viewProj: Float32Array,
    rig: FencerRigBones,
    weapon: WeaponKind2D,
    w: number,
    h: number,
  ): void {
    const bCtx = this.bodyCtx;
    const sCtx = this.silhouetteCtx;
    bCtx.clearRect(0, 0, w, h);

    const bodyItems: DrawItem[] = [];
    this.collectBodyItems(bodyItems, viewProj, rig, weapon, w, h);
    bodyItems.sort((a, b) => {
      const dd = b.depth - a.depth;
      // In side / 3-4 profile views, enforce anatomical orderBias so P2's rear leg/off-arm
      // never pop in front of the torso due to small Z offsets; only let camera depth override
      // in extreme head-on / shoulder-cam angles (> 0.45 m separation).
      if (Math.abs(dd) > 0.45) return dd;
      return a.orderBias - b.orderBias;
    });

    for (const item of bodyItems) {
      bCtx.save();
      item.draw(bCtx);
      bCtx.restore();
    }

    // Build solid dark silhouette from the unified body alpha
    sCtx.clearRect(0, 0, w, h);
    sCtx.globalCompositeOperation = "source-over";
    sCtx.drawImage(this.bodyCanvas, 0, 0);
    sCtx.globalCompositeOperation = "source-in";
    sCtx.fillStyle = this.outlineColor;
    sCtx.fillRect(0, 0, w, h);
    sCtx.globalCompositeOperation = "source-over";

    // Stamp 12 radial offsets for a smooth, crisp thick black contour around the whole body
    const r = Math.max(2.0, this.outlineWidthPx);
    const steps = 12;
    for (let i = 0; i < steps; i++) {
      const ang = (i / steps) * Math.PI * 2;
      mainCtx.drawImage(
        this.silhouetteCanvas,
        Math.round(Math.cos(ang) * r),
        Math.round(Math.sin(ang) * r),
      );
    }

    // Composite the unified body layer cleanly on top
    mainCtx.drawImage(this.bodyCanvas, 0, 0);

    // In anatomy debug mode, draw exact skeletal bone lines & joint pivot crosshairs on top
    if (this.anatomyDebugMode) {
      this.drawAnatomyJointOverlay(mainCtx, viewProj, rig, w, h);
    }
  }

  private tintSpriteForDebug(sprite: SpriteAsset2D, color: string): HTMLCanvasElement {
    const sw = sprite.widthPx ?? 256;
    const sh = sprite.heightPx ?? 256;
    if (this.tintCanvas.width !== sw || this.tintCanvas.height !== sh) {
      this.tintCanvas.width = sw;
      this.tintCanvas.height = sh;
    }
    const tCtx = this.tintCtx;
    tCtx.clearRect(0, 0, sw, sh);
    tCtx.globalCompositeOperation = "source-over";
    tCtx.drawImage(sprite.image, 0, 0, sw, sh);
    tCtx.globalCompositeOperation = "multiply";
    tCtx.fillStyle = color;
    tCtx.fillRect(0, 0, sw, sh);
    tCtx.globalCompositeOperation = "destination-in";
    tCtx.drawImage(sprite.image, 0, 0, sw, sh);
    tCtx.globalCompositeOperation = "source-over";
    return this.tintCanvas;
  }

  private drawAnatomyJointOverlay(
    ctx: CanvasRenderingContext2D,
    viewProj: Float32Array,
    rig: FencerRigBones,
    w: number,
    h: number,
  ): void {
    ctx.save();
    for (const part of BODY_PART_ORDER) {
      const b = rig.body[part];
      const p0 = projectPoint3D(viewProj, b.ax, b.ay, b.az, w, h);
      const p1 = projectPoint3D(viewProj, b.bx, b.by, b.bz, w, h);
      if (!p0.visible || !p1.visible) continue;
      ctx.strokeStyle = "rgba(0, 0, 0, 0.65)";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(p0.sx, p0.sy);
      ctx.lineTo(p1.sx, p1.sy);
      ctx.stroke();

      for (const pt of [p0, p1]) {
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  private drawBackdrop(ctx: CanvasRenderingContext2D, w: number, h: number): void {
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#1c293d");
    grad.addColorStop(0.58, "#293c56");
    grad.addColorStop(1, "#182334");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Subtle arena light beams
    const glow = ctx.createRadialGradient(w * 0.5, h * 0.16, 10, w * 0.5, h * 0.25, w * 0.55);
    glow.addColorStop(0, "rgba(150, 200, 250, 0.16)");
    glow.addColorStop(1, "rgba(150, 200, 250, 0.0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);
  }

  private drawPiste(
    ctx: CanvasRenderingContext2D,
    viewProj: Float32Array,
    w: number,
    h: number,
  ): void {
    const halfW = 0.78;
    const quad = (x0: number, x1: number, z0: number, z1: number, fill: string, stroke?: string) => {
      const p00 = projectPoint3D(viewProj, x0, 0, z0, w, h);
      const p10 = projectPoint3D(viewProj, x1, 0, z0, w, h);
      const p11 = projectPoint3D(viewProj, x1, 0, z1, w, h);
      const p01 = projectPoint3D(viewProj, x0, 0, z1, w, h);
      if (!p00.visible || !p10.visible || !p11.visible || !p01.visible) return;
      ctx.beginPath();
      ctx.moveTo(p00.sx, p00.sy);
      ctx.lineTo(p10.sx, p10.sy);
      ctx.lineTo(p11.sx, p11.sy);
      ctx.lineTo(p01.sx, p01.sy);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    };

    // Outer hall floor apron
    quad(-9.5, 9.5, -2.4, 2.4, "rgba(14, 21, 33, 0.92)");
    // Main metallic 14 m fencing piste (-7m..+7m)
    quad(-7.0, 7.0, -halfW, halfW, "#243144", "rgba(140, 178, 220, 0.45)");
    // Warning zones (last 2 m at each end)
    quad(-7.0, -5.0, -halfW, halfW, "rgba(195, 72, 62, 0.22)");
    quad(5.0, 7.0, -halfW, halfW, "rgba(195, 72, 62, 0.22)");

    // Regulation lines: center (0 m), en-garde (±2 m), warning (±5 m), rear ends (±7 m)
    const lines: Array<{ x: number; color: string; lw: number }> = [
      { x: 0, color: "rgba(235, 244, 255, 0.72)", lw: 2.2 },
      { x: -2.0, color: "rgba(140, 200, 255, 0.65)", lw: 2.0 },
      { x: 2.0, color: "rgba(255, 160, 130, 0.65)", lw: 2.0 },
      { x: -5.0, color: "rgba(255, 110, 95, 0.55)", lw: 1.8 },
      { x: 5.0, color: "rgba(255, 110, 95, 0.55)", lw: 1.8 },
      { x: -7.0, color: "rgba(255, 90, 80, 0.85)", lw: 2.4 },
      { x: 7.0, color: "rgba(255, 90, 80, 0.85)", lw: 2.4 },
    ];
    for (const ln of lines) {
      const a = projectPoint3D(viewProj, ln.x, 0.002, -halfW, w, h);
      const b = projectPoint3D(viewProj, ln.x, 0.002, halfW, w, h);
      if (!a.visible || !b.visible) continue;
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.strokeStyle = ln.color;
      ctx.lineWidth = ln.lw;
      ctx.stroke();
    }
  }

  private drawGroundShadow(
    ctx: CanvasRenderingContext2D,
    viewProj: Float32Array,
    rig: FencerRigBones,
    w: number,
    h: number,
  ): void {
    const cx = (rig.body.front_shoe.ax + rig.body.rear_shoe.ax) * 0.5;
    const cz = (rig.body.front_shoe.az + rig.body.rear_shoe.az) * 0.5;
    const center = projectPoint3D(viewProj, cx, 0.005, cz, w, h);
    if (!center.visible) return;
    const ppm = pixelsPerMeterAt(viewProj, cx, 0.01, cz, w, h);
    const spanX = Math.max(0.42, Math.abs(rig.body.front_shoe.bx - rig.body.rear_shoe.bx) * 0.68);
    ctx.save();
    ctx.fillStyle = "rgba(3, 6, 12, 0.45)";
    ctx.beginPath();
    ctx.ellipse(center.sx, center.sy, spanX * ppm, 0.13 * ppm, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  private collectBodyItems(
    items: DrawItem[],
    viewProj: Float32Array,
    rig: FencerRigBones,
    weapon: WeaponKind2D,
    w: number,
    h: number,
  ): void {
    const pal = PALETTES[rig.team];

    // 13 movable body segments rendered onto the unified fencer body canvas.
    // Facing-aware Z-order:
    //   facing ===  1 (P1, left):  off-arm & rear leg behind torso; front (sword-side) leg & sword arm in front
    //   facing === -1 (P2, right): sword arm & front leg behind torso; rear (back) leg & off-arm in front
    const partBias: Record<BodyPartId, number> =
      rig.facing === 1
        ? {
            off_upper_arm: 1,
            off_forearm: 2,
            rear_thigh: 3,
            rear_shin: 4,
            rear_shoe: 5,
            torso: 6,
            neck: 7,
            mask: 8,
            front_thigh: 9,
            front_shin: 10,
            front_shoe: 11,
            sword_upper_arm: 12,
            sword_forearm: 13,
          }
        : {
            sword_upper_arm: 1,
            sword_forearm: 2,
            front_thigh: 3,
            front_shin: 4,
            front_shoe: 5,
            torso: 6,
            neck: 7,
            mask: 8,
            rear_thigh: 9,
            rear_shin: 10,
            rear_shoe: 11,
            off_upper_arm: 12,
            off_forearm: 13,
          };

    const torsoPelvis = projectPoint3D(
      viewProj,
      rig.body.torso.ax,
      rig.body.torso.ay,
      rig.body.torso.az,
      w,
      h,
    );
    const torsoChest = projectPoint3D(
      viewProj,
      rig.body.torso.bx,
      rig.body.torso.by,
      rig.body.torso.bz,
      w,
      h,
    );

    const frontKneeProj = projectPoint3D(
      viewProj,
      rig.body.front_thigh.bx,
      rig.body.front_thigh.by,
      rig.body.front_thigh.bz,
      w,
      h,
    );
    const rearKneeProj = projectPoint3D(
      viewProj,
      rig.body.rear_thigh.bx,
      rig.body.rear_thigh.by,
      rig.body.rear_thigh.bz,
      w,
      h,
    );
    // Foreshorten P2's back thigh slightly and align its rear knee height with the front knee
    const p2RearKneeAdj =
      rig.facing === -1 && frontKneeProj.visible && rearKneeProj.visible && torsoPelvis.visible
        ? {
            sx: rearKneeProj.sx + (torsoPelvis.sx - rearKneeProj.sx) * 0.14,
            sy: frontKneeProj.sy,
          }
        : null;

    const HIP_TUCK_X = 0.55;
    const HIP_TUCK_Y = 0.35;
    const OFF_SHOULDER_TUCK_X = 0.45;
    const OFF_SHOULDER_TUCK_Y = 0.2;
    const P2_SWORD_SHOULDER_TUCK_X = 0.42;
    const P2_SWORD_SHOULDER_TUCK_Y = 0.15;
    const P1_OFF_ARM_BACK_M = 0.045;
    const P1_OFF_ARM_DOWN_M = 0.035;

    for (const part of BODY_PART_ORDER) {
      // When mask + torso sprites are loaded, their bib/collar overlap bridges the neck seamlessly
      if (part === "neck" && this.getSprite("mask", rig.team) && this.getSprite("torso", rig.team)) {
        continue;
      }
      const bone = rig.body[part];
      const p0 = projectPoint3D(viewProj, bone.ax, bone.ay, bone.az, w, h);
      const p1 = projectPoint3D(viewProj, bone.bx, bone.by, bone.bz, w, h);
      if (!p0.visible || !p1.visible) continue;

      const mx = (bone.ax + bone.bx) * 0.5;
      const my = (bone.ay + bone.by) * 0.5;
      const mz = (bone.az + bone.bz) * 0.5;
      const ppm = pixelsPerMeterAt(viewProj, mx, my, mz, w, h);
      const halfWidthPx = Math.max(2.5, bone.radius * ppm);
      const useLameTorso = weapon === "foil" || weapon === "sabre";
      const useLameArms = weapon === "sabre";
      const useBackTorso =
        part === "torso" &&
        rig.facing === 1 &&
        Boolean(this.getSprite(useLameTorso ? "torso_back_lame" : "torso_back", rig.team) ?? this.getSprite("torso_back", rig.team));
      const useFrontRearShin =
        part === "rear_shin" && rig.facing === -1 && Boolean(this.getSprite("shin_sock_front", rig.team));
      const useFrontRearShoe =
        part === "rear_shoe" && rig.facing === -1 && Boolean(this.getSprite("shoe_front", rig.team));

      let sprite: SpriteAsset2D | undefined;
      if (part === "torso") {
        if (useBackTorso) {
          sprite =
            (useLameTorso ? this.getSprite("torso_back_lame", rig.team) : undefined) ??
            this.getSprite("torso_back", rig.team);
        } else {
          sprite =
            (useLameTorso ? this.getSprite("torso_lame", rig.team) : undefined) ??
            this.getSprite("torso", rig.team);
        }
      } else if (useLameArms && (part === "sword_upper_arm" || part === "off_upper_arm")) {
        sprite = this.getSprite("upper_arm_lame", rig.team) ?? this.getSprite(part, rig.team);
      } else if (useLameArms && part === "sword_forearm") {
        sprite = this.getSprite("forearm_glove_lame", rig.team) ?? this.getSprite(part, rig.team);
      } else if (useLameArms && part === "off_forearm") {
        sprite = this.getSprite("off_forearm_hand_lame", rig.team) ?? this.getSprite(part, rig.team);
      } else if (useFrontRearShin) {
        sprite = this.getSprite("shin_sock_front", rig.team);
      } else if (useFrontRearShoe) {
        sprite = this.getSprite("shoe_front", rig.team);
      } else {
        sprite = this.getSprite(part, rig.team);
      }

      // Pull proximal hip/shoulder anchors cleanly into the torso and nudge P1's off-arm back & down
      let sx0 = p0.sx;
      let sy0 = p0.sy;
      let sx1 = p1.sx;
      let sy1 = p1.sy;
      if ((part === "front_thigh" || part === "rear_thigh") && torsoPelvis.visible) {
        sx0 = p0.sx + (torsoPelvis.sx - p0.sx) * HIP_TUCK_X;
        sy0 = p0.sy + (torsoPelvis.sy - p0.sy) * HIP_TUCK_Y;
        if (part === "rear_thigh" && p2RearKneeAdj) {
          sx1 = p2RearKneeAdj.sx;
          sy1 = p2RearKneeAdj.sy;
        }
      } else if (part === "rear_shin" && p2RearKneeAdj) {
        sx0 = p2RearKneeAdj.sx;
        sy0 = p2RearKneeAdj.sy;
      } else if (part === "off_upper_arm" && torsoChest.visible) {
        sx0 = p0.sx + (torsoChest.sx - p0.sx) * OFF_SHOULDER_TUCK_X;
        sy0 = p0.sy + (torsoChest.sy - p0.sy) * OFF_SHOULDER_TUCK_Y;
        if (rig.facing === 1) {
          const dx = -ppm * P1_OFF_ARM_BACK_M;
          const dy = ppm * P1_OFF_ARM_DOWN_M;
          sx0 += dx;
          sy0 += dy;
          sx1 += dx;
          sy1 += dy;
        }
      } else if (part === "off_forearm" && rig.facing === 1) {
        const dx = -ppm * P1_OFF_ARM_BACK_M;
        const dy = ppm * P1_OFF_ARM_DOWN_M;
        sx0 += dx;
        sy0 += dy;
        sx1 += dx;
        sy1 += dy;
      } else if (part === "sword_upper_arm" && rig.facing === -1 && torsoChest.visible) {
        sx0 = p0.sx + (torsoChest.sx - p0.sx) * P2_SWORD_SHOULDER_TUCK_X;
        sy0 = p0.sy + (torsoChest.sy - p0.sy) * P2_SWORD_SHOULDER_TUCK_Y;
      }

      // Keep both feet the exact same visual size (normalize foreshortened/projected shoe length to 0.21 m)
      if (part === "rear_shoe" || part === "front_shoe") {
        const targetShoePx = ppm * 0.21;
        const rawDx = sx1 - sx0;
        const rawDy = sy1 - sy0;
        const rawLen = Math.hypot(rawDx, rawDy);
        if (rawLen < ppm * 0.14) {
          sx1 = sx0 + rig.facing * targetShoePx;
          sy1 = sy0 + ppm * 0.014;
        } else {
          const scale = targetShoePx / rawLen;
          sx1 = sx0 + rawDx * scale;
          sy1 = sy0 + rawDy * scale;
        }
      }

      const { affine: rigidAffine, lengthPx } = computePixelRigidAffine2D(
        sx0,
        sy0,
        sx1,
        sy1,
        rig.facing,
      );
      const { affine: uprightBaseAffine } = computePixelRigidAffine2D(sx0, sy0, sx1, sy1, 1);

      items.push({
        depth: (p0.w + p1.w) * 0.5,
        orderBias: partBias[part],
        draw: (ctx) => {
          if (sprite) {
            const drawSprite = this.anatomyDebugMode
              ? { ...sprite, image: this.tintSpriteForDebug(sprite, ANATOMY_DEBUG_COLORS[part]) }
              : sprite;
            if (drawSprite.upright) {
              // torso_back sprite is already oriented for P1 facing right (+X), so draw unflipped (1)
              const uprightFacing: 1 | -1 = useBackTorso ? 1 : rig.facing;
              this.drawUprightSprite(ctx, drawSprite, uprightBaseAffine, lengthPx, halfWidthPx, uprightFacing);
              // Seamless fencing jacket hem + shoulder socket & neck collar bridges over torso
              if (part === "torso") {
                const chestP = p1;
                const pelvP = p0;
                const maskBase = projectPoint3D(
                  viewProj,
                  rig.body.mask.ax,
                  rig.body.mask.ay,
                  rig.body.mask.az,
                  w,
                  h,
                );
                const shSwRaw = projectPoint3D(
                  viewProj,
                  rig.body.sword_upper_arm.ax,
                  rig.body.sword_upper_arm.ay,
                  rig.body.sword_upper_arm.az,
                  w,
                  h,
                );
                const shSw: ProjectedPoint2D =
                  rig.facing === -1
                    ? {
                        ...shSwRaw,
                        sx: shSwRaw.sx + (chestP.sx - shSwRaw.sx) * P2_SWORD_SHOULDER_TUCK_X,
                        sy: shSwRaw.sy + (chestP.sy - shSwRaw.sy) * P2_SWORD_SHOULDER_TUCK_Y,
                      }
                    : shSwRaw;
                const shOffRaw = projectPoint3D(
                  viewProj,
                  rig.body.off_upper_arm.ax,
                  rig.body.off_upper_arm.ay,
                  rig.body.off_upper_arm.az,
                  w,
                  h,
                );
                const shOff: ProjectedPoint2D = {
                  ...shOffRaw,
                  sx:
                    shOffRaw.sx +
                    (chestP.sx - shOffRaw.sx) * OFF_SHOULDER_TUCK_X +
                    (rig.facing === 1 ? -ppm * P1_OFF_ARM_BACK_M : 0),
                  sy:
                    shOffRaw.sy +
                    (chestP.sy - shOffRaw.sy) * OFF_SHOULDER_TUCK_Y +
                    (rig.facing === 1 ? ppm * P1_OFF_ARM_DOWN_M : 0),
                };
                const hipFRaw = projectPoint3D(
                  viewProj,
                  rig.body.front_thigh.ax,
                  rig.body.front_thigh.ay,
                  rig.body.front_thigh.az,
                  w,
                  h,
                );
                const hipF: ProjectedPoint2D = {
                  ...hipFRaw,
                  sx: hipFRaw.sx + (pelvP.sx - hipFRaw.sx) * HIP_TUCK_X,
                  sy: hipFRaw.sy + (pelvP.sy - hipFRaw.sy) * HIP_TUCK_Y,
                };
                const hipRRaw = projectPoint3D(
                  viewProj,
                  rig.body.rear_thigh.ax,
                  rig.body.rear_thigh.ay,
                  rig.body.rear_thigh.az,
                  w,
                  h,
                );
                const hipR: ProjectedPoint2D = {
                  ...hipRRaw,
                  sx: hipRRaw.sx + (pelvP.sx - hipRRaw.sx) * HIP_TUCK_X,
                  sy: hipRRaw.sy + (pelvP.sy - hipRRaw.sy) * HIP_TUCK_Y,
                };
                ctx.fillStyle = this.anatomyDebugMode
                  ? ANATOMY_DEBUG_COLORS.torso
                  : useLameTorso
                    ? "#bdc8d6"
                    : "#f4f7fb";
                // Back-of-neck collar bridge (stays white collar even with lamé!)
                if (maskBase.visible) {
                  ctx.save();
                  if (!this.anatomyDebugMode) ctx.fillStyle = "#f4f7fb";
                  ctx.beginPath();
                  ctx.moveTo(chestP.sx - ppm * 0.055, chestP.sy + ppm * 0.02);
                  ctx.lineTo(chestP.sx + ppm * 0.055, chestP.sy + ppm * 0.02);
                  ctx.lineTo(maskBase.sx + ppm * 0.045, maskBase.sy - ppm * 0.02);
                  ctx.lineTo(maskBase.sx - ppm * 0.045, maskBase.sy - ppm * 0.02);
                  ctx.closePath();
                  ctx.fill();
                  ctx.restore();
                }
                // Smooth sloped trapezius-to-deltoid bridges (curved human shoulder, zero boxy corners)
                const drawCurvedShoulderBridge = (sh: ProjectedPoint2D) => {
                  const deltoidR = ppm * 0.04;
                  const topY = maskBase.visible
                    ? chestP.sy + (maskBase.sy - chestP.sy) * 0.35
                    : chestP.sy - ppm * 0.02;
                  const dirX = sh.sx >= chestP.sx ? 1 : -1;
                  const midX = chestP.sx + (sh.sx - chestP.sx) * 0.55;
                  const midTopY = topY + (sh.sy - deltoidR - topY) * 0.58;
                  ctx.beginPath();
                  ctx.moveTo(chestP.sx, topY);
                  ctx.quadraticCurveTo(midX, midTopY, sh.sx, sh.sy - deltoidR);
                  // Rounded outer deltoid cap concentric with shoulder pivot
                  if (dirX > 0) {
                    ctx.arc(sh.sx, sh.sy, deltoidR, -Math.PI * 0.5, Math.PI * 0.5, false);
                  } else {
                    ctx.arc(sh.sx, sh.sy, deltoidR, -Math.PI * 0.5, Math.PI * 0.5, true);
                  }
                  ctx.quadraticCurveTo(midX, sh.sy + deltoidR * 1.15, chestP.sx, chestP.sy + ppm * 0.08);
                  ctx.closePath();
                  ctx.fill();
                };
                if (shSw.visible) drawCurvedShoulderBridge(shSw);
                if (shOff.visible) drawCurvedShoulderBridge(shOff);
                // Tapered Olympic fencing jacket hem flowing naturally into spread lunge legs
                if (hipF.visible && hipR.visible) {
                  ctx.beginPath();
                  ctx.moveTo(pelvP.sx - ppm * 0.082, pelvP.sy - ppm * 0.07);
                  ctx.lineTo(pelvP.sx + ppm * 0.082, pelvP.sy - ppm * 0.07);
                  ctx.lineTo(hipF.sx + rig.facing * ppm * 0.012, hipF.sy + ppm * 0.02);
                  ctx.lineTo(pelvP.sx, pelvP.sy + ppm * 0.055);
                  ctx.lineTo(hipR.sx - rig.facing * ppm * 0.012, hipR.sy + ppm * 0.02);
                  ctx.closePath();
                  ctx.fill();
                }
              }
            } else if (useFrontRearShoe) {
              // Grounded upright 3/4-front foreshortened shoe anchored at the rear ankle opening,
              // sized to match the front shoe's visual scale on the piste.
              const aspect = (drawSprite.heightPx ?? 231) / Math.max(1, drawSprite.widthPx ?? 256);
              const drawW = ppm * 0.16;
              const drawH = drawW * aspect;
              const pivX = (drawSprite.pivotX / Math.max(1, drawSprite.widthPx ?? 256)) * drawW;
              const pivY = (drawSprite.pivotY / Math.max(1, drawSprite.heightPx ?? 231)) * drawH;
              ctx.drawImage(drawSprite.image, sx0 - pivX, sy0 - pivY, drawW, drawH);
            } else {
              this.drawHorizontalLimbSprite(
                ctx,
                drawSprite,
                rigidAffine,
                lengthPx,
                halfWidthPx,
                part === "front_shoe" || part === "rear_shoe",
              );
            }
          } else {
            this.drawPlaceholderBodyPart(ctx, part, rigidAffine, lengthPx, halfWidthPx, pal, weapon);
          }
        },
      });
    }
  }

  private collectWeaponItems(
    items: DrawItem[],
    viewProj: Float32Array,
    rig: FencerRigBones,
    weapon: WeaponKind2D,
    w: number,
    h: number,
  ): void {
    const pal = PALETTES[rig.team];

    // 1. Weapon Part 1 — Guard & Handle (own 2D affine transform based on blade angle, NO body outline)
    const gStart = projectPoint3D(viewProj, rig.guard.ax, rig.guard.ay, rig.guard.az, w, h);
    const bladeRootTarget = rig.bladeSegments[0] ?? rig.guard;
    const gDirPt = projectPoint3D(
      viewProj,
      bladeRootTarget.bx,
      bladeRootTarget.by,
      bladeRootTarget.bz,
      w,
      h,
    );
    if (gStart.visible && gDirPt.visible) {
      const ppm = pixelsPerMeterAt(viewProj, rig.guard.ax, rig.guard.ay, rig.guard.az, w, h);
      const dir3d = {
        x: bladeRootTarget.bx - rig.guard.ax,
        y: bladeRootTarget.by - rig.guard.ay,
        z: bladeRootTarget.bz - rig.guard.az,
      };
      const { affine } = computeGuardHandleAffine2D(gStart, gDirPt, dir3d, ppm, rig.facing);
      const guardPartId: WeaponPartId =
        weapon === "epee"
          ? "guard_handle_epee"
          : weapon === "foil"
            ? "guard_handle_foil"
            : "guard_handle_sabre";
      const sprite = this.getSprite(guardPartId, rig.team);

      const guardSplitFrac = weapon === "sabre" ? 0.76 : 0.5;
      const targetLenM = weapon === "epee" ? 0.22 : weapon === "sabre" ? 0.21 : 0.2;
      const targetHalfWM = weapon === "epee" ? 0.092 : weapon === "sabre" ? 0.084 : 0.074;

      const drawGuardSlice = (ctx: CanvasRenderingContext2D, slice: "full" | "handle" | "bell") => {
        if (!sprite) {
          if (slice !== "bell") {
            this.drawPlaceholderGuardAndHandle(ctx, affine, weapon, pal);
          }
          return;
        }
        ctx.transform(affine.a, affine.b, affine.c, affine.d, affine.tx, affine.ty);
        const sx = targetLenM / Math.max(1, sprite.refLengthPx);
        const sy = targetHalfWM / Math.max(1, sprite.refHalfWidthPx);
        ctx.scale(sx, sy);
        const imgW = sprite.widthPx ?? sprite.refLengthPx;
        const imgH = sprite.heightPx ?? sprite.refHalfWidthPx * 2;
        const splitX = Math.round(imgW * guardSplitFrac);
        if (slice === "handle") {
          ctx.drawImage(sprite.image, 0, 0, splitX, imgH, -sprite.pivotX, -sprite.pivotY, splitX, imgH);
        } else if (slice === "bell") {
          ctx.drawImage(
            sprite.image,
            splitX,
            0,
            imgW - splitX,
            imgH,
            -sprite.pivotX + splitX,
            -sprite.pivotY,
            imgW - splitX,
            imgH,
          );
        } else {
          ctx.drawImage(sprite.image, -sprite.pivotX, -sprite.pivotY);
        }
      };

      // 1. Weapon Guard ONLY (handle and separate sword_fingers omitted so the gloved hand grips cleanly inside/behind the guard;
      //    Sabre renders its full bell + curved knuckle-bow sprite, while Épée/Foil slice off the handle to keep the bell cup.)
      items.push({
        depth: gStart.w - 0.017,
        orderBias: 14.8,
        draw: (ctx) => drawGuardSlice(ctx, weapon === "sabre" ? "full" : "bell"),
      });
    }

    // 2. Weapon Part 2 — Elastic Blade Segments (per-segment 2D affine transforms for 3D motion)
    const bladeSprite = this.getSprite("blade_segment", rig.team);
    const totalSegs = rig.bladeSegments.length;
    for (let i = 0; i < totalSegs; i++) {
      const seg = rig.bladeSegments[i];
      const p0 = projectPoint3D(viewProj, seg.ax, seg.ay, seg.az, w, h);
      const p1 = projectPoint3D(viewProj, seg.bx, seg.by, seg.bz, w, h);
      if (!p0.visible || !p1.visible) continue;

      const mx = (seg.ax + seg.bx) * 0.5;
      const my = (seg.ay + seg.by) * 0.5;
      const mz = (seg.az + seg.bz) * 0.5;
      const ppm = pixelsPerMeterAt(viewProj, mx, my, mz, w, h);
      const { affine: bladeUnitAffine, lengthPx, halfWidthPx } = computeBladeSegmentAffine2D(
        p0,
        p1,
        seg.radius,
        ppm,
      );
      const { affine: bladeRigidAffine } = computePixelRigidAffine2D(p0.sx, p0.sy, p1.sx, p1.sy, 1);
      const isTip = i === totalSegs - 1;
      const depthShade = Math.max(-1, Math.min(1, mz / 0.65));

      items.push({
        depth: (p0.w + p1.w) * 0.5 - 0.02,
        orderBias: 15 + i * 0.05,
        draw: (ctx) => {
          if (bladeSprite) {
            this.drawSpriteWithAffine(ctx, bladeSprite, bladeUnitAffine, lengthPx, halfWidthPx);
          } else {
            this.drawPlaceholderBladeSegment(
              ctx,
              bladeRigidAffine,
              lengthPx,
              halfWidthPx,
              depthShade,
              isTip,
              weapon,
              pal,
            );
          }
        },
      });
    }
  }

  private drawHorizontalLimbSprite(
    ctx: CanvasRenderingContext2D,
    sprite: SpriteAsset2D,
    rigidAffine: Affine2D,
    lengthPx: number,
    halfWidthPx: number,
    preserveAspectFloor = false,
  ): void {
    ctx.save();
    ctx.transform(rigidAffine.a, rigidAffine.b, rigidAffine.c, rigidAffine.d, rigidAffine.tx, rigidAffine.ty);
    const L = Math.max(4, lengthPx);
    const ovStart = L * (sprite.overlapStartFrac ?? 0.14);
    const ovEnd = L * (sprite.overlapEndFrac ?? 0.12);
    const drawLen = L + ovStart + ovEnd;
    const aspect = (sprite.heightPx ?? 64) / Math.max(1, sprite.widthPx ?? 256);
    const baseH = halfWidthPx * 2.0 * (sprite.widthScale ?? 1.12);
    const targetH = preserveAspectFloor ? Math.max(baseH, drawLen * aspect * 0.88) : baseH;
    ctx.drawImage(sprite.image, -ovStart, -targetH * 0.5, drawLen, targetH);
    ctx.restore();
  }

  private drawUprightSprite(
    ctx: CanvasRenderingContext2D,
    sprite: SpriteAsset2D,
    uprightBaseAffine: Affine2D,
    lengthPx: number,
    halfWidthPx: number,
    facing: 1 | -1,
  ): void {
    ctx.save();
    ctx.transform(
      uprightBaseAffine.a,
      uprightBaseAffine.b,
      uprightBaseAffine.c,
      uprightBaseAffine.d,
      uprightBaseAffine.tx,
      uprightBaseAffine.ty,
    );
    // Rotate +90° so local -Y points along bone (pelvis->chest / neck->crown) and +X faces right
    ctx.rotate(Math.PI * 0.5);
    ctx.scale(facing, 1);

    const L = Math.max(4, lengthPx);
    const ovStart = L * (sprite.overlapStartFrac ?? 0.2);
    const ovEnd = L * (sprite.overlapEndFrac ?? 0.12);
    const drawH = L + ovStart + ovEnd;
    const aspect = (sprite.widthPx ?? 134) / Math.max(1, sprite.heightPx ?? 256);
    const drawW = Math.max(halfWidthPx * 2.0 * (sprite.widthScale ?? 1.18), drawH * aspect);
    ctx.drawImage(sprite.image, -drawW * 0.5, -(L + ovEnd), drawW, drawH);
    ctx.restore();
  }

  private drawSpriteWithAffine(
    ctx: CanvasRenderingContext2D,
    sprite: SpriteAsset2D,
    affine: Affine2D,
    lengthPx: number,
    halfWidthPx: number,
  ): void {
    ctx.transform(affine.a, affine.b, affine.c, affine.d, affine.tx, affine.ty);
    // Local affine already maps x in [0, 1] -> lengthPx and y in [-1, 1] -> halfWidthPx
    const invLen = 1 / Math.max(1, sprite.refLengthPx);
    const invHalfW = 1 / Math.max(1, sprite.refHalfWidthPx);
    const lenRatio = lengthPx > 1e-3 ? 1 : 0.001;
    const wRatio = halfWidthPx > 1e-3 ? 1 : 0.001;
    ctx.scale(invLen * lenRatio, invHalfW * wRatio);
    ctx.drawImage(sprite.image, -sprite.pivotX, -sprite.pivotY);
  }

  private drawPlaceholderBodyPart(
    ctx: CanvasRenderingContext2D,
    part: BodyPartId,
    affine: Affine2D,
    lengthPx: number,
    r: number,
    pal: TeamPalette,
    weapon: WeaponKind2D,
  ): void {
    // Uniform pixel-space transform: x in [0, lengthPx] along bone, y in [-r, +r] perpendicular
    ctx.transform(affine.a, affine.b, affine.c, affine.d, affine.tx, affine.ty);

    const hasLameTorso = weapon === "foil" || weapon === "sabre";
    const hasLameArm = weapon === "sabre";
    const L = Math.max(2, lengthPx);

    switch (part) {
      case "torso": {
        // Matches 3D wireframe torso prism: waist half-width = 1.08*r, shoulder flares +20% to 1.30*r
        const rWaist = r * 1.02;
        const rChest = r * 1.24;
        ctx.beginPath();
        ctx.moveTo(0, -rWaist);
        ctx.lineTo(L, -rChest);
        ctx.quadraticCurveTo(L + r * 0.25, 0, L, rChest);
        ctx.lineTo(0, rWaist);
        ctx.quadraticCurveTo(-r * 0.35, 0, 0, -rWaist);
        ctx.closePath();
        ctx.fillStyle = hasLameTorso ? pal.lame : pal.jacket;
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = hasLameTorso ? pal.lameStroke : pal.jacketStroke;
        ctx.stroke();

        // Team accent stripe along the front side of the jacket
        ctx.beginPath();
        ctx.moveTo(L * 0.12, -rWaist * 0.82);
        ctx.lineTo(L * 0.92, -rChest * 0.84);
        ctx.lineTo(L * 0.92, -rChest * 0.56);
        ctx.lineTo(L * 0.12, -rWaist * 0.54);
        ctx.closePath();
        ctx.fillStyle = pal.trim;
        ctx.fill();
        break;
      }
      case "neck": {
        // Mask bib / padded collar
        ctx.beginPath();
        ctx.moveTo(-r * 0.2, -r * 1.15);
        ctx.lineTo(L + r * 0.15, -r * 0.85);
        ctx.lineTo(L + r * 0.15, r * 0.85);
        ctx.lineTo(-r * 0.2, r * 1.15);
        ctx.closePath();
        ctx.fillStyle = weapon === "sabre" ? pal.lame : pal.jacketShade;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = pal.jacketStroke;
        ctx.stroke();
        break;
      }
      case "mask": {
        // Fencing mask oval matching exact head_top - neck height and 0.095 m radius
        const rx = Math.max(r * 0.85, L * 0.56);
        const ry = r * 1.02;
        ctx.beginPath();
        ctx.ellipse(L * 0.52, 0, rx, ry, 0, 0, Math.PI * 2);
        ctx.fillStyle = pal.maskShell;
        ctx.fill();
        ctx.lineWidth = 2.0;
        ctx.strokeStyle = weapon === "sabre" ? pal.guardHighlight : pal.trim;
        ctx.stroke();

        // Front visor mesh facing the opponent
        ctx.beginPath();
        ctx.ellipse(L * 0.54, ry * 0.22, rx * 0.68, ry * 0.62, 0, 0, Math.PI * 2);
        ctx.fillStyle = pal.maskMesh;
        ctx.fill();
        break;
      }
      case "front_shoe":
      case "rear_shoe": {
        // Grounded fencing shoe capsule from ankle (0) to toe (L)
        ctx.beginPath();
        ctx.moveTo(-r * 0.55, -r * 0.85);
        ctx.lineTo(L * 0.85, -r * 0.72);
        ctx.arc(L * 0.85, 0, r * 0.72, -Math.PI * 0.5, Math.PI * 0.5);
        ctx.lineTo(-r * 0.55, r * 0.85);
        ctx.arc(-r * 0.55, 0, r * 0.85, Math.PI * 0.5, -Math.PI * 0.5);
        ctx.closePath();
        ctx.fillStyle = pal.shoe;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = pal.trim;
        ctx.stroke();
        break;
      }
      case "sword_forearm": {
        this.drawTaperedLimb(ctx, L, r * 1.02, r * 0.85, hasLameArm ? pal.lame : pal.jacket, pal.jacketStroke);
        // Padded gauntlet cuff at wrist (x = L)
        ctx.beginPath();
        ctx.ellipse(L * 0.92, 0, r * 1.25, r * 1.08, 0, 0, Math.PI * 2);
        ctx.fillStyle = pal.glove;
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = pal.trim;
        ctx.stroke();
        break;
      }
      case "sword_upper_arm": {
        this.drawTaperedLimb(ctx, L, r * 1.08, r * 0.92, hasLameArm ? pal.lame : pal.jacket, pal.jacketStroke);
        break;
      }
      case "off_upper_arm":
      case "off_forearm": {
        this.drawTaperedLimb(ctx, L, r * 1.0, r * 0.82, pal.jacketShade, pal.jacketStroke);
        if (part === "off_forearm") {
          ctx.beginPath();
          ctx.arc(L, 0, r * 0.95, 0, Math.PI * 2);
          ctx.fillStyle = pal.glove;
          ctx.fill();
        }
        break;
      }
      case "front_thigh":
      case "rear_thigh": {
        this.drawTaperedLimb(ctx, L, r * 1.08, r * 0.82, pal.jacket, pal.jacketStroke);
        break;
      }
      case "front_shin":
      case "rear_shin": {
        this.drawTaperedLimb(ctx, L, r * 0.95, r * 0.72, pal.jacketShade, pal.jacketStroke);
        break;
      }
    }
  }

  private drawTaperedLimb(
    ctx: CanvasRenderingContext2D,
    lengthPx: number,
    rStart: number,
    rEnd: number,
    fill: string,
    stroke: string,
  ): void {
    // True anatomical capsule in uniform pixel space (round joints at 0 and lengthPx)
    ctx.beginPath();
    ctx.moveTo(0, -rStart);
    ctx.lineTo(lengthPx, -rEnd);
    ctx.arc(lengthPx, 0, rEnd, -Math.PI * 0.5, Math.PI * 0.5);
    ctx.lineTo(0, rStart);
    ctx.arc(0, 0, rStart, Math.PI * 0.5, -Math.PI * 0.5);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }

  private drawPlaceholderGuardAndHandle(
    ctx: CanvasRenderingContext2D,
    affine: Affine2D,
    weapon: WeaponKind2D,
    pal: TeamPalette,
  ): void {
    ctx.transform(affine.a, affine.b, affine.c, affine.d, affine.tx, affine.ty);

    // Local coordinates are in meters around wrist origin `(0, 0)` with blade pointing along `+X`
    // 1. Grip / handle behind the guard (`x in [-0.15, 0.0]`)
    ctx.beginPath();
    ctx.moveTo(-0.155, -0.014);
    ctx.lineTo(0.0, -0.017);
    ctx.lineTo(0.0, 0.017);
    ctx.lineTo(-0.155, 0.012);
    ctx.closePath();
    ctx.fillStyle = pal.grip;
    ctx.fill();
    ctx.lineWidth = 0.005;
    ctx.strokeStyle = pal.guardMetal;
    ctx.stroke();

    // Pommel cap
    ctx.beginPath();
    ctx.arc(-0.155, 0, 0.016, 0, Math.PI * 2);
    ctx.fillStyle = pal.guardMetal;
    ctx.fill();

    // 2. Weapon-specific bell guard (+ knuckle-bow for Sabre)
    if (weapon === "epee") {
      // Larger flared Épée bell guard (0.086 m rim radius)
      ctx.beginPath();
      ctx.ellipse(0.012, 0.0, 0.038, 0.086, 0, -Math.PI * 0.5, Math.PI * 0.5);
      ctx.lineTo(-0.012, 0.086);
      ctx.lineTo(-0.012, -0.086);
      ctx.closePath();
      ctx.fillStyle = pal.guardMetal;
      ctx.fill();
      ctx.lineWidth = 0.006;
      ctx.strokeStyle = pal.guardHighlight;
      ctx.stroke();
    } else if (weapon === "foil") {
      // Compact Foil bell guard (0.068 m radius)
      ctx.beginPath();
      ctx.ellipse(0.010, 0.0, 0.028, 0.068, 0, -Math.PI * 0.5, Math.PI * 0.5);
      ctx.lineTo(-0.008, 0.068);
      ctx.lineTo(-0.008, -0.068);
      ctx.closePath();
      ctx.fillStyle = pal.guardMetal;
      ctx.fill();
      ctx.lineWidth = 0.005;
      ctx.strokeStyle = pal.guardHighlight;
      ctx.stroke();
    } else {
      // Sabre guard: front shell + swept curved knuckle-bow finger guard looping to pommel
      ctx.beginPath();
      ctx.ellipse(0.010, 0.0, 0.030, 0.068, 0, -Math.PI * 0.5, Math.PI * 0.5);
      ctx.lineTo(-0.008, 0.068);
      ctx.lineTo(-0.008, -0.068);
      ctx.closePath();
      ctx.fillStyle = pal.guardMetal;
      ctx.fill();
      ctx.lineWidth = 0.005;
      ctx.strokeStyle = pal.guardHighlight;
      ctx.stroke();

      // Swept knuckle-bow arching over the fingers to the pommel
      ctx.beginPath();
      ctx.moveTo(0.018, 0.062);
      ctx.quadraticCurveTo(-0.075, 0.088, -0.155, 0.014);
      ctx.lineWidth = 0.013;
      ctx.lineCap = "round";
      ctx.strokeStyle = pal.guardHighlight;
      ctx.stroke();
      ctx.lineWidth = 0.007;
      ctx.strokeStyle = pal.guardMetal;
      ctx.stroke();
    }
  }

  private drawPlaceholderBladeSegment(
    ctx: CanvasRenderingContext2D,
    affine: Affine2D,
    lengthPx: number,
    halfWidthPx: number,
    depthShade: number,
    isTip: boolean,
    weapon: WeaponKind2D,
    pal: TeamPalette,
  ): void {
    ctx.transform(affine.a, affine.b, affine.c, affine.d, affine.tx, affine.ty);

    const L = Math.max(0.5, lengthPx);
    const hw0 = halfWidthPx;
    const hw1 = halfWidthPx * 0.85;

    // Subtle 3D depth luminance shift so out-of-plane blade motion reads clearly in 2D
    const lum = Math.round(205 + depthShade * 38);
    const blue = Math.min(255, lum + 18);
    const bladeFill = `rgb(${lum}, ${Math.min(255, lum + 8)}, ${blue})`;
    const edgeHi = `rgba(255, 255, 255, ${(0.55 + 0.3 * depthShade).toFixed(2)})`;

    ctx.beginPath();
    ctx.moveTo(-0.5, -hw0);
    ctx.lineTo(L + 0.5, -hw1);
    ctx.lineTo(L + 0.5, hw1);
    ctx.lineTo(-0.5, hw0);
    ctx.closePath();
    ctx.fillStyle = bladeFill;
    ctx.fill();

    // Specular edge sheen (top half of blade)
    ctx.beginPath();
    ctx.moveTo(0, -hw0 * 0.45);
    ctx.lineTo(L, -hw1 * 0.38);
    ctx.lineTo(L, hw1 * 0.08);
    ctx.lineTo(0, hw0 * 0.08);
    ctx.closePath();
    ctx.fillStyle = edgeHi;
    ctx.fill();

    // Crisp tip accent dot in uniform pixel space (no elongation!)
    if (isTip) {
      ctx.beginPath();
      ctx.arc(L, 0, Math.max(2.2, hw1 * (weapon === "sabre" ? 1.25 : 1.55)), 0, Math.PI * 2);
      ctx.fillStyle = pal.trim;
      ctx.fill();
    }
  }

  private drawMarkers(
    ctx: CanvasRenderingContext2D,
    viewProj: Float32Array,
    markers: ContactMarker[],
    w: number,
    h: number,
  ): void {
    for (const m of markers) {
      const p = projectPoint3D(viewProj, m.x, m.y, m.z, w, h);
      if (!p.visible) continue;
      const isHit = m.kind === "Tip Hit";
      const isGuard = m.kind === "Guard Block" || m.kind === "Blade Beat";
      const color = isHit
        ? `rgba(255, 85, 65, ${m.alpha.toFixed(2)})`
        : isGuard
          ? `rgba(255, 215, 90, ${m.alpha.toFixed(2)})`
          : `rgba(120, 225, 255, ${m.alpha.toFixed(2)})`;
      const radius = (isHit ? 26 : 16) * (1.35 - 0.55 * m.alpha);

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = isHit ? 3.2 : 2.0;
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, radius, 0, Math.PI * 2);
      ctx.stroke();

      // Spark rays
      const rays = isHit ? 8 : 5;
      for (let i = 0; i < rays; i++) {
        const a = (i / rays) * Math.PI * 2 + (1 - m.alpha) * 0.6;
        ctx.beginPath();
        ctx.moveTo(p.sx + Math.cos(a) * radius * 0.55, p.sy + Math.sin(a) * radius * 0.55);
        ctx.lineTo(p.sx + Math.cos(a) * radius * 1.35, p.sy + Math.sin(a) * radius * 1.35);
        ctx.stroke();
      }
      ctx.restore();
    }
  }
}
