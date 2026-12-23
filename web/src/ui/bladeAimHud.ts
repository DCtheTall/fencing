/**
 * Lower-Left Blade Orientation & On-Target Silhouette Reticle HUD.
 *
 * Projects the opponent's live 3D on-target geometry (torso prism, head, limbs — weapon-aware)
 * and P1's actual 3D blade orientation (`tip - guard`) into the same `(yaw, pitch)` angular
 * circle map centered on P1's sword hand, building real aiming intuition.
 */

import type { HudSnapshot } from "./formSandbox";

const MAX_ANGLE_DEG = 48; // Circle rim represents ±48° from straight-ahead (+X)
const CANVAS_CSS_SIZE = 152;

interface Pt2 {
  x: number;
  y: number;
}

function projectToMap(
  gx: number,
  gy: number,
  gz: number,
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  radius: number,
): Pt2 {
  const dx = Math.max(0.22, px - gx);
  const dy = py - gy;
  const dz = pz - gz;
  const yawDeg = (Math.atan2(dz, dx) * 180) / Math.PI;
  const pitchDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
  return {
    x: cx + (yawDeg / MAX_ANGLE_DEG) * radius,
    y: cy - (pitchDeg / MAX_ANGLE_DEG) * radius,
  };
}

/** 2D Monotone Chain convex hull for projecting P2's 8 torso vertices into a clean silhouette. */
function convexHull(pts: Pt2[]): Pt2[] {
  if (pts.length <= 3) return pts;
  const sorted = [...pts].sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  const cross = (o: Pt2, a: Pt2, b: Pt2) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: Pt2[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Pt2[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

function pointInPoly(px: number, py: number, poly: Pt2[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function distToSegment(px: number, py: number, a: Pt2, b: Pt2): number {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-6) return Math.hypot(px - a.x, py - a.y);
  const t = Math.max(0, Math.min(1, ((px - a.x) * vx + (py - a.y) * vy) / lenSq));
  return Math.hypot(px - (a.x + t * vx), py - (a.y + t * vy));
}

export class BladeAimHud {
  private readonly root: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly badgeEl: HTMLElement;
  private readonly readoutEl: HTMLElement;
  private readonly staminaPctEl: HTMLElement;
  private readonly staminaFillEl: HTMLElement;
  private visible = false;
  private prevOnTarget = false;
  private lastOnTargetPulseAt = 0;

  /** Fires on off-target -> on-target transition (debounced) for subtle haptic lock feedback. */
  public onTargetLock?: () => void;

  constructor(container: HTMLElement) {
    this.root = document.createElement("div");
    this.root.id = "blade-aim-hud";
    this.root.className = "blade-aim-hud hidden";
    this.root.innerHTML = `
      <div class="blade-aim-head">
        <span class="blade-aim-title">BLADE AIM</span>
        <span class="blade-aim-badge" id="blade-aim-badge">OFF</span>
      </div>
      <canvas id="blade-aim-canvas" width="${CANVAS_CSS_SIZE * 2}" height="${CANVAS_CSS_SIZE * 2}"></canvas>
      <div class="blade-aim-readout" id="blade-aim-readout">P 0° · Y 0°</div>
      <div class="blade-aim-stamina">
        <div class="blade-aim-stamina-head">
          <span class="blade-aim-stamina-label">STAMINA</span>
          <span class="blade-aim-stamina-pct" id="blade-aim-stamina-pct">100%</span>
        </div>
        <div class="blade-aim-stamina-track">
          <div class="blade-aim-stamina-fill" id="blade-aim-stamina-fill" style="width:100%"></div>
        </div>
      </div>
    `;
    container.appendChild(this.root);

    this.canvas = this.root.querySelector("#blade-aim-canvas") as HTMLCanvasElement;
    this.ctx = this.canvas.getContext("2d")!;
    this.badgeEl = this.root.querySelector("#blade-aim-badge") as HTMLElement;
    this.readoutEl = this.root.querySelector("#blade-aim-readout") as HTMLElement;
    this.staminaPctEl = this.root.querySelector("#blade-aim-stamina-pct") as HTMLElement;
    this.staminaFillEl = this.root.querySelector("#blade-aim-stamina-fill") as HTMLElement;
  }

  public setVisible(show: boolean): void {
    if (this.visible === show) return;
    this.visible = show;
    if (!show) {
      this.prevOnTarget = false;
    }
    this.root.classList.toggle("hidden", !show);
  }

  public update(
    snap: HudSnapshot,
    boneView: Float32Array,
    boneCount: number,
    torsoView: Float32Array,
    torsoCount: number,
  ): void {
    if (!this.visible) return;

    const segs = Math.max(1, snap.bladeSegments || 4);
    const bonesPerFencer = 16 + segs;
    const hasBones = boneCount >= bonesPerFencer * 2 && boneView.length >= bonesPerFencer * 2 * 8;

    let gx = 0;
    let gy = 1.1;
    let gz = 0;
    let bladePitchDeg = snap.p1WristPitchDeg;
    let bladeYawDeg = snap.p1WristYawDeg;

    if (hasBones) {
      // P1 blade guard (bone 13 start) and physical blade tip (bone 13 + segs end)
      const guardOff = 13 * 8;
      const tipOff = (13 + segs) * 8;
      gx = boneView[guardOff];
      gy = boneView[guardOff + 1];
      gz = boneView[guardOff + 2];
      const tx = boneView[tipOff + 4];
      const ty = boneView[tipOff + 5];
      const tz = boneView[tipOff + 6];

      const bdx = tx - gx;
      const bdy = ty - gy;
      const bdz = tz - gz;
      const horiz = Math.max(0.05, Math.hypot(bdx, bdz));
      bladePitchDeg = (Math.atan2(bdy, horiz) * 180) / Math.PI;
      bladeYawDeg = (Math.atan2(bdz, Math.max(0.05, bdx)) * 180) / Math.PI;
    }

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pxSize = Math.round(CANVAS_CSS_SIZE * dpr);
    if (this.canvas.width !== pxSize || this.canvas.height !== pxSize) {
      this.canvas.width = pxSize;
      this.canvas.height = pxSize;
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, CANVAS_CSS_SIZE, CANVAS_CSS_SIZE);

    const cx = CANVAS_CSS_SIZE * 0.5;
    const cy = CANVAS_CSS_SIZE * 0.5;
    const R = CANVAS_CSS_SIZE * 0.45;

    // Clip to outer circle map
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(8, 14, 24, 0.78)";
    ctx.fill();
    ctx.clip();

    // Subtle concentric ring & crosshairs
    ctx.strokeStyle = "rgba(130, 175, 230, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 0.5, 0, Math.PI * 2);
    ctx.moveTo(cx - R, cy);
    ctx.lineTo(cx + R, cy);
    ctx.moveTo(cx, cy - R);
    ctx.lineTo(cx, cy + R);
    ctx.stroke();

    // Project P2's 3D target geometry into the same (yaw, pitch) circle
    const weapon = snap.weapon.toLowerCase();
    const p2Base = bonesPerFencer;

    const boneSeg = (localIdx: number): { a: Pt2; b: Pt2; rPx: number } => {
      const off = (p2Base + localIdx) * 8;
      const ax = boneView[off];
      const ay = boneView[off + 1];
      const az = boneView[off + 2];
      const radM = boneView[off + 3];
      const bx = boneView[off + 4];
      const by = boneView[off + 5];
      const bz = boneView[off + 6];
      const a = projectToMap(gx, gy, gz, ax, ay, az, cx, cy, R);
      const b = projectToMap(gx, gy, gz, bx, by, bz, cx, cy, R);
      const midDist = Math.max(0.35, 0.5 * (ax + bx) - gx);
      const angRadDeg = (Math.atan2(radM, midDist) * 180) / Math.PI;
      const rPx = Math.max(2.5, (angRadDeg / MAX_ANGLE_DEG) * R);
      return { a, b, rPx };
    };

    // P2 Torso prism convex hull (torsoView vertices 8..15 -> floats 32..63)
    const torsoPts: Pt2[] = [];
    if (torsoCount >= 2 && torsoView.length >= 64) {
      for (let v = 8; v < 16; v++) {
        const o = v * 4;
        torsoPts.push(
          projectToMap(gx, gy, gz, torsoView[o], torsoView[o + 1], torsoView[o + 2], cx, cy, R),
        );
      }
    }
    const torsoHull = convexHull(torsoPts);

    // Limb & head segments
    const headSeg = hasBones ? boneSeg(2) : null; // neck -> head_top
    const armSegs = hasBones ? [boneSeg(9), boneSeg(10), boneSeg(11), boneSeg(12)] : [];
    const legSegs = hasBones
      ? [boneSeg(3), boneSeg(4), boneSeg(5), boneSeg(6), boneSeg(7), boneSeg(8)]
      : [];

    const drawCapsuleOutline = (
      seg: { a: Pt2; b: Pt2; rPx: number },
      stroke: string,
      fill: string,
    ) => {
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(seg.a.x, seg.a.y);
      ctx.lineTo(seg.b.x, seg.b.y);
      ctx.strokeStyle = fill;
      ctx.lineWidth = seg.rPx * 2;
      ctx.stroke();

      ctx.strokeStyle = stroke;
      ctx.lineWidth = Math.max(1.2, seg.rPx * 2 + 1.5);
      ctx.globalCompositeOperation = "source-over";
      ctx.stroke();
    };

    const drawGhostLine = (seg: { a: Pt2; b: Pt2; rPx: number }) => {
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(seg.a.x, seg.a.y);
      ctx.lineTo(seg.b.x, seg.b.y);
      ctx.strokeStyle = "rgba(140, 165, 195, 0.13)";
      ctx.lineWidth = Math.max(2, seg.rPx * 1.35);
      ctx.stroke();
    };

    const targetFill = "rgba(110, 215, 175, 0.14)";
    const targetStroke = "rgba(120, 225, 185, 0.34)";

    // 1. Draw off-target ghost limbs for spatial reference
    if (weapon === "foil") {
      if (headSeg) drawGhostLine(headSeg);
      for (const s of armSegs) drawGhostLine(s);
      for (const s of legSegs) drawGhostLine(s);
    } else if (weapon === "sabre") {
      for (const s of legSegs) drawGhostLine(s);
    }

    // 2. Draw dim valid on-target outline (weapon-specific)
    const validCapsules: { a: Pt2; b: Pt2; rPx: number }[] = [];
    if (weapon === "epee") {
      validCapsules.push(...legSegs, ...armSegs);
      if (headSeg) validCapsules.push(headSeg);
    } else if (weapon === "sabre") {
      validCapsules.push(...armSegs);
      if (headSeg) validCapsules.push(headSeg);
    }

    for (const s of validCapsules) {
      drawCapsuleOutline(s, targetStroke, targetFill);
    }

    if (torsoHull.length >= 3) {
      ctx.beginPath();
      ctx.moveTo(torsoHull[0].x, torsoHull[0].y);
      for (let i = 1; i < torsoHull.length; i++) {
        ctx.lineTo(torsoHull[i].x, torsoHull[i].y);
      }
      ctx.closePath();
      ctx.fillStyle = "rgba(110, 215, 175, 0.16)";
      ctx.fill();
      ctx.strokeStyle = "rgba(130, 235, 195, 0.45)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // 3. Compute P1 blade point on the circle map (clamped to rim)
    let bx = cx + (bladeYawDeg / MAX_ANGLE_DEG) * R;
    let by = cy - (bladePitchDeg / MAX_ANGLE_DEG) * R;
    const distFromCenter = Math.hypot(bx - cx, by - cy);
    const clamped = distFromCenter > R - 3;
    if (clamped) {
      const k = (R - 3) / distFromCenter;
      bx = cx + (bx - cx) * k;
      by = cy + (by - cy) * k;
    }

    // Check if the blade point lies inside P2's valid on-target silhouette
    let onTarget = !clamped && torsoHull.length >= 3 && pointInPoly(bx, by, torsoHull);
    if (!onTarget && !clamped) {
      for (const s of validCapsules) {
        if (distToSegment(bx, by, s.a, s.b) <= s.rPx + 2.5) {
          onTarget = true;
          break;
        }
      }
    }

    // 4. Draw bright glowing blade orientation point
    const glowColor = onTarget ? "rgba(72, 255, 178, 0.55)" : "rgba(255, 224, 128, 0.48)";
    const coreColor = onTarget ? "#6cffc2" : "#fff2bd";

    ctx.beginPath();
    ctx.arc(bx, by, onTarget ? 8.5 : 7.0, 0, Math.PI * 2);
    ctx.fillStyle = glowColor;
    ctx.fill();

    ctx.beginPath();
    ctx.arc(bx, by, 3.6, 0, Math.PI * 2);
    ctx.fillStyle = coreColor;
    ctx.fill();

    ctx.restore(); // end circle clip

    // Crisp outer rim ring
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.strokeStyle = onTarget ? "rgba(95, 240, 180, 0.65)" : "rgba(130, 175, 230, 0.35)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.restore();

    // Update compact badge, angle readout, and stamina bar
    this.badgeEl.textContent = onTarget ? "ON TARGET" : snap.weapon.toUpperCase();
    this.badgeEl.classList.toggle("on-target", onTarget);
    const pSign = bladePitchDeg >= 0 ? "+" : "";
    const ySign = bladeYawDeg >= 0 ? "+" : "";
    this.readoutEl.textContent = `Pitch ${pSign}${Math.round(bladePitchDeg)}° · Yaw ${ySign}${Math.round(bladeYawDeg)}°`;

    const stam = Math.max(0, Math.min(1, snap.p1Stamina ?? 1));
    const stamPct = Math.round(stam * 100);
    const stamTier = stam < 0.28 ? "low" : stam < 0.55 ? "mid" : "high";
    this.staminaPctEl.textContent = `${stamPct}%`;
    this.staminaPctEl.dataset.tier = stamTier;
    this.staminaFillEl.style.width = `${(stam * 100).toFixed(1)}%`;
    this.staminaFillEl.dataset.tier = stamTier;

    if (onTarget && !this.prevOnTarget) {
      const now = performance.now();
      if (now - this.lastOnTargetPulseAt >= 140) {
        this.lastOnTargetPulseAt = now;
        this.onTargetLock?.();
      }
    }
    this.prevOnTarget = onTarget;
  }
}
