import bladeTrailShaderCode from "./shaders/bladeTrail.wgsl?raw";

type Vec3 = [number, number, number];

interface TrailSample {
  x: number;
  y: number;
  z: number;
  bx: number; // blade base / guard world pos (used to widen smear down blade in Lightsaber Mode)
  by: number;
  bz: number;
  speed: number; // smoothed tip speed (m/s)
  timeMs: number;
}

const MAX_SAMPLES = 128;
const SUBDIVISIONS = 4; // Catmull-Rom sub-segments per raw sample interval
const MAX_TRAIL_AGE_MS = 1244; // 35% faster decay than 1680 ms
const LIGHTNING_TRAIL_AGE_MS = 1260; // 25% faster decay than standard light-painting
const FIRE_TRAIL_AGE_MS = 620; // Fluid sweeping fire ribbon that dissolves into wisps & embers
const SABER_TRAIL_AGE_MS = 70; // Ultra-short (~4 frames) crisp directional lightsaber swing smear
const FLOATS_PER_VERT = 9; // pos(3) + uv(2) + color(4)
const MAX_CRACK_SEGMENTS_PER_TEAM = 220; // headroom for dense bridging arcs + forked tendrils
const MAX_TRIANGLES = 2 * (MAX_SAMPLES * SUBDIVISIONS + MAX_CRACK_SEGMENTS_PER_TEAM) * 2;
const MAX_VERTS = MAX_TRIANGLES * 3;

/** Fast deterministic hash returning a pseudo-random value in [-1, +1]. */
function hashSigned(seed: number): number {
  let x = seed | 0;
  x = Math.imul(x ^ (x >>> 16), 0x45d9f3b);
  x = Math.imul(x ^ (x >>> 16), 0x45d9f3b);
  x = x ^ (x >>> 16);
  return ((x >>> 0) / 0x100000000) * 2.0 - 1.0;
}

/** Fast deterministic hash returning a pseudo-random value in [0, 1]. */
function hash01(seed: number): number {
  return hashSigned(seed) * 0.5 + 0.5;
}

function catmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

/**
 * Extracts each fencer's live blade tip world position from the `sim-core` bone buffer.
 * Within each fencer's bone block, bone +13 is the bell guard and bones +14..+14+N-1 are the
 * contiguous elastic blade segments (`localStyle == 2.0`), followed by CoM (`localStyle == 3.0`).
 * Stopping at the end of that contiguous run ignores any extra guard-ring bones appended afterward.
 */
function extractBladeTipsAndBases(
  bones: Float32Array,
  boneCount: number,
): [[Vec3 | null, Vec3 | null], [Vec3 | null, Vec3 | null]] {
  const readFencer = (baseIdx: number, endIdx: number): [Vec3 | null, Vec3 | null] => {
    let base: Vec3 | null = null;
    let tip: Vec3 | null = null;
    for (let i = baseIdx + 14; i < endIdx; i++) {
      const o = i * 8;
      const localStyle = bones[o + 7] % 10.0;
      if (localStyle < 1.5 || localStyle > 2.5) break;
      if (!base) {
        base = [bones[o + 0], bones[o + 1], bones[o + 2]];
      }
      tip = [bones[o + 4], bones[o + 5], bones[o + 6]];
    }
    return [tip, base];
  };

  let p2Start = -1;
  for (let i = 0; i < boneCount; i++) {
    if (bones[i * 8 + 7] >= 9.5) {
      p2Start = i;
      break;
    }
  }
  const p1End = p2Start > 0 ? p2Start : boneCount;
  const [p1Tip, p1Base] = readFencer(0, p1End);
  const [p2Tip, p2Base] = p2Start > 0 ? readFencer(p2Start, boneCount) : [null, null];
  return [
    [p1Tip, p2Tip],
    [p1Base, p2Base],
  ];
}

export interface DynamicPointLight {
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
  intensity: number;
  radius: number;
}

/**
 * Renders smooth, speed-reactive additive light-painting ribbons trailing each fencer's blade tip.
 * Faster tip velocity produces brighter, wider incandescent trails; Catmull-Rom spline subdivision
 * and exponential position/speed smoothing eliminate frame-to-frame jitter.
 */
export class BladeTrailRenderer {
  private device: GPUDevice;
  private pipeline: GPURenderPipeline;
  private vertexBuffer: GPUBuffer;
  private vertexScratch = new Float32Array(MAX_VERTS * FLOATS_PER_VERT);
  private trails: [TrailSample[], TrailSample[]] = [[], []];
  private smoothedSpeed: [number, number] = [0, 0];
  private lastSampleMs = 0;
  private lastSaberMode = false;
  private lastLightningMode = false;
  private lastFireMode = false;

  constructor(
    device: GPUDevice,
    format: GPUTextureFormat,
    cameraBindGroupLayout: GPUBindGroupLayout,
  ) {
    this.device = device;
    const module = device.createShaderModule({ code: bladeTrailShaderCode });

    this.pipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBindGroupLayout] }),
      vertex: {
        module,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: FLOATS_PER_VERT * 4,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x2" },
              { shaderLocation: 2, offset: 20, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module,
        entryPoint: "fs_main",
        targets: [
          {
            format,
            blend: {
              // Alpha-blended vibrant glow so colors stay richly saturated without washing out to white
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "less-equal",
      },
    });

    this.vertexBuffer = device.createBuffer({
      size: this.vertexScratch.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Samples up to `perTeam` sparse point lights along each active blade light-painting ribbon
   * so the glowing trails can act as real dynamic light sources in the scene without heavy compute.
   */
  public getSparseLights(perTeam: number = 4): DynamicPointLight[] {
    const nowMs = performance.now();
    const teamColors: [Vec3, Vec3] = this.lastFireMode
      ? [
          [1.0, 0.36, 0.08], // P1 (Left) Warm crimson-orange fire light
          [0.16, 0.98, 0.36], // P2 (Right) Emerald wildfire light
        ]
      : [
          [1.0, 0.18, 0.16], // P1 (Left) Red
          [0.14, 0.96, 0.50], // P2 (Right) Green
        ];
    const lights: DynamicPointLight[] = [];

    for (let team = 0; team < 2; team++) {
      const buf = this.trails[team];
      const n = buf.length;
      if (n < 2) continue;
      const [cr, cg, cb] = teamColors[team];

      const count = Math.min(perTeam, n);
      for (let k = 0; k < count; k++) {
        // k = 0 -> freshest glowing head (n - 1), k = count - 1 -> older tail
        const frac = count === 1 ? 0 : k / (count - 1);
        const idx = Math.max(0, Math.min(n - 1, Math.round((n - 1) * (1.0 - frac * 0.78))));
        const s = buf[idx];
        const ageLimit = this.lastSaberMode
          ? SABER_TRAIL_AGE_MS
          : this.lastFireMode
            ? FIRE_TRAIL_AGE_MS
            : this.lastLightningMode
              ? LIGHTNING_TRAIL_AGE_MS
              : MAX_TRAIL_AGE_MS;
        const ageFrac = Math.min(1.0, Math.max(0.0, (nowMs - s.timeMs) / ageLimit));
        const life = 1.0 - ageFrac;
        const speedNorm = Math.min(1.0, Math.max(0.0, (s.speed - 0.12) / 2.2));
        const intensity = Math.min(1.35, (0.20 + 1.05 * Math.pow(speedNorm, 0.7)) * Math.pow(life, 0.85));
        if (intensity < 0.04) continue;
        lights.push({
          x: s.x,
          y: s.y,
          z: s.z,
          r: cr,
          g: cg,
          b: cb,
          intensity,
          radius: 1.9 + 0.9 * speedNorm,
        });
      }
    }
    return lights;
  }

  private pushSample(
    team: 0 | 1,
    rawTip: Vec3 | null,
    rawBase: Vec3 | null,
    nowMs: number,
    dtSec: number,
    maxAgeMs: number,
    saberMode: boolean,
  ): void {
    const buf = this.trails[team];
    // Prune expired samples
    while (buf.length > 0 && nowMs - buf[0].timeMs > maxAgeMs) {
      buf.shift();
    }
    if (!rawTip) return;
    const bx = rawBase ? rawBase[0] : rawTip[0];
    const by = rawBase ? rawBase[1] : rawTip[1];
    const bz = rawBase ? rawBase[2] : rawTip[2];

    if (buf.length > 0) {
      const prev = buf[buf.length - 1];
      const dx = rawTip[0] - prev.x;
      const dy = rawTip[1] - prev.y;
      const dz = rawTip[2] - prev.z;
      const dist = Math.hypot(dx, dy, dz);

      // Reset trail cleanly on teleport (bout reset / replay scrub)
      if (dist > 0.65) {
        buf.length = 0;
        this.smoothedSpeed[team] = 0;
        buf.push({ x: rawTip[0], y: rawTip[1], z: rawTip[2], bx, by, bz, speed: 0, timeMs: nowMs });
        return;
      }

      // Skip near-duplicate points when paused/idle; decay rapidly in saber mode so smear vanishes on stop
      if (dist < 0.0015) {
        this.smoothedSpeed[team] *= saberMode ? 0.42 : 0.85;
        return;
      }

      const instSpeed = dtSec > 1e-4 ? dist / dtSec : 0;
      const smSpeed = saberMode
        ? this.smoothedSpeed[team] * 0.25 + instSpeed * 0.75
        : this.smoothedSpeed[team] * 0.58 + instSpeed * 0.42;
      this.smoothedSpeed[team] = smSpeed;

      // Skip Laplacian smoothing in saber mode so leading edge stays locked 1:1 to the live blade
      if (!saberMode && buf.length >= 2) {
        const prev2 = buf[buf.length - 2];
        const midX = 0.5 * (prev2.x + rawTip[0]);
        const midY = 0.5 * (prev2.y + rawTip[1]);
        const midZ = 0.5 * (prev2.z + rawTip[2]);
        prev.x = prev.x * 0.72 + midX * 0.28;
        prev.y = prev.y * 0.72 + midY * 0.28;
        prev.z = prev.z * 0.72 + midZ * 0.28;
      }

      buf.push({ x: rawTip[0], y: rawTip[1], z: rawTip[2], bx, by, bz, speed: smSpeed, timeMs: nowMs });
    } else {
      this.smoothedSpeed[team] = 0;
      buf.push({ x: rawTip[0], y: rawTip[1], z: rawTip[2], bx, by, bz, speed: 0, timeMs: nowMs });
    }

    if (buf.length > MAX_SAMPLES) {
      buf.shift();
    }
  }

  public updateAndDraw(
    pass: GPURenderPassEncoder,
    cameraBindGroup: GPUBindGroup,
    bones: Float32Array,
    boneCount: number,
    overrideTips?: [Vec3 | null, Vec3 | null],
    saberMode: boolean = false,
    lightningMode: boolean = false,
    fireMode: boolean = false,
    celMode: boolean = false,
  ): void {
    const activeFire = fireMode && !saberMode;
    const activeLightning = lightningMode && !saberMode && !activeFire;
    if (saberMode !== this.lastSaberMode || activeFire !== this.lastFireMode) {
      this.trails[0].length = 0;
      this.trails[1].length = 0;
      this.smoothedSpeed = [0, 0];
      this.lastSaberMode = saberMode;
      this.lastFireMode = activeFire;
    }

    this.lastLightningMode = activeLightning;
    const nowMs = performance.now();
    const dtSec = this.lastSampleMs > 0 ? Math.min(0.05, Math.max(0.004, (nowMs - this.lastSampleMs) * 0.001)) : 1 / 60;
    this.lastSampleMs = nowMs;
    const maxAgeMs = saberMode
      ? SABER_TRAIL_AGE_MS
      : activeFire
        ? FIRE_TRAIL_AGE_MS
        : activeLightning
          ? LIGHTNING_TRAIL_AGE_MS
          : MAX_TRAIL_AGE_MS;

    const [[rawP1Tip, rawP2Tip], [p1Base, p2Base]] = extractBladeTipsAndBases(bones, boneCount);
    const [p1Tip, p2Tip] = overrideTips ?? [rawP1Tip, rawP2Tip];
    this.pushSample(0, p1Tip, p1Base, nowMs, dtSec, maxAgeMs, saberMode);
    this.pushSample(1, p2Tip, p2Base, nowMs, dtSec, maxAgeMs, saberMode);

    // Deeply saturated team light-painting hues matching Olympic HUD score colors (Left = Red, Right = Green)
    const teamColors: [Vec3, Vec3] = saberMode
      ? [
          [1.00, 0.14, 0.12], // P1 (Left) Lightsaber Red
          [0.12, 0.96, 0.48], // P2 (Right) Lightsaber Green
        ]
      : [
          [1.00, 0.16, 0.14], // P1 (Left) Olympic crimson red
          [0.10, 0.92, 0.46], // P2 (Right) Olympic emerald green
        ];

    let vertCount = 0;
    const out = this.vertexScratch;
    const pushVert = (
      x: number,
      y: number,
      z: number,
      uAcross: number,
      vLifeOrMode: number,
      r: number,
      g: number,
      b: number,
      a: number,
    ) => {
      if (vertCount >= MAX_VERTS) return;
      const o = vertCount * FLOATS_PER_VERT;
      out[o + 0] = x;
      out[o + 1] = y;
      out[o + 2] = z;
      out[o + 3] = uAcross;
      out[o + 4] = vLifeOrMode;
      out[o + 5] = r;
      out[o + 6] = g;
      out[o + 7] = b;
      out[o + 8] = a;
      vertCount++;
    };

    // Approximate broadcast camera position for ribbon billboarding
    const camX = 0.0;
    const camY = 1.9;
    const camZ = 5.5;

    for (let team = 0; team < 2; team++) {
      const buf = this.trails[team];
      if (buf.length < 2) continue;

      // In Lightsaber Mode, vanish completely when the blade is stationary or moving slowly
      const liveSpeedGate = Math.min(1.0, Math.max(0.0, (this.smoothedSpeed[team] - 0.35) / 1.35));
      if (saberMode && liveSpeedGate < 0.01) continue;

      const [cr, cg, cb] = teamColors[team];

      const useFire = activeFire;
      const useLightning = activeLightning;
      const flickerStep = Math.floor(nowMs / 105); // ~9.5 Hz slower, deliberate electric re-strike cadence
      const fireAnimClock = ((nowMs * 0.001) % 1000.0) * 0.025; // packed into color.b in Fire Mode

      // Build smooth or jagged curve points
      const smoothPts: Array<{
        x: number;
        y: number;
        z: number;
        bx: number;
        by: number;
        bz: number;
        speed: number;
        ageFrac: number;
        sampleTag: number;
      }> = [];
      const n = buf.length;
      const subSteps = useLightning ? 2 : SUBDIVISIONS;
      for (let i = 0; i < n - 1; i++) {
        const s0 = buf[Math.max(0, i - 1)];
        const s1 = buf[i];
        const s2 = buf[i + 1];
        const s3 = buf[Math.min(n - 1, i + 2)];

        for (let k = 0; k < subSteps; k++) {
          const t = k / subSteps;
          const x = catmullRom(s0.x, s1.x, s2.x, s3.x, t);
          const y = catmullRom(s0.y, s1.y, s2.y, s3.y, t);
          const z = catmullRom(s0.z, s1.z, s2.z, s3.z, t);
          const bx = s1.bx + (s2.bx - s1.bx) * t;
          const by = s1.by + (s2.by - s1.by) * t;
          const bz = s1.bz + (s2.bz - s1.bz) * t;
          const speed = Math.max(0, catmullRom(s0.speed, s1.speed, s2.speed, s3.speed, t));
          const timeMs = s1.timeMs + (s2.timeMs - s1.timeMs) * t;
          const ageFrac = Math.min(1.0, Math.max(0.0, (nowMs - timeMs) / maxAgeMs));
          smoothPts.push({ x, y, z, bx, by, bz, speed, ageFrac, sampleTag: Math.floor(timeMs * 0.1) * 7 + k });
        }
      }
      // Append freshest tip point
      const last = buf[n - 1];
      smoothPts.push({
        x: last.x,
        y: last.y,
        z: last.z,
        bx: last.bx,
        by: last.by,
        bz: last.bz,
        speed: last.speed,
        ageFrac: Math.min(1.0, Math.max(0.0, (nowMs - last.timeMs) / maxAgeMs)),
        sampleTag: Math.floor(last.timeMs * 0.1) * 7,
      });

      // In Lightning Mode, displace intermediate vertices with random planar jitter so the main
      // path breaks into crisp jagged electric kinks while staying locked to the live blade tip.
      const m = smoothPts.length;
      if (useLightning && m >= 3) {
        for (let i = 1; i < m - 1; i++) {
          const cur = smoothPts[i];
          const prev = smoothPts[i - 1];
          const next = smoothPts[i + 1];
          let tx = next.x - prev.x;
          let ty = next.y - prev.y;
          let tz = next.z - prev.z;
          const tl = Math.hypot(tx, ty, tz);
          if (tl > 1e-6) {
            tx /= tl;
            ty /= tl;
            tz /= tl;
          } else {
            tx = 1;
            ty = 0;
            tz = 0;
          }
          const vx = camX - cur.x;
          const vy = camY - cur.y;
          const vz = camZ - cur.z;
          let sx = ty * vz - tz * vy;
          let sy = tz * vx - tx * vz;
          let sz = tx * vy - ty * vx;
          const sl = Math.hypot(sx, sy, sz);
          if (sl > 1e-6) {
            sx /= sl;
            sy /= sl;
            sz /= sl;
          } else {
            sx = 0;
            sy = 1;
            sz = 0;
          }
          // Out-of-plane secondary axis for subtle 3D crackle depth
          const nx = ty * sz - tz * sy;
          const ny = tz * sx - tx * sz;
          const nz = tx * sy - ty * sx;

          const speedNorm = Math.min(1.0, Math.max(0.0, (cur.speed - 0.10) / 2.2));
          const life = 1.0 - cur.ageFrac;
          const tipLock = Math.min(1.0, (m - 1 - i) / 3.0);
          const seed = cur.sampleTag * 37 + flickerStep * 131 + team * 997;
          const jitterAmp = (0.015 + 0.028 * speedNorm) * tipLock * (0.45 + 0.55 * life);
          const jSide = hashSigned(seed) * jitterAmp;
          const jDepth = hashSigned(seed + 7919) * jitterAmp * 0.25;
          cur.x += sx * jSide + nx * jDepth;
          cur.y += sy * jSide + ny * jDepth;
          cur.z += sz * jSide + nz * jDepth;
        }
      }

      // Emit camera-facing ribbon triangles along the curve
      const leftPts: Array<{ x: number; y: number; z: number; a: number; life: number }> = [];
      const rightPts: Array<{ x: number; y: number; z: number; a: number; life: number }> = [];

      for (let i = 0; i < m; i++) {
        const cur = smoothPts[i];
        const prev = smoothPts[Math.max(0, i - 1)];
        const next = smoothPts[Math.min(m - 1, i + 1)];

        // Curve tangent
        let tx = next.x - prev.x;
        let ty = next.y - prev.y;
        let tz = next.z - prev.z;
        const tl = Math.hypot(tx, ty, tz);
        if (tl > 1e-6) {
          tx /= tl;
          ty /= tl;
          tz /= tl;
        } else {
          tx = 1;
          ty = 0;
          tz = 0;
        }

        // Vector toward camera
        const vx = camX - cur.x;
        const vy = camY - cur.y;
        const vz = camZ - cur.z;

        // Ribbon side vector = normalize(cross(tangent, viewDir))
        let sx = ty * vz - tz * vy;
        let sy = tz * vx - tx * vz;
        let sz = tx * vy - ty * vx;
        const sl = Math.hypot(sx, sy, sz);
        if (sl > 1e-6) {
          sx /= sl;
          sy /= sl;
          sz /= sl;
        } else {
          sx = 0;
          sy = 1;
          sz = 0;
        }

        // Speed-reactive brightness & width:
        //  - Normal mode: crisp thin tip-only laser ribbon
        //  - Lightsaber mode: ultra-short, sharp-edged rotoscope/cel fan wedge (zero blur when idle)
        const speedNorm = Math.min(1.0, Math.max(0.0, (cur.speed - 0.15) / 2.4));
        const life = 1.0 - cur.ageFrac;
        const headTaper = i === 0 ? 0.0 : Math.min(1.0, i / 2.5);
        if (saberMode) {
          const saberSpeed = Math.min(1.0, Math.max(0.0, (cur.speed - 0.55) / 2.6));
          const alpha = Math.min(1.0, Math.pow(saberSpeed, 0.55) * liveSpeedGate * headTaper * 0.95);
          const bladeSpan = 0.82 * (0.16 + 0.84 * Math.pow(life, 0.65));
          const innerX = cur.x + (cur.bx - cur.x) * bladeSpan;
          const innerY = cur.y + (cur.by - cur.y) * bladeSpan;
          const innerZ = cur.z + (cur.bz - cur.z) * bladeSpan;
          leftPts.push({ x: cur.x, y: cur.y, z: cur.z, a: alpha, life });
          rightPts.push({ x: innerX, y: innerY, z: innerZ, a: alpha, life });
        } else if (useFire) {
          // 2D ribbon laid down in the blade's exact 3D orientation (slightly past tip -> down blade toward guard),
          // with gentle upward thermal buoyancy on older flame wisps.
          const fireMotion = Math.min(1.0, Math.max(0.0, (cur.speed - 0.08) / 1.35));
          const alpha = Math.min(1.0, (0.28 + 0.72 * Math.pow(fireMotion, 0.50)) * headTaper * 1.05);
          const bladeSpan = 0.34 + 0.26 * speedNorm * (0.35 + 0.65 * life);
          const riseY = cur.ageFrac * 0.14;
          // Extend flame slightly past the blade tip (~3 cm) so the tip itself looks engulfed in fire
          const bdx = cur.x - cur.bx;
          const bdy = cur.y - cur.by;
          const bdz = cur.z - cur.bz;
          const tipExt = 0.032 * (0.35 + 0.65 * life);
          const outerX = cur.x + bdx * tipExt;
          const outerY = cur.y + bdy * tipExt + riseY;
          const outerZ = cur.z + bdz * tipExt;
          const innerX = cur.x + (cur.bx - cur.x) * bladeSpan;
          const innerY = cur.y + (cur.by - cur.y) * bladeSpan + riseY * 0.45;
          const innerZ = cur.z + (cur.bz - cur.z) * bladeSpan;
          leftPts.push({ x: outerX, y: outerY, z: outerZ, a: alpha, life });
          rightPts.push({ x: innerX, y: innerY, z: innerZ, a: alpha, life });
        } else {
          // Photographic light-painting: continuous, unbroken incandescent filament with subtle
          // dwell-exposure boost (remains vivid around slow disengages/loops) and smooth tail fade.
          const motionVis = Math.min(1.0, Math.max(0.0, (cur.speed - 0.04) / 0.55));
          const tailFade = Math.min(1.0, life / 0.35);
          const smoothLife = tailFade * tailFade * (3.0 - 2.0 * tailFade);
          const alpha = Math.min(1.0, (0.38 + 0.62 * Math.pow(motionVis, 0.45)) * smoothLife * headTaper * 1.05);
          // Uniform tubular filament + optical bloom envelope (30% thinner in Lightning Mode)
          const baseW = useLightning ? 0.0091 : 0.017;
          const speedW = useLightning ? 0.0056 : 0.007;
          const halfW = (baseW + speedW * speedNorm) * (0.45 + 0.55 * Math.pow(life, 0.35));
          leftPts.push({ x: cur.x - sx * halfW, y: cur.y - sy * halfW, z: cur.z - sz * halfW, a: alpha, life });
          rightPts.push({ x: cur.x + sx * halfW, y: cur.y + sy * halfW, z: cur.z + sz * halfW, a: alpha, life });
        }
      }

      // In Fire Mode, diffuse one extra leading strip slightly past the front of the moving blade
      // so flames visibly wrap around and ahead of the steel instead of clipping abruptly at the blade edge.
      if (useFire && m >= 2) {
        const headCur = smoothPts[m - 1];
        const headPrev = smoothPts[m - 2];
        let tx = headCur.x - headPrev.x;
        let ty = headCur.y - headPrev.y;
        let tz = headCur.z - headPrev.z;
        const tl = Math.hypot(tx, ty, tz);
        if (tl > 1e-5) {
          tx /= tl;
          ty /= tl;
          tz /= tl;
          const headSpeedNorm = Math.min(1.0, Math.max(0.0, (headCur.speed - 0.15) / 2.4));
          const leadDist = 0.028 + 0.032 * headSpeedNorm; // ~2.8–6.0 cm forward flame diffusion
          const lHead = leftPts[m - 1];
          const rHead = rightPts[m - 1];
          leftPts.push({
            x: lHead.x + tx * leadDist,
            y: lHead.y + ty * leadDist + 0.012,
            z: lHead.z + tz * leadDist,
            a: lHead.a * 0.08,
            life: 0.72,
          });
          rightPts.push({
            x: rHead.x + tx * (leadDist * 0.78),
            y: rHead.y + ty * (leadDist * 0.78) + 0.008,
            z: rHead.z + tz * (leadDist * 0.78),
            a: rHead.a * 0.08,
            life: 0.72,
          });
        }
      }

      const emitCount = leftPts.length;
      for (let i = 0; i < emitCount - 1; i++) {
        const l0 = leftPts[i];
        const r0 = rightPts[i];
        const l1 = leftPts[i + 1];
        const r1 = rightPts[i + 1];
        if (l0.a < 0.004 && l1.a < 0.004) continue;

        const uL = saberMode || useFire ? 0.0 : -1.0;
        const uR = 1.0;
        // Normal/Lightning: uv.y = -life (< 0); Saber: [0, 1]; 3D Fire: [2, 3]; Cel Demon-Slayer Fire: [4, 5]
        const fireBase = celMode ? 4.0 : 2.0;
        const v0 = saberMode ? l0.life : useFire ? fireBase + l0.life : -Math.max(0.001, l0.life);
        const v1 = saberMode ? l1.life : useFire ? fireBase + l1.life : -Math.max(0.001, l1.life);
        const outR = useFire ? (team === 0 ? 1.0 : 0.0) : cr;
        const outG = useFire ? (team === 0 ? 0.0 : 1.0) : cg;
        const outB = useFire ? fireAnimClock : cb;

        // Triangle 1: l0 -> r0 -> r1
        pushVert(l0.x, l0.y, l0.z, uL, v0, outR, outG, outB, l0.a);
        pushVert(r0.x, r0.y, r0.z, uR, v0, outR, outG, outB, r0.a);
        pushVert(r1.x, r1.y, r1.z, uR, v1, outR, outG, outB, r1.a);
        // Triangle 2: l0 -> r1 -> l1
        pushVert(l0.x, l0.y, l0.z, uL, v0, outR, outG, outB, l0.a);
        pushVert(r1.x, r1.y, r1.z, uR, v1, outR, outG, outB, r1.a);
        pushVert(l1.x, l1.y, l1.z, uL, v1, outR, outG, outB, l1.a);
      }

      // Secondary thin electric cracks jumping between points along the trail + short forked tendrils
      if (useLightning && m >= 8) {
        const emitCrackPolyline = (
          pts: Array<{ x: number; y: number; z: number; halfW: number; a: number; life: number }>,
        ) => {
          const pCount = pts.length;
          if (pCount < 2) return;
          const cLeft: Array<{ x: number; y: number; z: number; a: number; life: number }> = [];
          const cRight: Array<{ x: number; y: number; z: number; a: number; life: number }> = [];
          for (let j = 0; j < pCount; j++) {
            const p = pts[j];
            const pPrev = pts[Math.max(0, j - 1)];
            const pNext = pts[Math.min(pCount - 1, j + 1)];
            let tx = pNext.x - pPrev.x;
            let ty = pNext.y - pPrev.y;
            let tz = pNext.z - pPrev.z;
            const tl = Math.hypot(tx, ty, tz);
            if (tl > 1e-6) {
              tx /= tl;
              ty /= tl;
              tz /= tl;
            } else {
              tx = 1;
              ty = 0;
              tz = 0;
            }
            const vx = camX - p.x;
            const vy = camY - p.y;
            const vz = camZ - p.z;
            let sx = ty * vz - tz * vy;
            let sy = tz * vx - tx * vz;
            let sz = tx * vy - ty * vx;
            const sl = Math.hypot(sx, sy, sz);
            if (sl > 1e-6) {
              sx /= sl;
              sy /= sl;
              sz /= sl;
            } else {
              sx = 0;
              sy = 1;
              sz = 0;
            }
            cLeft.push({ x: p.x - sx * p.halfW, y: p.y - sy * p.halfW, z: p.z - sz * p.halfW, a: p.a, life: p.life });
            cRight.push({ x: p.x + sx * p.halfW, y: p.y + sy * p.halfW, z: p.z + sz * p.halfW, a: p.a, life: p.life });
          }
          for (let j = 0; j < pCount - 1; j++) {
            const l0 = cLeft[j];
            const r0 = cRight[j];
            const l1 = cLeft[j + 1];
            const r1 = cRight[j + 1];
            const v0 = -Math.max(0.001, l0.life);
            const v1 = -Math.max(0.001, l1.life);
            pushVert(l0.x, l0.y, l0.z, -1.0, v0, cr, cg, cb, l0.a);
            pushVert(r0.x, r0.y, r0.z, 1.0, v0, cr, cg, cb, r0.a);
            pushVert(r1.x, r1.y, r1.z, 1.0, v1, cr, cg, cb, r1.a);
            pushVert(l0.x, l0.y, l0.z, -1.0, v0, cr, cg, cb, l0.a);
            pushVert(r1.x, r1.y, r1.z, 1.0, v1, cr, cg, cb, r1.a);
            pushVert(l1.x, l1.y, l1.z, -1.0, v1, cr, cg, cb, l1.a);
          }
        };

        // 1. Bridging cracks: dense small thin jagged electricity jumping along the trail
        const bridgeSlots = 26;
        for (let b = 0; b < bridgeSlots; b++) {
          const bSeed = flickerStep * 257 + b * 67 + team * 4099;
          if (hash01(bSeed) > 0.78) continue; // Organic flickering sparsity
          const iA = Math.floor(hash01(bSeed + 11) * (m - 4));
          const stride = 3 + Math.floor(hash01(bSeed + 23) * Math.min(12, Math.max(1, m - 1 - iA - 2)));
          const iB = Math.min(m - 1, iA + stride);
          const pA = smoothPts[iA];
          const pB = smoothPts[iB];
          const lifeMin = Math.min(1.0 - pA.ageFrac, 1.0 - pB.ageFrac);
          if (lifeMin < 0.12) continue;

          const dx = pB.x - pA.x;
          const dy = pB.y - pA.y;
          const dz = pB.z - pA.z;
          const dist = Math.hypot(dx, dy, dz);
          if (dist < 0.03 || dist > 0.48) continue;

          // Camera-plane perpendicular to chord pA -> pB
          const mx = 0.5 * (pA.x + pB.x);
          const my = 0.5 * (pA.y + pB.y);
          const mz = 0.5 * (pA.z + pB.z);
          const vx = camX - mx;
          const vy = camY - my;
          const vz = camZ - mz;
          let px = dy * vz - dz * vy;
          let py = dz * vx - dx * vz;
          let pz = dx * vy - dy * vx;
          const pl = Math.hypot(px, py, pz);
          if (pl > 1e-6) {
            px /= pl;
            py /= pl;
            pz /= pl;
          } else {
            px = 0;
            py = 1;
            pz = 0;
          }

          const segs = 4;
          const crackW = 0.0057 + 0.0036 * hash01(bSeed + 37);
          const crackAlpha = (0.56 + 0.40 * hash01(bSeed + 53)) * Math.min(1.0, lifeMin / 0.35);
          const arcPts: Array<{ x: number; y: number; z: number; halfW: number; a: number; life: number }> = [];
          for (let s = 0; s <= segs; s++) {
            const t = s / segs;
            const env = Math.sin(t * Math.PI); // 0 at endpoints so arc welds cleanly to the bolt
            const off = env * dist * 0.26 * hashSigned(bSeed + s * 97 + 101);
            arcPts.push({
              x: pA.x + dx * t + px * off,
              y: pA.y + dy * t + py * off,
              z: pA.z + dz * t + pz * off,
              halfW: crackW * (0.72 + 0.28 * env),
              a: crackAlpha,
              life: lifeMin,
            });
          }
          emitCrackPolyline(arcPts);
        }

        // 2. Short thin forked offshoot tendrils crackling off the main bolt
        const forkSlots = 10;
        for (let f = 0; f < forkSlots; f++) {
          const fSeed = flickerStep * 313 + f * 89 + team * 6131;
          if (hash01(fSeed) > 0.65) continue;
          const idx = 2 + Math.floor(hash01(fSeed + 17) * (m - 4));
          const anchor = smoothPts[idx];
          const life = 1.0 - anchor.ageFrac;
          if (life < 0.18) continue;

          const prev = smoothPts[idx - 1];
          const next = smoothPts[idx + 1];
          let tx = next.x - prev.x;
          let ty = next.y - prev.y;
          let tz = next.z - prev.z;
          const tl = Math.hypot(tx, ty, tz);
          if (tl < 1e-5) continue;
          tx /= tl;
          ty /= tl;
          tz /= tl;

          const vx = camX - anchor.x;
          const vy = camY - anchor.y;
          const vz = camZ - anchor.z;
          let sx = ty * vz - tz * vy;
          let sy = tz * vx - tx * vz;
          let sz = tx * vy - ty * vx;
          const sl = Math.hypot(sx, sy, sz);
          if (sl < 1e-5) continue;
          sx /= sl;
          sy /= sl;
          sz /= sl;

          const sideSign = hashSigned(fSeed + 29) >= 0 ? 1.0 : -1.0;
          const branchLen = 0.045 + 0.085 * hash01(fSeed + 41);
          const fwdBias = 0.35 * hashSigned(fSeed + 59);
          const dx = (sx * sideSign + tx * fwdBias) * branchLen;
          const dy = (sy * sideSign + ty * fwdBias) * branchLen;
          const dz = (sz * sideSign + tz * fwdBias) * branchLen;
          const baseAlpha = (0.52 + 0.38 * hash01(fSeed + 71)) * Math.min(1.0, life / 0.35);

          const forkPts: Array<{ x: number; y: number; z: number; halfW: number; a: number; life: number }> = [];
          const fSegs = 3;
          for (let s = 0; s <= fSegs; s++) {
            const t = s / fSegs;
            const jag = t > 0 ? branchLen * 0.24 * hashSigned(fSeed + s * 103 + 13) : 0;
            forkPts.push({
              x: anchor.x + dx * t + tx * jag,
              y: anchor.y + dy * t + ty * jag,
              z: anchor.z + dz * t + tz * jag,
              halfW: 0.0072 * (1.0 - 0.72 * t),
              a: baseAlpha * (1.0 - 0.65 * t),
              life,
            });
          }
          emitCrackPolyline(forkPts);
        }
      }
    }

    if (vertCount === 0) return;

    this.device.queue.writeBuffer(
      this.vertexBuffer,
      0,
      this.vertexScratch.buffer as ArrayBuffer,
      0,
      vertCount * FLOATS_PER_VERT * 4,
    );
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, cameraBindGroup);
    pass.setVertexBuffer(0, this.vertexBuffer);
    pass.draw(vertCount);
  }
}
