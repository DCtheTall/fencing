import bladeTrailShaderCode from "./shaders/bladeTrail.wgsl?raw";

type Vec3 = [number, number, number];

interface TrailSample {
  x: number;
  y: number;
  z: number;
  speed: number; // smoothed tip speed (m/s)
  timeMs: number;
}

const MAX_SAMPLES = 88;
const SUBDIVISIONS = 4; // Catmull-Rom sub-segments per raw sample interval
const MAX_TRAIL_AGE_MS = 1350;
const FLOATS_PER_VERT = 8; // pos(3) + vCross(1) + color(4)
const MAX_TRIANGLES = 2 * MAX_SAMPLES * SUBDIVISIONS * 2;
const MAX_VERTS = MAX_TRIANGLES * 3;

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
function extractBladeTips(bones: Float32Array, boneCount: number): [Vec3 | null, Vec3 | null] {
  const readFencerTip = (baseIdx: number, endIdx: number): Vec3 | null => {
    let tip: Vec3 | null = null;
    for (let i = baseIdx + 14; i < endIdx; i++) {
      const o = i * 8;
      const localStyle = bones[o + 7] % 10.0;
      if (localStyle < 1.5 || localStyle > 2.5) break;
      tip = [bones[o + 4], bones[o + 5], bones[o + 6]];
    }
    return tip;
  };

  let p2Start = -1;
  for (let i = 0; i < boneCount; i++) {
    if (bones[i * 8 + 7] >= 9.5) {
      p2Start = i;
      break;
    }
  }
  const p1End = p2Start > 0 ? p2Start : boneCount;
  const p1Tip = readFencerTip(0, p1End);
  const p2Tip = p2Start > 0 ? readFencerTip(p2Start, boneCount) : null;
  return [p1Tip, p2Tip];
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
              { shaderLocation: 1, offset: 12, format: "float32" },
              { shaderLocation: 2, offset: 16, format: "float32x4" },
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
    const teamColors: [Vec3, Vec3] = [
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
        const ageFrac = Math.min(1.0, Math.max(0.0, (nowMs - s.timeMs) / MAX_TRAIL_AGE_MS));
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

  private pushSample(team: 0 | 1, rawTip: Vec3 | null, nowMs: number, dtSec: number): void {
    const buf = this.trails[team];
    // Prune expired samples
    while (buf.length > 0 && nowMs - buf[0].timeMs > MAX_TRAIL_AGE_MS) {
      buf.shift();
    }
    if (!rawTip) return;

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
        buf.push({ x: rawTip[0], y: rawTip[1], z: rawTip[2], speed: 0, timeMs: nowMs });
        return;
      }

      // Skip near-duplicate points when paused so trail fades out cleanly
      if (dist < 0.0015) {
        this.smoothedSpeed[team] *= 0.85;
        return;
      }

      // Keep the newest head vertex pinned directly to the live blade tip (zero gap),
      // while gently smoothing the previous interior sample toward the midpoint of its neighbors
      // to remove micro-jitter without lagging the trail origin behind the tip.
      const instSpeed = dtSec > 1e-4 ? dist / dtSec : 0;
      const smSpeed = this.smoothedSpeed[team] * 0.58 + instSpeed * 0.42;
      this.smoothedSpeed[team] = smSpeed;

      if (buf.length >= 2) {
        const prev2 = buf[buf.length - 2];
        const midX = 0.5 * (prev2.x + rawTip[0]);
        const midY = 0.5 * (prev2.y + rawTip[1]);
        const midZ = 0.5 * (prev2.z + rawTip[2]);
        prev.x = prev.x * 0.72 + midX * 0.28;
        prev.y = prev.y * 0.72 + midY * 0.28;
        prev.z = prev.z * 0.72 + midZ * 0.28;
      }

      buf.push({ x: rawTip[0], y: rawTip[1], z: rawTip[2], speed: smSpeed, timeMs: nowMs });
    } else {
      this.smoothedSpeed[team] = 0;
      buf.push({ x: rawTip[0], y: rawTip[1], z: rawTip[2], speed: 0, timeMs: nowMs });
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
  ): void {
    const nowMs = performance.now();
    const dtSec = this.lastSampleMs > 0 ? Math.min(0.05, Math.max(0.004, (nowMs - this.lastSampleMs) * 0.001)) : 1 / 60;
    this.lastSampleMs = nowMs;

    const [p1Tip, p2Tip] = overrideTips ?? extractBladeTips(bones, boneCount);
    this.pushSample(0, p1Tip, nowMs, dtSec);
    this.pushSample(1, p2Tip, nowMs, dtSec);

    // Deeply saturated team light-painting hues matching Olympic HUD score colors (Left = Red, Right = Green)
    const teamColors: [Vec3, Vec3] = [
      [1.00, 0.16, 0.14], // P1 (Left) Olympic crimson red
      [0.10, 0.92, 0.46], // P2 (Right) Olympic emerald green
    ];

    let vertCount = 0;
    const out = this.vertexScratch;
    const pushVert = (x: number, y: number, z: number, vCross: number, r: number, g: number, b: number, a: number) => {
      if (vertCount >= MAX_VERTS) return;
      const o = vertCount * FLOATS_PER_VERT;
      out[o + 0] = x;
      out[o + 1] = y;
      out[o + 2] = z;
      out[o + 3] = vCross;
      out[o + 4] = r;
      out[o + 5] = g;
      out[o + 6] = b;
      out[o + 7] = a;
      vertCount++;
    };

    // Approximate broadcast camera position for ribbon billboarding
    const camX = 0.0;
    const camY = 1.9;
    const camZ = 5.5;

    for (let team = 0; team < 2; team++) {
      const buf = this.trails[team];
      if (buf.length < 2) continue;

      const [cr, cg, cb] = teamColors[team];

      // Build Catmull-Rom subdivided smooth curve points
      const smoothPts: Array<{ x: number; y: number; z: number; speed: number; ageFrac: number }> = [];
      const n = buf.length;
      for (let i = 0; i < n - 1; i++) {
        const s0 = buf[Math.max(0, i - 1)];
        const s1 = buf[i];
        const s2 = buf[i + 1];
        const s3 = buf[Math.min(n - 1, i + 2)];

        const steps = i === n - 2 ? SUBDIVISIONS : SUBDIVISIONS;
        for (let k = 0; k < steps; k++) {
          const t = k / SUBDIVISIONS;
          const x = catmullRom(s0.x, s1.x, s2.x, s3.x, t);
          const y = catmullRom(s0.y, s1.y, s2.y, s3.y, t);
          const z = catmullRom(s0.z, s1.z, s2.z, s3.z, t);
          const speed = Math.max(0, catmullRom(s0.speed, s1.speed, s2.speed, s3.speed, t));
          const timeMs = s1.timeMs + (s2.timeMs - s1.timeMs) * t;
          const ageFrac = Math.min(1.0, Math.max(0.0, (nowMs - timeMs) / MAX_TRAIL_AGE_MS));
          smoothPts.push({ x, y, z, speed, ageFrac });
        }
      }
      // Append freshest tip point
      const last = buf[n - 1];
      smoothPts.push({
        x: last.x,
        y: last.y,
        z: last.z,
        speed: last.speed,
        ageFrac: Math.min(1.0, Math.max(0.0, (nowMs - last.timeMs) / MAX_TRAIL_AGE_MS)),
      });

      // Emit camera-facing ribbon triangles along the smooth curve
      const m = smoothPts.length;
      const leftPts: Array<{ x: number; y: number; z: number; a: number }> = [];
      const rightPts: Array<{ x: number; y: number; z: number; a: number }> = [];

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

        // Speed-reactive brightness & fine laser-like width (persists smoothly before fading)
        const speedNorm = Math.min(1.0, Math.max(0.0, (cur.speed - 0.15) / 2.4));
        const life = 1.0 - cur.ageFrac;
        const headTaper = i === 0 ? 0.0 : Math.min(1.0, i / 2.5);
        const alpha = Math.min(1.0, Math.pow(speedNorm, 0.65) * Math.pow(life, 0.72) * headTaper * 1.08);
        const halfW = (0.005 + 0.014 * speedNorm) * (0.30 + 0.70 * life);

        leftPts.push({ x: cur.x - sx * halfW, y: cur.y - sy * halfW, z: cur.z - sz * halfW, a: alpha });
        rightPts.push({ x: cur.x + sx * halfW, y: cur.y + sy * halfW, z: cur.z + sz * halfW, a: alpha });
      }

      for (let i = 0; i < m - 1; i++) {
        const l0 = leftPts[i];
        const r0 = rightPts[i];
        const l1 = leftPts[i + 1];
        const r1 = rightPts[i + 1];
        if (l0.a < 0.004 && l1.a < 0.004) continue;

        // Triangle 1: l0 -> r0 -> r1
        pushVert(l0.x, l0.y, l0.z, -1.0, cr, cg, cb, l0.a);
        pushVert(r0.x, r0.y, r0.z, +1.0, cr, cg, cb, r0.a);
        pushVert(r1.x, r1.y, r1.z, +1.0, cr, cg, cb, r1.a);
        // Triangle 2: l0 -> r1 -> l1
        pushVert(l0.x, l0.y, l0.z, -1.0, cr, cg, cb, l0.a);
        pushVert(r1.x, r1.y, r1.z, +1.0, cr, cg, cb, r1.a);
        pushVert(l1.x, l1.y, l1.z, -1.0, cr, cg, cb, l1.a);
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
