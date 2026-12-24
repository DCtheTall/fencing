import sparkShaderCode from "./shaders/spark.wgsl?raw";
import { type DynamicPointLight } from "./bladeTrailRenderer";

export interface ContactMarker {
  x: number;
  y: number;
  z: number;
  kind: string;
  alpha: number;
  team?: number; // 0 = P1 (Left / Red), 1 = P2 (Right / Green)
  offTarget?: boolean; // true for Foil off-target (White)
  seed?: number;
}

type Vec3 = [number, number, number];

const MAX_PARTICLES = 512;
const MAX_EFFECTS = 40;
const MAX_INSTANCES = MAX_PARTICLES + MAX_EFFECTS;
const FLOATS_PER_INSTANCE = 16; // 64 bytes per instance

const SHAPE_STREAK = 0.0;
const SHAPE_GLINT = 1.0;
const SHAPE_RING = 2.0;
const SHAPE_HALO = 3.0;

const PARTICLE_STEEL = 0;
const PARTICLE_ENERGY = 1;

interface Particle {
  alive: boolean;
  kind: number; // 0 = steel ember, 1 = hit-confirm energy spark
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  life: number;
  baseWidth: number;
  drag: number;
  gravity: number;
  r: number;
  g: number;
  b: number;
  flickerPhase: number;
  bounces: number;
}

interface EffectBurst {
  alive: boolean;
  shape: number; // SHAPE_GLINT, SHAPE_RING, SHAPE_HALO
  x: number;
  y: number;
  z: number;
  age: number;
  life: number;
  rStart: number;
  rEnd: number;
  param: number;
  hotCore: number;
  tiltRad: number;
  r: number;
  g: number;
  b: number;
  alpha: number;
  lightPower: number;
  lightRadius: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Physical blackbody cooling ramp for incandescent carbon-steel sparks:
 * `temp = 1.0` (~6000K white-hot) -> `0.65` (~3500K gold) -> `0.30` (~1800K orange) -> `0.0` (ember red).
 */
function sampleBlackbody(temp: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, temp));
  if (t > 0.65) {
    const u = (t - 0.65) / 0.35;
    return [1.0, 0.78 + 0.21 * u, 0.26 + 0.70 * u];
  }
  if (t > 0.30) {
    const u = (t - 0.30) / 0.35;
    return [1.0, 0.34 + 0.44 * u, 0.05 + 0.21 * u];
  }
  const u = t / 0.30;
  return [0.58 + 0.42 * u, 0.06 + 0.28 * u, 0.02 + 0.03 * u];
}

function normalize3(x: number, y: number, z: number): Vec3 {
  const l = Math.hypot(x, y, z);
  return l > 1e-6 ? [x / l, y / l, z / l] : [1, 0, 0];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/**
 * Next-gen WebGPU ballistic spark & hit-confirm VFX renderer.
 *
 * - Blade clashes / parries / guard blocks: 4-layer steel-on-steel impact (white-hot core flash +
 *   anamorphic glint + warm metal halo + gravity/drag/piste-bouncing blackbody embers).
 * - Scoring touches: distinct 4-layer hit-confirm (hot white core pop + expanding SDF shockwave ring +
 *   4-point impact star + low-gravity directional team-colored energy streaks in Red / Green / White).
 * - Single additive instanced draw call (`spark.wgsl`), live camera billboarding, and dynamic point-light output.
 */
export class SparkRenderer {
  private device: GPUDevice;
  private pipelineDepth: GPURenderPipeline;
  private pipelineOverlay: GPURenderPipeline;
  private instanceBuffer: GPUBuffer;
  private instanceScratch = new Float32Array(MAX_INSTANCES * FLOATS_PER_INSTANCE);

  private particles: Particle[] = [];
  private particleCursor = 0;
  private effects: EffectBurst[] = [];
  private effectCursor = 0;

  private seenSeeds = new Set<number>();
  private activeSeeds = new Set<number>();
  private lastStepMs = 0;

  constructor(
    device: GPUDevice,
    format: GPUTextureFormat,
    cameraBindGroupLayout: GPUBindGroupLayout,
  ) {
    this.device = device;
    for (let i = 0; i < MAX_PARTICLES; i++) {
      this.particles.push({
        alive: false,
        kind: PARTICLE_STEEL,
        x: 0,
        y: 0,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        age: 0,
        life: 0.4,
        baseWidth: 0.008,
        drag: 2.2,
        gravity: -9.8,
        r: 1,
        g: 1,
        b: 1,
        flickerPhase: 0,
        bounces: 0,
      });
    }
    for (let i = 0; i < MAX_EFFECTS; i++) {
      this.effects.push({
        alive: false,
        shape: SHAPE_HALO,
        x: 0,
        y: 0,
        z: 0,
        age: 0,
        life: 0.2,
        rStart: 0.04,
        rEnd: 0.3,
        param: 0.14,
        hotCore: 0.8,
        tiltRad: 0,
        r: 1,
        g: 1,
        b: 1,
        alpha: 1,
        lightPower: 0,
        lightRadius: 2.0,
      });
    }

    const module = device.createShaderModule({ code: sparkShaderCode });
    const instanceBufferLayout: GPUVertexBufferLayout = {
      arrayStride: FLOATS_PER_INSTANCE * 4,
      stepMode: "instance",
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x4" },
        { shaderLocation: 1, offset: 16, format: "float32x4" },
        { shaderLocation: 2, offset: 32, format: "float32x4" },
        { shaderLocation: 3, offset: 48, format: "float32x4" },
      ],
    };

    const additiveTarget: GPUColorTargetState = {
      format,
      blend: {
        color: { srcFactor: "src-alpha", dstFactor: "one", operation: "add" },
        alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      },
    };

    // Depth-tested pipeline for ballistic steel embers (naturally occluded behind fencers/piste)
    this.pipelineDepth = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBindGroupLayout] }),
      vertex: { module, entryPoint: "vs_main", buffers: [instanceBufferLayout] },
      fragment: { module, entryPoint: "fs_main", targets: [additiveTarget] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    // Always-visible pipeline for hit-confirm rings, core impact flashes, and slash-stars
    this.pipelineOverlay = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [cameraBindGroupLayout] }),
      vertex: { module, entryPoint: "vs_main", buffers: [instanceBufferLayout] },
      fragment: { module, entryPoint: "fs_main", targets: [additiveTarget] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });

    this.instanceBuffer = device.createBuffer({
      size: this.instanceScratch.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
  }

  public clear(): void {
    for (const p of this.particles) p.alive = false;
    for (const e of this.effects) e.alive = false;
    this.seenSeeds.clear();
  }

  private allocParticle(): Particle {
    const p = this.particles[this.particleCursor];
    this.particleCursor = (this.particleCursor + 1) % MAX_PARTICLES;
    return p;
  }

  private allocEffect(): EffectBurst {
    const e = this.effects[this.effectCursor];
    this.effectCursor = (this.effectCursor + 1) % MAX_EFFECTS;
    return e;
  }

  private spawnBurst(m: ContactMarker, saberMode: boolean): void {
    const seed =
      m.seed ??
      (((Math.round(m.x * 1000) * 73856093) ^
        (Math.round(m.y * 1000) * 19349663) ^
        (Math.round(m.z * 1000) * 83492791)) >>>
        0);
    const rng = mulberry32(seed);

    const isTouch = m.kind === "Tip Hit";
    const isCorps = m.kind === "Corps-a-Corps Halt";
    const isBeat = m.kind === "Blade Beat";
    const isGuard = m.kind === "Guard Block";
    const isBladeClash = m.kind === "Blade Contact" || isBeat || isGuard;

    if (isBladeClash) {
      // --- Realistic Steel-on-Steel 4-Layer Clash (exaggerated in Lightsaber Mode!) ---
      const heavy = isBeat || isGuard;
      const scale = (heavy ? 1.15 : 0.88) * (saberMode ? 1.85 : 1.0);

      // Layer 1: Razor-thin anamorphic white-hot glint (2-4 frames)
      const glint = this.allocEffect();
      glint.alive = true;
      glint.shape = SHAPE_GLINT;
      glint.x = m.x;
      glint.y = m.y;
      glint.z = m.z;
      glint.age = 0;
      glint.life = (heavy ? 0.085 : 0.065) * (saberMode ? 1.45 : 1.0);
      glint.rStart = 0.09 * scale;
      glint.rEnd = 0.24 * scale;
      glint.param = saberMode ? 0.34 : 0.22; // bolder plasma cross-glint in Lightsaber Mode
      glint.hotCore = 0.98;
      glint.tiltRad = (rng() - 0.5) * 0.45;
      glint.r = 1.0;
      glint.g = saberMode ? 0.96 : 0.92;
      glint.b = saberMode ? 0.86 : 0.72;
      glint.alpha = 1.0;
      glint.lightPower = (heavy ? 1.15 : 0.82) * (saberMode ? 1.65 : 1.0);
      glint.lightRadius = saberMode ? 3.4 : 2.5;

      // Layer 2: Soft warm-gold metal halo (~110-160 ms)
      const halo = this.allocEffect();
      halo.alive = true;
      halo.shape = SHAPE_HALO;
      halo.x = m.x;
      halo.y = m.y;
      halo.z = m.z;
      halo.age = 0;
      halo.life = saberMode ? 0.17 : 0.12;
      halo.rStart = 0.06 * scale;
      halo.rEnd = 0.19 * scale;
      halo.param = 0.0;
      halo.hotCore = saberMode ? 0.72 : 0.45;
      halo.tiltRad = 0;
      halo.r = 1.0;
      halo.g = saberMode ? 0.84 : 0.72;
      halo.b = saberMode ? 0.48 : 0.24;
      halo.alpha = saberMode ? 0.78 : 0.48;
      halo.lightPower = 0;
      halo.lightRadius = 0;

      // Layer 3 & 4: Ballistic glowing steel/plasma embers with gravity, drag & piste bounce
      const baseCount = heavy ? 22 + Math.floor(rng() * 10) : 12 + Math.floor(rng() * 8);
      const count = saberMode ? Math.min(48, Math.round(baseCount * 1.9)) : baseCount;
      const sprayYaw = rng() * Math.PI * 2;
      const sprayDirX = Math.cos(sprayYaw) * 0.45;
      const sprayDirZ = Math.sin(sprayYaw) * 0.45;

      for (let i = 0; i < count; i++) {
        const p = this.allocParticle();
        p.alive = true;
        p.kind = PARTICLE_STEEL;
        p.x = m.x + (rng() - 0.5) * 0.015;
        p.y = m.y + (rng() - 0.5) * 0.015;
        p.z = m.z + (rng() - 0.5) * 0.015;

        const theta = rng() * Math.PI * 2;
        const cosPhi = -0.35 + rng() * 1.35;
        const sinPhi = Math.sqrt(Math.max(0, 1 - cosPhi * cosPhi));
        const dx = sinPhi * Math.cos(theta) + sprayDirX;
        const dy = cosPhi + 0.28;
        const dz = sinPhi * Math.sin(theta) + sprayDirZ;
        const [nx, ny, nz] = normalize3(dx, dy, dz);

        const speed = (1.6 + rng() * (heavy ? 3.8 : 2.9)) * (0.8 + 0.4 * rng()) * (saberMode ? 1.45 : 1.0);
        p.vx = nx * speed;
        p.vy = ny * speed;
        p.vz = nz * speed;
        p.age = 0;
        p.life = (0.24 + rng() * 0.42) * (saberMode ? 1.25 : 1.0);
        p.baseWidth = (0.0045 + rng() * 0.0055) * (saberMode ? 1.38 : 1.0);
        p.drag = 1.9 + rng() * 1.6;
        p.gravity = -9.8;
        p.r = 1.0;
        p.g = 0.95;
        p.b = 0.85;
        p.flickerPhase = rng() * Math.PI * 2;
        p.bounces = 0;
      }
      return;
    }

    if (isTouch) {
      // --- Distinct Olympic / Fighting-Game Hit-Confirm Burst ---
      let tr = 1.0;
      let tg = 0.16;
      let tb = 0.14; // P1 (Left) Olympic Red
      if (m.offTarget) {
        tr = 0.94;
        tg = 0.97;
        tb = 1.0; // Foil Off-Target White
      } else if (m.team === 1) {
        tr = 0.12;
        tg = 0.94;
        tb = 0.48; // P2 (Right) Olympic Green
      }

      // Layer 1: Expanding crisp SDF shockwave ring (+25% scale)
      const ring = this.allocEffect();
      ring.alive = true;
      ring.shape = SHAPE_RING;
      ring.x = m.x;
      ring.y = m.y;
      ring.z = m.z;
      ring.age = 0;
      ring.life = 0.25;
      ring.rStart = 0.044;
      ring.rEnd = 0.425;
      ring.param = 0.14;
      ring.hotCore = 0.72;
      ring.tiltRad = 0;
      ring.r = tr;
      ring.g = tg;
      ring.b = tb;
      ring.alpha = 0.95;
      ring.lightPower = 0.95;
      ring.lightRadius = 3.0;

      // Layer 2: Stylized 4-point impact slash-star (white core, team rim, +25% scale)
      const star = this.allocEffect();
      star.alive = true;
      star.shape = SHAPE_GLINT;
      star.x = m.x;
      star.y = m.y;
      star.z = m.z;
      star.age = 0;
      star.life = 0.16;
      star.rStart = 0.075;
      star.rEnd = 0.35;
      star.param = 0.82; // bold 4-point anime hit star
      star.hotCore = 0.92;
      star.tiltRad = (rng() - 0.5) * 0.7;
      star.r = tr;
      star.g = tg;
      star.b = tb;
      star.alpha = 1.0;
      star.lightPower = 0;
      star.lightRadius = 0;

      // Layer 3: Radial team-colored light halo (+25% scale)
      const halo = this.allocEffect();
      halo.alive = true;
      halo.shape = SHAPE_HALO;
      halo.x = m.x;
      halo.y = m.y;
      halo.z = m.z;
      halo.age = 0;
      halo.life = 0.22;
      halo.rStart = 0.10;
      halo.rEnd = 0.325;
      halo.param = 0;
      halo.hotCore = 0.45;
      halo.tiltRad = 0;
      halo.r = tr;
      halo.g = tg;
      halo.b = tb;
      halo.alpha = 0.45;
      halo.lightPower = 0;
      halo.lightRadius = 0;

      // Layer 4: Sleek low-gravity directional energy sparks (+25% burst reach & width)
      const count = 20;
      for (let i = 0; i < count; i++) {
        const p = this.allocParticle();
        p.alive = true;
        p.kind = PARTICLE_ENERGY;
        p.x = m.x;
        p.y = m.y;
        p.z = m.z;

        const theta = (i / count) * Math.PI * 2 + (rng() - 0.5) * 0.28;
        const cosPhi = -0.85 + rng() * 1.7;
        const sinPhi = Math.sqrt(Math.max(0, 1 - cosPhi * cosPhi));
        const speed = (1.8 + rng() * 2.6) * 1.25;
        p.vx = sinPhi * Math.cos(theta) * speed;
        p.vy = cosPhi * speed;
        p.vz = sinPhi * Math.sin(theta) * speed;
        p.age = 0;
        p.life = 0.22 + rng() * 0.18;
        p.baseWidth = (0.007 + rng() * 0.005) * 1.25;
        p.drag = 4.6 + rng() * 1.8;
        p.gravity = -2.2;
        p.r = tr;
        p.g = tg;
        p.b = tb;
        p.flickerPhase = rng() * Math.PI * 2;
        p.bounces = 0;
      }
      return;
    }

    if (isCorps) {
      // Soft magenta pulse ring for Corps-a-Corps halt
      const ring = this.allocEffect();
      ring.alive = true;
      ring.shape = SHAPE_RING;
      ring.x = m.x;
      ring.y = m.y;
      ring.z = m.z;
      ring.age = 0;
      ring.life = 0.26;
      ring.rStart = 0.05;
      ring.rEnd = 0.36;
      ring.param = 0.16;
      ring.hotCore = 0.5;
      ring.tiltRad = 0;
      ring.r = 1.0;
      ring.g = 0.26;
      ring.b = 0.78;
      ring.alpha = 0.75;
      ring.lightPower = 0.45;
      ring.lightRadius = 2.0;
    }
  }

  /**
   * Ingests new contact markers, advances ballistic spark physics & effect timers,
   * and prepares instance data for drawing and dynamic lighting.
   */
  public step(markers: ContactMarker[], saberMode: boolean = false): void {
    const nowMs = performance.now();
    const dt =
      this.lastStepMs > 0
        ? Math.min(0.05, Math.max(0.001, (nowMs - this.lastStepMs) * 0.001))
        : 1 / 60;
    this.lastStepMs = nowMs;

    // Spawn bursts once per newly arrived marker seed
    this.activeSeeds.clear();
    for (const m of markers) {
      const seed =
        m.seed ??
        (((Math.round(m.x * 1000) * 73856093) ^
          (Math.round(m.y * 1000) * 19349663) ^
          (Math.round(m.z * 1000) * 83492791)) >>>
          0);
      this.activeSeeds.add(seed);
      if (!this.seenSeeds.has(seed)) {
        this.seenSeeds.add(seed);
        this.spawnBurst(m, saberMode);
      }
    }
    // Prune expired seeds so repeated deterministic replays/resets spawn fresh bursts cleanly
    for (const s of this.seenSeeds) {
      if (!this.activeSeeds.has(s)) {
        this.seenSeeds.delete(s);
      }
    }

    // Step ballistic particles (gravity + air drag + subtle curl jitter + piste floor bounce)
    for (const p of this.particles) {
      if (!p.alive) continue;
      p.age += dt;
      if (p.age >= p.life) {
        p.alive = false;
        continue;
      }

      const dragFactor = Math.exp(-p.drag * dt);
      p.vx *= dragFactor;
      p.vy = p.vy * dragFactor + p.gravity * dt;
      p.vz *= dragFactor;

      // Subtle high-frequency air turbulence on light steel embers
      if (p.kind === PARTICLE_STEEL) {
        const t = p.age * 18.0 + p.flickerPhase;
        p.vx += Math.sin(t) * 0.45 * dt;
        p.vz += Math.cos(t * 1.17) * 0.45 * dt;
      }

      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;

      // Piste floor bounce at Y = 0.004 m (skittering hot steel sparks!)
      if (p.kind === PARTICLE_STEEL && p.y < 0.004 && p.vy < 0) {
        p.y = 0.004;
        p.vy = -p.vy * 0.46;
        p.vx *= 0.76;
        p.vz *= 0.76;
        p.bounces++;
      }
    }

    // Step analytical effects (flashes, glints, shockwave rings, halos)
    for (const e of this.effects) {
      if (!e.alive) continue;
      e.age += dt;
      if (e.age >= e.life) {
        e.alive = false;
      }
    }
  }

  /**
   * Returns up to `maxLights` active dynamic point lights from live clash flashes and touch pulses.
   */
  public getDynamicLights(maxLights: number = 4): DynamicPointLight[] {
    const out: DynamicPointLight[] = [];
    for (const e of this.effects) {
      if (!e.alive || e.lightPower <= 0.01) continue;
      const frac = Math.min(1, e.age / e.life);
      const decay = Math.pow(1 - frac, 1.8);
      const intensity = e.lightPower * decay;
      if (intensity < 0.03) continue;
      out.push({
        x: e.x,
        y: e.y,
        z: e.z,
        r: e.r,
        g: e.g,
        b: e.b,
        intensity,
        radius: e.lightRadius,
      });
      if (out.length >= maxLights) break;
    }
    return out;
  }

  /**
   * Uploads all active spark & effect instances and renders in two crisp additive passes:
   *  1. Depth-tested ballistic steel embers (naturally occluded behind fencers/piste)
   *  2. Always-visible hit-confirm shockwave rings, core flashes, and energy bursts
   */
  public draw(
    pass: GPURenderPassEncoder,
    cameraBindGroup: GPUBindGroup,
    eyePos: Vec3,
  ): void {
    const out = this.instanceScratch;
    let depthCount = 0;

    const writeInstance = (
      slot: number,
      cx: number,
      cy: number,
      cz: number,
      shape: number,
      ux: number,
      uy: number,
      uz: number,
      param: number,
      vx: number,
      vy: number,
      vz: number,
      hotCore: number,
      r: number,
      g: number,
      b: number,
      a: number,
    ) => {
      if (slot >= MAX_INSTANCES) return;
      const o = slot * FLOATS_PER_INSTANCE;
      out[o + 0] = cx;
      out[o + 1] = cy;
      out[o + 2] = cz;
      out[o + 3] = shape;
      out[o + 4] = ux;
      out[o + 5] = uy;
      out[o + 6] = uz;
      out[o + 7] = param;
      out[o + 8] = vx;
      out[o + 9] = vy;
      out[o + 10] = vz;
      out[o + 11] = hotCore;
      out[o + 12] = r;
      out[o + 13] = g;
      out[o + 14] = b;
      out[o + 15] = a;
    };

    const emitParticle = (p: Particle, slot: number): boolean => {
      const lifeFrac = p.age / p.life;
      const rem = 1.0 - lifeFrac;
      const speed = Math.hypot(p.vx, p.vy, p.vz);

      // Velocity-aligned motion-blur stretch: fast sparks -> crisp needles, slow embers -> glowing beads
      const dir: Vec3 = speed > 0.04 ? [p.vx / speed, p.vy / speed, p.vz / speed] : [0, 1, 0];
      const stretchSec = p.kind === PARTICLE_STEEL ? 0.024 : 0.032;
      const halfLen = Math.max(p.baseWidth * 1.25, Math.min(0.18, speed * stretchSec));
      const halfW = p.baseWidth * (0.45 + 0.55 * rem);

      // Camera-facing perpendicular side axis
      const toCam = normalize3(eyePos[0] - p.x, eyePos[1] - p.y, eyePos[2] - p.z);
      let side = cross3(dir, toCam);
      const sideLen = Math.hypot(side[0], side[1], side[2]);
      if (sideLen > 1e-4) {
        side = [side[0] / sideLen, side[1] / sideLen, side[2] / sideLen];
      } else {
        side = [0, 1, 0];
      }

      // Center shifted slightly behind tip so head sits at exact particle position
      const cx = p.x - dir[0] * halfLen * 0.5;
      const cy = p.y - dir[1] * halfLen * 0.5;
      const cz = p.z - dir[2] * halfLen * 0.5;

      let r = p.r;
      let g = p.g;
      let b = p.b;
      let alpha = Math.pow(rem, 0.72);
      let hotCore = 0.78;

      if (p.kind === PARTICLE_STEEL) {
        // Blackbody temperature cooling + carbon-steel shimmer
        const shimmer = 0.82 + 0.18 * Math.sin(p.age * 46.0 + p.flickerPhase);
        const temp = Math.max(0, Math.min(1, Math.pow(rem, 0.78) * 1.05));
        [r, g, b] = sampleBlackbody(temp);
        alpha = Math.min(1.0, Math.pow(rem, 0.68) * shimmer * 1.15);
        hotCore = 0.35 + 0.60 * temp;
      } else {
        alpha = Math.min(1.0, Math.pow(rem, 0.80) * 1.1);
        hotCore = 0.55 + 0.35 * rem;
      }

      writeInstance(
        slot,
        cx,
        cy,
        cz,
        SHAPE_STREAK,
        dir[0] * halfLen,
        dir[1] * halfLen,
        dir[2] * halfLen,
        0.0,
        side[0] * halfW,
        side[1] * halfW,
        side[2] * halfW,
        hotCore,
        r,
        g,
        b,
        alpha,
      );
      return true;
    };

    // Pass 1: Depth-tested ballistic steel embers
    for (const p of this.particles) {
      if (!p.alive || p.kind !== PARTICLE_STEEL) continue;
      if (depthCount < MAX_INSTANCES && emitParticle(p, depthCount)) {
        depthCount++;
      }
    }

    // Pass 2: Always-visible hit-confirm energy sparks + core flashes, glints, shockwave rings, halos
    let totalCount = depthCount;
    for (const p of this.particles) {
      if (!p.alive || p.kind !== PARTICLE_ENERGY) continue;
      if (totalCount < MAX_INSTANCES && emitParticle(p, totalCount)) {
        totalCount++;
      }
    }

    for (const e of this.effects) {
      if (!e.alive || totalCount >= MAX_INSTANCES) continue;
      const frac = Math.min(1, e.age / e.life);
      const easeOut = 1 - Math.pow(1 - frac, 3);
      const radius = e.rStart + (e.rEnd - e.rStart) * easeOut;
      const alpha = e.alpha * Math.pow(1 - frac, e.shape === SHAPE_RING ? 1.25 : 1.5);

      // Camera-facing orthonormal billboard basis (optionally rotated by tiltRad)
      const toCam = normalize3(eyePos[0] - e.x, eyePos[1] - e.y, eyePos[2] - e.z);
      const worldUp: Vec3 = Math.abs(toCam[1]) > 0.92 ? [1, 0, 0] : [0, 1, 0];
      const right0 = normalize3(...cross3(worldUp, toCam));
      const up0 = normalize3(...cross3(toCam, right0));

      const ct = Math.cos(e.tiltRad);
      const st = Math.sin(e.tiltRad);
      const ux = (right0[0] * ct + up0[0] * st) * radius;
      const uy = (right0[1] * ct + up0[1] * st) * radius;
      const uz = (right0[2] * ct + up0[2] * st) * radius;
      const vx = (-right0[0] * st + up0[0] * ct) * radius;
      const vy = (-right0[1] * st + up0[1] * ct) * radius;
      const vz = (-right0[2] * st + up0[2] * ct) * radius;

      // Shrink ring thickness slightly as it expands
      const param = e.shape === SHAPE_RING ? e.param * (1.0 - 0.45 * frac) : e.param;

      writeInstance(
        totalCount,
        e.x,
        e.y,
        e.z,
        e.shape,
        ux,
        uy,
        uz,
        param,
        vx,
        vy,
        vz,
        e.hotCore,
        e.r,
        e.g,
        e.b,
        alpha,
      );
      totalCount++;
    }

    if (totalCount === 0) return;

    this.device.queue.writeBuffer(
      this.instanceBuffer,
      0,
      this.instanceScratch.buffer as ArrayBuffer,
      0,
      totalCount * FLOATS_PER_INSTANCE * 4,
    );

    if (depthCount > 0) {
      pass.setPipeline(this.pipelineDepth);
      pass.setBindGroup(0, cameraBindGroup);
      pass.setVertexBuffer(0, this.instanceBuffer);
      pass.draw(6, depthCount, 0, 0);
    }

    const overlayCount = totalCount - depthCount;
    if (overlayCount > 0) {
      pass.setPipeline(this.pipelineOverlay);
      pass.setBindGroup(0, cameraBindGroup);
      pass.setVertexBuffer(0, this.instanceBuffer);
      pass.draw(6, overlayCount, 0, depthCount);
    }
  }
}
