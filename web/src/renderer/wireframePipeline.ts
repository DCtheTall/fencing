import boneShaderCode from "./shaders/bone.wgsl?raw";
import lineShaderCode from "./shaders/line.wgsl?raw";
import prismShaderCode from "./shaders/prism.wgsl?raw";
import bladeTrailShaderCode from "./shaders/bladeTrail.wgsl?raw";
import { buildPisteLineVertices } from "./pisteGeometry";
import { Model3DRenderer, type FencerGender } from "./model3dRenderer";
export type { FencerGender };
import { BladeTrailRenderer } from "./bladeTrailRenderer";

const MAX_BONES = 256;
const BONE_BYTE_STRIDE = 32; // 8 * f32
const MAX_PRISMS = 8;
const PRISM_VERTS_PER_BODY = 8;
const PRISM_VERT_STRIDE = 16; // 4 * f32 (pos: vec3, style: f32)
const MAX_SPARK_QUADS = 768; // 768 glowing camera-facing quads (4608 vertices * 8 floats)
const SPARK_FLOATS_PER_VERT = 8; // pos(3) + vCross(1) + color(4)

// Fast deterministic PRNG (Mulberry32) for per-burst spark variation
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// 12 evenly distributed 3D unit directions (icosahedron vertices) used as jittered base rays
const SPARK_DIRS: ReadonlyArray<readonly [number, number, number]> = (() => {
  const phi = (1 + Math.sqrt(5)) * 0.5;
  const raw: Array<[number, number, number]> = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
  ];
  return raw.map(([x, y, z]) => {
    const l = Math.hypot(x, y, z);
    return [x / l, y / l, z / l] as const;
  });
})();

export interface ContactMarker {
  x: number;
  y: number;
  z: number;
  alpha: number;
  seed?: number; // PRNG seed for organic per-burst spark randomization
  team?: 0 | 1; // Scoring fencer for Tip Hit (0 = P1 blue, 1 = P2 red)
  kind:
    | "Blade Beat"
    | "Blade Contact"
    | "Guard Block"
    | "Corps-a-Corps Halt"
    | "Body Deflect"
    | "Tip Hit";
}

export type WireframeStyle = "cylinder12" | "octaTaper" | "hexPrism" | "doubleRing" | "model3d" | "cel3d";
type WireframeMeshKey = Exclude<WireframeStyle, "model3d" | "cel3d">;

export interface CylinderMesh {
  vertices: Float32Array;
  wireIndices: Uint16Array;
  solidIndices: Uint16Array;
}

/**
 * Generates selectable unit wireframe bone meshes (y in [0, 1], radius ~ 1.0)
 * with zero diagonal cross-hatching so the user can compare visual styles live:
 * - `cylinder12`: Classic 12-sided cylinder (top/bottom rings + 6 struts)
 * - `octaTaper`: 8-sided tapered athletic limb (wider center ring, tapered joint ends)
 * - `hexPrism`: Minimalist 6-sided hexagonal prism (ultra-clean broadcast readability)
 * - `doubleRing`: 12-sided structural cage with mid-section ring + 4 cardinal struts
 */
export function createWireframeMesh(style: WireframeStyle): CylinderMesh {
  if (style === "octaTaper") {
    return buildRingStackMesh(8, [
      { y: 0.0, r: 0.72 },
      { y: 0.5, r: 1.08 },
      { y: 1.0, r: 0.72 },
    ], 1);
  }
  if (style === "hexPrism") {
    return buildRingStackMesh(6, [
      { y: 0.0, r: 1.0 },
      { y: 1.0, r: 1.0 },
    ], 1);
  }
  if (style === "doubleRing") {
    return buildRingStackMesh(12, [
      { y: 0.0, r: 1.0 },
      { y: 0.5, r: 1.0 },
      { y: 1.0, r: 1.0 },
    ], 3);
  }
  // Default: cylinder12
  return buildRingStackMesh(12, [
    { y: 0.0, r: 1.0 },
    { y: 1.0, r: 1.0 },
  ], 2);
}

/** Convenience wrapper preserving default 12-segment unit cylinder helper. */
export function createUnitCylinderMesh(segments = 12): CylinderMesh {
  return buildRingStackMesh(segments, [
    { y: 0.0, r: 1.0 },
    { y: 1.0, r: 1.0 },
  ], 2);
}

function buildRingStackMesh(
  segments: number,
  rings: Array<{ y: number; r: number }>,
  strutStep: number,
): CylinderMesh {
  const vertices: number[] = [];
  for (const ring of rings) {
    for (let i = 0; i < segments; i++) {
      const angle = (i / segments) * Math.PI * 2;
      vertices.push(Math.cos(angle) * ring.r, ring.y, Math.sin(angle) * ring.r);
    }
  }

  const wireIndices: number[] = [];
  const solidIndices: number[] = [];

  // Ring loops
  for (let rIdx = 0; rIdx < rings.length; rIdx++) {
    const base = rIdx * segments;
    for (let i = 0; i < segments; i++) {
      const next = (i + 1) % segments;
      wireIndices.push(base + i, base + next);
    }
  }

  // Longitudinal struts & solid quads between consecutive rings
  for (let rIdx = 0; rIdx < rings.length - 1; rIdx++) {
    const lo = rIdx * segments;
    const hi = (rIdx + 1) * segments;
    for (let i = 0; i < segments; i++) {
      const next = (i + 1) % segments;
      if (i % strutStep === 0) {
        wireIndices.push(lo + i, hi + i);
      }
      solidIndices.push(lo + i, lo + next, hi + next, lo + i, hi + next, hi + i);
    }
  }

  return {
    vertices: new Float32Array(vertices),
    wireIndices: new Uint16Array(wireIndices),
    solidIndices: new Uint16Array(solidIndices),
  };
}

interface MeshGpuBuffers {
  vertexBuffer: GPUBuffer;
  wireIndexBuffer: GPUBuffer;
  wireIndexCount: number;
  solidIndexBuffer: GPUBuffer;
  solidIndexCount: number;
}

export class WireframeRenderer {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private depthTexture: GPUTexture;
  private width = 1;
  private height = 1;

  private cameraBuffer: GPUBuffer;
  private boneStorageBuffer: GPUBuffer;

  private meshCache: Record<WireframeMeshKey, MeshGpuBuffers>;
  private activeStyle: WireframeStyle = "model3d";
  private model3d: Model3DRenderer;
  private bladeTrails: BladeTrailRenderer;

  private pisteVertexBuffer: GPUBuffer;
  private pisteVertexCount: number;
  private markerVertexBuffer: GPUBuffer;
  private markerScratch = new Float32Array(MAX_SPARK_QUADS * 6 * SPARK_FLOATS_PER_VERT);

  private prismVertexBuffer: GPUBuffer;
  private prismWireIndexBuffer: GPUBuffer;
  private prismSolidIndexBuffer: GPUBuffer;

  private boneBindGroup: GPUBindGroup;
  private lineBindGroup: GPUBindGroup;

  private depthPrepassPipeline: GPURenderPipeline;
  private wireframePipeline: GPURenderPipeline;
  private prismDepthPipeline: GPURenderPipeline;
  private prismWirePipeline: GPURenderPipeline;
  private pistePipeline: GPURenderPipeline;
  private sparkPipeline: GPURenderPipeline;

  public enableDepthPrepass = true;

  private constructor(
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    width: number,
    height: number,
    fencerGender: FencerGender = "female",
  ) {
    this.device = device;
    this.context = context;
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);

    this.depthTexture = this.createDepthTexture(this.width, this.height);

    this.cameraBuffer = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.boneStorageBuffer = device.createBuffer({
      size: MAX_BONES * BONE_BYTE_STRIDE,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const uploadMesh = (mesh: CylinderMesh): MeshGpuBuffers => {
      const vertexBuffer = device.createBuffer({
        size: mesh.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(
        vertexBuffer,
        0,
        mesh.vertices.buffer as ArrayBuffer,
        mesh.vertices.byteOffset,
        mesh.vertices.byteLength,
      );

      const wireIndexBuffer = device.createBuffer({
        size: Math.ceil(mesh.wireIndices.byteLength / 4) * 4,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(
        wireIndexBuffer,
        0,
        mesh.wireIndices.buffer as ArrayBuffer,
        mesh.wireIndices.byteOffset,
        mesh.wireIndices.byteLength,
      );

      const solidIndexBuffer = device.createBuffer({
        size: Math.ceil(mesh.solidIndices.byteLength / 4) * 4,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(
        solidIndexBuffer,
        0,
        mesh.solidIndices.buffer as ArrayBuffer,
        mesh.solidIndices.byteOffset,
        mesh.solidIndices.byteLength,
      );

      return {
        vertexBuffer,
        wireIndexBuffer,
        wireIndexCount: mesh.wireIndices.length,
        solidIndexBuffer,
        solidIndexCount: mesh.solidIndices.length,
      };
    };

    this.meshCache = {
      cylinder12: uploadMesh(createWireframeMesh("cylinder12")),
      octaTaper: uploadMesh(createWireframeMesh("octaTaper")),
      hexPrism: uploadMesh(createWireframeMesh("hexPrism")),
      doubleRing: uploadMesh(createWireframeMesh("doubleRing")),
    };

    const piste = buildPisteLineVertices();
    this.pisteVertexCount = piste.vertexCount;
    this.pisteVertexBuffer = device.createBuffer({
      size: piste.data.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.pisteVertexBuffer,
      0,
      piste.data.buffer as ArrayBuffer,
      piste.data.byteOffset,
      piste.data.byteLength,
    );

    this.markerVertexBuffer = device.createBuffer({
      size: this.markerScratch.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // Oriented trapezoidal torso prism buffers (up to MAX_PRISMS bodies, 8 vertices each)
    this.prismVertexBuffer = device.createBuffer({
      size: MAX_PRISMS * PRISM_VERTS_PER_BODY * PRISM_VERT_STRIDE,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const prismWireIdx: number[] = [];
    const prismSolidIdx: number[] = [];
    for (let p = 0; p < MAX_PRISMS; p++) {
      const b = p * 8;
      // Waist ring, shoulder ring, and 4 angled corner struts (zero diagonals)
      prismWireIdx.push(
        b + 0, b + 1, b + 1, b + 2, b + 2, b + 3, b + 3, b + 0,
        b + 4, b + 5, b + 5, b + 6, b + 6, b + 7, b + 7, b + 4,
        b + 0, b + 4, b + 1, b + 5, b + 2, b + 6, b + 3, b + 7,
      );
      // 6 faces (12 triangles) for solid inner depth-prepass
      prismSolidIdx.push(
        b + 0, b + 2, b + 1, b + 0, b + 3, b + 2,
        b + 4, b + 5, b + 6, b + 4, b + 6, b + 7,
        b + 0, b + 1, b + 5, b + 0, b + 5, b + 4,
        b + 1, b + 2, b + 6, b + 1, b + 6, b + 5,
        b + 2, b + 3, b + 7, b + 2, b + 7, b + 6,
        b + 3, b + 0, b + 4, b + 3, b + 4, b + 7,
      );
    }
    const prismWireArr = new Uint16Array(prismWireIdx);
    const prismSolidArr = new Uint16Array(prismSolidIdx);
    this.prismWireIndexBuffer = device.createBuffer({
      size: Math.ceil(prismWireArr.byteLength / 4) * 4,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.prismWireIndexBuffer,
      0,
      prismWireArr.buffer as ArrayBuffer,
      prismWireArr.byteOffset,
      prismWireArr.byteLength,
    );
    this.prismSolidIndexBuffer = device.createBuffer({
      size: Math.ceil(prismSolidArr.byteLength / 4) * 4,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.prismSolidIndexBuffer,
      0,
      prismSolidArr.buffer as ArrayBuffer,
      prismSolidArr.byteOffset,
      prismSolidArr.byteLength,
    );

    const boneModule = device.createShaderModule({ code: boneShaderCode });
    const lineModule = device.createShaderModule({ code: lineShaderCode });
    const prismModule = device.createShaderModule({ code: prismShaderCode });

    const boneBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      ],
    });
    const lineBindGroupLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
    });

    this.boneBindGroup = device.createBindGroup({
      layout: boneBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: { buffer: this.boneStorageBuffer } },
      ],
    });
    this.lineBindGroup = device.createBindGroup({
      layout: lineBindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: this.cameraBuffer } }],
    });

    const boneLayout = device.createPipelineLayout({ bindGroupLayouts: [boneBindGroupLayout] });
    const lineLayout = device.createPipelineLayout({ bindGroupLayouts: [lineBindGroupLayout] });

    const cylVertexLayout: GPUVertexBufferLayout = {
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
    };

    this.depthPrepassPipeline = device.createRenderPipeline({
      layout: boneLayout,
      vertex: { module: boneModule, entryPoint: "vs_depth", buffers: [cylVertexLayout] },
      fragment: { module: boneModule, entryPoint: "fs_depth", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    this.wireframePipeline = device.createRenderPipeline({
      layout: boneLayout,
      vertex: { module: boneModule, entryPoint: "vs_wire", buffers: [cylVertexLayout] },
      fragment: { module: boneModule, entryPoint: "fs_wire", targets: [{ format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    const prismVertexLayout: GPUVertexBufferLayout = {
      arrayStride: PRISM_VERT_STRIDE,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32" },
      ],
    };

    this.prismDepthPipeline = device.createRenderPipeline({
      layout: lineLayout,
      vertex: { module: prismModule, entryPoint: "vs_depth", buffers: [prismVertexLayout] },
      fragment: { module: prismModule, entryPoint: "fs_depth", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
        depthBias: 2,
        depthBiasSlopeScale: 1.5,
      },
    });

    this.prismWirePipeline = device.createRenderPipeline({
      layout: lineLayout,
      vertex: { module: prismModule, entryPoint: "vs_wire", buffers: [prismVertexLayout] },
      fragment: { module: prismModule, entryPoint: "fs_wire", targets: [{ format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    this.pistePipeline = device.createRenderPipeline({
      layout: lineLayout,
      vertex: {
        module: lineModule,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: { module: lineModule, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    const sparkModule = device.createShaderModule({ code: bladeTrailShaderCode });
    this.sparkPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [lineBindGroupLayout] }),
      vertex: {
        module: sparkModule,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: SPARK_FLOATS_PER_VERT * 4,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32" },
              { shaderLocation: 2, offset: 16, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module: sparkModule,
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
      primitive: { topology: "triangle-list", cullMode: "none" },
      // Render sparks cleanly on top of fencer/blade geometry so touches are never occluded by torso/mask
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });

    this.model3d = new Model3DRenderer(device, format, fencerGender);
    this.model3d.loadAssets().catch((err) => {
      console.error("[Model3DRenderer] Failed to load 3D GLB assets:", err);
    });
    this.bladeTrails = new BladeTrailRenderer(device, format, lineBindGroupLayout);
  }

  public static async create(
    canvas: HTMLCanvasElement,
    fencerGender: FencerGender = "female",
  ): Promise<WireframeRenderer> {
    if (!navigator.gpu) {
      throw new Error("WebGPU is not supported in this browser. Use Chrome, Edge, or Safari with WebGPU enabled.");
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error("No suitable WebGPU adapter found.");
    }
    const device = await adapter.requestDevice();
    const context = canvas.getContext("webgpu");
    if (!context) {
      throw new Error("Failed to acquire WebGPU canvas context.");
    }
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: "opaque" });
    return new WireframeRenderer(device, context, format, canvas.width, canvas.height, fencerGender);
  }

  public setWireframeStyle(style: WireframeStyle): void {
    this.activeStyle = style;
  }

  public setWeapon(weapon: "epee" | "foil" | "sabre"): void {
    this.model3d.setWeapon(weapon);
  }

  public setFrenchGrip(idx: 0 | 1, enabled: boolean): void {
    this.model3d.setFrenchGrip(idx, enabled);
  }

  public setShoeColor(idx: 0 | 1, rgb: [number, number, number] | null): void {
    this.model3d.setShoeColor(idx, rgb);
  }

  public setTouchLights(p1Valid: boolean, p2Valid: boolean, p1Off: boolean, p2Off: boolean): void {
    this.model3d.setTouchLights(p1Valid, p2Valid, p1Off, p2Off);
  }

  public setOverheadLight(enabled: boolean): void {
    this.model3d.overheadLightEnabled = enabled;
  }

  private createDepthTexture(w: number, h: number): GPUTexture {
    return this.device.createTexture({
      size: [w, h],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  public resize(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.depthTexture.destroy();
    this.depthTexture = this.createDepthTexture(w, h);
  }

  public render(
    viewProj: Float32Array,
    boneFloatView: Float32Array,
    boneCount: number,
    torsoFloatView?: Float32Array,
    torsoCount = 0,
    markers: ContactMarker[] = [],
  ): void {
    const clampedBones = Math.min(boneCount, MAX_BONES);
    const clampedPrisms = Math.min(torsoCount, MAX_PRISMS);
    this.device.queue.writeBuffer(this.cameraBuffer, 0, viewProj.buffer as ArrayBuffer, viewProj.byteOffset, 64);
    if (clampedBones > 0) {
      this.device.queue.writeBuffer(
        this.boneStorageBuffer,
        0,
        boneFloatView.buffer as ArrayBuffer,
        boneFloatView.byteOffset,
        clampedBones * BONE_BYTE_STRIDE,
      );
    }
    if (clampedPrisms > 0 && torsoFloatView) {
      this.device.queue.writeBuffer(
        this.prismVertexBuffer,
        0,
        torsoFloatView.buffer as ArrayBuffer,
        torsoFloatView.byteOffset,
        clampedPrisms * PRISM_VERTS_PER_BODY * PRISM_VERT_STRIDE,
      );
    }

    // Build 3D wireframe octahedron/burst lines for active blade contact markers
    let markerVerts = 0;
    const maxSparkVerts = MAX_SPARK_QUADS * 6;
    const pushSparkVert = (
      x: number,
      y: number,
      z: number,
      vCross: number,
      r: number,
      g: number,
      b: number,
      a: number,
    ) => {
      const off = markerVerts * SPARK_FLOATS_PER_VERT;
      this.markerScratch[off + 0] = x;
      this.markerScratch[off + 1] = y;
      this.markerScratch[off + 2] = z;
      this.markerScratch[off + 3] = vCross;
      this.markerScratch[off + 4] = r;
      this.markerScratch[off + 5] = g;
      this.markerScratch[off + 6] = b;
      this.markerScratch[off + 7] = a;
      markerVerts++;
    };

    // Approximate camera world position for spark quad billboarding
    const camX = 0.0;
    const camY = 1.9;
    const camZ = 5.5;

    const pushSparkQuad = (
      x0: number,
      y0: number,
      z0: number,
      x1: number,
      y1: number,
      z1: number,
      w0: number,
      w1: number,
      r1: number,
      g1: number,
      b1: number,
      a0: number,
      a1: number,
      r0 = r1,
      g0 = g1,
      b0 = b1,
    ) => {
      if (markerVerts + 6 > maxSparkVerts) return;
      const rx = x1 - x0;
      const ry = y1 - y0;
      const rz = z1 - z0;
      const mx = 0.5 * (x0 + x1);
      const my = 0.5 * (y0 + y1);
      const mz = 0.5 * (z0 + z1);
      const vx = camX - mx;
      const vy = camY - my;
      const vz = camZ - mz;
      // Cross(rayDir, toCam) -> billboard side vector perpendicular to spark streak
      let sx = ry * vz - rz * vy;
      let sy = rz * vx - rx * vz;
      let sz = rx * vy - ry * vx;
      const sl = Math.hypot(sx, sy, sz);
      if (sl < 1e-5) {
        sx = 0;
        sy = 1;
        sz = 0;
      } else {
        sx /= sl;
        sy /= sl;
        sz /= sl;
      }

      const l0x = x0 - sx * w0, l0y = y0 - sy * w0, l0z = z0 - sz * w0;
      const r0x = x0 + sx * w0, r0y = y0 + sy * w0, r0z = z0 + sz * w0;
      const l1x = x1 - sx * w1, l1y = y1 - sy * w1, l1z = z1 - sz * w1;
      const r1x = x1 + sx * w1, r1y = y1 + sy * w1, r1z = z1 + sz * w1;

      pushSparkVert(l0x, l0y, l0z, -1, r0, g0, b0, a0);
      pushSparkVert(r0x, r0y, r0z, 1, r0, g0, b0, a0);
      pushSparkVert(r1x, r1y, r1z, 1, r1, g1, b1, a1);

      pushSparkVert(l0x, l0y, l0z, -1, r0, g0, b0, a0);
      pushSparkVert(r1x, r1y, r1z, 1, r1, g1, b1, a1);
      pushSparkVert(l1x, l1y, l1z, -1, r1, g1, b1, a1);
    };

    for (const m of markers) {
      // Render fast radial sparks for blade contacts/guards (white), touches (team blue/red), and corps-a-corps (pink)
      const isTouch = m.kind === "Tip Hit";
      const isCorps = m.kind === "Corps-a-Corps Halt";
      const isBladeClash =
        m.kind === "Blade Contact" || m.kind === "Blade Beat" || m.kind === "Guard Block";
      if (!isTouch && !isCorps && !isBladeClash) continue;

      // PRNG per-burst state: randomize overall burst size ±15% (10-20% range) + 3D orientation & rays
      const rng = mulberry32(
        m.seed ?? (((m.x * 73856093) ^ (m.y * 19349663) ^ (m.z * 83492791)) >>> 0),
      );
      const burstSizeScale = 0.85 + rng() * 0.30; // 0.85x..1.15x (±15%) overall burst size variation

      const isMajor = isTouch || isCorps;
      const age = Math.min(1.0, Math.max(0.0, 1.0 - m.alpha));
      const fade = Math.pow(Math.max(0.0, m.alpha), 0.52);
      // Fast ease-out radial expansion: outer tip bursts out immediately, inner tail chases behind
      const outerT = 1.0 - Math.pow(1.0 - age, 3.0);
      const innerT = Math.pow(age, 1.35);
      const maxR = (isMajor ? 0.38 : m.kind === "Blade Beat" ? 0.28 : 0.24) * burstSizeScale;
      const baseHalfW = (isMajor ? 0.017 : 0.011) * burstSizeScale;

      // Blade clashes: blazing white at peak brightness, cooling into incandescent yellow trails
      const coolT = Math.min(1.0, age * 1.15);
      let r = 1.0;
      let g = 0.99 - 0.14 * coolT;
      let b = 0.96 - 0.72 * coolT;
      let tailR = 1.0;
      let tailG = 0.74;
      let tailB = 0.08;
      if (isTouch) {
        if (m.team === 1) {
          // P2 (Right) vivid Olympic emerald green
          r = 0.12;
          g = 0.94;
          b = 0.48;
        } else {
          // P1 (Left) vivid Olympic crimson red
          r = 1.0;
          g = 0.16;
          b = 0.14;
        }
        tailR = r;
        tailG = g;
        tailB = b;
      } else if (isCorps) {
        // Corps-a-corps halt: vivid hot pink
        r = 1.0;
        g = 0.24;
        b = 0.78;
        tailR = r;
        tailG = g;
        tailB = b;
      }

      // Brief central impact flash star right at the contact/touch point
      const flashDur = isMajor ? 0.55 : 0.42;
      if (age < flashDur) {
        const flashR = (isMajor ? 0.08 : 0.048) * burstSizeScale * (1.0 - age / flashDur);
        const flashA = Math.min(1.0, (1.0 - age / flashDur) * 1.25);
        pushSparkQuad(
          m.x - flashR, m.y, m.z,
          m.x + flashR, m.y, m.z,
          flashR * 0.55, flashR * 0.55,
          r, g, b, flashA, flashA,
        );
        pushSparkQuad(
          m.x, m.y - flashR, m.z,
          m.x, m.y + flashR, m.z,
          flashR * 0.55, flashR * 0.55,
          r, g, b, flashA, flashA,
        );
      }

      const yaw = rng() * Math.PI * 2;
      const pitch = (rng() - 0.5) * Math.PI;
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);

      // Richer hit-confirm burst (22-26 rays), corps-a-corps (14-16), blade clashes (10-13)
      const rayCount = isTouch
        ? 22 + Math.floor(rng() * 5)
        : isCorps
          ? 14 + Math.floor(rng() * 3)
          : 10 + Math.floor(rng() * 4);
      for (let i = 0; i < rayCount; i++) {
        const [bx0, by0, bz0] = SPARK_DIRS[i % SPARK_DIRS.length];
        // For second-layer rays (i >= 12), rotate by golden angle so all 22-26 rays spread evenly in 3D
        const layerAngle = i >= SPARK_DIRS.length ? 2.399963 : 0.0;
        const cl = Math.cos(layerAngle);
        const sl = Math.sin(layerAngle);
        const bx = bx0 * cl - bz0 * sl;
        const by = by0;
        const bz = bx0 * sl + bz0 * cl;
        // Rotate base direction by random burst yaw + pitch
        const py = by * cp - bz * sp;
        const pz = by * sp + bz * cp;
        const rx = bx * cy - pz * sy;
        const rz = bx * sy + pz * cy;
        // Add per-ray 3D angular jitter and re-normalize
        const jx = rx + (rng() - 0.5) * 0.55;
        const jy = py + (rng() - 0.5) * 0.55;
        const jz = rz + (rng() - 0.5) * 0.55;
        const jl = Math.hypot(jx, jy, jz) || 1.0;
        const dx = jx / jl;
        const dy = jy / jl;
        const dz = jz / jl;

        // Per-ray speed/length, start offset, tail chase, width, and brightness randomness
        const raySizeVar = 0.85 + rng() * 0.30; // additional ±15% per-spark size variation
        const rayScale = (0.60 + rng() * 0.72) * raySizeVar;
        const startOffset = rng() * 0.020 * burstSizeScale;
        const tailChase = 0.76 + rng() * 0.20;
        const halfW = baseHalfW * (0.75 + rng() * 0.50) * raySizeVar;
        const bright = 1.02 + rng() * 0.28;

        const rOuter = startOffset + maxR * rayScale * outerT;
        const rInner = startOffset + maxR * rayScale * Math.min(outerT * 0.88, innerT * tailChase);
        pushSparkQuad(
          m.x + dx * rInner,
          m.y + dy * rInner,
          m.z + dz * rInner,
          m.x + dx * rOuter,
          m.y + dy * rOuter,
          m.z + dz * rOuter,
          halfW * 0.42,
          halfW,
          Math.min(1.42, r * bright),
          Math.min(1.42, g * bright),
          Math.min(1.42, b * bright),
          isBladeClash ? fade * 0.64 : fade * 0.40,
          Math.min(1.0, fade * 1.22),
          Math.min(1.35, tailR * bright),
          Math.min(1.35, tailG * bright),
          Math.min(1.35, tailB * bright),
        );
      }
    }
    if (markerVerts > 0) {
      this.device.queue.writeBuffer(
        this.markerVertexBuffer,
        0,
        this.markerScratch.buffer as ArrayBuffer,
        0,
        markerVerts * SPARK_FLOATS_PER_VERT * 4,
      );
    }

    // Feed sparse light-painting blade trail samples + live spark bursts into the 3D lighting model
    const dynLights = this.bladeTrails.getSparseLights(4);
    let sparkLightsAdded = 0;
    for (const m of markers) {
      if (sparkLightsAdded >= 4 || m.alpha <= 0.04) continue;
      const isClash =
        m.kind === "Blade Contact" || m.kind === "Blade Beat" || m.kind === "Guard Block";
      const isHit = m.kind === "Tip Hit";
      const lr = isClash ? 1.0 : isHit ? (m.team === 1 ? 0.12 : 1.0) : 0.85;
      const lg = isClash ? 0.90 : isHit ? (m.team === 1 ? 0.94 : 0.16) : 0.92;
      const lb = isClash ? 0.58 : isHit ? (m.team === 1 ? 0.48 : 0.14) : 1.0;
      dynLights.push({
        x: m.x,
        y: m.y,
        z: m.z,
        r: lr,
        g: lg,
        b: lb,
        intensity: Math.min(1.25, m.alpha * (isClash ? 1.2 : 0.85)),
        radius: isClash ? 2.8 : 2.3,
      });
      sparkLightsAdded++;
    }
    this.model3d.setDynamicLights(dynLights);

    const encoder = this.device.createCommandEncoder();

    const useModel3d = this.activeStyle === "model3d" && this.model3d.ready;
    const useCel3d = this.activeStyle === "cel3d" && this.model3d.ready;
    const use3dArena = useModel3d || useCel3d;

    // Pass 0: Render 1024x1024 directional shadow map (cast shadows on piste, floor, and fencers)
    if (use3dArena && clampedBones > 0) {
      this.model3d.renderShadowMap(encoder, viewProj, boneFloatView, clampedBones, useCel3d);
    }

    // Pass 1 (Cel Shaded only): Render offscreen MRT G-buffer (2-tone cel + self-shadow + normal/depth)
    if (useCel3d && clampedBones > 0) {
      this.model3d.renderCelGbuffer(encoder, this.width, this.height, viewProj, boneFloatView, clampedBones);
    }

    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: use3dArena
            ? { r: 0.012, g: 0.016, b: 0.026, a: 1.0 }
            : { r: 0.045, g: 0.062, b: 0.095, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    // 1. Arena floor & regulation piste (solid brushed metallic grey + blue receding floor in 3D/Cel modes)
    if (use3dArena) {
      this.model3d.drawArenaFloor(pass);
    } else {
      pass.setPipeline(this.pistePipeline);
      pass.setBindGroup(0, this.lineBindGroup);
      pass.setVertexBuffer(0, this.pisteVertexBuffer);
      pass.draw(this.pisteVertexCount);
    }

    // 2-4. Render either 3D Cel Shaded (2-tone + 1px/3px outlines), standard 3D Model, or wireframe rigs
    if (useCel3d) {
      if (clampedBones > 0) {
        this.model3d.drawCelComposite(pass);
      }
    } else if (useModel3d) {
      if (clampedBones > 0) {
        this.model3d.draw(pass, viewProj, boneFloatView, clampedBones);
      }
    } else {
      const wireKey: WireframeMeshKey =
        this.activeStyle === "model3d" || this.activeStyle === "cel3d" ? "octaTaper" : this.activeStyle;

      // 2. Depth prepass (both limbs & trapezoidal torso prisms first so all occlusions are exact)
      if (this.enableDepthPrepass) {
        if (clampedBones > 0) {
          const mesh = this.meshCache[wireKey];
          pass.setPipeline(this.depthPrepassPipeline);
          pass.setBindGroup(0, this.boneBindGroup);
          pass.setVertexBuffer(0, mesh.vertexBuffer);
          pass.setIndexBuffer(mesh.solidIndexBuffer, "uint16");
          pass.drawIndexed(mesh.solidIndexCount, clampedBones);
        }
        if (clampedPrisms > 0) {
          pass.setPipeline(this.prismDepthPipeline);
          pass.setBindGroup(0, this.lineBindGroup);
          pass.setVertexBuffer(0, this.prismVertexBuffer);
          pass.setIndexBuffer(this.prismSolidIndexBuffer, "uint16");
          pass.drawIndexed(clampedPrisms * 36);
        }
      }

      // 3. Instanced wireframe limbs & blade
      if (clampedBones > 0) {
        const mesh = this.meshCache[wireKey];
        pass.setPipeline(this.wireframePipeline);
        pass.setBindGroup(0, this.boneBindGroup);
        pass.setVertexBuffer(0, mesh.vertexBuffer);
        pass.setIndexBuffer(mesh.wireIndexBuffer, "uint16");
        pass.drawIndexed(mesh.wireIndexCount, clampedBones);
      }

      // 4. Oriented upside-down trapezoidal torso prisms
      if (clampedPrisms > 0) {
        pass.setPipeline(this.prismWirePipeline);
        pass.setBindGroup(0, this.lineBindGroup);
        pass.setVertexBuffer(0, this.prismVertexBuffer);
        pass.setIndexBuffer(this.prismWireIndexBuffer, "uint16");
        pass.drawIndexed(clampedPrisms * 24);
      }
    }

    // 5. Smooth speed-reactive light-painting blade tip trails (pinned directly to 3D tip in 3D/Cel mode)
    if (clampedBones > 0) {
      this.bladeTrails.updateAndDraw(
        pass,
        this.lineBindGroup,
        boneFloatView,
        clampedBones,
        use3dArena ? this.model3d.lastBladeTips : undefined,
      );
    }

    // 6. Fast radial spark bursts (white on blade contact/guard block, team-colored on touch)
    if (markerVerts > 0) {
      pass.setPipeline(this.sparkPipeline);
      pass.setBindGroup(0, this.lineBindGroup);
      pass.setVertexBuffer(0, this.markerVertexBuffer);
      pass.draw(markerVerts);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
