import boneShaderCode from "./shaders/bone.wgsl?raw";
import lineShaderCode from "./shaders/line.wgsl?raw";
import prismShaderCode from "./shaders/prism.wgsl?raw";
import pixelArtShaderCode from "./shaders/pixelArt.wgsl?raw";
import { buildPisteLineVertices } from "./pisteGeometry";
import { Model3DRenderer, type FencerGender } from "./model3dRenderer";
export type { FencerGender };
import type { MaskFlagId, ShoeColorwayId } from "./shoeColorways";
export type { MaskFlagId, ShoeColorwayId };
import { BladeTrailRenderer } from "./bladeTrailRenderer";
import { SparkRenderer } from "./sparkRenderer";

/** Returns true during pause phases between touches/halts where pre-action stance snaps can occur. */
export function isBetweenTouchesPhase(matchPhase: string): boolean {
  const p = matchPhase.toUpperCase();
  if (p === "FENCE" || p.startsWith("LOCKOUT") || p.startsWith("MATCH OVER")) {
    return false;
  }
  return (
    p.includes("TOUCH") ||
    p.includes("HALT") ||
    p.includes("OFF-TARGET") ||
    p.includes("SIMULTANEOUS") ||
    p.includes("EN GARDE")
  );
}

const MAX_BONES = 256;
const BONE_BYTE_STRIDE = 32; // 8 * f32
const MAX_PRISMS = 8;
const PRISM_VERTS_PER_BODY = 8;
const PRISM_VERT_STRIDE = 16; // 4 * f32 (pos: vec3, style: f32)

export interface ContactMarker {
  x: number;
  y: number;
  z: number;
  alpha: number;
  seed?: number; // PRNG seed for organic per-burst spark randomization
  team?: 0 | 1; // Scoring fencer for Tip Hit (0 = P1 Left Red, 1 = P2 Right Green)
  offTarget?: boolean; // True for Foil off-target hits (White)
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
  private format: GPUTextureFormat;
  private depthTexture: GPUTexture;
  private width = 1;
  private height = 1;
  private pixelArtEnabled = false;
  private model3dOutline1px = false;
  private betweenTouches = false;
  private lightningTrailEnabled = false;
  private fireTrailEnabled = false;
  private smoothedBones = new Float32Array(MAX_BONES * 8);
  private smoothedBoneCount = 0;
  private animTimeSec = 0;
  private pixelArtPipeline: GPURenderPipeline;
  private pixelArtBindGroupLayout: GPUBindGroupLayout;
  private pixelArtBindGroup: GPUBindGroup | null = null;
  private pixelSceneTex: GPUTexture | null = null;
  private pixelDepthTex: GPUTexture | null = null;
  private pixelW = 0;
  private pixelH = 0;

  private cameraBuffer: GPUBuffer;
  private boneStorageBuffer: GPUBuffer;

  private meshCache: Record<WireframeMeshKey, MeshGpuBuffers>;
  private activeStyle: WireframeStyle = "model3d";
  private model3d: Model3DRenderer;
  private model3dLoadPromise: Promise<void>;
  private bladeTrails: BladeTrailRenderer;
  private sparks: SparkRenderer;

  private pisteVertexBuffer: GPUBuffer;
  private pisteVertexCount: number;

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

  public enableDepthPrepass = true;

  private constructor(
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    width: number,
    height: number,
    fencerGender: FencerGender | [FencerGender, FencerGender] = "female",
  ) {
    this.device = device;
    this.context = context;
    this.format = format;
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

    this.model3d = new Model3DRenderer(device, format, fencerGender);
    this.model3dLoadPromise = this.model3d.loadAssets().catch((err) => {
      console.error("[Model3DRenderer] Failed to load 3D GLB assets:", err);
    });
    this.bladeTrails = new BladeTrailRenderer(device, format, lineBindGroupLayout);
    this.sparks = new SparkRenderer(device, format, lineBindGroupLayout);

    // 2D Pixel Art postprocessing pass (upscales low-res cel scene with Bayer dithering + palette quantization)
    this.pixelArtBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    const pixelArtModule = device.createShaderModule({ code: pixelArtShaderCode });
    this.pixelArtPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.pixelArtBindGroupLayout] }),
      vertex: { module: pixelArtModule, entryPoint: "vs_main" },
      fragment: { module: pixelArtModule, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
  }

  public static async create(
    canvas: HTMLCanvasElement,
    fencerGender: FencerGender | [FencerGender, FencerGender] = "female",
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

  public setOffHandV2Enabled(enabled: boolean): void {
    this.model3d.setOffHandV2Enabled(enabled);
  }

  public setShoeColor(idx: 0 | 1, rgb: [number, number, number] | null): void {
    this.model3d.setShoeColor(idx, rgb);
  }

  public setShoeColorway(idx: 0 | 1, id: ShoeColorwayId): void {
    this.model3d.setShoeColorway(idx, id);
  }

  public setWhiteMask(idx: 0 | 1, enabled: boolean): void {
    this.model3d.setWhiteMask(idx, enabled);
  }

  public setMaskFlag(idx: 0 | 1, id: MaskFlagId): void {
    this.model3d.setMaskFlag(idx, id);
  }

  public setTouchLights(p1Valid: boolean, p2Valid: boolean, p1Off: boolean, p2Off: boolean): void {
    this.model3d.setTouchLights(p1Valid, p2Valid, p1Off, p2Off);
  }

  public setScoreMachineState(
    p1Score: number,
    p2Score: number,
    clockSecs: number,
    p1Valid: boolean,
    p2Valid: boolean,
    p1OffTarget: boolean,
    p2OffTarget: boolean,
    priorityFencer: number | null,
  ): void {
    this.model3d.setScoreMachineState({
      p1Score,
      p2Score,
      clockSecs,
      p1Valid,
      p2Valid,
      p1OffTarget,
      p2OffTarget,
      priority: priorityFencer === 0 ? 1 : priorityFencer === 1 ? 2 : 0,
    });
  }

  public setOverheadLight(enabled: boolean): void {
    this.model3d.overheadLightEnabled = enabled;
  }

  public setLightsaberMode(enabled: boolean): void {
    this.model3d.lightsaberModeEnabled = enabled;
  }

  public setLightningTrail(enabled: boolean): void {
    this.lightningTrailEnabled = enabled;
    if (enabled) {
      this.fireTrailEnabled = false;
    }
  }

  public setFireTrail(enabled: boolean): void {
    this.fireTrailEnabled = enabled;
    if (enabled) {
      this.lightningTrailEnabled = false;
    }
  }

  public setPixelArtMode(enabled: boolean): void {
    this.pixelArtEnabled = enabled;
  }

  public setHideP1Mask(hidden: boolean): void {
    this.model3d.hideP1Mask = hidden;
  }

  /** Enables a crisp 1px black outer silhouette stroke for `model3d` (used in 480p headless renders). */
  public setModel3dOutline1px(enabled: boolean): void {
    this.model3dOutline1px = enabled;
  }

  /** Enables smooth visual bone slewing during between-touches pauses so pre-action stance changes aren't choppy. */
  public setBetweenTouches(active: boolean): void {
    this.betweenTouches = active;
  }

  /** Resets visual pose smoothing state (call on replay seek / bout reset so scrubbing snaps cleanly). */
  public resetPoseSmoothing(): void {
    this.smoothedBoneCount = 0;
  }

  public setFencerGender(gender: FencerGender): void {
    this.model3d.setFencerGender(gender);
  }

  public setFencerGenderFor(idx: 0 | 1, gender: FencerGender): void {
    this.model3d.setFencerGenderFor(idx, gender);
  }

  public getVisualSettings(): {
    style: WireframeStyle;
    pixelArt: boolean;
    overheadLight: boolean;
    lightsaber: boolean;
    lightningTrail: boolean;
    fireTrail: boolean;
    fencerGender: FencerGender;
    fencerGenders: [FencerGender, FencerGender];
  } {
    return {
      style: this.activeStyle,
      pixelArt: this.pixelArtEnabled,
      overheadLight: this.model3d.overheadLightEnabled,
      lightsaber: this.model3d.lightsaberModeEnabled,
      lightningTrail: this.lightningTrailEnabled,
      fireTrail: this.fireTrailEnabled,
      fencerGender: this.model3d.getFencerGender(),
      fencerGenders: this.model3d.getFencerGenders(),
    };
  }

  public async waitForAssets(): Promise<void> {
    await this.model3dLoadPromise;
    await this.model3d.ensureGenderAssetsLoaded();
  }

  public destroy(): void {
    this.depthTexture.destroy();
    this.pixelSceneTex?.destroy();
    this.pixelDepthTex?.destroy();
    this.device.destroy();
  }

  private ensurePixelTargets(w: number, h: number): void {
    const pw = Math.max(1, Math.floor(w));
    const ph = Math.max(1, Math.floor(h));
    if (this.pixelW === pw && this.pixelH === ph && this.pixelSceneTex && this.pixelDepthTex && this.pixelArtBindGroup) {
      return;
    }
    this.pixelSceneTex?.destroy();
    this.pixelDepthTex?.destroy();
    this.pixelW = pw;
    this.pixelH = ph;
    this.pixelSceneTex = this.device.createTexture({
      size: [pw, ph],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.pixelDepthTex = this.createDepthTexture(pw, ph);
    this.pixelArtBindGroup = this.device.createBindGroup({
      layout: this.pixelArtBindGroupLayout,
      entries: [{ binding: 0, resource: this.pixelSceneTex.createView() }],
    });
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
    eyePos: [number, number, number] = [0.0, 1.9, 5.5],
    dt = 1 / 60,
  ): void {
    const clampedBones = Math.min(boneCount, MAX_BONES);
    const clampedPrisms = Math.min(torsoCount, MAX_PRISMS);
    let activeBones = boneFloatView;
    if (clampedBones > 0) {
      this.model3d.setBodyScaleFromRawBones(boneFloatView, clampedBones);
      const floatCount = clampedBones * 8;
      let p2Start = clampedBones;
      for (let i = 0; i < clampedBones; i++) {
        if (boneFloatView[i * 8 + 7] >= 9.5) {
          p2Start = i;
          break;
        }
      }
      const p2Off = p2Start * 8;
      const teleported =
        this.smoothedBoneCount !== clampedBones ||
        Math.abs(boneFloatView[0] - this.smoothedBones[0]) > 0.30 ||
        (p2Off < floatCount && Math.abs(boneFloatView[p2Off] - this.smoothedBones[p2Off]) > 0.30);

      const safeDt = Math.max(1 / 240, Math.min(0.1, dt));
      this.animTimeSec += safeDt;

      // Subtle organic multi-frequency sway for the off-hand elbow (with phase-lagged hand follow-through)
      const offArmSway = (team: 0 | 1, t: number): [number, number, number] => {
        const ph = team === 0 ? 0.0 : 2.71828;
        const sx =
          0.011 * Math.sin(t * 1.35 + ph) +
          0.007 * Math.sin(t * 2.47 + ph * 1.7 + 0.9) +
          0.004 * Math.sin(t * 3.83 + ph * 0.6 + 2.1);
        const sy =
          0.014 * Math.sin(t * 1.12 + ph * 1.3 + 1.2) +
          0.008 * Math.sin(t * 2.19 + ph * 0.8 + 3.1) +
          0.004 * Math.sin(t * 3.41 + ph * 1.9 + 0.4);
        const sz =
          0.012 * Math.sin(t * 0.93 + ph * 2.1 + 2.4) +
          0.007 * Math.sin(t * 1.91 + ph * 1.1 + 0.5) +
          0.004 * Math.sin(t * 3.17 + ph * 1.4 + 4.0);
        return [sx, sy, sz];
      };

      if (teleported) {
        this.smoothedBones.set(boneFloatView.subarray(0, floatCount), 0);
        this.smoothedBoneCount = clampedBones;
      } else if (!this.betweenTouches) {
        // Active fencing: velocity-adaptive One-Euro visual smoothing per limb group
        // Smooths 30 Hz bot footwork/guard jitter on legs & arms while staying near-zero-lag
        // on fast lunges/extensions and keeping blade tips 100% locked to exact physics.
        const twoPiDt = 2 * Math.PI * safeDt;
        const oneEuroAlpha = (dx: number, dy: number, dz: number, minCutoff: number, beta: number): number => {
          const speed = Math.hypot(dx, dy, dz) / safeDt;
          const fc = minCutoff + beta * speed;
          const tau = 1 / (twoPiDt * fc);
          return 1 / (1 + tau);
        };

        // Pass 1: smooth body & limb bones (localIdx 0..12) and track smoothed vs raw sword wrist delta
        const wristDelta: [number, number, number][] = [
          [0, 0, 0],
          [0, 0, 0],
        ];
        const bladeSegCounts: [number, number] = [0, 0];
        for (let i = 0; i < clampedBones; i++) {
          const style = boneFloatView[i * 8 + 7];
          const localStyle = style % 10.0;
          if (localStyle > 1.5 && localStyle < 2.5) {
            bladeSegCounts[style >= 9.5 ? 1 : 0] += 1;
          }
        }
        const bladeSegSeen: [number, number] = [0, 0];

        for (let i = 0; i < clampedBones; i++) {
          const o = i * 8;
          const style = boneFloatView[o + 7];
          const localStyle = style % 10.0;
          const team: 0 | 1 = style >= 9.5 ? 1 : 0;
          const localIdx = team === 0 ? i : i - p2Start;
          const isBladeSeg = localStyle > 1.5 && localStyle < 2.5;

          let rx0 = boneFloatView[o + 0];
          let ry0 = boneFloatView[o + 1];
          let rz0 = boneFloatView[o + 2];
          let rx1 = boneFloatView[o + 4];
          let ry1 = boneFloatView[o + 5];
          let rz1 = boneFloatView[o + 6];

          if (localIdx === 9) {
            // Off-hand upper arm: shoulder stays anchored, elbow gets subtle organic sway
            const [ex, ey, ez] = offArmSway(team, this.animTimeSec);
            rx1 += ex;
            ry1 += ey;
            rz1 += ez;
          } else if (localIdx === 10) {
            // Off-hand forearm: elbow matches bone 9 end, hand trails with slight phase lag
            const [ex, ey, ez] = offArmSway(team, this.animTimeSec);
            const [hx, hy, hz] = offArmSway(team, this.animTimeSec - 0.18);
            rx0 += ex;
            ry0 += ey;
            rz0 += ez;
            rx1 += hx * 0.85;
            ry1 += hy * 0.85;
            rz1 += hz * 0.85;
          }

          if (localIdx <= 12) {
            let minCutoff = 6.0;
            let beta = 2.2;
            if (localIdx >= 3 && localIdx <= 8) {
              // Front & rear legs
              minCutoff = 3.2;
              beta = 1.6;
            } else if (localIdx === 9 || localIdx === 10) {
              // Off-hand / balance arm
              minCutoff = 2.8;
              beta = 1.4;
            } else if (localIdx === 11 || localIdx === 12) {
              // Sword arm (lighter filter to preserve crisp extensions/parries)
              minCutoff = 5.0;
              beta = 2.5;
            }

            const a0 = oneEuroAlpha(
              rx0 - this.smoothedBones[o + 0],
              ry0 - this.smoothedBones[o + 1],
              rz0 - this.smoothedBones[o + 2],
              minCutoff,
              beta,
            );
            const a1 = oneEuroAlpha(
              rx1 - this.smoothedBones[o + 4],
              ry1 - this.smoothedBones[o + 5],
              rz1 - this.smoothedBones[o + 6],
              minCutoff,
              beta,
            );
            this.smoothedBones[o + 0] += (rx0 - this.smoothedBones[o + 0]) * a0;
            this.smoothedBones[o + 1] += (ry0 - this.smoothedBones[o + 1]) * a0;
            this.smoothedBones[o + 2] += (rz0 - this.smoothedBones[o + 2]) * a0;
            this.smoothedBones[o + 3] = boneFloatView[o + 3];
            this.smoothedBones[o + 4] += (rx1 - this.smoothedBones[o + 4]) * a1;
            this.smoothedBones[o + 5] += (ry1 - this.smoothedBones[o + 5]) * a1;
            this.smoothedBones[o + 6] += (rz1 - this.smoothedBones[o + 6]) * a1;
            this.smoothedBones[o + 7] = style;

            if (localIdx === 12) {
              wristDelta[team][0] = this.smoothedBones[o + 4] - rx1;
              wristDelta[team][1] = this.smoothedBones[o + 5] - ry1;
              wristDelta[team][2] = this.smoothedBones[o + 6] - rz1;
            }
          } else if (localIdx === 13) {
            // Bell guard stays anchored to smoothed sword wrist
            const wd = wristDelta[team];
            this.smoothedBones[o + 0] = rx0 + wd[0];
            this.smoothedBones[o + 1] = ry0 + wd[1];
            this.smoothedBones[o + 2] = rz0 + wd[2];
            this.smoothedBones[o + 3] = boneFloatView[o + 3];
            this.smoothedBones[o + 4] = rx1 + wd[0];
            this.smoothedBones[o + 5] = ry1 + wd[1];
            this.smoothedBones[o + 6] = rz1 + wd[2];
            this.smoothedBones[o + 7] = style;
          } else if (isBladeSeg) {
            // Linearly blend wrist offset from 1.0 at guard to 0.0 at tip so guard stays glued to hand
            // while the blade tip stays 100% locked to exact physics/contact sparks.
            const wd = wristDelta[team];
            const totalSegs = Math.max(1, bladeSegCounts[team]);
            const segIdx = bladeSegSeen[team]++;
            const w0 = 1 - segIdx / totalSegs;
            const w1 = 1 - (segIdx + 1) / totalSegs;
            this.smoothedBones[o + 0] = rx0 + wd[0] * w0;
            this.smoothedBones[o + 1] = ry0 + wd[1] * w0;
            this.smoothedBones[o + 2] = rz0 + wd[2] * w0;
            this.smoothedBones[o + 3] = boneFloatView[o + 3];
            this.smoothedBones[o + 4] = rx1 + wd[0] * w1;
            this.smoothedBones[o + 5] = ry1 + wd[1] * w1;
            this.smoothedBones[o + 6] = rz1 + wd[2] * w1;
            this.smoothedBones[o + 7] = style;
          } else {
            // CoM marker & any auxiliary bones: raw
            this.smoothedBones[o + 0] = rx0;
            this.smoothedBones[o + 1] = ry0;
            this.smoothedBones[o + 2] = rz0;
            this.smoothedBones[o + 3] = boneFloatView[o + 3];
            this.smoothedBones[o + 4] = rx1;
            this.smoothedBones[o + 5] = ry1;
            this.smoothedBones[o + 6] = rz1;
            this.smoothedBones[o + 7] = style;
          }
        }
        activeBones = this.smoothedBones;
      } else {
        // Between-touches pause: frame-rate-independent exponential slew (~95 ms time constant; ~0.1605 at 60 Hz)
        const alpha = 1 - Math.exp(-Math.max(0, dt) * 10.5);
        // Relax bent blade segments back toward a straight forte axis during touch/halt pauses
        // so blades don't stay frozen curved in mid-air while fencers adjust stance between touches.
        let inBlade = false;
        let bladeTeam = -1;
        let guardX = 0;
        let guardY = 0;
        let guardZ = 0;
        let dirX = 1;
        let dirY = 0;
        let dirZ = 0;
        let accumLen = 0;

        for (let i = 0; i < clampedBones; i++) {
          const o = i * 8;
          const style = boneFloatView[o + 7];
          const localStyle = style % 10.0;
          const team = style >= 9.5 ? 1 : 0;
          const isBladeSeg = localStyle > 1.5 && localStyle < 2.5;

          let tx0 = boneFloatView[o + 0];
          let ty0 = boneFloatView[o + 1];
          let tz0 = boneFloatView[o + 2];
          let tx1 = boneFloatView[o + 4];
          let ty1 = boneFloatView[o + 5];
          let tz1 = boneFloatView[o + 6];

          if (isBladeSeg) {
            const segDx = tx1 - tx0;
            const segDy = ty1 - ty0;
            const segDz = tz1 - tz0;
            const segLen = Math.hypot(segDx, segDy, segDz);
            if (!inBlade || bladeTeam !== team) {
              inBlade = true;
              bladeTeam = team;
              guardX = tx0;
              guardY = ty0;
              guardZ = tz0;
              if (segLen > 1e-5) {
                dirX = segDx / segLen;
                dirY = segDy / segLen;
                dirZ = segDz / segLen;
              } else {
                dirX = team === 0 ? 1 : -1;
                dirY = 0;
                dirZ = 0;
              }
              accumLen = 0;
            }
            tx0 = guardX + dirX * accumLen;
            ty0 = guardY + dirY * accumLen;
            tz0 = guardZ + dirZ * accumLen;
            accumLen += segLen;
            tx1 = guardX + dirX * accumLen;
            ty1 = guardY + dirY * accumLen;
            tz1 = guardZ + dirZ * accumLen;
          } else {
            inBlade = false;
          }

          this.smoothedBones[o + 0] += (tx0 - this.smoothedBones[o + 0]) * alpha;
          this.smoothedBones[o + 1] += (ty0 - this.smoothedBones[o + 1]) * alpha;
          this.smoothedBones[o + 2] += (tz0 - this.smoothedBones[o + 2]) * alpha;
          this.smoothedBones[o + 3] = boneFloatView[o + 3];
          this.smoothedBones[o + 4] += (tx1 - this.smoothedBones[o + 4]) * alpha;
          this.smoothedBones[o + 5] += (ty1 - this.smoothedBones[o + 5]) * alpha;
          this.smoothedBones[o + 6] += (tz1 - this.smoothedBones[o + 6]) * alpha;
          this.smoothedBones[o + 7] = style;
        }
        activeBones = this.smoothedBones;
      }
    }
    this.device.queue.writeBuffer(this.cameraBuffer, 0, viewProj.buffer as ArrayBuffer, viewProj.byteOffset, 64);
    if (clampedBones > 0) {
      this.device.queue.writeBuffer(
        this.boneStorageBuffer,
        0,
        activeBones.buffer as ArrayBuffer,
        activeBones.byteOffset,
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

    // Step ballistic steel embers & hit-confirm shockwave/star effects
    const saberActive = !this.model3d.overheadLightEnabled && this.model3d.lightsaberModeEnabled;
    this.sparks.step(markers, saberActive);

    // Feed sparse light-painting blade trail samples + live spark/hit-confirm flashes into 3D lighting.
    // In Lightsaber Mode (overhead off + saber on), dim the trail light sources so the blades own the glow.
    const trailLights = this.bladeTrails.getSparseLights(saberActive ? 2 : 4);
    if (saberActive) {
      for (const l of trailLights) {
        l.intensity *= 0.22;
      }
    }
    const dynLights = [
      ...this.sparks.getDynamicLights(saberActive ? 2 : 4),
      ...trailLights,
    ];
    this.model3d.setDynamicLights(dynLights);

    const encoder = this.device.createCommandEncoder();

    const useModel3d = this.activeStyle === "model3d" && this.model3d.ready;
    const useCel3d = this.activeStyle === "cel3d" && this.model3d.ready;
    const use3dArena = useModel3d || useCel3d;
    const usePixelArt = use3dArena && this.pixelArtEnabled;

    // Target ~400p virtual height for crisp high-detail 2D pixel-art sprite density regardless of display DPI
    const pixelScale = Math.max(2, Math.round(this.height / 400));
    const targetW = usePixelArt ? Math.max(1, Math.floor(this.width / pixelScale)) : this.width;
    const targetH = usePixelArt ? Math.max(1, Math.floor(this.height / pixelScale)) : this.height;
    if (usePixelArt) {
      this.ensurePixelTargets(targetW, targetH);
    }

    // Pass 0: Render 1024x1024 directional shadow map (cast shadows on piste, floor, and fencers)
    if (use3dArena && clampedBones > 0) {
      this.model3d.renderShadowMap(encoder, viewProj, activeBones, clampedBones, useCel3d);
    }

    // Pass 1 (Cel Shaded, 3D Pixel Art, or Headless 1px 3D Outline): Render offscreen MRT G-buffer
    const useModel3dOutline = useModel3d && (usePixelArt || this.model3dOutline1px);
    if ((useCel3d || useModel3dOutline) && clampedBones > 0) {
      this.model3d.renderCelGbuffer(encoder, targetW, targetH, viewProj, activeBones, clampedBones, useCel3d);
    }

    const swapView = this.context.getCurrentTexture().createView();
    const sceneColorView = usePixelArt && this.pixelSceneTex ? this.pixelSceneTex.createView() : swapView;
    const sceneDepthView = usePixelArt && this.pixelDepthTex ? this.pixelDepthTex.createView() : this.depthTexture.createView();

    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: sceneColorView,
          clearValue: use3dArena
            ? { r: 0.012, g: 0.016, b: 0.026, a: 1.0 }
            : { r: 0.045, g: 0.062, b: 0.095, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: sceneDepthView,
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

    // 2-4. Render either 3D Cel Shaded (2-tone + 1px/3px outlines), 3D Model (with 2px black outline in Pixel Art), or wireframe rigs
    if (useCel3d) {
      if (clampedBones > 0) {
        this.model3d.drawCelComposite(pass, usePixelArt ? "pixel_cel" : "cel");
      }
    } else if (useModel3d) {
      if (clampedBones > 0) {
        if (usePixelArt) {
          this.model3d.drawCelComposite(pass, "pixel_3d");
        } else if (this.model3dOutline1px) {
          this.model3d.drawCelComposite(pass, "outline_3d_1px");
        } else {
          this.model3d.draw(pass, viewProj, activeBones, clampedBones);
        }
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

    // 5. Smooth speed-reactive light-painting blade tip trails (wide plasma blade smear in Lightsaber Mode)
    if (clampedBones > 0) {
      this.bladeTrails.updateAndDraw(
        pass,
        this.lineBindGroup,
        activeBones,
        clampedBones,
        use3dArena ? this.model3d.lastBladeTips : undefined,
        saberActive,
        this.lightningTrailEnabled,
        this.fireTrailEnabled,
        this.activeStyle === "cel3d",
      );
    }

    // 6. Ballistic steel clash sparks + hit-confirm shockwaves/stars
    this.sparks.draw(pass, this.lineBindGroup, eyePos);

    pass.end();

    // Pass 3 (2D Pixel Art postprocess): Nearest-neighbor upscale + 4x4 Bayer dithering + retro palette quantization
    if (usePixelArt && this.pixelArtBindGroup) {
      const pixelPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: swapView,
            clearValue: { r: 0.012, g: 0.016, b: 0.026, a: 1.0 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pixelPass.setPipeline(this.pixelArtPipeline);
      pixelPass.setBindGroup(0, this.pixelArtBindGroup);
      pixelPass.draw(3);
      pixelPass.end();
    }

    this.device.queue.submit([encoder.finish()]);
  }
}
