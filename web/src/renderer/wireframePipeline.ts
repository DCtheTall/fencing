import boneShaderCode from "./shaders/bone.wgsl?raw";
import lineShaderCode from "./shaders/line.wgsl?raw";
import prismShaderCode from "./shaders/prism.wgsl?raw";
import { buildPisteLineVertices } from "./pisteGeometry";

const MAX_BONES = 256;
const BONE_BYTE_STRIDE = 32; // 8 * f32
const MAX_PRISMS = 8;
const PRISM_VERTS_PER_BODY = 8;
const PRISM_VERT_STRIDE = 16; // 4 * f32 (pos: vec3, style: f32)

export type WireframeStyle = "cylinder12" | "octaTaper" | "hexPrism" | "doubleRing";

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

  private meshCache: Record<WireframeStyle, MeshGpuBuffers>;
  private activeStyle: WireframeStyle = "octaTaper";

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
  }

  public static async create(canvas: HTMLCanvasElement): Promise<WireframeRenderer> {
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
    return new WireframeRenderer(device, context, format, canvas.width, canvas.height);
  }

  public setWireframeStyle(style: WireframeStyle): void {
    this.activeStyle = style;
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

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.045, g: 0.062, b: 0.095, a: 1.0 },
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

    // 1. Piste floor grid
    pass.setPipeline(this.pistePipeline);
    pass.setBindGroup(0, this.lineBindGroup);
    pass.setVertexBuffer(0, this.pisteVertexBuffer);
    pass.draw(this.pisteVertexCount);

    // 2. Depth prepass (both limbs & trapezoidal torso prisms first so all occlusions are exact)
    if (this.enableDepthPrepass) {
      if (clampedBones > 0) {
        const mesh = this.meshCache[this.activeStyle];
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
      const mesh = this.meshCache[this.activeStyle];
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

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
