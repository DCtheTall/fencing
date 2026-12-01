import boneShaderCode from "./shaders/bone.wgsl?raw";
import lineShaderCode from "./shaders/line.wgsl?raw";
import { buildPisteLineVertices } from "./pisteGeometry";

const MAX_BONES = 256;
const BONE_BYTE_STRIDE = 32; // 8 * f32

interface CylinderMesh {
  vertices: Float32Array;
  wireIndices: Uint16Array;
  solidIndices: Uint16Array;
}

/**
 * Generates a unit cylinder (y in [0, 1], radius = 1.0) with:
 * - `wireIndices`: top ring, bottom ring, and longitudinal struts (NO diagonal cross-hatching)
 * - `solidIndices`: triangle-list for the optional inner depth-prepass
 */
export function createUnitCylinderMesh(segments = 12): CylinderMesh {
  const vertices: number[] = [];
  for (let i = 0; i < segments; i++) {
    const angle = (i / segments) * Math.PI * 2;
    const x = Math.cos(angle);
    const z = Math.sin(angle);
    vertices.push(x, 0.0, z); // bottom ring: index i
  }
  for (let i = 0; i < segments; i++) {
    const angle = (i / segments) * Math.PI * 2;
    const x = Math.cos(angle);
    const z = Math.sin(angle);
    vertices.push(x, 1.0, z); // top ring: index segments + i
  }

  const wireIndices: number[] = [];
  const solidIndices: number[] = [];

  for (let i = 0; i < segments; i++) {
    const next = (i + 1) % segments;
    const b0 = i;
    const b1 = next;
    const t0 = segments + i;
    const t1 = segments + next;

    // Wireframe: bottom ring, top ring, and every 2nd longitudinal strut for crispness
    wireIndices.push(b0, b1);
    wireIndices.push(t0, t1);
    if (i % 2 === 0) {
      wireIndices.push(b0, t0);
    }

    // Solid side quad (two triangles) for depth-occlusion prepass
    solidIndices.push(b0, b1, t1, b0, t1, t0);
  }

  return {
    vertices: new Float32Array(vertices),
    wireIndices: new Uint16Array(wireIndices),
    solidIndices: new Uint16Array(solidIndices),
  };
}

export class WireframeRenderer {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private depthTexture: GPUTexture;
  private width = 1;
  private height = 1;

  private cameraBuffer: GPUBuffer;
  private boneStorageBuffer: GPUBuffer;

  private cylVertexBuffer: GPUBuffer;
  private cylWireIndexBuffer: GPUBuffer;
  private cylWireIndexCount: number;
  private cylSolidIndexBuffer: GPUBuffer;
  private cylSolidIndexCount: number;

  private pisteVertexBuffer: GPUBuffer;
  private pisteVertexCount: number;

  private boneBindGroup: GPUBindGroup;
  private lineBindGroup: GPUBindGroup;

  private depthPrepassPipeline: GPURenderPipeline;
  private wireframePipeline: GPURenderPipeline;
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

    const cyl = createUnitCylinderMesh(12);
    this.cylVertexBuffer = device.createBuffer({
      size: cyl.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.cylVertexBuffer,
      0,
      cyl.vertices.buffer as ArrayBuffer,
      cyl.vertices.byteOffset,
      cyl.vertices.byteLength,
    );

    this.cylWireIndexCount = cyl.wireIndices.length;
    this.cylWireIndexBuffer = device.createBuffer({
      size: Math.ceil(cyl.wireIndices.byteLength / 4) * 4,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.cylWireIndexBuffer,
      0,
      cyl.wireIndices.buffer as ArrayBuffer,
      cyl.wireIndices.byteOffset,
      cyl.wireIndices.byteLength,
    );

    this.cylSolidIndexCount = cyl.solidIndices.length;
    this.cylSolidIndexBuffer = device.createBuffer({
      size: Math.ceil(cyl.solidIndices.byteLength / 4) * 4,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.cylSolidIndexBuffer,
      0,
      cyl.solidIndices.buffer as ArrayBuffer,
      cyl.solidIndices.byteOffset,
      cyl.solidIndices.byteLength,
    );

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

    const boneModule = device.createShaderModule({ code: boneShaderCode });
    const lineModule = device.createShaderModule({ code: lineShaderCode });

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

  public render(viewProj: Float32Array, boneFloatView: Float32Array, boneCount: number): void {
    const clampedBones = Math.min(boneCount, MAX_BONES);
    this.device.queue.writeBuffer(this.cameraBuffer, 0, viewProj.buffer, viewProj.byteOffset, 64);
    if (clampedBones > 0) {
      this.device.queue.writeBuffer(
        this.boneStorageBuffer,
        0,
        boneFloatView.buffer,
        boneFloatView.byteOffset,
        clampedBones * BONE_BYTE_STRIDE,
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

    // 2. Optional inner solid depth-prepass so front limbs occlude rear wireframe lines
    if (clampedBones > 0) {
      if (this.enableDepthPrepass) {
        pass.setPipeline(this.depthPrepassPipeline);
        pass.setBindGroup(0, this.boneBindGroup);
        pass.setVertexBuffer(0, this.cylVertexBuffer);
        pass.setIndexBuffer(this.cylSolidIndexBuffer, "uint16");
        pass.drawIndexed(this.cylSolidIndexCount, clampedBones);
      }

      // 3. Instanced wireframe cylinders (single drawIndexed call)
      pass.setPipeline(this.wireframePipeline);
      pass.setBindGroup(0, this.boneBindGroup);
      pass.setVertexBuffer(0, this.cylVertexBuffer);
      pass.setIndexBuffer(this.cylWireIndexBuffer, "uint16");
      pass.drawIndexed(this.cylWireIndexCount, clampedBones);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }
}
