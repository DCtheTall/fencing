import skinnedShaderCode from "./shaders/skinnedMesh.wgsl?raw";
import skinnedCelShaderCode from "./shaders/skinnedCel.wgsl?raw";
import celOutlineShaderCode from "./shaders/celOutline.wgsl?raw";
import { loadGlb, type ParsedGlbMesh } from "./glbLoader";

const MAX_JOINTS = 96;
const OBJ_UNIFORM_BYTES = 96; // model (64) + tint (16) + flags (16)

type Vec3 = [number, number, number];

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm(a: Vec3, fallback: Vec3 = [0, 1, 0]): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l < 1e-6) return fallback;
  return [a[0] / l, a[1] / l, a[2] / l];
}

/** Builds a right-handed 3x3 basis [X=dir, Y=up, Z=right] from primary direction and hint up. */
function makeBasis(primary: Vec3, hintUp: Vec3): [Vec3, Vec3, Vec3] {
  const x = norm(primary, [1, 0, 0]);
  let z = cross(x, hintUp);
  if (Math.hypot(z[0], z[1], z[2]) < 1e-4) {
    const alt: Vec3 = Math.abs(x[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    z = cross(x, alt);
  }
  z = norm(z, [0, 0, 1]);
  const y = norm(cross(z, x), [0, 1, 0]);
  return [x, y, z];
}

/**
 * Writes the rigid transform M that maps rest frame (pRest, basisRest) -> live frame (pLive, basisLive)
 * into `out` at `offset` (16 floats, column-major).
 * M(v) = pLive + R_live * R_rest^T * (v - pRest)
 */
function writeFrameDeltaMatrix(
  out: Float32Array,
  offset: number,
  pRest: Vec3,
  bRest: [Vec3, Vec3, Vec3],
  pLive: Vec3,
  bLive: [Vec3, Vec3, Vec3],
): void {
  const [rx0, ry0, rz0] = bRest;
  const [lx0, ly0, lz0] = bLive;
  // R = L * R0^T where columns of L are [lx0, ly0, lz0] and rows of R0^T are [rx0, ry0, rz0]
  // R[row][col] = lx0[row]*rx0[col] + ly0[row]*ry0[col] + lz0[row]*rz0[col]
  const r00 = lx0[0] * rx0[0] + ly0[0] * ry0[0] + lz0[0] * rz0[0];
  const r10 = lx0[1] * rx0[0] + ly0[1] * ry0[0] + lz0[1] * rz0[0];
  const r20 = lx0[2] * rx0[0] + ly0[2] * ry0[0] + lz0[2] * rz0[0];

  const r01 = lx0[0] * rx0[1] + ly0[0] * ry0[1] + lz0[0] * rz0[1];
  const r11 = lx0[1] * rx0[1] + ly0[1] * ry0[1] + lz0[1] * rz0[1];
  const r21 = lx0[2] * rx0[1] + ly0[2] * ry0[1] + lz0[2] * rz0[1];

  const r02 = lx0[0] * rx0[2] + ly0[0] * ry0[2] + lz0[0] * rz0[2];
  const r12 = lx0[1] * rx0[2] + ly0[1] * ry0[2] + lz0[1] * rz0[2];
  const r22 = lx0[2] * rx0[2] + ly0[2] * ry0[2] + lz0[2] * rz0[2];

  const tx = pLive[0] - (r00 * pRest[0] + r01 * pRest[1] + r02 * pRest[2]);
  const ty = pLive[1] - (r10 * pRest[0] + r11 * pRest[1] + r12 * pRest[2]);
  const tz = pLive[2] - (r20 * pRest[0] + r21 * pRest[1] + r22 * pRest[2]);

  out[offset + 0] = r00;
  out[offset + 1] = r10;
  out[offset + 2] = r20;
  out[offset + 3] = 0;

  out[offset + 4] = r01;
  out[offset + 5] = r11;
  out[offset + 6] = r21;
  out[offset + 7] = 0;

  out[offset + 8] = r02;
  out[offset + 9] = r12;
  out[offset + 10] = r22;
  out[offset + 11] = 0;

  out[offset + 12] = tx;
  out[offset + 13] = ty;
  out[offset + 14] = tz;
  out[offset + 15] = 1;
}

/** Transforms a rest-space point `p` by the rigid frame delta (pRest, bRest) -> (pLive, bLive). */
function transformPointByFrameDelta(
  p: Vec3,
  pRest: Vec3,
  bRest: [Vec3, Vec3, Vec3],
  pLive: Vec3,
  bLive: [Vec3, Vec3, Vec3],
): Vec3 {
  const [rx0, ry0, rz0] = bRest;
  const [lx0, ly0, lz0] = bLive;
  const dx = p[0] - pRest[0];
  const dy = p[1] - pRest[1];
  const dz = p[2] - pRest[2];
  // Project delta onto rest basis, then reconstruct in live basis
  const cx = dx * rx0[0] + dy * rx0[1] + dz * rx0[2];
  const cy = dx * ry0[0] + dy * ry0[1] + dz * ry0[2];
  const cz = dx * rz0[0] + dy * rz0[1] + dz * rz0[2];
  return [
    pLive[0] + cx * lx0[0] + cy * ly0[0] + cz * lz0[0],
    pLive[1] + cx * lx0[1] + cy * ly0[1] + cz * lz0[1],
    pLive[2] + cx * lx0[2] + cy * ly0[2] + cz * lz0[2],
  ];
}

interface GpuGlbAsset {
  parsed: ParsedGlbMesh;
  posBuffer: GPUBuffer;
  normBuffer: GPUBuffer;
  uvBuffer: GPUBuffer;
  jointBuffer: GPUBuffer;
  weightBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
  texture: GPUTexture;
  jointIndexByName: Map<string, number>;
  restPos: Vec3[];
}

interface DrawSlot {
  objUniformBuffer: GPUBuffer;
  jointStorageBuffer: GPUBuffer;
  bindGroup: GPUBindGroup;
  jointScratch: Float32Array;
  objScratch: Float32Array;
}

interface ExtractedPose {
  pelvis: Vec3;
  chest: Vec3;
  neck: Vec3;
  headTop: Vec3;
  frontHip: Vec3;
  frontKnee: Vec3;
  frontAnkle: Vec3;
  frontToe: Vec3;
  rearHip: Vec3;
  rearKnee: Vec3;
  rearAnkle: Vec3;
  rearToe: Vec3;
  offShoulder: Vec3;
  offElbow: Vec3;
  offHand: Vec3;
  swordShoulder: Vec3;
  swordElbow: Vec3;
  swordWrist: Vec3;
  bladeStart: Vec3;
  bladeDir: Vec3;
  bladeNodes: Vec3[];
}

function readBoneEnds(bones: Float32Array, idx: number): [Vec3, Vec3] {
  const o = idx * 8;
  return [
    [bones[o + 0], bones[o + 1], bones[o + 2]],
    [bones[o + 4], bones[o + 5], bones[o + 6]],
  ];
}

function extractFencerPose(bones: Float32Array, baseIdx: number, endIdx: number): ExtractedPose | null {
  if (baseIdx + 15 > endIdx) return null;
  const [pelvis, chest] = readBoneEnds(bones, baseIdx + 0);
  const [, neck] = readBoneEnds(bones, baseIdx + 1);
  const [, headTop] = readBoneEnds(bones, baseIdx + 2);
  const [frontHip, frontKnee] = readBoneEnds(bones, baseIdx + 3);
  const [, frontAnkle] = readBoneEnds(bones, baseIdx + 4);
  const [, frontToe] = readBoneEnds(bones, baseIdx + 5);
  const [rearHip, rearKnee] = readBoneEnds(bones, baseIdx + 6);
  const [, rearAnkle] = readBoneEnds(bones, baseIdx + 7);
  const [, rearToe] = readBoneEnds(bones, baseIdx + 8);
  const [offShoulder, offElbow] = readBoneEnds(bones, baseIdx + 9);
  const [, offHand] = readBoneEnds(bones, baseIdx + 10);
  const [swordShoulder, swordElbow] = readBoneEnds(bones, baseIdx + 11);
  const [, swordWrist] = readBoneEnds(bones, baseIdx + 12);
  // Bone 13 is bell guard disk; Bones 14..14+N-1 are the N elastic blade segments (style % 10 == 2.0)
  const [bladeStart, bladeN1] = readBoneEnds(bones, baseIdx + 14);
  const bladeDir = norm(sub(bladeN1, bladeStart), [1, 0, 0]);
  const bladeNodes: Vec3[] = [bladeStart];
  for (let i = baseIdx + 14; i < endIdx; i++) {
    const localStyle = bones[i * 8 + 7] % 10.0;
    if (localStyle < 1.5 || localStyle > 2.5) break;
    const [, segEnd] = readBoneEnds(bones, i);
    bladeNodes.push(segEnd);
  }

  return {
    pelvis,
    chest,
    neck,
    headTop,
    frontHip,
    frontKnee,
    frontAnkle,
    frontToe,
    rearHip,
    rearKnee,
    rearAnkle,
    rearToe,
    offShoulder,
    offElbow,
    offHand,
    swordShoulder,
    swordElbow,
    swordWrist,
    bladeStart,
    bladeDir,
    bladeNodes,
  };
}

export class Model3DRenderer {
  private device: GPUDevice;
  private pipeline: GPURenderPipeline;
  private celPipeline: GPURenderPipeline;
  private outlinePipeline: GPURenderPipeline;
  private outlineBindGroupLayout: GPUBindGroupLayout;
  private cameraBuffer: GPUBuffer;
  private cameraBindGroup: GPUBindGroup;
  private cameraScratch = new Float32Array(20);
  private objBindGroupLayout: GPUBindGroupLayout;
  private sampler: GPUSampler;

  private fencerAsset: GpuGlbAsset | null = null;
  private epeeAsset: GpuGlbAsset | null = null;
  private fencerSlots: [DrawSlot, DrawSlot] | null = null;
  private weaponSlots: [DrawSlot, DrawSlot] | null = null;
  private skinnedBladeSegCount = -1;

  private celColorTex: GPUTexture | null = null;
  private celNormDepthTex: GPUTexture | null = null;
  private celDepthTex: GPUTexture | null = null;
  private outlineBindGroup: GPUBindGroup | null = null;
  private celWidth = 0;
  private celHeight = 0;

  public ready = false;

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.device = device;
    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      mipmapFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    this.cameraBuffer = device.createBuffer({
      size: 80, // mat4x4 (64) + eyePos vec4 (16)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const cameraBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ],
    });
    this.cameraBindGroup = device.createBindGroup({
      layout: cameraBindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: this.cameraBuffer } }],
    });

    this.objBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });

    const skinnedVertexBuffers: GPUVertexBufferLayout[] = [
      { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
      { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x3" }] },
      { arrayStride: 8, attributes: [{ shaderLocation: 2, offset: 0, format: "float32x2" }] },
      { arrayStride: 8, attributes: [{ shaderLocation: 3, offset: 0, format: "uint16x4" }] },
      { arrayStride: 16, attributes: [{ shaderLocation: 4, offset: 0, format: "float32x4" }] },
    ];
    const meshPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [cameraBindGroupLayout, this.objBindGroupLayout],
    });

    const shader = device.createShaderModule({ code: skinnedShaderCode });
    this.pipeline = device.createRenderPipeline({
      layout: meshPipelineLayout,
      vertex: { module: shader, entryPoint: "vs_main", buffers: skinnedVertexBuffers },
      fragment: { module: shader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    const celShader = device.createShaderModule({ code: skinnedCelShaderCode });
    this.celPipeline = device.createRenderPipeline({
      layout: meshPipelineLayout,
      vertex: { module: celShader, entryPoint: "vs_main", buffers: skinnedVertexBuffers },
      fragment: {
        module: celShader,
        entryPoint: "fs_main",
        targets: [{ format: "rgba8unorm" }, { format: "rgba16float" }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    this.outlineBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
      ],
    });
    const outlineShader = device.createShaderModule({ code: celOutlineShaderCode });
    this.outlinePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.outlineBindGroupLayout] }),
      vertex: { module: outlineShader, entryPoint: "vs_main" },
      fragment: {
        module: outlineShader,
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
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
    });
  }

  public async loadAssets(): Promise<void> {
    const [fencerParsed, epeeParsed] = await Promise.all([
      loadGlb("/models/fencer_epee.glb?v=6"),
      loadGlb("/models/weapon_epee.glb?v=3"),
    ]);
    this.fencerAsset = this.uploadGlb(fencerParsed);
    this.epeeAsset = this.uploadGlb(epeeParsed);
    this.fencerSlots = [
      this.createDrawSlot(this.fencerAsset.texture),
      this.createDrawSlot(this.fencerAsset.texture),
    ];
    this.weaponSlots = [
      this.createDrawSlot(this.epeeAsset.texture),
      this.createDrawSlot(this.epeeAsset.texture),
    ];
    this.ready = true;
  }

  private uploadGlb(parsed: ParsedGlbMesh): GpuGlbAsset {
    const mkBuf = (data: ArrayBufferView, usage: GPUBufferUsageFlags) => {
      const byteLength = Math.ceil(data.byteLength / 4) * 4;
      const buf = this.device.createBuffer({ size: Math.max(16, byteLength), usage });
      this.device.queue.writeBuffer(buf, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
      return buf;
    };

    const posBuffer = mkBuf(parsed.positions, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const normBuffer = mkBuf(parsed.normals, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const uvBuffer = mkBuf(parsed.uvs, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const jointBuffer = mkBuf(parsed.joints, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const weightBuffer = mkBuf(parsed.weights, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const indexBuffer = mkBuf(parsed.indices, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);

    let texture: GPUTexture;
    if (parsed.baseColorImage) {
      const img = parsed.baseColorImage;
      texture = this.device.createTexture({
        size: { width: img.width, height: img.height },
        format: "rgba8unorm-srgb",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.device.queue.copyExternalImageToTexture({ source: img }, { texture }, [img.width, img.height]);
      img.close();
    } else {
      texture = this.device.createTexture({
        size: { width: 1, height: 1 },
        format: "rgba8unorm-srgb",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.device.queue.writeTexture({ texture }, new Uint8Array([235, 238, 242, 255]), { bytesPerRow: 4 }, [1, 1]);
    }

    const jointIndexByName = new Map<string, number>();
    const restPos: Vec3[] = [];
    for (let i = 0; i < parsed.jointNames.length; i++) {
      jointIndexByName.set(parsed.jointNames[i], i);
      restPos.push([
        parsed.restWorldPositions[i * 3 + 0],
        parsed.restWorldPositions[i * 3 + 1],
        parsed.restWorldPositions[i * 3 + 2],
      ]);
    }

    return {
      parsed,
      posBuffer,
      normBuffer,
      uvBuffer,
      jointBuffer,
      weightBuffer,
      indexBuffer,
      indexCount: parsed.indices.length,
      texture,
      jointIndexByName,
      restPos,
    };
  }

  private createDrawSlot(texture: GPUTexture): DrawSlot {
    const objUniformBuffer = this.device.createBuffer({
      size: OBJ_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const jointStorageBuffer = this.device.createBuffer({
      size: MAX_JOINTS * 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const bindGroup = this.device.createBindGroup({
      layout: this.objBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: objUniformBuffer } },
        { binding: 1, resource: { buffer: jointStorageBuffer } },
        { binding: 2, resource: texture.createView() },
        { binding: 3, resource: this.sampler },
      ],
    });
    const jointScratch = new Float32Array(MAX_JOINTS * 16);
    for (let i = 0; i < MAX_JOINTS; i++) {
      jointScratch[i * 16 + 0] = 1;
      jointScratch[i * 16 + 5] = 1;
      jointScratch[i * 16 + 10] = 1;
      jointScratch[i * 16 + 15] = 1;
    }
    return {
      objUniformBuffer,
      jointStorageBuffer,
      bindGroup,
      jointScratch,
      objScratch: new Float32Array(OBJ_UNIFORM_BYTES / 4),
    };
  }

  private solveFencerJoints(asset: GpuGlbAsset, pose: ExtractedPose, out: Float32Array): Vec3 {
    const getRest = (name: string): Vec3 => {
      const idx = asset.jointIndexByName.get(name);
      return idx !== undefined ? asset.restPos[idx] : [0, 0, 0];
    };

    // Rest-pose reference axes in glTF Y-up space (face = +Z, up = +Y, right = -X, left = +X)
    const restUp: Vec3 = [0, 1, 0];
    const restFwd: Vec3 = [0, 0, 1];

    // Live torso coordinate frame:
    // Right-hand rule: torsoUp (+Y) x leftToRight (-X in rest) = +Z (chest forward!)
    const torsoUp = norm(sub(pose.chest, pose.pelvis), [0, 1, 0]);
    const shoulderLeftToRight = norm(sub(pose.swordShoulder, pose.offShoulder), [-1, 0, 0]);
    const torsoFwd = norm(cross(torsoUp, shoulderLeftToRight), [0, 0, 1]);

    const torsoBasisRest = makeBasis(restUp, restFwd);
    const torsoBasisLive = makeBasis(torsoUp, torsoFwd);

    // Key rest joint positions
    const hipsRestPos = getRest("mixamorig:Hips");
    const neckRestPos = getRest("mixamorig:Neck");
    const headRestPos = getRest("mixamorig:Head");
    const rArmRestPos = getRest("mixamorig:RightArm");
    const rForeRestPos = getRest("mixamorig:RightForeArm");
    const rHandRestPos = getRest("mixamorig:RightHand");
    const lArmRestPos = getRest("mixamorig:LeftArm");
    const lForeRestPos = getRest("mixamorig:LeftForeArm");
    const lHandRestPos = getRest("mixamorig:LeftHand");
    const rUpLegRestPos = getRest("mixamorig:RightUpLeg");
    const rLegRestPos = getRest("mixamorig:RightLeg");
    const rFootRestPos = getRest("mixamorig:RightFoot");
    const lUpLegRestPos = getRest("mixamorig:LeftUpLeg");
    const lLegRestPos = getRest("mixamorig:LeftLeg");
    const lFootRestPos = getRest("mixamorig:LeftFoot");
    const lToeRestPos = getRest("mixamorig:LeftToeBase");

    // Rigidly place child sockets on the seamless torso frame (zero hip/armpit tearing)
    const xformTorso = (p: Vec3): Vec3 =>
      transformPointByFrameDelta(p, hipsRestPos, torsoBasisRest, pose.pelvis, torsoBasisLive);

    const neckLivePos = xformTorso(neckRestPos);
    const rArmLivePos = xformTorso(rArmRestPos);
    const lArmLivePos = xformTorso(lArmRestPos);
    const rUpLegLivePos = xformTorso(rUpLegRestPos);
    const lUpLegLivePos = xformTorso(lUpLegRestPos);

    // Head looks toward the opponent (along sword-shoulder direction), with smooth neck half-turn
    const opponentDir = norm(
      [pose.swordShoulder[0] - pose.offShoulder[0], 0, pose.swordShoulder[2] - pose.offShoulder[2]],
      shoulderLeftToRight,
    );
    const headFwd = norm(add(scale(opponentDir, 0.9), scale(torsoFwd, 0.1)), opponentDir);
    const neckFwd = norm(add(scale(torsoFwd, 0.45), scale(headFwd, 0.55)), headFwd);
    const neckDirLive = norm(sub(pose.headTop, pose.neck), torsoUp);
    const neckBasisLive = makeBasis(neckDirLive, neckFwd);
    const headBasisLive = makeBasis(neckDirLive, headFwd);
    const headLivePos = add(neckLivePos, scale(neckDirLive, dist(neckRestPos, headRestPos)));

    // --- Sword Arm (RIGHT arm in Mixamo, rest dir -X, elbow flex hinge = cross(upper, fore) -> +Y in rest) ---
    const rUpperLiveDir = norm(sub(pose.swordElbow, pose.swordShoulder), opponentDir);
    const rForeLiveDir = norm(sub(pose.swordWrist, pose.swordElbow), rUpperLiveDir);
    const rHingeRaw = cross(rUpperLiveDir, rForeLiveDir);
    const rHingeLen = Math.hypot(rHingeRaw[0], rHingeRaw[1], rHingeRaw[2]);
    const rArmUpLive =
      rHingeLen > 0.12
        ? norm(add(rHingeRaw, scale(torsoUp, 0.18)), torsoUp)
        : torsoUp;

    const rArmRest = makeBasis(sub(rForeRestPos, rArmRestPos), restUp);
    const rArmLive = makeBasis(rUpperLiveDir, rArmUpLive);
    const rForeRest = makeBasis(sub(rHandRestPos, rForeRestPos), restUp);
    const rForeLive = makeBasis(rForeLiveDir, rArmUpLive);
    // Handshake orientation for pistol grip: rest thumb side (+Z) maps to world UP (+Y)
    // so the thinner upper prong sits between thumb and index finger and lower fingers wrap the pistol handle.
    const rHandRest = makeBasis([-1, 0, 0], restFwd);
    const rHandLive = makeBasis(pose.bladeDir, [0, 1, 0]);

    const rForeLivePos = add(rArmLivePos, scale(rUpperLiveDir, dist(rArmRestPos, rForeRestPos)));
    const rHandLivePos = add(rForeLivePos, scale(rForeLiveDir, dist(rForeRestPos, rHandRestPos)));

    // --- Off Arm (LEFT arm in Mixamo, rest dir +X, elbow flex hinge = cross(fore, upper) -> +Y in rest) ---
    const lUpperLiveDir = norm(sub(pose.offElbow, pose.offShoulder), scale(opponentDir, -1));
    const lForeLiveDir = norm(sub(pose.offHand, pose.offElbow), lUpperLiveDir);
    const lHingeRaw = cross(lForeLiveDir, lUpperLiveDir);
    const lHingeLen = Math.hypot(lHingeRaw[0], lHingeRaw[1], lHingeRaw[2]);
    const lArmUpLive =
      lHingeLen > 0.12
        ? norm(add(lHingeRaw, scale(torsoUp, 0.18)), torsoUp)
        : torsoUp;

    const lArmRest = makeBasis(sub(lForeRestPos, lArmRestPos), restUp);
    const lArmLive = makeBasis(lUpperLiveDir, lArmUpLive);
    const lForeRest = makeBasis(sub(lHandRestPos, lForeRestPos), restUp);
    const lForeLive = makeBasis(lForeLiveDir, lArmUpLive);

    // Off-hand (LEFT hand): palm facing toward opponent with 30 deg anatomical wrist flexion
    // In rest pose (glTF Y-up): left fingers = +X, left palm normal = -Y.
    const lHandRest = makeBasis([1, 0, 0], [0, -1, 0]);
    const [lfx, lfy] = makeBasis(lForeLiveDir, opponentDir);
    const cos30 = Math.cos(Math.PI / 6);
    const sin30 = Math.sin(Math.PI / 6);
    const lHandDirLive = add(scale(lfx, cos30), scale(lfy, sin30));
    const lHandPalmLive = sub(scale(lfy, cos30), scale(lfx, sin30));
    const lHandLive = makeBasis(lHandDirLive, lHandPalmLive);

    const lForeLivePos = add(lArmLivePos, scale(lUpperLiveDir, dist(lArmRestPos, lForeRestPos)));
    const lHandLivePos = add(lForeLivePos, scale(lForeLiveDir, dist(lForeRestPos, lHandRestPos)));

    // --- Front Leg (RIGHT leg in Mixamo) aligned with front foot forward direction (zero knee/ankle twist) ---
    const frontFootFwd = norm(
      [pose.frontToe[0] - pose.frontAnkle[0], 0, pose.frontToe[2] - pose.frontAnkle[2]],
      opponentDir,
    );
    const rThighLiveDir = norm(sub(pose.frontKnee, pose.frontHip), [0, -1, 0]);
    const rShinLiveDir = norm(sub(pose.frontAnkle, pose.frontKnee), [0, -1, 0]);

    const rUpLegRest = makeBasis(sub(rLegRestPos, rUpLegRestPos), restFwd);
    const rUpLegLive = makeBasis(rThighLiveDir, frontFootFwd);
    const rLegRest = makeBasis(sub(rFootRestPos, rLegRestPos), restFwd);
    const rLegLive = makeBasis(rShinLiveDir, frontFootFwd);
    // Keep front shoe sole strictly parallel to the piste floor
    const rFootRest = makeBasis(restFwd, restUp);
    const rFootLive = makeBasis(frontFootFwd, [0, 1, 0]);

    const rLegLivePos = add(rUpLegLivePos, scale(rThighLiveDir, dist(rUpLegRestPos, rLegRestPos)));
    const rFootLivePos = add(rLegLivePos, scale(rShinLiveDir, dist(rLegRestPos, rFootRestPos)));

    // --- Rear Leg (LEFT leg in Mixamo) aligned with rear foot forward direction (zero knee/ankle twist) ---
    const rearFootFwd = norm(
      [pose.rearToe[0] - pose.rearAnkle[0], 0, pose.rearToe[2] - pose.rearAnkle[2]],
      torsoFwd,
    );
    const lThighLiveDir = norm(sub(pose.rearKnee, pose.rearHip), [0, -1, 0]);
    const lShinLiveDir = norm(sub(pose.rearAnkle, pose.rearKnee), [0, -1, 0]);

    const lUpLegRest = makeBasis(sub(lLegRestPos, lUpLegRestPos), restFwd);
    const lUpLegLive = makeBasis(lThighLiveDir, rearFootFwd);
    const lLegRest = makeBasis(sub(lFootRestPos, lLegRestPos), restFwd);
    const lLegLive = makeBasis(lShinLiveDir, rearFootFwd);
    const lFootRest = makeBasis(sub(lToeRestPos, lFootRestPos), restUp);
    const lFootLive = makeBasis(sub(pose.rearToe, pose.rearAnkle), [0, 1, 0]);

    const lLegLivePos = add(lUpLegLivePos, scale(lThighLiveDir, dist(lUpLegRestPos, lLegRestPos)));
    const lFootLivePos = add(lLegLivePos, scale(lShinLiveDir, dist(lLegRestPos, lFootRestPos)));

    const names = asset.parsed.jointNames;
    for (let j = 0; j < names.length && j < MAX_JOINTS; j++) {
      const name = names[j];
      const off = j * 16;

      if (
        name === "mixamorig:Hips" ||
        name === "mixamorig:Spine" ||
        name === "mixamorig:Spine1" ||
        name === "mixamorig:Spine2" ||
        name === "mixamorig:RightShoulder" ||
        name === "mixamorig:LeftShoulder"
      ) {
        // Unified rigid torso core (zero waist/chest/clavicle stretching or pinching)
        writeFrameDeltaMatrix(out, off, hipsRestPos, torsoBasisRest, pose.pelvis, torsoBasisLive);
      } else if (name === "mixamorig:Neck") {
        writeFrameDeltaMatrix(out, off, neckRestPos, torsoBasisRest, neckLivePos, neckBasisLive);
      } else if (name === "mixamorig:Head" || name === "mixamorig:HeadTop_End") {
        writeFrameDeltaMatrix(out, off, headRestPos, torsoBasisRest, headLivePos, headBasisLive);
      } else if (name === "mixamorig:RightArm") {
        writeFrameDeltaMatrix(out, off, rArmRestPos, rArmRest, rArmLivePos, rArmLive);
      } else if (name === "mixamorig:RightForeArm") {
        writeFrameDeltaMatrix(out, off, rForeRestPos, rForeRest, rForeLivePos, rForeLive);
      } else if (name.startsWith("mixamorig:RightHand")) {
        writeFrameDeltaMatrix(out, off, rHandRestPos, rHandRest, rHandLivePos, rHandLive);
      } else if (name === "mixamorig:LeftArm") {
        writeFrameDeltaMatrix(out, off, lArmRestPos, lArmRest, lArmLivePos, lArmLive);
      } else if (name === "mixamorig:LeftForeArm") {
        writeFrameDeltaMatrix(out, off, lForeRestPos, lForeRest, lForeLivePos, lForeLive);
      } else if (name.startsWith("mixamorig:LeftHand")) {
        writeFrameDeltaMatrix(out, off, lHandRestPos, lHandRest, lHandLivePos, lHandLive);
      } else if (name === "mixamorig:RightUpLeg") {
        writeFrameDeltaMatrix(out, off, rUpLegRestPos, rUpLegRest, rUpLegLivePos, rUpLegLive);
      } else if (name === "mixamorig:RightLeg") {
        writeFrameDeltaMatrix(out, off, rLegRestPos, rLegRest, rLegLivePos, rLegLive);
      } else if (name.startsWith("mixamorig:RightFoot") || name.startsWith("mixamorig:RightToe")) {
        writeFrameDeltaMatrix(out, off, rFootRestPos, rFootRest, rFootLivePos, rFootLive);
      } else if (name === "mixamorig:LeftUpLeg") {
        writeFrameDeltaMatrix(out, off, lUpLegRestPos, lUpLegRest, lUpLegLivePos, lUpLegLive);
      } else if (name === "mixamorig:LeftLeg") {
        writeFrameDeltaMatrix(out, off, lLegRestPos, lLegRest, lLegLivePos, lLegLive);
      } else if (name.startsWith("mixamorig:LeftFoot") || name.startsWith("mixamorig:LeftToe")) {
        writeFrameDeltaMatrix(out, off, lFootRestPos, lFootRest, lFootLivePos, lFootLive);
      } else {
        writeFrameDeltaMatrix(out, off, hipsRestPos, torsoBasisRest, pose.pelvis, torsoBasisLive);
      }
    }

    return rHandLivePos;
  }

  /**
   * Dynamically skins the Épée blade vertices (X > 0) across `1 + segCount` joints:
   * - Joint 0: rigid bell guard + Visconti pistol grip (X <= 0)
   * - Joints 1..segCount: the `segCount` elastic physics blade segments from `sim-core`
   * Re-runs automatically whenever the physics blade-segments flag changes.
   */
  private ensureWeaponBladeWeights(ea: GpuGlbAsset, segCount: number): void {
    const clampedSegs = Math.max(1, Math.min(MAX_JOINTS - 1, segCount));
    if (this.skinnedBladeSegCount === clampedSegs) return;
    this.skinnedBladeSegCount = clampedSegs;

    const pos = ea.parsed.positions;
    const vertCount = pos.length / 3;
    const joints = new Uint16Array(vertCount * 4);
    const weights = new Float32Array(vertCount * 4);
    const bladeLen = 0.88;

    for (let v = 0; v < vertCount; v++) {
      const x = pos[v * 3 + 0];
      const o = v * 4;
      if (x <= 0.01) {
        // Bell guard & Visconti pistol grip: rigidly bound to joint 0
        joints[o] = 0;
        weights[o] = 1.0;
      } else {
        // Smoothly interpolate across adjacent elastic blade segment joints 1..clampedSegs
        const u = Math.min(1.0, Math.max(0.0, x / bladeLen)) * clampedSegs - 0.5;
        if (u <= 0.0) {
          const w1 = Math.min(1.0, Math.max(0.0, u + 0.5));
          joints[o] = 0;
          joints[o + 1] = 1;
          weights[o] = 1.0 - w1;
          weights[o + 1] = w1;
        } else {
          const k = Math.min(clampedSegs - 1, Math.floor(u));
          const kNext = Math.min(clampedSegs - 1, k + 1);
          const frac = u - k;
          joints[o] = 1 + k;
          joints[o + 1] = 1 + kNext;
          weights[o] = 1.0 - frac;
          weights[o + 1] = frac;
        }
      }
    }

    this.device.queue.writeBuffer(ea.jointBuffer, 0, joints.buffer as ArrayBuffer, 0, joints.byteLength);
    this.device.queue.writeBuffer(ea.weightBuffer, 0, weights.buffer as ArrayBuffer, 0, weights.byteLength);
  }

  private solveWeaponJoints(
    pose: ExtractedPose,
    handPos: Vec3,
    out: Float32Array,
  ): void {
    const nodes = pose.bladeNodes;
    const segCount = Math.max(1, Math.min(MAX_JOINTS - 1, nodes.length - 1));
    const bladeLen = 0.88;
    const segLen = bladeLen / segCount;

    const weaponRestBasis = makeBasis([1, 0, 0], [0, 1, 0]);
    const guardLiveBasis = makeBasis(pose.bladeDir, [0, 1, 0]);
    const [bx, by, bz] = guardLiveBasis;

    // Seat bell guard 12.8 cm ahead of wrist joint (hand shifted forward & slightly down on handle)
    // so thumb/index pinch the thin upper prong and curled fingers wrap snugly around the lower handle.
    const guardOrigin = add(
      add(handPos, scale(bx, 0.128)),
      add(scale(by, 0.004), scale(bz, -0.028)),
    );

    // Joint 0: Rigid bell guard + Visconti pistol grip
    writeFrameDeltaMatrix(out, 0, [0, 0, 0], weaponRestBasis, guardOrigin, guardLiveBasis);

    // Keep blade base pinned cleanly to guardOrigin while following exact physics flex offsets
    const guardShift = sub(guardOrigin, nodes[0]);

    for (let s = 0; s < segCount; s++) {
      const p0 = add(nodes[s], guardShift);
      const p1 = add(nodes[s + 1], guardShift);
      const segDir = norm(sub(p1, p0), pose.bladeDir);
      const segLiveBasis = makeBasis(segDir, [0, 1, 0]);
      const pRestMid: Vec3 = [(s + 0.5) * segLen, 0, 0];
      const pLiveMid: Vec3 = [
        (p0[0] + p1[0]) * 0.5,
        (p0[1] + p1[1]) * 0.5,
        (p0[2] + p1[2]) * 0.5,
      ];
      writeFrameDeltaMatrix(out, (1 + s) * 16, pRestMid, weaponRestBasis, pLiveMid, segLiveBasis);
    }
  }

  private ensureCelTargets(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (this.celWidth === w && this.celHeight === h && this.celColorTex && this.celNormDepthTex && this.celDepthTex) {
      return;
    }
    this.celColorTex?.destroy();
    this.celNormDepthTex?.destroy();
    this.celDepthTex?.destroy();

    this.celWidth = w;
    this.celHeight = h;
    this.celColorTex = this.device.createTexture({
      size: [w, h],
      format: "rgba8unorm",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.celNormDepthTex = this.device.createTexture({
      size: [w, h],
      format: "rgba16float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.celDepthTex = this.device.createTexture({
      size: [w, h],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.outlineBindGroup = this.device.createBindGroup({
      layout: this.outlineBindGroupLayout,
      entries: [
        { binding: 0, resource: this.celColorTex.createView() },
        { binding: 1, resource: this.celNormDepthTex.createView() },
      ],
    });
  }

  private drawGeometry(
    pass: GPURenderPassEncoder,
    pipeline: GPURenderPipeline,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
  ): void {
    if (!this.ready || !this.fencerAsset || !this.epeeAsset || !this.fencerSlots || !this.weaponSlots) {
      return;
    }

    this.cameraScratch.set(viewProj.subarray(0, 16), 0);
    this.cameraScratch[16] = 0.0;
    this.cameraScratch[17] = 2.0;
    this.cameraScratch[18] = 5.5;
    this.cameraScratch[19] = 1.0;
    this.device.queue.writeBuffer(this.cameraBuffer, 0, this.cameraScratch.buffer as ArrayBuffer, 0, 80);

    // Locate P2's starting bone index (first bone with style >= 9.5)
    let p2Start = -1;
    for (let i = 0; i < boneCount; i++) {
      if (bones[i * 8 + 7] >= 9.5) {
        p2Start = i;
        break;
      }
    }

    const poses: Array<{ pose: ExtractedPose; team: number }> = [];
    const p1End = p2Start > 0 ? p2Start : boneCount;
    const p1 = extractFencerPose(bones, 0, p1End);
    if (p1) poses.push({ pose: p1, team: 0 });
    if (p2Start > 0) {
      const p2 = extractFencerPose(bones, p2Start, boneCount);
      if (p2) poses.push({ pose: p2, team: 1 });
    }

    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.cameraBindGroup);

    // 1. Draw Skinned Fencers
    const fa = this.fencerAsset;
    pass.setVertexBuffer(0, fa.posBuffer);
    pass.setVertexBuffer(1, fa.normBuffer);
    pass.setVertexBuffer(2, fa.uvBuffer);
    pass.setVertexBuffer(3, fa.jointBuffer);
    pass.setVertexBuffer(4, fa.weightBuffer);
    pass.setIndexBuffer(fa.indexBuffer, "uint32");

    const solvedHands: Vec3[] = [];
    for (const { pose, team } of poses) {
      const slot = this.fencerSlots[team];
      const handPos = this.solveFencerJoints(fa, pose, slot.jointScratch);
      solvedHands.push(handPos);
      this.device.queue.writeBuffer(slot.jointStorageBuffer, 0, slot.jointScratch.buffer as ArrayBuffer, 0, MAX_JOINTS * 64);

      // Identity model matrix (skinning matrices already output world coordinates)
      const u = slot.objScratch;
      u.fill(0);
      u[0] = 1; u[5] = 1; u[10] = 1; u[15] = 1;
      // Subtle tint to distinguish P1 (crisp warm white) vs P2 (cool ice white)
      if (team === 0) {
        u[16] = 1.02; u[17] = 1.01; u[18] = 0.99; u[19] = 0.22;
      } else {
        u[16] = 0.94; u[17] = 0.98; u[18] = 1.05; u[19] = 0.22;
      }
      u[20] = 1.0; // useSkin = true
      u[21] = 0.22; // rimStrength
      u[22] = 0.15; // metallicHint (fabric)
      this.device.queue.writeBuffer(slot.objUniformBuffer, 0, u.buffer as ArrayBuffer, 0, OBJ_UNIFORM_BYTES);

      pass.setBindGroup(1, slot.bindGroup);
      pass.drawIndexed(fa.indexCount);
    }

    // 2. Draw Elastic Skinned 3D Épée Weapons (each blade segment pinned to sim-core physics nodes)
    const ea = this.epeeAsset;
    if (poses.length > 0) {
      const segCount = Math.max(1, poses[0].pose.bladeNodes.length - 1);
      this.ensureWeaponBladeWeights(ea, segCount);
    }
    pass.setVertexBuffer(0, ea.posBuffer);
    pass.setVertexBuffer(1, ea.normBuffer);
    pass.setVertexBuffer(2, ea.uvBuffer);
    pass.setVertexBuffer(3, ea.jointBuffer);
    pass.setVertexBuffer(4, ea.weightBuffer);
    pass.setIndexBuffer(ea.indexBuffer, "uint32");

    for (let idx = 0; idx < poses.length; idx++) {
      const { pose, team } = poses[idx];
      const slot = this.weaponSlots[team];
      this.solveWeaponJoints(pose, solvedHands[idx], slot.jointScratch);
      this.device.queue.writeBuffer(slot.jointStorageBuffer, 0, slot.jointScratch.buffer as ArrayBuffer, 0, MAX_JOINTS * 64);

      const u = slot.objScratch;
      u.fill(0);
      u[0] = 1; u[5] = 1; u[10] = 1; u[15] = 1; // Identity model (skinning outputs world coordinates)
      u[16] = 1.0; u[17] = 1.0; u[18] = 1.0; u[19] = 0.65; // shiny steel specular
      u[20] = 1.0; // useSkin = true (elastic N-segment blade!)
      u[21] = 0.30; // rimStrength
      u[22] = 0.85; // metallicHint (steel)
      this.device.queue.writeBuffer(slot.objUniformBuffer, 0, u.buffer as ArrayBuffer, 0, OBJ_UNIFORM_BYTES);

      pass.setBindGroup(1, slot.bindGroup);
      pass.drawIndexed(ea.indexCount);
    }
  }

  public draw(
    pass: GPURenderPassEncoder,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
  ): void {
    this.drawGeometry(pass, this.pipeline, viewProj, bones, boneCount);
  }

  public renderCelGbuffer(
    encoder: GPUCommandEncoder,
    width: number,
    height: number,
    viewProj: Float32Array,
    bones: Float32Array,
    boneCount: number,
  ): void {
    if (!this.ready) return;
    this.ensureCelTargets(width, height);
    if (!this.celColorTex || !this.celNormDepthTex || !this.celDepthTex) return;

    const celPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.celColorTex.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: "clear",
          storeOp: "store",
        },
        {
          view: this.celNormDepthTex.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 100.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.celDepthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    this.drawGeometry(celPass, this.celPipeline, viewProj, bones, boneCount);
    celPass.end();
  }

  public drawCelComposite(pass: GPURenderPassEncoder): void {
    if (!this.ready || !this.outlineBindGroup) return;
    pass.setPipeline(this.outlinePipeline);
    pass.setBindGroup(0, this.outlineBindGroup);
    pass.draw(3);
  }
}
