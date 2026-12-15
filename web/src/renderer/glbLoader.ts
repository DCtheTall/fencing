/**
 * Zero-dependency binary glTF 2.0 (.glb) loader for WebGPU skinned & rigid meshes.
 * Extracts positions, normals, UVs, indices, skinning JOINTS_0/WEIGHTS_0,
 * inverseBindMatrices, joint names, and the embedded baseColor texture.
 */

export interface ParsedGlbMesh {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  joints: Uint16Array; // 4 per vertex
  weights: Float32Array; // 4 per vertex
  indices: Uint32Array;
  isSkinned: boolean;
  jointNames: string[];
  jointParents: number[]; // index in jointNames or -1
  inverseBindMatrices: Float32Array; // 16 * numJoints (column-major)
  restWorldPositions: Float32Array; // 3 * numJoints (computed from inv(IBM))
  baseColorImage: ImageBitmap | null;
}

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  type: string;
}

interface GltfBufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
}

const COMPONENT_SIZES: Record<number, number> = {
  5120: 1, // BYTE
  5121: 1, // UNSIGNED_BYTE
  5122: 2, // SHORT
  5123: 2, // UNSIGNED_SHORT
  5125: 4, // UNSIGNED_INT
  5126: 4, // FLOAT
};

const TYPE_COUNTS: Record<string, number> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT4: 16,
};

function readAccessorAsFloat32(
  gltf: any,
  bin: DataView,
  accessorIdx: number,
): Float32Array {
  const acc: GltfAccessor = gltf.accessors[accessorIdx];
  const bv: GltfBufferView = gltf.bufferViews[acc.bufferView!];
  const comps = TYPE_COUNTS[acc.type];
  const compBytes = COMPONENT_SIZES[acc.componentType];
  const stride = bv.byteStride ?? comps * compBytes;
  const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const out = new Float32Array(acc.count * comps);

  for (let i = 0; i < acc.count; i++) {
    const rowOff = baseOffset + i * stride;
    for (let c = 0; c < comps; c++) {
      const off = rowOff + c * compBytes;
      let val = 0;
      if (acc.componentType === 5126) val = bin.getFloat32(off, true);
      else if (acc.componentType === 5121) val = bin.getUint8(off) / 255.0;
      else if (acc.componentType === 5123) val = bin.getUint16(off, true) / 65535.0;
      out[i * comps + c] = val;
    }
  }
  return out;
}

function readAccessorAsUint16(
  gltf: any,
  bin: DataView,
  accessorIdx: number,
): Uint16Array {
  const acc: GltfAccessor = gltf.accessors[accessorIdx];
  const bv: GltfBufferView = gltf.bufferViews[acc.bufferView!];
  const comps = TYPE_COUNTS[acc.type];
  const compBytes = COMPONENT_SIZES[acc.componentType];
  const stride = bv.byteStride ?? comps * compBytes;
  const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const out = new Uint16Array(acc.count * comps);

  for (let i = 0; i < acc.count; i++) {
    const rowOff = baseOffset + i * stride;
    for (let c = 0; c < comps; c++) {
      const off = rowOff + c * compBytes;
      let val = 0;
      if (acc.componentType === 5121) val = bin.getUint8(off);
      else if (acc.componentType === 5123) val = bin.getUint16(off, true);
      else if (acc.componentType === 5125) val = bin.getUint32(off, true);
      out[i * comps + c] = val;
    }
  }
  return out;
}

function readIndices(gltf: any, bin: DataView, accessorIdx: number): Uint32Array {
  const acc: GltfAccessor = gltf.accessors[accessorIdx];
  const bv: GltfBufferView = gltf.bufferViews[acc.bufferView!];
  const compBytes = COMPONENT_SIZES[acc.componentType];
  const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const out = new Uint32Array(acc.count);

  for (let i = 0; i < acc.count; i++) {
    const off = baseOffset + i * compBytes;
    if (acc.componentType === 5123) out[i] = bin.getUint16(off, true);
    else if (acc.componentType === 5125) out[i] = bin.getUint32(off, true);
    else if (acc.componentType === 5121) out[i] = bin.getUint8(off);
  }
  return out;
}

/** Inverts a rigid/uniform-scale 4x4 column-major matrix to extract the bind-pose world position. */
function extractTranslationFromIBM(ibm: Float32Array, offset: number): [number, number, number] {
  // IBM = [R^T, -R^T * t; 0, 1] (or with uniform scale s: IBM_upper = R^T / s)
  // For general affine M = [A, b; 0, 1], M^-1 translation is -A^-1 * b.
  const a00 = ibm[offset + 0], a10 = ibm[offset + 1], a20 = ibm[offset + 2];
  const a01 = ibm[offset + 4], a11 = ibm[offset + 5], a21 = ibm[offset + 6];
  const a02 = ibm[offset + 8], a12 = ibm[offset + 9], a22 = ibm[offset + 10];
  const tx = ibm[offset + 12], ty = ibm[offset + 13], tz = ibm[offset + 14];

  // Cofactor inverse of 3x3 A
  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const c10 = -(a01 * a22 - a02 * a21);
  const c11 = a00 * a22 - a02 * a20;
  const c12 = -(a00 * a21 - a01 * a20);
  const c20 = a01 * a12 - a02 * a11;
  const c21 = -(a00 * a12 - a02 * a10);
  const c22 = a00 * a11 - a01 * a10;

  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-10) return [0, 0, 0];
  const invDet = 1.0 / det;

  // A^-1 = adj(A)/det = C^T / det; pos = -(A^-1) * t
  const px = -((c00 * tx + c10 * ty + c20 * tz) * invDet);
  const py = -((c01 * tx + c11 * ty + c21 * tz) * invDet);
  const pz = -((c02 * tx + c12 * ty + c22 * tz) * invDet);
  return [px, py, pz];
}

export async function loadGlb(url: string): Promise<ParsedGlbMesh> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch GLB ${url}: HTTP ${resp.status}`);
  }
  const buf = await resp.arrayBuffer();
  return parseGlbBuffer(buf, url);
}

export async function parseGlbBuffer(buf: ArrayBuffer, label = "<buffer>"): Promise<ParsedGlbMesh> {
  const view = new DataView(buf);
  const magic = view.getUint32(0, true);
  if (magic !== 0x46546c67) {
    throw new Error(`Invalid GLB header magic in ${label}`);
  }

  let offset = 12;
  let gltf: any = null;
  let binSlice: DataView | null = null;
  const decoder = new TextDecoder();

  while (offset < buf.byteLength) {
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const chunkStart = offset + 8;
    if (chunkType === 0x4e4f534a) {
      gltf = JSON.parse(decoder.decode(new Uint8Array(buf, chunkStart, chunkLen)));
    } else if (chunkType === 0x004e4942) {
      binSlice = new DataView(buf, chunkStart, chunkLen);
    }
    offset = chunkStart + chunkLen;
  }

  if (!gltf || !binSlice) {
    throw new Error(`Missing JSON or BIN chunk in ${label}`);
  }

  const prim = gltf.meshes[0].primitives[0];
  const attrs = prim.attributes;
  const positions = readAccessorAsFloat32(gltf, binSlice, attrs.POSITION);
  const vertCount = positions.length / 3;
  const normals =
    attrs.NORMAL !== undefined
      ? readAccessorAsFloat32(gltf, binSlice, attrs.NORMAL)
      : new Float32Array(vertCount * 3);
  const uvs =
    attrs.TEXCOORD_0 !== undefined
      ? readAccessorAsFloat32(gltf, binSlice, attrs.TEXCOORD_0)
      : new Float32Array(vertCount * 2);
  const indices = readIndices(gltf, binSlice, prim.indices);

  const isSkinned = attrs.JOINTS_0 !== undefined && attrs.WEIGHTS_0 !== undefined && gltf.skins?.length > 0;
  const joints = isSkinned
    ? readAccessorAsUint16(gltf, binSlice, attrs.JOINTS_0)
    : new Uint16Array(vertCount * 4);
  const weights = isSkinned
    ? readAccessorAsFloat32(gltf, binSlice, attrs.WEIGHTS_0)
    : new Float32Array(vertCount * 4);

  let jointNames: string[] = [];
  let jointParents: number[] = [];
  let inverseBindMatrices: Float32Array = new Float32Array(16);
  let restWorldPositions: Float32Array = new Float32Array(3);

  if (isSkinned) {
    const skin = gltf.skins[0];
    const jointNodes: number[] = skin.joints;
    const nodeToJoint = new Map<number, number>();
    jointNodes.forEach((nodeIdx, jIdx) => nodeToJoint.set(nodeIdx, jIdx));

    jointNames = jointNodes.map((nIdx) => String(gltf.nodes[nIdx].name ?? `joint_${nIdx}`));
    jointParents = new Array(jointNodes.length).fill(-1);
    for (let nIdx = 0; nIdx < gltf.nodes.length; nIdx++) {
      const children: number[] = gltf.nodes[nIdx].children ?? [];
      const pJoint = nodeToJoint.get(nIdx);
      if (pJoint !== undefined) {
        for (const cNode of children) {
          const cJoint = nodeToJoint.get(cNode);
          if (cJoint !== undefined) {
            jointParents[cJoint] = pJoint;
          }
        }
      }
    }

    inverseBindMatrices = readAccessorAsFloat32(gltf, binSlice, skin.inverseBindMatrices);
    restWorldPositions = new Float32Array(jointNodes.length * 3);
    for (let j = 0; j < jointNodes.length; j++) {
      const [px, py, pz] = extractTranslationFromIBM(inverseBindMatrices, j * 16);
      restWorldPositions[j * 3 + 0] = px;
      restWorldPositions[j * 3 + 1] = py;
      restWorldPositions[j * 3 + 2] = pz;
    }
  }

  // Decode embedded baseColor texture if present
  let baseColorImage: ImageBitmap | null = null;
  if (gltf.images && gltf.images.length > 0) {
    let imgIdx = 0;
    const matIdx = prim.material ?? 0;
    const mat = gltf.materials?.[matIdx];
    const texIdx = mat?.pbrMetallicRoughness?.baseColorTexture?.index;
    if (texIdx !== undefined && gltf.textures?.[texIdx]?.source !== undefined) {
      imgIdx = gltf.textures[texIdx].source;
    }
    const imgDef = gltf.images[imgIdx];
    if (imgDef.bufferView !== undefined) {
      const bv: GltfBufferView = gltf.bufferViews[imgDef.bufferView];
      const imgBytes = new Uint8Array(
        buf,
        binSlice.byteOffset + (bv.byteOffset ?? 0),
        bv.byteLength,
      );
      const blob = new Blob([imgBytes], { type: imgDef.mimeType || "image/jpeg" });
      baseColorImage = await createImageBitmap(blob);
    }
  }

  return {
    positions,
    normals,
    uvs,
    joints,
    weights,
    indices,
    isSkinned,
    jointNames,
    jointParents,
    inverseBindMatrices,
    restWorldPositions,
    baseColorImage,
  };
}
