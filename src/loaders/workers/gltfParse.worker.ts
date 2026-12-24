/**
 * Off-main-thread Web Worker that parses `.glb` and `.gltf` (+ external `.bin`/images)
 * via `@gltf-transform/core`, bakes static node hierarchy transforms into mesh space,
 * generates missing smooth normals and MikkTSpace-style orthogonal tangents, and
 * builds a 16-bin SAH BLAS per primitive—returning everything via zero-copy Transferables.
 */
import { WebIO, type Document, type Node as GltfNode, type Primitive } from '@gltf-transform/core';
import {
  ALL_EXTENSIONS,
  type EmissiveStrength,
  type IOR,
} from '@gltf-transform/extensions';
import { mat4, vec3 } from 'wgpu-matrix';
import { buildBlas } from '../../accel/BlasBuilder';
import type { Aabb } from '../../accel/BvhTypes';
import {
  MATERIAL_FLAG_ALPHA_MASK,
  MATERIAL_FLAG_DOUBLE_SIDED,
  PACKED_VERTEX_FLOATS,
} from '../../renderer/GpuStructs';

export interface ParsedTextureBlob {
  readonly mimeType: string;
  readonly bytes: Uint8Array;
}

export interface ParsedMaterialData {
  readonly name: string;
  readonly baseColorFactor: readonly [number, number, number, number];
  readonly emissiveFactor: readonly [number, number, number];
  readonly metallicFactor: number;
  readonly roughnessFactor: number;
  readonly ior: number;
  readonly alphaCutoff: number;
  readonly flags: number;
  readonly baseColorTexIndex: number;
  readonly metallicRoughnessTexIndex: number;
  readonly normalTexIndex: number;
  readonly emissiveTexIndex: number;
}

export interface ParsedMeshPrimitive {
  readonly name: string;
  readonly materialIndex: number;
  readonly packedVertices: Float32Array;
  readonly reorderedIndices: Uint32Array;
  readonly vertexCount: number;
  readonly triCount: number;
  readonly blasNodesBuffer: ArrayBuffer;
  readonly blasNodeCount: number;
  readonly localBounds: Aabb;
}

export interface GltfParseWorkerRequest {
  readonly id: number;
  readonly fileName: string;
  readonly isGlb: boolean;
  readonly primaryBytes: ArrayBuffer;
  readonly externalResources: Record<string, ArrayBuffer>;
}

export interface GltfParseWorkerResponse {
  readonly id: number;
  readonly name: string;
  readonly primitives: readonly ParsedMeshPrimitive[];
  readonly materials: readonly ParsedMaterialData[];
  readonly textures: readonly ParsedTextureBlob[];
  readonly modelBounds: Aabb;
  readonly error?: string;
}

self.onmessage = async (event: MessageEvent<GltfParseWorkerRequest>) => {
  const req = event.data;
  try {
    const io = new WebIO().registerExtensions(ALL_EXTENSIONS);
    let doc: Document;

    if (req.isGlb) {
      doc = await io.readBinary(new Uint8Array(req.primaryBytes));
    } else {
      const jsonText = new TextDecoder().decode(req.primaryBytes);
      const json = JSON.parse(jsonText);
      const resources: Record<string, Uint8Array<ArrayBuffer>> = {};
      for (const [key, buf] of Object.entries(req.externalResources)) {
        resources[key] = new Uint8Array(buf);
      }
      doc = await io.readJSON({ json, resources });
    }

    const parsed = extractDocumentData(doc, req.fileName);
    const transferables: Transferable[] = [];
    for (const prim of parsed.primitives) {
      transferables.push(
        prim.packedVertices.buffer,
        prim.reorderedIndices.buffer,
        prim.blasNodesBuffer
      );
    }
    for (const tex of parsed.textures) {
      transferables.push(tex.bytes.buffer);
    }

    const response: GltfParseWorkerResponse = {
      id: req.id,
      ...parsed,
    };
    self.postMessage(response, transferables);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const response: GltfParseWorkerResponse = {
      id: req.id,
      name: req.fileName,
      primitives: [],
      materials: [],
      textures: [],
      modelBounds: { minX: 0, minY: 0, minZ: 0, maxX: 0, maxY: 0, maxZ: 0 },
      error: message,
    };
    self.postMessage(response);
  }
};

/**
 * Extracts textures, PBR materials (including `KHR_materials_emissive_strength` and
 * `KHR_materials_ior`), and all triangle mesh primitives from a parsed glTF `Document`.
 */
function extractDocumentData(
  doc: Document,
  fileName: string
): Omit<GltfParseWorkerResponse, 'id' | 'error'> {
  const root = doc.getRoot();
  const gltfTextures = root.listTextures();
  const textureIndexMap = new Map(gltfTextures.map((tex, idx) => [tex, idx]));

  const textures: ParsedTextureBlob[] = gltfTextures.map((tex) => {
    const raw = tex.getImage();
    const copy = raw ? new Uint8Array(raw.byteLength) : new Uint8Array(0);
    if (raw) {
      copy.set(raw);
    }
    return {
      mimeType: tex.getMimeType() || 'image/png',
      bytes: copy,
    };
  });

  const gltfMaterials = root.listMaterials();
  const materialIndexMap = new Map(gltfMaterials.map((mat, idx) => [mat, idx]));

  const materials: ParsedMaterialData[] = gltfMaterials.map((mat, idx) => {
    const base = mat.getBaseColorFactor();
    const emissive = mat.getEmissiveFactor();
    const emissiveExt = mat.getExtension<EmissiveStrength>(
      'KHR_materials_emissive_strength'
    );
    const emissiveStrength = emissiveExt ? emissiveExt.getEmissiveStrength() : 1.0;

    const iorExt = mat.getExtension<IOR>('KHR_materials_ior');
    const ior = iorExt ? iorExt.getIOR() : 1.5;

    let flags = 0;
    if (mat.getDoubleSided()) {
      flags |= MATERIAL_FLAG_DOUBLE_SIDED;
    }
    if (mat.getAlphaMode() === 'MASK') {
      flags |= MATERIAL_FLAG_ALPHA_MASK;
    }

    const baseTex = mat.getBaseColorTexture();
    const mrTex = mat.getMetallicRoughnessTexture();
    const normTex = mat.getNormalTexture();
    const emisTex = mat.getEmissiveTexture();

    return {
      name: mat.getName() || `Material_${idx}`,
      baseColorFactor: [base[0], base[1], base[2], base[3]],
      emissiveFactor: [
        emissive[0] * emissiveStrength,
        emissive[1] * emissiveStrength,
        emissive[2] * emissiveStrength,
      ],
      metallicFactor: mat.getMetallicFactor(),
      roughnessFactor: Math.max(0.04, mat.getRoughnessFactor()),
      ior,
      alphaCutoff: mat.getAlphaCutoff(),
      flags,
      baseColorTexIndex: baseTex ? (textureIndexMap.get(baseTex) ?? -1) : -1,
      metallicRoughnessTexIndex: mrTex ? (textureIndexMap.get(mrTex) ?? -1) : -1,
      normalTexIndex: normTex ? (textureIndexMap.get(normTex) ?? -1) : -1,
      emissiveTexIndex: emisTex ? (textureIndexMap.get(emisTex) ?? -1) : -1,
    };
  });

  if (materials.length === 0) {
    materials.push({
      name: 'DefaultMaterial',
      baseColorFactor: [0.8, 0.8, 0.8, 1.0],
      emissiveFactor: [0, 0, 0],
      metallicFactor: 0.0,
      roughnessFactor: 0.5,
      ior: 1.5,
      alphaCutoff: 0.5,
      flags: 0,
      baseColorTexIndex: -1,
      metallicRoughnessTexIndex: -1,
      normalTexIndex: -1,
      emissiveTexIndex: -1,
    });
  }

  const primitives: ParsedMeshPrimitive[] = [];
  let modelMinX = Infinity;
  let modelMinY = Infinity;
  let modelMinZ = Infinity;
  let modelMaxX = -Infinity;
  let modelMaxY = -Infinity;
  let modelMaxZ = -Infinity;

  const visitNode = (node: GltfNode, parentWorld: Float32Array): void => {
    const localMat = new Float32Array(node.getMatrix());
    const worldMat = mat4.multiply(parentWorld, localMat) as Float32Array;
    const mesh = node.getMesh();

    if (mesh) {
      const normalMat = computeNormalMatrix(worldMat);
      mesh.listPrimitives().forEach((prim, primIdx) => {
        // Mode 4 = TRIANGLES
        if (prim.getMode() !== 4) {
          return;
        }
        const built = bakePrimitiveWithTransform(
          prim,
          `${mesh.getName() || node.getName() || 'Mesh'}_${primIdx}`,
          worldMat,
          normalMat,
          materialIndexMap.get(prim.getMaterial()!) ?? 0
        );
        if (!built) {
          return;
        }
        primitives.push(built);
        modelMinX = Math.min(modelMinX, built.localBounds.minX);
        modelMinY = Math.min(modelMinY, built.localBounds.minY);
        modelMinZ = Math.min(modelMinZ, built.localBounds.minZ);
        modelMaxX = Math.max(modelMaxX, built.localBounds.maxX);
        modelMaxY = Math.max(modelMaxY, built.localBounds.maxY);
        modelMaxZ = Math.max(modelMaxZ, built.localBounds.maxZ);
      });
    }

    for (const child of node.listChildren()) {
      visitNode(child, worldMat);
    }
  };

  const identity = mat4.identity() as Float32Array;
  const scenes = root.listScenes();
  if (scenes.length > 0) {
    for (const child of scenes[0]!.listChildren()) {
      visitNode(child, identity);
    }
  } else {
    for (const node of root.listNodes()) {
      if (node.listParents().every((p) => p.propertyType === 'Root')) {
        visitNode(node, identity);
      }
    }
  }

  const modelBounds: Aabb =
    primitives.length > 0
      ? {
          minX: modelMinX,
          minY: modelMinY,
          minZ: modelMinZ,
          maxX: modelMaxX,
          maxY: modelMaxY,
          maxZ: modelMaxZ,
        }
      : { minX: -0.5, minY: -0.5, minZ: -0.5, maxX: 0.5, maxY: 0.5, maxZ: 0.5 };

  return {
    name: fileName.replace(/\.(glb|gltf)$/i, ''),
    primitives,
    materials,
    textures,
    modelBounds,
  };
}

/**
 * Bakes a node's world transform into a primitive's vertices/normals/tangents,
 * packs vertices into 48-byte `PackedVertex` layout, synthesizes any missing
 * normals or tangents, and builds its 16-bin SAH BLAS immediately in the worker.
 */
function bakePrimitiveWithTransform(
  prim: Primitive,
  name: string,
  worldMat: Float32Array,
  normalMat: Float32Array,
  materialIndex: number
): ParsedMeshPrimitive | null {
  const posAccessor = prim.getAttribute('POSITION');
  if (!posAccessor) {
    return null;
  }

  const vertexCount = posAccessor.getCount();
  if (vertexCount === 0) {
    return null;
  }

  const normAccessor = prim.getAttribute('NORMAL');
  const uvAccessor = prim.getAttribute('TEXCOORD_0');
  const tanAccessor = prim.getAttribute('TANGENT');
  const idxAccessor = prim.getIndices();

  let indices: Uint32Array;
  if (idxAccessor) {
    const rawIdx = idxAccessor.getArray();
    indices = rawIdx ? new Uint32Array(rawIdx) : new Uint32Array(0);
  } else {
    indices = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) {
      indices[i] = i;
    }
  }

  const triCount = Math.floor(indices.length / 3);
  if (triCount === 0) {
    return null;
  }
  if (indices.length !== triCount * 3) {
    indices = indices.slice(0, triCount * 3);
  }

  const packedVertices = new Float32Array(vertexCount * PACKED_VERTEX_FLOATS);
  const posTmp: number[] = [0, 0, 0];
  const normTmp: number[] = [0, 0, 0];
  const uvTmp: number[] = [0, 0];
  const tanTmp: number[] = [0, 0, 0, 1];

  for (let v = 0; v < vertexCount; v++) {
    posAccessor.getElement(v, posTmp);
    const wp = vec3.transformMat4(posTmp, worldMat);

    if (uvAccessor) {
      uvAccessor.getElement(v, uvTmp);
    } else {
      uvTmp[0] = 0;
      uvTmp[1] = 0;
    }

    const base = v * PACKED_VERTEX_FLOATS;
    packedVertices[base] = wp[0] ?? 0;
    packedVertices[base + 1] = wp[1] ?? 0;
    packedVertices[base + 2] = wp[2] ?? 0;
    packedVertices[base + 3] = uvTmp[0] ?? 0;

    if (normAccessor) {
      normAccessor.getElement(v, normTmp);
      const wn = transformDirection(normTmp, normalMat);
      packedVertices[base + 4] = wn[0];
      packedVertices[base + 5] = wn[1];
      packedVertices[base + 6] = wn[2];
    }
    packedVertices[base + 7] = uvTmp[1] ?? 0;

    if (tanAccessor) {
      tanAccessor.getElement(v, tanTmp);
      const wt = transformDirection(tanTmp, normalMat);
      packedVertices[base + 8] = wt[0];
      packedVertices[base + 9] = wt[1];
      packedVertices[base + 10] = wt[2];
      packedVertices[base + 11] = tanTmp[3] || 1.0;
    }
  }

  if (!normAccessor) {
    generateSmoothNormals(packedVertices, indices, vertexCount, triCount);
  }
  if (!tanAccessor) {
    generateTangents(packedVertices, indices, vertexCount, triCount);
  }

  const blas = buildBlas(packedVertices, indices);

  return {
    name,
    materialIndex,
    packedVertices,
    reorderedIndices: blas.reorderedIndices,
    vertexCount,
    triCount,
    blasNodesBuffer: blas.nodesBuffer,
    blasNodeCount: blas.nodeCount,
    localBounds: blas.localBounds,
  };
}

/**
 * Computes the inverse-transpose normal matrix so non-uniformly scaled glTF nodes
 * preserve perpendicular surface normals after transform baking.
 */
function computeNormalMatrix(worldMat: Float32Array): Float32Array {
  const inv = mat4.inverse(worldMat);
  return mat4.transpose(inv) as Float32Array;
}

function transformDirection(
  dir: readonly number[] | Float32Array,
  mat: Float32Array
): readonly [number, number, number] {
  const x = dir[0] ?? 0;
  const y = dir[1] ?? 0;
  const z = dir[2] ?? 0;
  const nx = (mat[0] ?? 1) * x + (mat[4] ?? 0) * y + (mat[8] ?? 0) * z;
  const ny = (mat[1] ?? 0) * x + (mat[5] ?? 1) * y + (mat[9] ?? 0) * z;
  const nz = (mat[2] ?? 0) * x + (mat[6] ?? 0) * y + (mat[10] ?? 1) * z;
  const len = Math.hypot(nx, ny, nz) || 1.0;
  return [nx / len, ny / len, nz / len];
}

/**
 * Synthesizes area-weighted smooth vertex normals when a glTF primitive omits `NORMAL`.
 */
function generateSmoothNormals(
  verts: Float32Array,
  indices: Uint32Array,
  vertexCount: number,
  triCount: number
): void {
  for (let t = 0; t < triCount; t++) {
    const i0 = (indices[t * 3] ?? 0) * PACKED_VERTEX_FLOATS;
    const i1 = (indices[t * 3 + 1] ?? 0) * PACKED_VERTEX_FLOATS;
    const i2 = (indices[t * 3 + 2] ?? 0) * PACKED_VERTEX_FLOATS;

    const e1x = (verts[i1] ?? 0) - (verts[i0] ?? 0);
    const e1y = (verts[i1 + 1] ?? 0) - (verts[i0 + 1] ?? 0);
    const e1z = (verts[i1 + 2] ?? 0) - (verts[i0 + 2] ?? 0);
    const e2x = (verts[i2] ?? 0) - (verts[i0] ?? 0);
    const e2y = (verts[i2 + 1] ?? 0) - (verts[i0 + 1] ?? 0);
    const e2z = (verts[i2 + 2] ?? 0) - (verts[i0 + 2] ?? 0);

    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    verts[i0 + 4] = (verts[i0 + 4] ?? 0) + nx;
    verts[i0 + 5] = (verts[i0 + 5] ?? 0) + ny;
    verts[i0 + 6] = (verts[i0 + 6] ?? 0) + nz;
    verts[i1 + 4] = (verts[i1 + 4] ?? 0) + nx;
    verts[i1 + 5] = (verts[i1 + 5] ?? 0) + ny;
    verts[i1 + 6] = (verts[i1 + 6] ?? 0) + nz;
    verts[i2 + 4] = (verts[i2 + 4] ?? 0) + nx;
    verts[i2 + 5] = (verts[i2 + 5] ?? 0) + ny;
    verts[i2 + 6] = (verts[i2 + 6] ?? 0) + nz;
  }

  for (let v = 0; v < vertexCount; v++) {
    const base = v * PACKED_VERTEX_FLOATS;
    const nx = verts[base + 4] ?? 0;
    const ny = verts[base + 5] ?? 1;
    const nz = verts[base + 6] ?? 0;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-8) {
      verts[base + 4] = nx / len;
      verts[base + 5] = ny / len;
      verts[base + 6] = nz / len;
    } else {
      verts[base + 4] = 0;
      verts[base + 5] = 1;
      verts[base + 6] = 0;
    }
  }
}

/**
 * Computes Lengyel/MikkTSpace-style orthogonal tangent vectors with handedness bit
 * (`tangent.w = ±1`) when a glTF primitive omits `TANGENT`, enabling tangent-space
 * normal mapping in both the G-Buffer raster pass and compute ray hits.
 */
function generateTangents(
  verts: Float32Array,
  indices: Uint32Array,
  vertexCount: number,
  triCount: number
): void {
  const tan1 = new Float32Array(vertexCount * 3);
  const tan2 = new Float32Array(vertexCount * 3);

  for (let t = 0; t < triCount; t++) {
    const idx0 = indices[t * 3] ?? 0;
    const idx1 = indices[t * 3 + 1] ?? 0;
    const idx2 = indices[t * 3 + 2] ?? 0;

    const i0 = idx0 * PACKED_VERTEX_FLOATS;
    const i1 = idx1 * PACKED_VERTEX_FLOATS;
    const i2 = idx2 * PACKED_VERTEX_FLOATS;

    const x1 = (verts[i1] ?? 0) - (verts[i0] ?? 0);
    const y1 = (verts[i1 + 1] ?? 0) - (verts[i0 + 1] ?? 0);
    const z1 = (verts[i1 + 2] ?? 0) - (verts[i0 + 2] ?? 0);
    const x2 = (verts[i2] ?? 0) - (verts[i0] ?? 0);
    const y2 = (verts[i2 + 1] ?? 0) - (verts[i0 + 1] ?? 0);
    const z2 = (verts[i2 + 2] ?? 0) - (verts[i0 + 2] ?? 0);

    const s1 = (verts[i1 + 3] ?? 0) - (verts[i0 + 3] ?? 0);
    const t1 = (verts[i1 + 7] ?? 0) - (verts[i0 + 7] ?? 0);
    const s2 = (verts[i2 + 3] ?? 0) - (verts[i0 + 3] ?? 0);
    const t2 = (verts[i2 + 7] ?? 0) - (verts[i0 + 7] ?? 0);

    const det = s1 * t2 - s2 * t1;
    if (Math.abs(det) < 1e-8) {
      continue;
    }
    const r = 1.0 / det;
    const sx = (t2 * x1 - t1 * x2) * r;
    const sy = (t2 * y1 - t1 * y2) * r;
    const sz = (t2 * z1 - t1 * z2) * r;
    const tx = (s1 * x2 - s2 * x1) * r;
    const ty = (s1 * y2 - s2 * y1) * r;
    const tz = (s1 * z2 - s2 * z1) * r;

    for (const idx of [idx0, idx1, idx2]) {
      tan1[idx * 3] = (tan1[idx * 3] ?? 0) + sx;
      tan1[idx * 3 + 1] = (tan1[idx * 3 + 1] ?? 0) + sy;
      tan1[idx * 3 + 2] = (tan1[idx * 3 + 2] ?? 0) + sz;
      tan2[idx * 3] = (tan2[idx * 3] ?? 0) + tx;
      tan2[idx * 3 + 1] = (tan2[idx * 3 + 1] ?? 0) + ty;
      tan2[idx * 3 + 2] = (tan2[idx * 3 + 2] ?? 0) + tz;
    }
  }

  for (let v = 0; v < vertexCount; v++) {
    const base = v * PACKED_VERTEX_FLOATS;
    const nx = verts[base + 4] ?? 0;
    const ny = verts[base + 5] ?? 1;
    const nz = verts[base + 6] ?? 0;
    const t1x = tan1[v * 3] ?? 0;
    const t1y = tan1[v * 3 + 1] ?? 0;
    const t1z = tan1[v * 3 + 2] ?? 0;

    // Gram-Schmidt orthogonalize
    const dot = nx * t1x + ny * t1y + nz * t1z;
    let ox = t1x - nx * dot;
    let oy = t1y - ny * dot;
    let oz = t1z - nz * dot;
    const len = Math.hypot(ox, oy, oz);

    if (len > 1e-6) {
      ox /= len;
      oy /= len;
      oz /= len;
    } else {
      // Fallback orthonormal tangent
      const upX = Math.abs(ny) < 0.99 ? 0 : 1;
      const upY = Math.abs(ny) < 0.99 ? 1 : 0;
      ox = upY * nz - 0 * ny;
      oy = 0 * nx - upX * nz;
      oz = upX * ny - upY * nx;
      const flen = Math.hypot(ox, oy, oz) || 1.0;
      ox /= flen;
      oy /= flen;
      oz /= flen;
    }

    const cx = ny * t1z - nz * t1y;
    const cy = nz * t1x - nx * t1z;
    const cz = nx * t1y - ny * t1x;
    const handedness =
      cx * (tan2[v * 3] ?? 0) +
        cy * (tan2[v * 3 + 1] ?? 0) +
        cz * (tan2[v * 3 + 2] ?? 0) <
      0
        ? -1.0
        : 1.0;

    verts[base + 8] = ox;
    verts[base + 9] = oy;
    verts[base + 10] = oz;
    verts[base + 11] = handedness;
  }
}
