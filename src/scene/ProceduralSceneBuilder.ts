import { buildBlas } from '../accel/BlasBuilder';
import type { LoadedModelPackage } from '../loaders/GltfLoaderService';
import type {
  ParsedMaterialData,
  ParsedMeshPrimitive,
} from '../loaders/workers/gltfParse.worker';
import {
  MATERIAL_FLAG_DOUBLE_SIDED,
  PACKED_VERTEX_FLOATS,
} from '../renderer/GpuStructs';

/**
 * Packs raw procedural geometry arrays into the same 48-byte `PackedVertex` +
 * SAH BLAS `ParsedMeshPrimitive` format produced by `gltfParse.worker.ts`, so
 * built-in and imported `.glb`/`.gltf` assets share a single unified GPU pipeline.
 */
function createPrimitiveFromRaw(
  name: string,
  materialIndex: number,
  positions: readonly number[],
  normals: readonly number[],
  uvs: readonly number[],
  indices: readonly number[]
): ParsedMeshPrimitive {
  const vertexCount = positions.length / 3;
  const packedVertices = new Float32Array(vertexCount * PACKED_VERTEX_FLOATS);

  for (let v = 0; v < vertexCount; v++) {
    const base = v * PACKED_VERTEX_FLOATS;
    const nx = normals[v * 3] ?? 0;
    const ny = normals[v * 3 + 1] ?? 1;
    const nz = normals[v * 3 + 2] ?? 0;

    // Simple orthogonal tangent basis
    const upX = Math.abs(ny) < 0.99 ? 0 : 1;
    const upY = Math.abs(ny) < 0.99 ? 1 : 0;
    let tx = upY * nz;
    let ty = -upX * nz;
    let tz = upX * ny - upY * nx;
    const tLen = Math.hypot(tx, ty, tz) || 1.0;
    tx /= tLen;
    ty /= tLen;
    tz /= tLen;

    packedVertices[base] = positions[v * 3] ?? 0;
    packedVertices[base + 1] = positions[v * 3 + 1] ?? 0;
    packedVertices[base + 2] = positions[v * 3 + 2] ?? 0;
    packedVertices[base + 3] = uvs[v * 2] ?? 0;

    packedVertices[base + 4] = nx;
    packedVertices[base + 5] = ny;
    packedVertices[base + 6] = nz;
    packedVertices[base + 7] = uvs[v * 2 + 1] ?? 0;

    packedVertices[base + 8] = tx;
    packedVertices[base + 9] = ty;
    packedVertices[base + 10] = tz;
    packedVertices[base + 11] = 1.0;
  }

  const idxArray = new Uint32Array(indices);
  const blas = buildBlas(packedVertices, idxArray);

  return {
    name,
    materialIndex,
    packedVertices,
    reorderedIndices: blas.reorderedIndices,
    vertexCount,
    triCount: Math.floor(idxArray.length / 3),
    blasNodesBuffer: blas.nodesBuffer,
    blasNodeCount: blas.nodeCount,
    localBounds: blas.localBounds,
  };
}

function buildQuad(
  name: string,
  materialIndex: number,
  p0: readonly [number, number, number],
  p1: readonly [number, number, number],
  p2: readonly [number, number, number],
  p3: readonly [number, number, number],
  normal: readonly [number, number, number]
): ParsedMeshPrimitive {
  return createPrimitiveFromRaw(
    name,
    materialIndex,
    [...p0, ...p1, ...p2, ...p3],
    [...normal, ...normal, ...normal, ...normal],
    [0, 0, 1, 0, 1, 1, 0, 1],
    [0, 1, 2, 0, 2, 3]
  );
}

function buildBox(
  name: string,
  materialIndex: number,
  hx: number,
  hy: number,
  hz: number
): ParsedMeshPrimitive {
  const faces: {
    verts: readonly (readonly [number, number, number])[];
    n: readonly [number, number, number];
  }[] = [
    {
      n: [0, 0, 1],
      verts: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
    },
    {
      n: [0, 0, -1],
      verts: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]],
    },
    {
      n: [1, 0, 0],
      verts: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
    },
    {
      n: [-1, 0, 0],
      verts: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]],
    },
    {
      n: [0, 1, 0],
      verts: [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
    },
    {
      n: [0, -1, 0],
      verts: [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
    },
  ];

  const pos: number[] = [];
  const norm: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];

  faces.forEach((f, fi) => {
    const base = fi * 4;
    for (const v of f.verts) {
      pos.push(v[0], v[1], v[2]);
      norm.push(f.n[0], f.n[1], f.n[2]);
    }
    uvs.push(0, 0, 1, 0, 1, 1, 0, 1);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  });

  return createPrimitiveFromRaw(name, materialIndex, pos, norm, uvs, idx);
}

/**
 * Builds a CCW-wound UV sphere primitive with outward-facing unit normals.
 */
function buildUvSphere(
  name: string,
  materialIndex: number,
  radius: number,
  rings = 20,
  sectors = 32
): ParsedMeshPrimitive {
  const pos: number[] = [];
  const norm: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];

  for (let r = 0; r <= rings; r++) {
    const v = r / rings;
    const theta = v * Math.PI;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);

    for (let s = 0; s <= sectors; s++) {
      const u = s / sectors;
      const phi = u * Math.PI * 2.0;
      const nx = sinT * Math.cos(phi);
      const ny = cosT;
      const nz = sinT * Math.sin(phi);

      pos.push(nx * radius, ny * radius, nz * radius);
      norm.push(nx, ny, nz);
      uvs.push(u, v);
    }
  }

  const stride = sectors + 1;
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < sectors; s++) {
      const a = r * stride + s;
      const b = a + 1;
      const c = (r + 1) * stride + s;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }

  return createPrimitiveFromRaw(name, materialIndex, pos, norm, uvs, idx);
}

/**
 * Generates a physically accurate Cornell Box room (2.4 x 2.2 x 2.4 m)
 * with red/green diffuse walls and a warm overhead emissive area panel
 * to showcase ReSTIR PT color bleeding and real-time shadow validation.
 */
export function createCornellRoomModel(): LoadedModelPackage {
  const materials: ParsedMaterialData[] = [
    {
      name: 'MatteWhite',
      baseColorFactor: [0.76, 0.75, 0.72, 1.0],
      emissiveFactor: [0, 0, 0],
      metallicFactor: 0.0,
      roughnessFactor: 0.88,
      ior: 1.5,
      alphaCutoff: 0.5,
      flags: MATERIAL_FLAG_DOUBLE_SIDED,
      baseColorTexIndex: -1,
      metallicRoughnessTexIndex: -1,
      normalTexIndex: -1,
      emissiveTexIndex: -1,
    },
    {
      name: 'CornellRed',
      baseColorFactor: [0.72, 0.08, 0.07, 1.0],
      emissiveFactor: [0, 0, 0],
      metallicFactor: 0.0,
      roughnessFactor: 0.9,
      ior: 1.5,
      alphaCutoff: 0.5,
      flags: MATERIAL_FLAG_DOUBLE_SIDED,
      baseColorTexIndex: -1,
      metallicRoughnessTexIndex: -1,
      normalTexIndex: -1,
      emissiveTexIndex: -1,
    },
    {
      name: 'CornellGreen',
      baseColorFactor: [0.09, 0.58, 0.14, 1.0],
      emissiveFactor: [0, 0, 0],
      metallicFactor: 0.0,
      roughnessFactor: 0.9,
      ior: 1.5,
      alphaCutoff: 0.5,
      flags: MATERIAL_FLAG_DOUBLE_SIDED,
      baseColorTexIndex: -1,
      metallicRoughnessTexIndex: -1,
      normalTexIndex: -1,
      emissiveTexIndex: -1,
    },
    {
      name: 'CeilingLight',
      baseColorFactor: [1.0, 1.0, 1.0, 1.0],
      emissiveFactor: [18.0, 15.5, 11.5],
      metallicFactor: 0.0,
      roughnessFactor: 0.5,
      ior: 1.5,
      alphaCutoff: 0.5,
      flags: MATERIAL_FLAG_DOUBLE_SIDED,
      baseColorTexIndex: -1,
      metallicRoughnessTexIndex: -1,
      normalTexIndex: -1,
      emissiveTexIndex: -1,
    },
  ];

  const W = 1.4;
  const H = 2.2;
  const D = 1.4;
  const LW = 0.42;

  const primitives: ParsedMeshPrimitive[] = [
    // Floor
    buildQuad('Floor', 0, [-W, 0, D], [W, 0, D], [W, 0, -D], [-W, 0, -D], [0, 1, 0]),
    // Ceiling
    buildQuad('Ceiling', 0, [-W, H, -D], [W, H, -D], [W, H, D], [-W, H, D], [0, -1, 0]),
    // Back wall
    buildQuad('BackWall', 0, [-W, 0, -D], [W, 0, -D], [W, H, -D], [-W, H, -D], [0, 0, 1]),
    // Left wall (Red)
    buildQuad('LeftWallRed', 1, [-W, 0, D], [-W, 0, -D], [-W, H, -D], [-W, H, D], [1, 0, 0]),
    // Right wall (Green)
    buildQuad('RightWallGreen', 2, [W, 0, -D], [W, 0, D], [W, H, D], [W, H, -D], [-1, 0, 0]),
    // Overhead Emissive Area Light
    buildQuad(
      'AreaLight',
      3,
      [-LW, H - 0.015, -LW],
      [LW, H - 0.015, -LW],
      [LW, H - 0.015, LW],
      [-LW, H - 0.015, LW],
      [0, -1, 0]
    ),
  ];

  return {
    id: 'builtin_cornell_room',
    name: 'CornellRoom',
    primitives,
    materials,
    decodedTextures: [],
    modelBounds: { minX: -W, minY: 0, minZ: -D, maxX: W, maxY: H, maxZ: D },
  };
}

/** Generates the tall matte plaster plinth on the left side of the Cornell Box. */
export function createTallBoxModel(): LoadedModelPackage {
  return {
    id: 'builtin_tall_box',
    name: 'TallPlinth',
    primitives: [buildBox('TallPlinthMesh', 0, 0.36, 0.65, 0.36)],
    materials: [
      {
        name: 'PlasterWhite',
        baseColorFactor: [0.82, 0.81, 0.78, 1.0],
        emissiveFactor: [0, 0, 0],
        metallicFactor: 0.0,
        roughnessFactor: 0.72,
        ior: 1.5,
        alphaCutoff: 0.5,
        flags: 0,
        baseColorTexIndex: -1,
        metallicRoughnessTexIndex: -1,
        normalTexIndex: -1,
        emissiveTexIndex: -1,
      },
    ],
    decodedTextures: [],
    modelBounds: {
      minX: -0.36,
      minY: -0.65,
      minZ: -0.36,
      maxX: 0.36,
      maxY: 0.65,
      maxZ: 0.36,
    },
  };
}

/** Generates a low-roughness metallic gold sphere to showcase glossy GI reflections. */
export function createGoldSphereModel(): LoadedModelPackage {
  return {
    id: 'builtin_gold_sphere',
    name: 'GoldPbrSphere',
    primitives: [buildUvSphere('GoldSphereMesh', 0, 0.34, 24, 36)],
    materials: [
      {
        name: 'BrushedGold',
        baseColorFactor: [0.96, 0.78, 0.38, 1.0],
        emissiveFactor: [0, 0, 0],
        metallicFactor: 0.95,
        roughnessFactor: 0.16,
        ior: 1.5,
        alphaCutoff: 0.5,
        flags: 0,
        baseColorTexIndex: -1,
        metallicRoughnessTexIndex: -1,
        normalTexIndex: -1,
        emissiveTexIndex: -1,
      },
    ],
    decodedTextures: [],
    modelBounds: {
      minX: -0.34,
      minY: -0.34,
      minZ: -0.34,
      maxX: 0.34,
      maxY: 0.34,
      maxZ: 0.34,
    },
  };
}

/** Generates a glossy cobalt dielectric sphere to showcase Fresnel + diffuse bounce. */
export function createCeramicSphereModel(): LoadedModelPackage {
  return {
    id: 'builtin_ceramic_sphere',
    name: 'CeramicSphere',
    primitives: [buildUvSphere('CeramicSphereMesh', 0, 0.32, 24, 36)],
    materials: [
      {
        name: 'CobaltCeramic',
        baseColorFactor: [0.22, 0.48, 0.85, 1.0],
        emissiveFactor: [0, 0, 0],
        metallicFactor: 0.05,
        roughnessFactor: 0.28,
        ior: 1.5,
        alphaCutoff: 0.5,
        flags: 0,
        baseColorTexIndex: -1,
        metallicRoughnessTexIndex: -1,
        normalTexIndex: -1,
        emissiveTexIndex: -1,
      },
    ],
    decodedTextures: [],
    modelBounds: {
      minX: -0.32,
      minY: -0.32,
      minZ: -0.32,
      maxX: 0.32,
      maxY: 0.32,
      maxZ: 0.32,
    },
  };
}

/** Generates a movable cyan emissive orb to test dynamic ReSTIR PT temporal/spatial tracking. */
export function createEmissiveOrbModel(): LoadedModelPackage {
  return {
    id: 'builtin_emissive_orb',
    name: 'EmissiveLampOrb',
    primitives: [buildUvSphere('LampOrbMesh', 0, 0.16, 16, 24)],
    materials: [
      {
        name: 'CyanNeon',
        baseColorFactor: [1.0, 1.0, 1.0, 1.0],
        emissiveFactor: [6.0, 16.0, 22.0],
        metallicFactor: 0.0,
        roughnessFactor: 0.3,
        ior: 1.5,
        alphaCutoff: 0.5,
        flags: 0,
        baseColorTexIndex: -1,
        metallicRoughnessTexIndex: -1,
        normalTexIndex: -1,
        emissiveTexIndex: -1,
      },
    ],
    decodedTextures: [],
    modelBounds: {
      minX: -0.16,
      minY: -0.16,
      minZ: -0.16,
      maxX: 0.16,
      maxY: 0.16,
      maxZ: 0.16,
    },
  };
}
