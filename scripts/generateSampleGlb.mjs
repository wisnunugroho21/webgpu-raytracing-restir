import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { Document, NodeIO } from '@gltf-transform/core';
import { KHRMaterialsEmissiveStrength } from '@gltf-transform/extensions';

const OUT_DIR = path.resolve(process.cwd(), 'public/models');
fs.mkdirSync(OUT_DIR, { recursive: true });

const io = new NodeIO().registerExtensions([KHRMaterialsEmissiveStrength]);

function createPrimitiveMesh(doc, name, positions, normals, uvs, indices, material) {
  const buffer = doc.getRoot().listBuffers()[0] ?? doc.createBuffer();
  const posAcc = doc.createAccessor().setType('VEC3').setArray(new Float32Array(positions)).setBuffer(buffer);
  const normAcc = doc.createAccessor().setType('VEC3').setArray(new Float32Array(normals)).setBuffer(buffer);
  const uvAcc = doc.createAccessor().setType('VEC2').setArray(new Float32Array(uvs)).setBuffer(buffer);
  const idxAcc = doc.createAccessor().setType('SCALAR').setArray(new Uint32Array(indices)).setBuffer(buffer);

  const prim = doc
    .createPrimitive()
    .setAttribute('POSITION', posAcc)
    .setAttribute('NORMAL', normAcc)
    .setAttribute('TEXCOORD_0', uvAcc)
    .setIndices(idxAcc)
    .setMaterial(material);

  return doc.createMesh(name).addPrimitive(prim);
}

// 1. Procedural PBR Metallic Torus Knot (.glb)
async function generateTorusKnotGlb() {
  const doc = new Document();
  const scene = doc.createScene('TorusKnotScene');
  const mat = doc
    .createMaterial('CopperAlloy')
    .setBaseColorFactor([0.92, 0.56, 0.36, 1.0])
    .setMetallicFactor(0.92)
    .setRoughnessFactor(0.22);

  const p = 2;
  const q = 3;
  const tubularSegs = 96;
  const radialSegs = 18;
  const R = 0.36;
  const tubeR = 0.1;

  const evalKnot = (t) => {
    const cosQt = Math.cos(q * t);
    const sinQt = Math.sin(q * t);
    const cosPt = Math.cos(p * t);
    const sinPt = Math.sin(p * t);
    const r = R * (0.65 + 0.35 * cosQt);
    return [r * cosPt, r * sinPt, R * 0.38 * sinQt];
  };

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= tubularSegs; i++) {
    const u = i / tubularSegs;
    const t = u * Math.PI * 2;
    const c = evalKnot(t);
    const cNext = evalKnot(t + 0.002);
    const tx = cNext[0] - c[0];
    const ty = cNext[1] - c[1];
    const tz = cNext[2] - c[2];
    const tLen = Math.hypot(tx, ty, tz) || 1;
    const T = [tx / tLen, ty / tLen, tz / tLen];

    const up = Math.abs(T[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    let bx = T[1] * up[2] - T[2] * up[1];
    let by = T[2] * up[0] - T[0] * up[2];
    let bz = T[0] * up[1] - T[1] * up[0];
    const bLen = Math.hypot(bx, by, bz) || 1;
    const B = [bx / bLen, by / bLen, bz / bLen];
    const N = [
      B[1] * T[2] - B[2] * T[1],
      B[2] * T[0] - B[0] * T[2],
      B[0] * T[1] - B[1] * T[0],
    ];

    for (let j = 0; j <= radialSegs; j++) {
      const v = j / radialSegs;
      const phi = v * Math.PI * 2;
      const cosPhi = Math.cos(phi);
      const sinPhi = Math.sin(phi);
      const nx = N[0] * cosPhi + B[0] * sinPhi;
      const ny = N[1] * cosPhi + B[1] * sinPhi;
      const nz = N[2] * cosPhi + B[2] * sinPhi;
      positions.push(c[0] + nx * tubeR, c[1] + ny * tubeR + 0.48, c[2] + nz * tubeR);
      normals.push(nx, ny, nz);
      uvs.push(u * 4, v);
    }
  }

  const stride = radialSegs + 1;
  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = (i + 1) * stride + j;
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }

  const mesh = createPrimitiveMesh(doc, 'TorusKnot', positions, normals, uvs, indices, mat);
  scene.addChild(doc.createNode('TorusKnotNode').setMesh(mesh));
  await io.write(path.join(OUT_DIR, 'pbr_torus_knot.glb'), doc);
}

function buildBoxGeometry(hx, hy, hz, offsetY = 0) {
  const faces = [
    { n: [0, 0, 1], v: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]] },
    { n: [0, 0, -1], v: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]] },
    { n: [1, 0, 0], v: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]] },
    { n: [-1, 0, 0], v: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]] },
    { n: [0, 1, 0], v: [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]] },
    { n: [0, -1, 0], v: [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]] },
  ];
  const pos = [];
  const norm = [];
  const uvs = [];
  const idx = [];
  faces.forEach((f, fi) => {
    const base = fi * 4;
    for (const p of f.v) {
      pos.push(p[0], p[1] + offsetY, p[2]);
      norm.push(f.n[0], f.n[1], f.n[2]);
    }
    uvs.push(0, 0, 1, 0, 1, 1, 0, 1);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  });
  return { pos, norm, uvs, idx };
}

// 2. Emissive Lantern (.glb using KHR_materials_emissive_strength)
async function generateEmissiveLanternGlb() {
  const doc = new Document();
  const scene = doc.createScene('LanternScene');
  const ext = doc.createExtension(KHRMaterialsEmissiveStrength);

  const frameMat = doc
    .createMaterial('DarkIron')
    .setBaseColorFactor([0.14, 0.14, 0.16, 1.0])
    .setMetallicFactor(0.85)
    .setRoughnessFactor(0.35);

  const coreMat = doc
    .createMaterial('WarmAmberCore')
    .setBaseColorFactor([1.0, 0.85, 0.55, 1.0])
    .setEmissiveFactor([1.0, 0.58, 0.18])
    .setExtension('KHR_materials_emissive_strength', ext.createEmissiveStrength().setEmissiveStrength(14.0));

  const baseGeo = buildBoxGeometry(0.18, 0.04, 0.18, 0.04);
  const topGeo = buildBoxGeometry(0.18, 0.04, 0.18, 0.44);
  const coreGeo = buildBoxGeometry(0.11, 0.16, 0.11, 0.24);

  const baseMesh = createPrimitiveMesh(doc, 'LanternBase', baseGeo.pos, baseGeo.norm, baseGeo.uvs, baseGeo.idx, frameMat);
  const topMesh = createPrimitiveMesh(doc, 'LanternTop', topGeo.pos, topGeo.norm, topGeo.uvs, topGeo.idx, frameMat);
  const coreMesh = createPrimitiveMesh(doc, 'LanternCore', coreGeo.pos, coreGeo.norm, coreGeo.uvs, coreGeo.idx, coreMat);

  scene.addChild(doc.createNode('Base').setMesh(baseMesh));
  scene.addChild(doc.createNode('Top').setMesh(topMesh));
  scene.addChild(doc.createNode('Core').setMesh(coreMesh));
  await io.write(path.join(OUT_DIR, 'emissive_lantern.glb'), doc);
}

// Minimal valid RGBA PNG encoder for embedded texture testing
function encodePngRgba(width, height, rgba) {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) {
      c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  };
  const makeChunk = (type, data) => {
    const out = Buffer.alloc(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    out.write(type, 4, 4, 'ascii');
    data.copy(out, 8);
    out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
    return out;
  };

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA

  const rawRows = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    rawRows[y * (width * 4 + 1)] = 0;
    rgba.copy(rawRows, y * (width * 4 + 1) + 1, y * width * 4, (y + 1) * width * 4);
  }
  const idat = zlib.deflateSync(rawRows);
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', idat),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

// 3. Textured Checkered Cube (.glb with embedded PNG baseColorTexture)
async function generateTexturedCubeGlb() {
  const doc = new Document();
  const scene = doc.createScene('TexturedCubeScene');

  const size = 64;
  const rgba = Buffer.alloc(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const check = ((x >> 3) + (y >> 3)) & 1;
      const idx = (y * size + x) * 4;
      rgba[idx] = check ? 235 : 42;
      rgba[idx + 1] = check ? 225 : 138;
      rgba[idx + 2] = check ? 210 : 196;
      rgba[idx + 3] = 255;
    }
  }
  const pngBytes = encodePngRgba(size, size, rgba);
  const tex = doc.createTexture('CheckerTex').setMimeType('image/png').setImage(new Uint8Array(pngBytes));

  const mat = doc
    .createMaterial('CheckerMat')
    .setBaseColorTexture(tex)
    .setMetallicFactor(0.1)
    .setRoughnessFactor(0.42);

  const geo = buildBoxGeometry(0.28, 0.28, 0.28, 0.28);
  const mesh = createPrimitiveMesh(doc, 'CheckeredCube', geo.pos, geo.norm, geo.uvs, geo.idx, mat);
  scene.addChild(doc.createNode('CubeNode').setMesh(mesh));
  await io.write(path.join(OUT_DIR, 'checkered_cube.glb'), doc);
}

await Promise.all([
  generateTorusKnotGlb(),
  generateEmissiveLanternGlb(),
  generateTexturedCubeGlb(),
]);

console.log('Generated sample .glb models in public/models/');
