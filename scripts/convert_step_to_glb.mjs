#!/usr/bin/env node
/**
 * Thorlabs STEP / IGES / BREP / STL -> Binary glTF 2.0 (.glb) Converter for SimuView.
 *
 * Uses `occt-import-js` (WebAssembly OpenCascade) to tessellate official Thorlabs
 * CAD files directly in Node.js — zero Python/Conda dependencies required.
 *
 * Usage:
 *   node scripts/convert_step_to_glb.mjs --self-test
 *   node scripts/convert_step_to_glb.mjs --input MB1224.step --output public/models/thorlabs/MB1224.glb
 *   node scripts/convert_step_to_glb.mjs --convert-dir ./thorlabs_cad_downloads
 *   node scripts/convert_step_to_glb.mjs --manifest
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const DEFAULT_OUT_DIR = path.join(REPO_ROOT, 'public', 'models', 'thorlabs');

const SUPPORTED_EXTS = new Set(['.step', '.stp', '.iges', '.igs', '.brep', '.stl']);

/**
 * Minimal valid ISO-10303-21 STEP AP214 solid (10 x 10 x 10 mm cube) used by --self-test.
 */
const MINIMAL_STEP_CUBE = `ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('SimuView Self-Test Cube'),'2;1');
FILE_NAME('simuview_cube.step','2026-01-01T00:00:00',('SimuView'),('SimuView'),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#10=APPLICATION_CONTEXT('automotive design');
#11=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#10);
#12=PRODUCT_CONTEXT('',#10,'mechanical');
#13=PRODUCT('Cube','Cube','',(#12));
#14=PRODUCT_DEFINITION_FORMATION('','',#13);
#15=PRODUCT_DEFINITION_CONTEXT('part definition',#10,'design');
#16=PRODUCT_DEFINITION('design','',#14,#15);
#17=PRODUCT_DEFINITION_SHAPE('','',#16);
#18=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#19=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#20=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#21=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#18,'distance_accuracy_value','');
#22=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#21))GLOBAL_UNIT_ASSIGNED_CONTEXT((#18,#19,#20))REPRESENTATION_CONTEXT('Context3D','3D Context'));
#30=CARTESIAN_POINT('',(0.,0.,0.));
#31=DIRECTION('',(0.,0.,1.));
#32=DIRECTION('',(1.,0.,0.));
#33=AXIS2_PLACEMENT_3D('',#30,#31,#32);
#40=CARTESIAN_POINT('',(0.,0.,0.));
#41=CARTESIAN_POINT('',(10.,0.,0.));
#42=CARTESIAN_POINT('',(10.,10.,0.));
#43=CARTESIAN_POINT('',(0.,10.,0.));
#44=CARTESIAN_POINT('',(0.,0.,10.));
#45=CARTESIAN_POINT('',(10.,0.,10.));
#46=CARTESIAN_POINT('',(10.,10.,10.));
#47=CARTESIAN_POINT('',(0.,10.,10.));
#50=VERTEX_POINT('',#40);
#51=VERTEX_POINT('',#41);
#52=VERTEX_POINT('',#42);
#53=VERTEX_POINT('',#43);
#54=VERTEX_POINT('',#44);
#55=VERTEX_POINT('',#45);
#56=VERTEX_POINT('',#46);
#57=VERTEX_POINT('',#47);
#60=DIRECTION('',(1.,0.,0.));
#61=DIRECTION('',(0.,1.,0.));
#62=DIRECTION('',(0.,0.,1.));
#63=DIRECTION('',(-1.,0.,0.));
#64=DIRECTION('',(0.,-1.,0.));
#65=DIRECTION('',(0.,0.,-1.));
#70=VECTOR('',#60,10.);
#71=VECTOR('',#61,10.);
#72=VECTOR('',#62,10.);
#73=VECTOR('',#63,10.);
#74=VECTOR('',#64,10.);
#80=LINE('',#40,#70);
#81=LINE('',#41,#71);
#82=LINE('',#42,#73);
#83=LINE('',#43,#74);
#84=LINE('',#44,#70);
#85=LINE('',#45,#71);
#86=LINE('',#46,#73);
#87=LINE('',#47,#74);
#88=LINE('',#40,#72);
#89=LINE('',#41,#72);
#90=LINE('',#42,#72);
#91=LINE('',#43,#72);
#100=EDGE_CURVE('',#50,#51,#80,.T.);
#101=EDGE_CURVE('',#51,#52,#81,.T.);
#102=EDGE_CURVE('',#52,#53,#82,.T.);
#103=EDGE_CURVE('',#53,#50,#83,.T.);
#104=EDGE_CURVE('',#54,#55,#84,.T.);
#105=EDGE_CURVE('',#55,#56,#85,.T.);
#106=EDGE_CURVE('',#56,#57,#86,.T.);
#107=EDGE_CURVE('',#57,#54,#87,.T.);
#108=EDGE_CURVE('',#50,#54,#88,.T.);
#109=EDGE_CURVE('',#51,#55,#89,.T.);
#110=EDGE_CURVE('',#52,#56,#90,.T.);
#111=EDGE_CURVE('',#53,#57,#91,.T.);
#120=PLANE('',#121);#121=AXIS2_PLACEMENT_3D('',#40,#65,#60);
#122=PLANE('',#123);#123=AXIS2_PLACEMENT_3D('',#44,#62,#60);
#124=PLANE('',#125);#125=AXIS2_PLACEMENT_3D('',#40,#64,#60);
#126=PLANE('',#127);#127=AXIS2_PLACEMENT_3D('',#41,#60,#61);
#128=PLANE('',#129);#129=AXIS2_PLACEMENT_3D('',#42,#61,#63);
#130=PLANE('',#131);#131=AXIS2_PLACEMENT_3D('',#43,#63,#64);
#140=ORIENTED_EDGE('',*,*,#100,.F.);#141=ORIENTED_EDGE('',*,*,#103,.F.);#142=ORIENTED_EDGE('',*,*,#102,.F.);#143=ORIENTED_EDGE('',*,*,#101,.F.);
#144=EDGE_LOOP('',(#140,#141,#142,#143));#145=FACE_OUTER_BOUND('',#144,.T.);#146=ADVANCED_FACE('',(#145),#120,.T.);
#150=ORIENTED_EDGE('',*,*,#104,.T.);#151=ORIENTED_EDGE('',*,*,#105,.T.);#152=ORIENTED_EDGE('',*,*,#106,.T.);#153=ORIENTED_EDGE('',*,*,#107,.T.);
#154=EDGE_LOOP('',(#150,#151,#152,#153));#155=FACE_OUTER_BOUND('',#154,.T.);#156=ADVANCED_FACE('',(#155),#122,.T.);
#160=ORIENTED_EDGE('',*,*,#100,.T.);#161=ORIENTED_EDGE('',*,*,#109,.T.);#162=ORIENTED_EDGE('',*,*,#104,.F.);#163=ORIENTED_EDGE('',*,*,#108,.F.);
#164=EDGE_LOOP('',(#160,#161,#162,#163));#165=FACE_OUTER_BOUND('',#164,.T.);#166=ADVANCED_FACE('',(#165),#124,.T.);
#170=ORIENTED_EDGE('',*,*,#101,.T.);#171=ORIENTED_EDGE('',*,*,#110,.T.);#172=ORIENTED_EDGE('',*,*,#105,.F.);#173=ORIENTED_EDGE('',*,*,#109,.F.);
#174=EDGE_LOOP('',(#170,#171,#172,#173));#175=FACE_OUTER_BOUND('',#174,.T.);#176=ADVANCED_FACE('',(#175),#126,.T.);
#180=ORIENTED_EDGE('',*,*,#102,.T.);#181=ORIENTED_EDGE('',*,*,#111,.T.);#182=ORIENTED_EDGE('',*,*,#106,.F.);#183=ORIENTED_EDGE('',*,*,#110,.F.);
#184=EDGE_LOOP('',(#180,#181,#182,#183));#185=FACE_OUTER_BOUND('',#184,.T.);#186=ADVANCED_FACE('',(#185),#128,.T.);
#190=ORIENTED_EDGE('',*,*,#103,.T.);#191=ORIENTED_EDGE('',*,*,#108,.T.);#192=ORIENTED_EDGE('',*,*,#107,.F.);#193=ORIENTED_EDGE('',*,*,#111,.F.);
#194=EDGE_LOOP('',(#190,#191,#192,#193));#195=FACE_OUTER_BOUND('',#194,.T.);#196=ADVANCED_FACE('',(#195),#130,.T.);
#200=CLOSED_SHELL('',(#146,#156,#166,#176,#186,#196));
#201=MANIFOLD_SOLID_BREP('Cube',#200);
#202=ADVANCED_BREP_SHAPE_REPRESENTATION('Cube',(#201,#33),#22);
#203=SHAPE_DEFINITION_REPRESENTATION(#17,#202);
ENDSEC;
END-ISO-10303-21;
`;

let cachedOcct = null;

async function getOcct() {
  if (cachedOcct) return cachedOcct;
  let initOcct;
  try {
    const mod = await import('occt-import-js');
    initOcct = mod.default || mod;
  } catch (err) {
    throw new Error(
      `Failed to import 'occt-import-js'. Install it with: npm install -D occt-import-js\n(${err.message})`
    );
  }
  cachedOcct = await initOcct();
  return cachedOcct;
}

/**
 * Map a STEP/CAD RGB color [r, g, b] in [0..1] to realistic Thorlabs PBR material properties.
 */
function inferPbrMaterial(rgb) {
  const r = rgb && rgb.length >= 3 ? Math.min(1, Math.max(0, rgb[0])) : 0.16;
  const g = rgb && rgb.length >= 3 ? Math.min(1, Math.max(0, rgb[1])) : 0.17;
  const b = rgb && rgb.length >= 3 ? Math.min(1, Math.max(0, rgb[2])) : 0.19;

  const maxC = Math.max(r, g, b);
  const minC = Math.min(r, g, b);
  const sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0;
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;

  // Black-anodized aluminum (typical Thorlabs hardware)
  if (lum < 0.24 && sat < 0.25) {
    return {
      name: 'ThorlabsBlackAnodized',
      baseColorFactor: [Math.max(r, 0.08), Math.max(g, 0.085), Math.max(b, 0.095), 1.0],
      metallicFactor: 0.72,
      roughnessFactor: 0.36,
    };
  }
  // Brushed stainless steel / machined aluminum
  if (sat < 0.16 && lum >= 0.52) {
    return {
      name: 'ThorlabsStainless',
      baseColorFactor: [r, g, b, 1.0],
      metallicFactor: 0.88,
      roughnessFactor: 0.24,
    };
  }
  // Brass / gold / copper accents
  if (r > 0.55 && g > 0.35 && b < 0.35 && sat > 0.35) {
    return {
      name: 'ThorlabsBrassGold',
      baseColorFactor: [r, g, b, 1.0],
      metallicFactor: 0.9,
      roughnessFactor: 0.22,
    };
  }
  // Optical glass / lens cyan-blue tint
  if (b > r + 0.18 && b > 0.45 && lum > 0.35) {
    return {
      name: 'ThorlabsOpticalGlass',
      baseColorFactor: [r, g, b, 0.85],
      metallicFactor: 0.08,
      roughnessFactor: 0.1,
    };
  }
  return {
    name: 'ThorlabsStandardMetal',
    baseColorFactor: [r, g, b, 1.0],
    metallicFactor: 0.65,
    roughnessFactor: 0.38,
  };
}

/**
 * Compute flat normals for an indexed triangle mesh if normals are missing.
 */
function computeNormals(positions, indices) {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3;
    const i1 = indices[i + 1] * 3;
    const i2 = indices[i + 2] * 3;

    const ax = positions[i1] - positions[i0];
    const ay = positions[i1 + 1] - positions[i0 + 1];
    const az = positions[i1 + 2] - positions[i0 + 2];
    const bx = positions[i2] - positions[i0];
    const by = positions[i2 + 1] - positions[i0 + 1];
    const bz = positions[i2 + 2] - positions[i0 + 2];

    let nx = ay * bz - az * by;
    let ny = az * bx - ax * bz;
    let nz = ax * by - ay * bx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    normals[i0] += nx; normals[i0 + 1] += ny; normals[i0 + 2] += nz;
    normals[i1] += nx; normals[i1 + 1] += ny; normals[i1 + 2] += nz;
    normals[i2] += nx; normals[i2 + 1] += ny; normals[i2 + 2] += nz;
  }
  for (let i = 0; i < normals.length; i += 3) {
    const len = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= len;
    normals[i + 1] /= len;
    normals[i + 2] /= len;
  }
  return normals;
}

/**
 * Parse a binary or ASCII STL buffer into a normalized mesh array compatible with our GLB writer.
 */
function parseStlBuffer(buffer) {
  // Heuristic: check if binary STL size matches header + 50 * triCount
  if (buffer.length >= 84) {
    const triCount = buffer.readUInt32LE(80);
    if (84 + triCount * 50 === buffer.length) {
      const positions = new Float32Array(triCount * 9);
      const normals = new Float32Array(triCount * 9);
      const indices = new Uint32Array(triCount * 3);
      for (let t = 0; t < triCount; t++) {
        const off = 84 + t * 50;
        const nx = buffer.readFloatLE(off);
        const ny = buffer.readFloatLE(off + 4);
        const nz = buffer.readFloatLE(off + 8);
        for (let v = 0; v < 3; v++) {
          const vOff = off + 12 + v * 12;
          const idx = t * 9 + v * 3;
          positions[idx] = buffer.readFloatLE(vOff);
          positions[idx + 1] = buffer.readFloatLE(vOff + 4);
          positions[idx + 2] = buffer.readFloatLE(vOff + 8);
          normals[idx] = nx;
          normals[idx + 1] = ny;
          normals[idx + 2] = nz;
          indices[t * 3 + v] = t * 3 + v;
        }
      }
      return [{ name: 'STLMesh', positions, normals, indices, color: [0.16, 0.17, 0.19] }];
    }
  }

  // ASCII STL fallback
  const text = buffer.toString('utf8');
  const posList = [];
  const vertexRe = /vertex\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/g;
  let match;
  while ((match = vertexRe.exec(text)) !== null) {
    posList.push(parseFloat(match[1]), parseFloat(match[2]), parseFloat(match[3]));
  }
  const positions = new Float32Array(posList);
  const indices = new Uint32Array(positions.length / 3);
  for (let i = 0; i < indices.length; i++) indices[i] = i;
  const normals = computeNormals(positions, indices);
  return [{ name: 'STLMesh', positions, normals, indices, color: [0.16, 0.17, 0.19] }];
}

/**
 * Load CAD file (STEP/STP/IGES/BREP/STL) and return tessellated mesh primitives.
 */
async function loadCadMeshes(inputPath, linearDeflection = 0.25, angularDeflection = 0.5) {
  const ext = path.extname(inputPath).toLowerCase();
  const fileBuffer = fs.readFileSync(inputPath);

  if (ext === '.stl') {
    return parseStlBuffer(fileBuffer);
  }

  const occt = await getOcct();
  const params = {
    linearUnit: 'millimeter',
    linearDeflectionType: 'bounding_box_ratio',
    linearDeflection: Math.min(Math.max(linearDeflection * 0.01, 0.001), 0.05),
    angularDeflection,
  };

  let result;
  if (ext === '.step' || ext === '.stp') {
    result = occt.ReadStepFile(fileBuffer, params);
  } else if (ext === '.iges' || ext === '.igs') {
    result = occt.ReadIgesFile(fileBuffer, params);
  } else if (ext === '.brep') {
    result = occt.ReadBrepFile(fileBuffer, params);
  } else {
    throw new Error(`Unsupported CAD format: ${ext}`);
  }

  if (!result || !result.success || !Array.isArray(result.meshes) || result.meshes.length === 0) {
    throw new Error(`OpenCascade failed to tessellate ${path.basename(inputPath)} (0 meshes produced).`);
  }

  const outMeshes = [];
  for (let i = 0; i < result.meshes.length; i++) {
    const m = result.meshes[i];
    if (!m.attributes?.position?.array?.length || !m.index?.array?.length) continue;

    const positions = new Float32Array(m.attributes.position.array);
    const indices = new Uint32Array(m.index.array);
    const normals =
      m.attributes.normal?.array?.length === positions.length
        ? new Float32Array(m.attributes.normal.array)
        : computeNormals(positions, indices);

    // Pick body color or first face color if available
    let color = Array.isArray(m.color) && m.color.length >= 3 ? m.color : null;
    if (!color && Array.isArray(m.brep_faces)) {
      const coloredFace = m.brep_faces.find((f) => Array.isArray(f.color) && f.color.length >= 3);
      if (coloredFace) color = coloredFace.color;
    }

    outMeshes.push({
      name: m.name || `Body_${i}`,
      positions,
      normals,
      indices,
      color: color || [0.16, 0.17, 0.19],
    });
  }

  if (outMeshes.length === 0) {
    throw new Error(`No renderable triangle meshes extracted from ${path.basename(inputPath)}.`);
  }
  return outMeshes;
}

/**
 * Center all meshes around their combined bounding-box centroid and scale uniformly.
 */
function centerAndScaleMeshes(meshes, scale = 0.1) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const m of meshes) {
    const p = m.positions;
    for (let i = 0; i < p.length; i += 3) {
      if (p[i] < minX) minX = p[i];
      if (p[i] > maxX) maxX = p[i];
      if (p[i + 1] < minY) minY = p[i + 1];
      if (p[i + 1] > maxY) maxY = p[i + 1];
      if (p[i + 2] < minZ) minZ = p[i + 2];
      if (p[i + 2] > maxZ) maxZ = p[i + 2];
    }
  }

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;

  for (const m of meshes) {
    const p = m.positions;
    for (let i = 0; i < p.length; i += 3) {
      p[i] = (p[i] - cx) * scale;
      p[i + 1] = (p[i + 1] - cy) * scale;
      p[i + 2] = (p[i + 2] - cz) * scale;
    }
  }
}

function pad4(n) {
  return (n + 3) & ~3;
}

/**
 * Encode tessellated meshes into a spec-compliant binary glTF 2.0 (.glb) Buffer.
 */
function encodeGlb(meshes, assetName = 'SimuViewCAD') {
  const binChunks = [];
  let binOffset = 0;

  const bufferViews = [];
  const accessors = [];
  const materials = [];
  const primitives = [];

  let totalTriangles = 0;

  const appendBufferView = (typedArray, target) => {
    const raw = Buffer.from(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
    const paddedLen = pad4(raw.length);
    const padBytes = paddedLen - raw.length;
    const viewIndex = bufferViews.length;
    bufferViews.push({
      buffer: 0,
      byteOffset: binOffset,
      byteLength: raw.length,
      target,
    });
    binChunks.push(raw);
    if (padBytes > 0) binChunks.push(Buffer.alloc(padBytes));
    binOffset += paddedLen;
    return viewIndex;
  };

  for (const m of meshes) {
    const pos = m.positions;
    const norm = m.normals;
    const idx = m.indices;
    const vertCount = pos.length / 3;
    if (vertCount === 0 || idx.length === 0) continue;

    totalTriangles += Math.floor(idx.length / 3);

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < pos.length; i += 3) {
      if (pos[i] < minX) minX = pos[i];
      if (pos[i] > maxX) maxX = pos[i];
      if (pos[i + 1] < minY) minY = pos[i + 1];
      if (pos[i + 1] > maxY) maxY = pos[i + 1];
      if (pos[i + 2] < minZ) minZ = pos[i + 2];
      if (pos[i + 2] > maxZ) maxZ = pos[i + 2];
    }

    const posView = appendBufferView(pos, 34962); // ARRAY_BUFFER
    const posAccessor = accessors.length;
    accessors.push({
      bufferView: posView,
      componentType: 5126, // FLOAT
      count: vertCount,
      type: 'VEC3',
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
    });

    const normView = appendBufferView(norm, 34962);
    const normAccessor = accessors.length;
    accessors.push({
      bufferView: normView,
      componentType: 5126,
      count: vertCount,
      type: 'VEC3',
    });

    const idxView = appendBufferView(idx, 34963); // ELEMENT_ARRAY_BUFFER
    const idxAccessor = accessors.length;
    accessors.push({
      bufferView: idxView,
      componentType: 5125, // UNSIGNED_INT
      count: idx.length,
      type: 'SCALAR',
    });

    const pbr = inferPbrMaterial(m.color);
    const matIndex = materials.length;
    materials.push({
      name: pbr.name,
      pbrMetallicRoughness: {
        baseColorFactor: pbr.baseColorFactor,
        metallicFactor: pbr.metallicFactor,
        roughnessFactor: pbr.roughnessFactor,
      },
      doubleSided: false,
    });

    primitives.push({
      attributes: {
        POSITION: posAccessor,
        NORMAL: normAccessor,
      },
      indices: idxAccessor,
      material: matIndex,
    });
  }

  const gltfJson = {
    asset: {
      version: '2.0',
      generator: 'SimuView convert_step_to_glb.mjs (occt-import-js)',
    },
    scene: 0,
    scenes: [{ name: assetName, nodes: [0] }],
    nodes: [{ name: assetName, mesh: 0 }],
    meshes: [{ name: assetName, primitives }],
    materials,
    accessors,
    bufferViews,
    buffers: [{ byteLength: binOffset }],
  };

  const jsonRaw = Buffer.from(JSON.stringify(gltfJson), 'utf8');
  const jsonPaddedLen = pad4(jsonRaw.length);
  const jsonChunk = Buffer.alloc(jsonPaddedLen, 0x20); // space padding per glTF spec
  jsonRaw.copy(jsonChunk);

  const binBuffer = Buffer.concat(binChunks, binOffset);
  const totalLength = 12 + 8 + jsonChunk.length + 8 + binBuffer.length;

  const header = Buffer.alloc(12);
  header.writeUInt32LE(0x46546c67, 0); // 'glTF'
  header.writeUInt32LE(2, 4); // version 2
  header.writeUInt32LE(totalLength, 8);

  const jsonChunkHeader = Buffer.alloc(8);
  jsonChunkHeader.writeUInt32LE(jsonChunk.length, 0);
  jsonChunkHeader.writeUInt32LE(0x4e4f534a, 4); // 'JSON'

  const binChunkHeader = Buffer.alloc(8);
  binChunkHeader.writeUInt32LE(binBuffer.length, 0);
  binChunkHeader.writeUInt32LE(0x004e4942, 4); // 'BIN\0'

  return {
    glb: Buffer.concat([header, jsonChunkHeader, jsonChunk, binChunkHeader, binBuffer]),
    totalTriangles,
    primitiveCount: primitives.length,
  };
}

/**
 * Convert one CAD file to a binary .glb file on disk.
 */
async function convertFile(inputPath, outputPath, scale = 0.1) {
  const meshes = await loadCadMeshes(inputPath);
  centerAndScaleMeshes(meshes, scale);
  const assetName = path.basename(outputPath, '.glb');
  const { glb, totalTriangles, primitiveCount } = encodeGlb(meshes, assetName);
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, glb);
  return {
    outputPath,
    sizeBytes: glb.length,
    totalTriangles,
    primitiveCount,
  };
}

/**
 * Verify a .glb buffer has valid glTF 2.0 header, JSON chunk, and non-zero triangles.
 */
function verifyGlbBuffer(buf) {
  if (buf.length < 28) throw new Error('GLB buffer too small');
  const magic = buf.toString('ascii', 0, 4);
  if (magic !== 'glTF') throw new Error(`Invalid GLB magic header: ${magic}`);
  const version = buf.readUInt32LE(4);
  if (version !== 2) throw new Error(`Unsupported glTF version: ${version}`);
  const declaredLen = buf.readUInt32LE(8);
  if (declaredLen !== buf.length) {
    throw new Error(`GLB length mismatch: header=${declaredLen}, actual=${buf.length}`);
  }
  const jsonLen = buf.readUInt32LE(12);
  const jsonType = buf.toString('ascii', 16, 20);
  if (jsonType !== 'JSON') throw new Error(`Expected JSON chunk, got ${jsonType}`);
  const gltf = JSON.parse(buf.toString('utf8', 20, 20 + jsonLen));
  const prims = gltf.meshes?.[0]?.primitives ?? [];
  let triCount = 0;
  for (const prim of prims) {
    const idxAcc = gltf.accessors?.[prim.indices];
    if (idxAcc) triCount += Math.floor(idxAcc.count / 3);
  }
  if (triCount <= 0) throw new Error('GLB contains 0 triangles');
  return { version, primitiveCount: prims.length, triCount };
}

/**
 * Scan `outDir` for `.glb` files and write `manifest.json` so the 2D Catalog Browser
 * knows which Thorlabs parts have real CAD `.glb` assets installed.
 */
function writeGlbManifest(outDir = DEFAULT_OUT_DIR) {
  fs.mkdirSync(outDir, { recursive: true });
  const files = fs
    .readdirSync(outDir)
    .filter((f) => f.toLowerCase().endsWith('.glb'))
    .sort((a, b) => a.localeCompare(b));

  const models = {};
  for (const file of files) {
    const full = path.join(outDir, file);
    const stat = fs.statSync(full);
    const partNumber = path.basename(file, path.extname(file));
    models[partNumber] = {
      partNumber,
      file,
      modelPath: `/models/thorlabs/${file}`,
      sizeBytes: stat.size,
      updatedAt: stat.mtime.toISOString(),
    };
  }

  const manifest = {
    schemaVersion: '1.0.0',
    generatedAt: new Date().toISOString(),
    count: files.length,
    availableParts: Object.keys(models),
    models,
  };

  const manifestPath = path.join(outDir, 'manifest.json');
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n', 'utf8');
  return { manifestPath, count: files.length };
}

/**
 * Self-test: writes a minimal ISO-10303-21 STEP cube to tmp, converts it via occt-import-js,
 * validates the glTF 2.0 header and triangle count, and cleans up temp files.
 */
async function runSelfTest() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'simuview-cad-selftest-'));
  const stepPath = path.join(tmpDir, 'test_cube.step');
  const glbPath = path.join(tmpDir, 'test_cube.glb');
  try {
    fs.writeFileSync(stepPath, MINIMAL_STEP_CUBE, 'utf8');
    const res = await convertFile(stepPath, glbPath, 0.1);
    const glbBuf = fs.readFileSync(glbPath);
    const check = verifyGlbBuffer(glbBuf);
    console.log(
      `[self-test OK] occt-import-js STEP -> GLB verified: ` +
      `magic=glTF v${check.version}, primitives=${check.primitiveCount}, ` +
      `triangles=${check.triCount}, bytes=${res.sizeBytes}`
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function printHelp() {
  console.log(`
SimuView Thorlabs STEP/IGES/BREP/STL -> GLB Converter (occt-import-js)

Usage:
  node scripts/convert_step_to_glb.mjs --self-test
  node scripts/convert_step_to_glb.mjs --input <file.step> --output <out.glb> [--scale 0.1]
  node scripts/convert_step_to_glb.mjs --convert-dir <dir> [--out-dir public/models/thorlabs] [--scale 0.1]
  node scripts/convert_step_to_glb.mjs --manifest [--out-dir public/models/thorlabs]

Options:
  --input <path>        Single input .step/.stp/.iges/.brep/.stl file
  --output <path>       Output .glb file path (used with --input)
  --convert-dir <dir>   Batch-convert all supported CAD files in <dir> to <out-dir>/<PART>.glb
  --out-dir <dir>       Output directory (default: public/models/thorlabs)
  --scale <number>      Uniform scale factor (default: 0.1, mapping mm -> SimuView 10 mm/unit)
  --manifest            Regenerate public/models/thorlabs/manifest.json from existing .glb files
  --self-test           Run built-in STEP -> GLB conversion & glTF header verification test
  --help, -h            Show this help message
`.trim());
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 0 || args.includes('--help') || args.includes('-h')) {
    printHelp();
    return;
  }

  const getFlag = (name) => {
    const idx = args.indexOf(name);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : null;
  };

  const outDir = path.resolve(getFlag('--out-dir') || DEFAULT_OUT_DIR);
  const scale = parseFloat(getFlag('--scale') || '0.1');

  if (args.includes('--self-test')) {
    await runSelfTest();
    return;
  }

  const inputFile = getFlag('--input');
  const outputFile = getFlag('--output');
  const convertDir = getFlag('--convert-dir');
  const doManifest = args.includes('--manifest');

  if (inputFile) {
    const inPath = path.resolve(inputFile);
    const outPath = outputFile
      ? path.resolve(outputFile)
      : path.join(outDir, `${path.basename(inPath, path.extname(inPath))}.glb`);
    const res = await convertFile(inPath, outPath, scale);
    console.log(
      `[ok] ${path.basename(inPath)} -> ${path.relative(REPO_ROOT, res.outputPath)} ` +
      `(${res.totalTriangles} tris, ${(res.sizeBytes / 1024).toFixed(1)} KB)`
    );
    const m = writeGlbManifest(path.dirname(outPath));
    console.log(`[manifest] Updated ${path.relative(REPO_ROOT, m.manifestPath)} (${m.count} models)`);
    return;
  }

  if (convertDir) {
    const dirPath = path.resolve(convertDir);
    if (!fs.existsSync(dirPath) || !fs.statSync(dirPath).isDirectory()) {
      throw new Error(`Directory not found: ${dirPath}`);
    }
    const entries = fs
      .readdirSync(dirPath)
      .filter((f) => SUPPORTED_EXTS.has(path.extname(f).toLowerCase()))
      .sort((a, b) => a.localeCompare(b));

    if (entries.length === 0) {
      console.log(`[warn] No STEP/STP/IGES/BREP/STL files found in ${dirPath}`);
    }

    let okCount = 0;
    let failCount = 0;
    for (const file of entries) {
      const inPath = path.join(dirPath, file);
      const partName = path.basename(file, path.extname(file));
      const outPath = path.join(outDir, `${partName}.glb`);
      try {
        const res = await convertFile(inPath, outPath, scale);
        console.log(
          `[ok] ${file} -> ${partName}.glb (${res.totalTriangles} tris, ${(res.sizeBytes / 1024).toFixed(1)} KB)`
        );
        okCount++;
      } catch (err) {
        console.error(`[fail] ${file}: ${err.message}`);
        failCount++;
      }
    }
    const m = writeGlbManifest(outDir);
    console.log(
      `[summary] converted=${okCount} failed=${failCount} | manifest=${path.relative(REPO_ROOT, m.manifestPath)} (${m.count} total .glb)`
    );
    return;
  }

  if (doManifest) {
    const m = writeGlbManifest(outDir);
    console.log(`[manifest] Wrote ${path.relative(REPO_ROOT, m.manifestPath)} (${m.count} .glb models)`);
    return;
  }

  printHelp();
}

main().catch((err) => {
  console.error(`[error] ${err.message}`);
  process.exit(1);
});
