// Simplified render meshes for the Quest (physics keeps the full STLs).
//
// The CAD export is ~800k visual triangles: too many to draw in stereo at
// 72-90 Hz on a Quest. This compiles the baked model with the same MuJoCo
// WASM build the app uses (so vertices are in MuJoCo's re-centered mesh
// frame), simplifies every visual mesh with meshoptimizer to a 0.25 mm
// geometric error, and writes public/model/render.{bin,json}.
//
//   node tools/build_render_meshes.mjs      (after tools/build_model.py)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';
import { MeshoptSimplifier } from 'meshoptimizer/simplifier';
import { loadModel } from '../src/core.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const dir = path.join(here, '../public/model');
const MAX_ERROR = 0.00025; // metres

const M = await loadMujoco();
await MeshoptSimplifier.ready;
const { model } = await loadModel(M, async (f) => new Uint8Array(fs.readFileSync(path.join(dir, f))));

const used = new Set();
for (let g = 0; g < model.ngeom; g++) {
  if (model.geom_type[g] === M.mjtGeom.mjGEOM_MESH.value && model.geom_group[g] === 2) used.add(model.geom_dataid[g]);
}

const chunks = [];
const index = {};
let offset = 0, before = 0, after = 0;
for (const m of [...used].sort((a, b) => a - b)) {
  const name = M.mj_id2name(model, M.mjtObj.mjOBJ_MESH.value, m);
  const va = model.mesh_vertadr[m], vn = model.mesh_vertnum[m];
  const fa = model.mesh_faceadr[m], fn = model.mesh_facenum[m];
  const pos = Float32Array.from(model.mesh_vert.subarray(3 * va, 3 * (va + vn)));
  const idx = Uint32Array.from(model.mesh_face.subarray(3 * fa, 3 * (fa + fn)));
  const [simp] = MeshoptSimplifier.simplify(idx, pos, 3, 0, MAX_ERROR, ['ErrorAbsolute']);
  const [remap, nUnique] = MeshoptSimplifier.compactMesh(simp);
  const outPos = new Float32Array(3 * nUnique);
  for (let v = 0; v < vn; v++) {
    const r = remap[v];
    if (r !== 0xffffffff) outPos.set(pos.subarray(3 * v, 3 * v + 3), 3 * r);
  }
  index[name] = { pos: [offset, outPos.length], idx: [offset + outPos.byteLength, simp.length] };
  chunks.push(Buffer.from(outPos.buffer), Buffer.from(simp.buffer));
  offset += outPos.byteLength + simp.byteLength;
  before += fn;
  after += simp.length / 3;
}
fs.writeFileSync(path.join(dir, 'render.bin'), Buffer.concat(chunks));
fs.writeFileSync(path.join(dir, 'render.json'), JSON.stringify(index));
console.log(`render meshes: ${used.size} meshes, ${before} → ${after} triangles (${(offset / 1e6).toFixed(1)} MB)`);
