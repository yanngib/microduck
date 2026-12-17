// Compare the JS sim (src/core.js) with the Python rehearsal rollout
// (tools/reference_rollout.json, from tools/reference_rollout.py).
//
//   node tools/check_js_sim.mjs            # training-style friction scan (default app setting)
//   node tools/check_js_sim.mjs --joint    # CPU MujocoController's scan: should track Python closely
//
// Reports per-step observation error and trunk trajectory divergence, and
// fails if the robot falls or the walk goes nowhere.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-node';
import { loadModel, Duck } from '../src/core.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const modelDir = path.join(here, '../public/model');
const polDir = path.join(here, '../../policies');
const frictionMatch = process.argv.includes('--joint') ? 'joint' : 'dof';

const M = await loadMujoco();
const { model, bam } = await loadModel(M, async (f) => new Uint8Array(fs.readFileSync(path.join(modelDir, f))));
const sessions = {
  walking: await ort.InferenceSession.create(path.join(polDir, 'alpha_walking.onnx')),
  standing: await ort.InferenceSession.create(path.join(polDir, 'alpha_stand.onnx')),
};
const run = async (s, obs) => {
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', obs, [1, obs.length]) });
  return out[s.outputNames[0]].data;
};
const duck = new Duck(M, model, bam, sessions, run, { frictionMatch });

const ref = JSON.parse(fs.readFileSync(path.join(here, 'reference_rollout.json')));
const sched = ref.schedule.slice();
let firstObsErr = 0, maxObsErr1s = 0, policyMismatch = 0;
const rows = [];
for (let k = 0; k < ref.steps.length; k++) {
  const t = k * 0.02;
  while (sched.length && t >= sched[0][0] - 1e-9) duck.setVelocity(...sched.shift()[1]);
  const r = ref.steps[k];
  if (r.policy !== duck.current) policyMismatch++;
  const { obs } = await duck.step();
  const err = Math.max(...obs.map((v, i) => Math.abs(v - r.obs[i])));
  if (k === 0) firstObsErr = err;
  if (t < 1.0) maxObsErr1s = Math.max(maxObsErr1s, err);
  if (k % 25 === 0 || k === ref.steps.length - 1) {
    const p = duck.trunkPos();
    rows.push([t.toFixed(2), duck.current, p.map((v) => v.toFixed(3)).join(','), r.qpos.slice(0, 3).map((v) => v.toFixed(3)).join(',')]);
  }
}
console.log(`friction scan: ${frictionMatch}`);
console.log('t     policy     js trunk xyz           py trunk xyz');
for (const r of rows) console.log(r[0].padEnd(5), r[1].padEnd(10), r[2].padEnd(22), r[3]);
const end = duck.trunkPos(), refEnd = ref.steps.at(-1).qpos;
const dEnd = Math.hypot(end[0] - refEnd[0], end[1] - refEnd[1]);
console.log(`obs error: step0=${firstObsErr.toExponential(2)} max(first 1s)=${maxObsErr1s.toExponential(2)}; policy-label mismatches=${policyMismatch}`);
console.log(`final xy distance JS vs Python: ${(dEnd * 100).toFixed(1)} cm; JS fallen=${duck.fallen()}`);

const walked = end[0] > 0.08;
const ok = firstObsErr < 1e-4 && policyMismatch === 0 && !duck.fallen() && walked && end[2] > 0.09;
console.log(ok ? 'PASS' : 'FAIL');
process.exit(ok ? 0 : 1);
