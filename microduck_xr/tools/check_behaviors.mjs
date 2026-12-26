// Headless run of every trick in the JS sim: does the duck end upright?
//   node tools/check_behaviors.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-node';
import { loadModel, Duck } from '../src/core.js';
import { POLICY_FILES } from '../src/policies.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const modelDir = path.join(here, '../public/model');
const polDir = path.join(here, '../../policies');

const M = await loadMujoco();
const { model, bam } = await loadModel(M, async (f) => new Uint8Array(fs.readFileSync(path.join(modelDir, f))));
const sessions = {};
for (const [name, file] of Object.entries(POLICY_FILES)) {
  sessions[name] = await ort.InferenceSession.create(path.join(polDir, file));
}
const run = async (s, obs) => {
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', obs, [1, obs.length]) });
  return out[s.outputNames[0]].data;
};

async function scenario(name, fn, seconds) {
  const events = [];
  const duck = new Duck(M, model, bam, sessions, run, { log: (m) => events.push(m) });
  for (let i = 0; i < 50; i++) await duck.step(); // settle 1 s
  const ballStart = duck.ballQpos !== null ? [...duck.data.qpos.slice(duck.ballQpos, duck.ballQpos + 2)] : null;
  fn(duck);
  let minZ = Infinity;
  const t0 = performance.now();
  for (let i = 0; i < seconds * 50; i++) {
    await duck.step();
    minZ = Math.min(minZ, duck.trunkPos()[2]);
  }
  const ms = (performance.now() - t0) / (seconds * 50);
  const p = duck.trunkPos();
  let extra = '';
  if (name.startsWith('kick')) {
    const b = duck.data.qpos.slice(duck.ballQpos, duck.ballQpos + 2);
    extra = ` ball moved ${(Math.hypot(b[0] - ballStart[0], b[1] - ballStart[1]) * 100).toFixed(0)} cm`;
  }
  const ok = !duck.fallen();
  console.log(`${ok ? 'ok  ' : 'FELL'} ${name.padEnd(12)} end z=${(p[2] * 1000).toFixed(0)}mm min z=${(minZ * 1000).toFixed(0)}mm policy=${duck.current}${extra}  (${ms.toFixed(2)} ms/step)  [${events.join('; ')}]`);
  return ok;
}

const results = [
  await scenario('stand', () => {}, 3),
  await scenario('walk+turn', (d) => d.setVelocity(0.3, 0, 0.8), 4),
  await scenario('sit', (d) => d.toggleSit(), 4),
  await scenario('ground_pick', (d) => d.trigger('ground_pick'), 4),
  await scenario('roulade', (d) => d.trigger('roulade'), 4),
  await scenario('kick_left', (d) => d.trigger('kick_left'), 4),
  await scenario('kick_right', (d) => d.trigger('kick_right'), 4),
];
// sit then stand back up with the same sitstand policy
{
  const events = [];
  const duck = new Duck(M, model, bam, sessions, run, { log: (m) => events.push(m) });
  for (let i = 0; i < 50; i++) await duck.step();
  duck.toggleSit();
  let minZ = Infinity;
  for (let i = 0; i < 200; i++) { await duck.step(); minZ = Math.min(minZ, duck.trunkPos()[2]); }
  duck.toggleSit();
  for (let i = 0; i < 200; i++) await duck.step();
  const ok = !duck.fallen() && duck.trunkPos()[2] > 0.1;
  console.log(`${ok ? 'ok  ' : 'FAIL'} sit→stand    seated min z=${(minZ * 1000).toFixed(0)}mm, end z=${(duck.trunkPos()[2] * 1000).toFixed(0)}mm  [${events.join('; ')}]`);
  results.push(ok);
}
// flamingo: lift, hold and lower each leg in turn, then hand back to standing
{
  const events = [];
  const duck = new Duck(M, model, bam, sessions, run, { log: (m) => events.push(m) });
  const id = (type, name) => M.mj_name2id(model, M.mjtObj[type].value, name);
  const feet = { left: id('mjOBJ_SITE', 'left_foot'), right: id('mjOBJ_SITE', 'right_foot') };
  const footZ = (f) => duck.data.site_xpos[3 * feet[f] + 2];
  for (let i = 0; i < 50; i++) await duck.step();
  let ok = true;
  const lifts = [];
  for (const [up, down] of [['left', 'right'], ['right', 'left']]) {
    duck.toggleFlamingo();
    for (let i = 0; i < 250; i++) await duck.step();
    const lift = footZ(up) - footZ(down);
    lifts.push(`${up} foot +${(lift * 1000).toFixed(0)}mm`);
    ok &&= lift > 0.05 && !duck.fallen();
    duck.toggleFlamingo();
    for (let i = 0; i < 150; i++) await duck.step();
    ok &&= !duck.fallen() && duck.current === 'standing' && Math.abs(footZ('left') - footZ('right')) < 0.01;
  }
  console.log(`${ok ? 'ok  ' : 'FAIL'} flamingo     ${lifts.join(', ')}, end z=${(duck.trunkPos()[2] * 1000).toFixed(0)}mm policy=${duck.current}  [${events.join('; ')}]`);
  results.push(ok);
}
process.exit(results.every(Boolean) ? 0 : 1);
