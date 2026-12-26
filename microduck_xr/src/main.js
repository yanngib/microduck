// Microduck in passthrough AR (Meta Quest Browser), with Meta's IWER
// emulator (Quest 3 + synthetic room) when the browser has no native AR.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import loadMujoco from '@mujoco/mujoco';
import mujocoWasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import * as ort from 'onnxruntime-web/wasm';
import ortMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { loadModel, Duck, CONTROL_DT } from './core.js';
import { POLICY_FILES } from './policies.js';
import { DuckView } from './view.js';
import { Hud } from './hud.js';

const $status = document.getElementById('status');
const $enter = document.getElementById('enter');
const $log = document.getElementById('log');
let lastLog = '';
const log = (msg) => {
  lastLog = msg;
  $log.textContent = msg;
  console.log('[duck]', msg);
};

// ---------------------------------------------------------------- emulation
// ?emulate=1 forces IWER, ?emulate=0 disables it; by default it is installed
// only when the browser can't do immersive-ar itself (i.e. not on a Quest).
async function setupEmulation() {
  const flag = new URLSearchParams(location.search).get('emulate');
  if (flag === '0') return null;
  if (flag !== '1' && navigator.xr) {
    const native = await navigator.xr.isSessionSupported('immersive-ar').catch(() => false);
    if (native) return null;
  }
  const [{ XRDevice, metaQuest3 }, { DevUI }, { SyntheticEnvironmentModule }] = await Promise.all([
    import('iwer'), import('@iwer/devui'), import('@iwer/sem'),
  ]);
  const device = new XRDevice(metaQuest3);
  device.installRuntime({ forceInstall: true });
  device.installDevUI(DevUI);
  device.installSEM(SyntheticEnvironmentModule);
  const room = new URLSearchParams(location.search).get('room') || 'sunlit_living_room';
  await device.sem.loadDefaultEnvironment(room);
  return device;
}

// ---------------------------------------------------------------- loading
async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

async function loadEverything() {
  $status.textContent = 'Loading MuJoCo…';
  const M = await loadMujoco({ locateFile: () => mujocoWasmUrl });

  $status.textContent = 'Loading the microduck model…';
  const { model, bam } = await loadModel(M, (f) => fetchBytes(`model/${f}`));
  const [renderIndex, renderBin] = await Promise.all([
    fetch('model/render.json').then((r) => r.json()),
    fetch('model/render.bin').then((r) => r.arrayBuffer()),
  ]);

  $status.textContent = 'Loading policies…';
  ort.env.wasm.wasmPaths = { mjs: ortMjsUrl, wasm: ortWasmUrl };
  ort.env.wasm.numThreads = 1;
  const sessions = {};
  const missing = [];
  await Promise.all(Object.entries(POLICY_FILES).map(async ([name, file]) => {
    try {
      sessions[name] = await ort.InferenceSession.create(await fetchBytes(`policies/${file}`));
    } catch (e) {
      missing.push(file);
      console.warn(`policy ${name} unavailable`, e);
    }
  }));
  if (!sessions.walking && !sessions.standing) throw new Error('walking/standing policies missing from ../policies');
  const run = async (s, obs) => {
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', obs, [1, obs.length]) });
    return out[s.outputNames[0]].data;
  };
  const duck = new Duck(M, model, bam, sessions, run, { log });
  const view = new DuckView(M, model, { index: renderIndex, bin: renderBin.buffer ?? renderBin });
  return { M, model, duck, view, missing };
}

// ---------------------------------------------------------------- scene
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local-floor');
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const previewBg = new THREE.Color(0x15181c);
scene.background = previewBg;
const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.01, 50);
camera.position.set(0.55, 0.4, 0.55);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.target.set(0, 0.1, 0);
orbit.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8070, 1.6));

// Everything placed in the room hangs off `anchor`: the duck's MuJoCo world
// frame, its light and the shadow catcher. Placing the duck moves `anchor`.
const anchor = new THREE.Group();
scene.add(anchor);
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(0.4, 1.5, 0.6);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
Object.assign(sun.shadow.camera, { left: -0.6, right: 0.6, top: 0.6, bottom: -0.6, near: 0.1, far: 4 });
sun.shadow.bias = -0.0005;
anchor.add(sun, sun.target);
const shadowCatcher = new THREE.Mesh(
  new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2),
  new THREE.ShadowMaterial({ opacity: 0.35 }),
);
shadowCatcher.receiveShadow = true;
anchor.add(shadowCatcher);
const grid = new THREE.GridHelper(2, 20, 0x4a525c, 0x2c3138); // preview only
anchor.add(grid);

// Placement reticle + aiming ray (XR only).
const reticle = new THREE.Mesh(
  new THREE.RingGeometry(0.06, 0.075, 40).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf2a03d }),
);
reticle.matrixAutoUpdate = false;
reticle.visible = false;
scene.add(reticle);

const hud = new Hud();

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// ---------------------------------------------------------------- XR input
const controllers = [0, 1].map((i) => {
  const c = renderer.xr.getController(i);
  const ray = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -1)]),
    new THREE.LineBasicMaterial({ color: 0xf2a03d, transparent: true, opacity: 0.6 }),
  );
  ray.scale.z = 2;
  c.add(ray);
  c.userData.ray = ray;
  c.addEventListener('connected', (e) => {
    c.userData.source = e.data;
    ray.visible = e.data.handedness === 'right';
    if (e.data.handedness === 'left') c.add(hud.mesh);
  });
  c.addEventListener('disconnected', () => {
    c.userData.source = null;
    if (hud.mesh.parent === c) c.remove(hud.mesh);
  });
  scene.add(c);
  return c;
});
const source = (hand) => controllers.find((c) => c.userData.source?.handedness === hand);

const prevButtons = { left: [], right: [] };
function pressed(hand, gp, i) {
  const now = !!gp.buttons[i]?.pressed;
  const was = !!prevButtons[hand][i];
  prevButtons[hand][i] = now;
  return now && !was;
}
const dead = (v) => (Math.abs(v) < 0.2 ? 0 : (v - Math.sign(v) * 0.2) / 0.8);

let hitSource = null;
let hitSourceFor = null;
let lastHit = null; // { matrix }

async function ensureHitSource(session, ctrl) {
  const src = ctrl?.userData.source;
  if (!src || hitSourceFor === src || !session.requestHitTestSource) return;
  hitSourceFor = src;
  hitSource?.cancel?.();
  hitSource = null;
  try {
    hitSource = await session.requestHitTestSource({ space: src.targetRaySpace });
  } catch (e) {
    console.warn('hit-test unavailable, falling back to the floor plane', e);
  }
}

const _m = new THREE.Matrix4(), _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _s = new THREE.Vector3();
const _up = new THREE.Vector3();
function updateReticle(frame, right) {
  lastHit = null;
  const ref = renderer.xr.getReferenceSpace();
  if (hitSource) {
    for (const h of frame.getHitTestResults(hitSource)) {
      const pose = h.getPose(ref);
      if (!pose) continue;
      _m.fromArray(pose.transform.matrix);
      _up.set(0, 1, 0).applyQuaternion(_q.setFromRotationMatrix(_m));
      if (_up.y > 0.9) { // horizontal surfaces only: floor, table, bed…
        lastHit = _m.clone();
        break;
      }
    }
  }
  if (!lastHit && right) {
    // No hit-test: intersect the controller ray with the floor (y = 0).
    right.updateMatrixWorld();
    const o = new THREE.Vector3().setFromMatrixPosition(right.matrixWorld);
    const d = new THREE.Vector3(0, 0, -1).transformDirection(right.matrixWorld);
    if (d.y < -0.05) {
      const t = -o.y / d.y;
      if (t < 6) lastHit = new THREE.Matrix4().makeTranslation(o.x + t * d.x, 0, o.z + t * d.z);
    }
  }
  reticle.visible = !!lastHit;
  if (lastHit) reticle.matrix.copy(lastHit);
}

// ---------------------------------------------------------------- app
let app = null;
let placed = false;
let fallenFor = 0;

function placeDuck(matrix) {
  matrix.decompose(_p, _q, _s);
  anchor.position.copy(_p);
  // Face the user: MuJoCo +x (duck forward) points towards the headset.
  const cam = renderer.xr.getCamera();
  const dx = cam.position.x - _p.x, dz = cam.position.z - _p.z;
  anchor.rotation.set(0, Math.atan2(-dz, dx), 0);
  app.duck.reset();
  anchor.visible = true;
  placed = true;
  log('placed');
}

function resetInPlace() {
  const [x, y] = app.duck.trunkPos();
  app.duck.reset({ x, y, yaw: app.duck.trunkYaw() });
  log('reset');
}

function handleXRInput(session, frame) {
  const right = source('right'), left = source('left');
  ensureHitSource(session, right);
  updateReticle(frame, right);
  const duck = app.duck;

  const rg = right?.userData.source?.gamepad, lg = left?.userData.source?.gamepad;
  if (rg) {
    if (pressed('right', rg, 0) && lastHit) placeDuck(lastHit);
    if (pressed('right', rg, 1)) duck.push();
    if (pressed('right', rg, 3)) resetInPlace();
    if (pressed('right', rg, 4)) duck.trigger('kick_right');
    if (pressed('right', rg, 5)) duck.trigger('roulade');
  }
  if (lg) {
    if (pressed('left', lg, 0)) duck.toggleSit();
    if (pressed('left', lg, 3)) duck.toggleFlamingo();
    if (pressed('left', lg, 4)) duck.trigger('kick_left');
    if (pressed('left', lg, 5)) duck.trigger('ground_pick');
  }
  const lx = dead(lg?.axes[2] ?? 0), ly = dead(lg?.axes[3] ?? 0);
  const rx = dead(rg?.axes[2] ?? 0);
  const headMode = !!lg?.buttons[1]?.pressed;
  if (headMode) {
    duck.setHead([0, -ly * 1.0, -lx * 1.4, 0]);
    duck.setVelocity(0, 0, -rx * 1.5);
  } else {
    if (duck.headOffset.some((v) => v !== 0)) duck.setHead([0, 0, 0, 0]);
    duck.setVelocity(-ly * 0.3, -lx * 0.2, -rx * 1.5);
  }
}

// Keyboard: same keys as scripts/infer_policy.py where they exist.
const keyVel = { x: 0, y: 0, w: 0 };
addEventListener('keydown', (e) => {
  if (!app || e.repeat) return;
  const d = app.duck;
  const k = e.key.toLowerCase();
  const map = {
    arrowup: () => (keyVel.x = 0.3), arrowdown: () => (keyVel.x = -0.3),
    arrowleft: () => (keyVel.y = 0.2), arrowright: () => (keyVel.y = -0.2),
    a: () => (keyVel.w = 1.5), e: () => (keyVel.w = -1.5),
    ' ': () => Object.assign(keyVel, { x: 0, y: 0, w: 0 }),
    k: () => d.trigger('kick_left'), l: () => d.trigger('kick_right'), r: () => d.trigger('roulade'),
    g: () => d.trigger('ground_pick'), y: () => d.toggleSit(), f: () => d.toggleFlamingo(), p: () => d.push(), x: () => resetInPlace(),
  };
  if (!map[k]) return;
  e.preventDefault();
  map[k]();
  d.setVelocity(keyVel.x, keyVel.y, keyVel.w);
});

// Fixed-rate 50 Hz control in sim time, decoupled from the display rate.
let simAcc = 0, simBusy = false;
function advanceSim(dt) {
  simAcc = Math.min(simAcc + dt, 0.1); // never try to catch up more than 100 ms
  if (simBusy || simAcc < CONTROL_DT) return;
  simBusy = true;
  (async () => {
    while (simAcc >= CONTROL_DT) {
      simAcc -= CONTROL_DT;
      await app.duck.step();
    }
  })().catch((e) => log(`sim error: ${e.message}`)).finally(() => { simBusy = false; });
}

function hudLines() {
  const d = app.duck;
  const v = d.velCmd.map((x) => x.toFixed(2)).join(' ');
  return [
    d.current.replace('_', ' '),
    placed ? `cmd  ${v}` : 'Aim + right trigger to place',
    lastLog,
    'A/X kick · B roll · Y pick · LT sit',
    'L stick click: one leg',
  ];
}

let lastT = null;
renderer.setAnimationLoop((t, frame) => {
  const dt = lastT === null ? 0 : Math.min((t - lastT) / 1000, 0.1);
  lastT = t;
  if (app) {
    const session = renderer.xr.getSession();
    if (frame && session) handleXRInput(session, frame);
    if (!session || placed) advanceSim(dt);
    // Auto-reset after 3 s on the ground (outside the roll, which goes through it).
    fallenFor = app.duck.fallen() && app.duck.current !== 'roulade' ? fallenFor + dt : 0;
    if (fallenFor > 3) { fallenFor = 0; resetInPlace(); log('fell — reset'); }
    app.view.update(app.duck.data, { ballVisible: app.duck.ballShown });
    // Keep the shadow camera on the duck (anchor frame: MuJoCo x,y -> three x,-z).
    const [x, y] = app.duck.trunkPos();
    sun.target.position.set(x, 0, -y);
    sun.position.set(x + 0.4, 1.5, -y + 0.6);
    if (session) hud.draw(hudLines());
  }
  renderer.render(scene, camera);
});

// ---------------------------------------------------------------- XR session
async function enterAR() {
  const session = await navigator.xr.requestSession('immersive-ar', {
    requiredFeatures: ['local-floor'],
    optionalFeatures: ['hit-test', 'plane-detection'],
  });
  scene.background = null;
  grid.visible = false;
  anchor.visible = false;
  placed = false;
  hitSource = null;
  hitSourceFor = null;
  session.addEventListener('end', () => {
    scene.background = previewBg;
    grid.visible = true;
    anchor.visible = true;
    anchor.position.set(0, 0, 0);
    anchor.rotation.set(0, 0, 0);
    reticle.visible = false;
    $enter.textContent = 'Enter AR';
  });
  await renderer.xr.setSession(session);
  $enter.textContent = 'In AR…';
}

$enter.addEventListener('click', () => enterAR().catch((e) => log(`AR failed: ${e.message}`)));

(async () => {
  try {
    const emulated = await setupEmulation();
    app = await loadEverything();
    window.microduck = { app, iwer: emulated, renderer }; // for devtools / automated checks
    anchor.add(app.view.root);
    const arOK = navigator.xr && (await navigator.xr.isSessionSupported('immersive-ar').catch(() => false));
    const parts = [
      emulated ? 'Emulating a Meta Quest 3 with IWER (synthetic room).' : arOK ? 'Passthrough AR ready.' : 'No WebXR AR here. Preview only.',
      'Preview: arrows walk, A/E turn, K/L/R/G/Y tricks.',
    ];
    if (app.missing.length) parts.push(`Missing policies: ${app.missing.join(', ')}`);
    $status.textContent = parts.join('\n');
    $enter.disabled = !arOK;
  } catch (e) {
    console.error(e);
    $status.textContent = `Failed to load: ${e.message}`;
  }
})();
