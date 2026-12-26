// Microduck simulation core: MuJoCo (WASM) + BAM XL330 actuators + ONNX policy
// switching. A JS port of microduck_rl/scripts/infer_policy.py
// (PolicyInference with --new-cmd-obs, projected gravity, BAM on).
// Runs in the browser and in Node (tools/check_js_sim.mjs), so it has no DOM
// or three.js dependency.

export const CONTROL_DT = 0.02; // 50 Hz policy
export const DECIMATION = 4; // 4 x 5 ms physics steps

const SWITCH_THRESHOLD = 0.05;
const GROUND_PICK_PERIOD = 4.0;
const BEHAVIOR_DURATION = { kick_left: 3.0, kick_right: 3.0, roulade: 2.0, flamingo: Infinity };
const FLAMINGO_LOWER_S = 2.0; // foot back down (~1.5 s) before standing takes over
const VEL_LIMITS = { xMax: 0.3, xMin: -0.3, yMax: 0.2, yMin: -0.2, ang: 1.5 };
export const HEAD_MAX = 1.4;
export const BODY_MAX = { xy: 0.02, z: 0.03, angle: (30 * Math.PI) / 180 };
const PUSH_MAX = 1.0;

/** Load the baked model (public/model) into a MuJoCo VFS. `read(path)` -> Uint8Array. */
export async function loadModel(M, read) {
  const vfs = new M.MjVFS();
  const meshes = JSON.parse(new TextDecoder().decode(await read('meshes.json')));
  await Promise.all(meshes.map(async (f) => vfs.addBuffer(`assets/${f}`, await read(`assets/${f}`))));
  vfs.addBuffer('microduck.xml', await read('microduck.xml'));
  const model = M.MjModel.from_xml_path('microduck.xml', vfs);
  vfs.delete();
  const bam = JSON.parse(new TextDecoder().decode(await read('bam.json')));
  return { model, bam };
}

/**
 * BAM voltage-controlled XL330 (M6 friction) — port of bam.mujoco.MujocoController
 * + bam.actuator.VoltageControlledActuator, with max_current=None as in
 * infer_policy.py.
 *
 * frictionMatch: 'dof' (default) scans DOF-friction constraints by DOF index,
 * as the training-time actuator (bam.mjlab.BamActuator) does. 'joint' copies
 * the CPU MujocoController, which compares efc_id against JOINT ids (off by 5
 * on a floating-base robot); only used to reproduce the Python reference.
 */
export class BamController {
  constructor(M, model, data, cfg, { frictionMatch = 'dof' } = {}) {
    this.M = M;
    this.model = model;
    this.data = data;
    this.cfg = cfg;
    this.f = cfg.friction;
    this.n = cfg.actuators.length;
    this.actIdx = cfg.actuators.map((n) => M.mj_name2id(model, M.mjtObj.mjOBJ_ACTUATOR.value, n));
    const trnid = model.actuator_trnid;
    this.jntIdx = this.actIdx.map((a) => trnid[2 * a]);
    this.qposIdx = this.jntIdx.map((j) => model.jnt_qposadr[j]);
    this.dofIdx = this.jntIdx.map((j) => model.jnt_dofadr[j]);
    this.matchIdx = frictionMatch === 'joint' ? this.jntIdx : this.dofIdx;
    this.FRICTION_DOF = M.mjtConstraint.mjCNSTR_FRICTION_DOF.value;
    this.qTarget = new Float64Array(this.n);
    this.prevTorque = new Float64Array(this.n);
    this.kpFw = cfg.kp_fw;
  }

  reset() {
    const qpos = this.data.qpos;
    for (let i = 0; i < this.n; i++) this.qTarget[i] = qpos[this.qposIdx[i]];
    this.prevTorque.fill(0);
  }

  update() {
    const { cfg, f, data, model } = this;
    const qpos = data.qpos, qvel = data.qvel, ctrl = data.ctrl;

    let vin = cfg.vin;
    if (cfg.vin_drop_gain) {
      let load = 0;
      for (let i = 0; i < this.n; i++) load += Math.abs(this.prevTorque[i]);
      vin = Math.max(vin - cfg.vin_drop_gain * load, cfg.vin_min ?? -Infinity);
    }
    const kt = cfg.kt, R = cfg.R;
    for (let i = 0; i < this.n; i++) {
      const q = qpos[this.qposIdx[i]], dq = qvel[this.dofIdx[i]];
      let duty = (this.qTarget[i] - q) * this.kpFw * cfg.error_gain;
      duty = Math.min(cfg.max_pwm, Math.max(-cfg.max_pwm, duty));
      const torque = (kt * vin * duty) / R - (kt * kt * dq) / R;
      ctrl[this.actIdx[i]] = torque;
      this.prevTorque[i] = torque;
    }

    // External torque on each gearbox = bias + constraints, minus our own
    // DOF-friction constraint force from the previous solve.
    const nefc = data.nefc;
    const efcId = data.efc_id, efcType = data.efc_type, efcForce = data.efc_force;
    const bias = data.qfrc_bias, cons = data.qfrc_constraint, act = data.qfrc_actuator;
    const fl = model.dof_frictionloss, damp = model.dof_damping;
    for (let i = 0; i < this.n; i++) {
      const dof = this.dofIdx[i], match = this.matchIdx[i];
      let fric = 0;
      for (let e = 0; e < nefc; e++) {
        if (efcType[e] === this.FRICTION_DOF && efcId[e] === match) fric += efcForce[e];
      }
      const ext = -bias[dof] + cons[dof] - fric;
      const mot = act[dof];
      const dq = qvel[dof];
      fl[dof] = frictionBudgetM6(f, mot, ext, dq);
      damp[dof] = f.friction_viscous;
    }
  }
}

/** bam.model.Model.compute_frictions for m6 (directional + stribeck + quadratic). */
export function frictionBudgetM6(f, mot, ext, dq) {
  const gear = Math.abs(ext * f.load_friction_external - mot * f.load_friction_motor);
  const gearS = Math.abs(ext * f.load_friction_external_stribeck - mot * f.load_friction_motor_stribeck);
  const s = Math.exp(-Math.pow(Math.abs(dq / f.dtheta_stribeck), f.alpha));
  let fl = f.friction_base + gear;
  fl += s * f.friction_stribeck;
  fl += gearS * s;
  const enableQuad = Math.sign(ext) !== Math.sign(mot) ? 1 : 0;
  const dirMotor = Math.abs(ext) < Math.abs(mot) ? 1 : 0;
  const dirExt = Math.abs(ext) > Math.abs(mot) ? 1 : 0;
  const q2m = f.load_friction_external_quad * ext * ext;
  const q2e = f.load_friction_motor_quad * mot * mot;
  fl += s * (dirMotor * q2m + dirExt * q2e) * enableQuad;
  return fl;
}

function quatRotateInverse(q, v) {
  // vec - w*t + cross(xyz, t), t = 2*cross(xyz, vec)   (infer_policy.quat_rotate_inverse)
  const [w, x, y, z] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [
    v[0] - w * tx + (y * tz - z * ty),
    v[1] - w * ty + (z * tx - x * tz),
    v[2] - w * tz + (x * ty - y * tx),
  ];
}

/**
 * The duck: physics + controller + policy state machine.
 * `sessions` maps policy names (walking, standing, sitstand, ground_pick,
 * kick_left, kick_right, roulade, flamingo) to opaque session objects; `run(session,
 * Float32Array obs) -> Promise<Float32Array action>` evaluates one.
 */
export class Duck {
  constructor(M, model, bam, sessions, run, opts = {}) {
    this.M = M;
    this.model = model;
    this.data = new M.MjData(model);
    this.bamCfg = bam;
    this.sessions = sessions;
    this.run = run;
    this.log = opts.log ?? (() => {});
    this.ctrl = new BamController(M, model, this.data, bam, opts);
    this.n = model.nu;
    this.defaultPose = Float32Array.from(bam.default_pose);

    const id = (type, name) => M.mj_name2id(model, M.mjtObj[type].value, name);
    this.trunkBody = id('mjOBJ_BODY', 'trunk_base');
    const trunkJnt = id('mjOBJ_JOINT', 'trunk_base_freejoint');
    this.trunkQpos = model.jnt_qposadr[trunkJnt];
    this.trunkQvel = model.jnt_dofadr[trunkJnt];
    const gyro = id('mjOBJ_SENSOR', 'imu_ang_vel');
    this.gyroAdr = model.sensor_adr[gyro];
    const ball = id('mjOBJ_JOINT', 'ball_free');
    this.ballQpos = ball >= 0 ? model.jnt_qposadr[ball] : null;
    this.ballQvel = ball >= 0 ? model.jnt_dofadr[ball] : null;

    this.reset();
  }

  has(name) {
    return !!this.sessions[name];
  }

  /** Put the duck back at the origin in the default pose and restart standing. */
  reset({ x = 0, y = 0, yaw = 0 } = {}) {
    const { M, model, data } = this;
    M.mj_resetData(model, data);
    const qpos = data.qpos;
    const a = this.trunkQpos;
    qpos[a] = x;
    qpos[a + 1] = y;
    qpos[a + 2] = this.bamCfg.init_trunk_z;
    qpos[a + 3] = Math.cos(yaw / 2);
    qpos[a + 4] = 0;
    qpos[a + 5] = 0;
    qpos[a + 6] = Math.sin(yaw / 2);
    for (let i = 0; i < this.n; i++) qpos[this.ctrl.qposIdx[i]] = this.defaultPose[i];
    if (this.ballQpos !== null) {
      // Park the ball out of the way until a kick places it.
      qpos.set([x - 0.6, y + 0.6, this.bamCfg.ball.radius, 1, 0, 0, 0], this.ballQpos);
    }
    this.ballShown = false; // the view hides the ball until a kick places it
    this.ctrl.reset();
    this.ctrl.qTarget.set(this.defaultPose);
    M.mj_forward(model, data);

    this.lastAction = new Float32Array(this.n);
    this.velCmd = [0, 0, 0];
    this.headOffset = [0, 0, 0, 0];
    this.bodyCmd = [0, 0, 0, 0, 0, 0];
    this.command = new Float32Array(13);
    this.sitMode = false;
    this.groundPickMode = false;
    this.groundPickPhase = 0;
    this.behaviorMode = null;
    this.behaviorTimeLeft = 0;
    this.flamingoUp = false;
    this.flamingoSide = -1; // +1 left leg lifted, -1 right; alternates, left first
    this.time = 0;
    this.current = this.has('walking') ? 'walking' : this.has('standing') ? 'standing' : 'sitstand';
    this._updateSession();
    this._updateCommand();
  }

  // --- command building (PolicyInference._update_command, new_cmd_obs) ---
  _updateCommand() {
    const cmd = new Float32Array(13);
    if (this.behaviorMode === null) {
      if (this.current === 'walking') cmd.set(this.velCmd, 0);
      else if (this.current === 'sitstand') cmd[0] = this.sitMode ? 1 : 0;
      cmd.set(this.headOffset, 3);
      cmd.set(this.bodyCmd, 7);
    } else if (this.behaviorMode === 'flamingo') {
      cmd[0] = this.flamingoUp ? 1 : 0;
      cmd[1] = this.flamingoSide;
    }
    if (this.groundPickMode) {
      cmd[0] = Math.cos(2 * Math.PI * this.groundPickPhase);
      cmd[1] = Math.sin(2 * Math.PI * this.groundPickPhase);
      cmd[2] = 0;
    }
    this.command = cmd;
  }

  _updateSession() {
    if (!(this.has('walking') && this.has('standing'))) return;
    if (this.groundPickMode || this.sitMode || this.behaviorMode !== null) return;
    const mag = Math.hypot(...this.velCmd);
    const want = mag <= SWITCH_THRESHOLD ? 'standing' : 'walking';
    if (want !== this.current && (this.current === 'walking' || this.current === 'standing' || this.current === 'sitstand')) {
      this.current = want;
      this.log(`policy → ${want}`);
    }
  }

  _backToLocomotion() {
    this.velCmd = [0, 0, 0];
    this.current = this.has('walking') ? 'walking' : this.has('standing') ? 'standing' : 'sitstand';
    this._updateSession();
  }

  /** Twist command, clamped to the training ranges. Ignored mid-trick. */
  setVelocity(vx, vy, wz) {
    if (this.behaviorMode || this.groundPickMode || this.sitMode) return;
    const L = VEL_LIMITS;
    const v = [
      Math.min(L.xMax, Math.max(L.xMin, vx)),
      Math.min(L.yMax, Math.max(L.yMin, vy)),
      Math.min(L.ang, Math.max(-L.ang, wz)),
    ];
    // Like a key press in infer_policy: only a CHANGE re-evaluates the policy
    // switch (so a held-zero stick doesn't yank sitstand mid-rise).
    if (v.every((x, i) => Math.abs(x - this.velCmd[i]) < 1e-4)) return;
    this.velCmd = v;
    this._updateSession();
    this._updateCommand();
  }

  setHead(offset) {
    this.headOffset = offset.map((v) => Math.min(HEAD_MAX, Math.max(-HEAD_MAX, v)));
    this._updateCommand();
  }

  setBody(cmd) {
    const caps = [BODY_MAX.xy, BODY_MAX.xy, BODY_MAX.z, BODY_MAX.angle, BODY_MAX.angle, BODY_MAX.angle];
    this.bodyCmd = cmd.map((v, i) => Math.min(caps[i], Math.max(-caps[i], v)));
    this._updateCommand();
  }

  busy() {
    return this.behaviorMode || (this.groundPickMode && 'ground_pick') || null;
  }

  trigger(name) {
    if (!this.has(name)) return this.log(`${name}: policy not loaded`);
    if (this.busy()) return this.log(`${name}: busy with ${this.busy()}`);
    if (this.sitMode) return this.log(`${name}: stand up first`);
    if (name === 'ground_pick') {
      this.groundPickMode = true;
      this.groundPickPhase = 0;
      this.current = 'ground_pick';
    } else {
      if (name.startsWith('kick')) this._placeBall(name);
      this.behaviorMode = name;
      this.behaviorTimeLeft = BEHAVIOR_DURATION[name];
      this.velCmd = [0, 0, 0];
      this.current = name;
    }
    this.log(`${name} ▶`);
    this._updateCommand();
  }

  /**
   * Lift a leg (the other one each time), or lower it if it is up. Pressed
   * again while the leg is coming down, the same one goes back up.
   */
  toggleFlamingo() {
    if (this.behaviorMode !== 'flamingo') {
      this.trigger('flamingo');
      if (this.behaviorMode !== 'flamingo') return;
      this.flamingoSide = -this.flamingoSide;
      this.flamingoUp = true;
    } else {
      this.flamingoUp = !this.flamingoUp;
      this.behaviorTimeLeft = this.flamingoUp ? Infinity : FLAMINGO_LOWER_S;
    }
    this.log(`${this.flamingoSide > 0 ? 'left' : 'right'} leg ${this.flamingoUp ? '▲' : '▼'}`);
    this._updateCommand();
  }

  toggleSit() {
    if (!this.has('sitstand')) return this.log('sit: policy not loaded');
    if (this.busy()) return this.log(`sit: busy with ${this.busy()}`);
    this.sitMode = !this.sitMode;
    if (this.sitMode) {
      this.velCmd = [0, 0, 0];
      this.current = 'sitstand';
    }
    this.log(this.sitMode ? 'sit ▼' : 'stand ▲');
    this._updateCommand();
  }

  push() {
    const a = Math.random() * 2 * Math.PI;
    const qvel = this.data.qvel;
    qvel[this.trunkQvel] = PUSH_MAX * Math.cos(a);
    qvel[this.trunkQvel + 1] = PUSH_MAX * Math.sin(a);
    this.log('push!');
  }

  _placeBall(behavior) {
    if (this.ballQpos === null) return;
    const qpos = this.data.qpos, qvel = this.data.qvel;
    const a = this.trunkQpos;
    const yaw = this.trunkYaw();
    const { offset_x, offset_abs_y, radius } = this.bamCfg.ball;
    const oy = behavior === 'kick_right' ? -offset_abs_y : offset_abs_y;
    const bx = qpos[a] + Math.cos(yaw) * offset_x - Math.sin(yaw) * oy;
    const by = qpos[a + 1] + Math.sin(yaw) * offset_x + Math.cos(yaw) * oy;
    qpos.set([bx, by, radius, 1, 0, 0, 0], this.ballQpos);
    this.ballShown = true;
    for (let i = 0; i < 6; i++) qvel[this.ballQvel + i] = 0;
  }

  trunkYaw() {
    const q = this.data.qpos, a = this.trunkQpos;
    const [w, x, y, z] = [q[a + 3], q[a + 4], q[a + 5], q[a + 6]];
    return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  }

  trunkPos() {
    const q = this.data.qpos, a = this.trunkQpos;
    return [q[a], q[a + 1], q[a + 2]];
  }

  /** Fallen = trunk tilted past ~70° (gravity's body-z component). */
  fallen() {
    return this._projectedGravity()[2] > -0.35;
  }

  _projectedGravity() {
    const xq = this.data.xquat, b = 4 * this.trunkBody;
    return quatRotateInverse([xq[b], xq[b + 1], xq[b + 2], xq[b + 3]], [0, 0, -1]);
  }

  observation() {
    const { data, n } = this;
    const obs = new Float32Array(6 + 3 * n + 13);
    const sd = data.sensordata;
    obs[0] = sd[this.gyroAdr];
    obs[1] = sd[this.gyroAdr + 1];
    obs[2] = sd[this.gyroAdr + 2];
    obs.set(this._projectedGravity(), 3);
    const qpos = data.qpos, qvel = data.qvel;
    for (let i = 0; i < n; i++) {
      obs[6 + i] = qpos[this.ctrl.qposIdx[i]] - this.defaultPose[i];
      obs[6 + n + i] = qvel[this.ctrl.dofIdx[i]];
    }
    obs.set(this.lastAction, 6 + 2 * n);
    obs.set(this.command, 6 + 3 * n);
    return obs;
  }

  /** One 50 Hz control step: timers, policy inference, 4 physics substeps. */
  async step() {
    if (this.groundPickMode) {
      const p = this.groundPickPhase + CONTROL_DT / GROUND_PICK_PERIOD;
      if (p >= 0.7) {
        this.groundPickMode = false;
        this._backToLocomotion();
        this.log('ground_pick done');
      } else this.groundPickPhase = p;
      this._updateCommand();
    }
    if (this.behaviorMode !== null) {
      this.behaviorTimeLeft -= CONTROL_DT;
      if (this.behaviorTimeLeft <= 0) {
        this.log(`${this.behaviorMode} done`);
        this.behaviorMode = null;
        this._backToLocomotion();
        this._updateCommand();
      }
    }

    const obs = this.observation();
    const action = await this.run(this.sessions[this.current], obs);
    this.lastAction = Float32Array.from(action);
    for (let i = 0; i < this.n; i++) this.ctrl.qTarget[i] = this.defaultPose[i] + action[i];

    for (let k = 0; k < DECIMATION; k++) {
      this.ctrl.update();
      this.M.mj_step(this.model, this.data);
    }
    this.time += CONTROL_DT;
    return { obs, action };
  }
}
