#!/usr/bin/env python3
"""Microduck MuJoCo sim + control panel.

Same physics and policies as microduck_rl/scripts/infer_policy.py (BAM M6
XL330 actuators, 50 Hz policies, the 61-D observation), but driven from a
Tk panel instead of terminal keys:

  * Duck tab-side: velocity / head / body sliders and buttons for sit,
    ground pick, kicks, roulade, push and reset.
  * Motors side: one slider per servo spanning that joint's full range.
    In "Policy" mode the sliders follow the joints live. Dragging one (or
    picking "Motors" mode) pauses the policy and drives the servos straight
    from the sliders; "Hang in air" holds the trunk up so the legs move freely.

The panel is a separate process (ui.py): on macOS the MuJoCo viewer owns the
main thread under mjpython, and Tk must own its own. They talk JSON lines
over stdin/stdout.

Run from the repo root with ./run.sh.
"""

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RL_DIR = os.path.join(ROOT, "microduck_rl")
sys.path.insert(0, os.path.join(RL_DIR, "scripts"))

import infer_policy as ip  # noqa: E402  (needs the sys.path entry above)

POLICY_FILES = {
    "walking": "alpha_walking.onnx",
    "standing": "alpha_stand.onnx",
    "sitstand": "alpha_sitstand.onnx",
    "ground_pick": "alpha_ground_pick.onnx",
    "roulade": "roulade.onnx",
    "kick_left": "ball_kick_left.onnx",
    "kick_right": "ball_kick_right.onnx",
}

DECIMATION = 4
TIMESTEP = 0.005
CONTROL_DT = DECIMATION * TIMESTEP
STAND_Z = 0.125
HANG_Z = 0.26
PUSH_SPEED = 1.0
SWEEP_SECONDS = 3.0
STATE_HZ = 20


def yaw_of(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def smoothstep(a, b, s):
    s = min(max(s, 0.0), 1.0)
    return a + (b - a) * (3 * s * s - 2 * s * s * s)


class Panel:
    """The Tk panel subprocess, seen from the sim side."""

    def __init__(self):
        self.commands = queue.Queue()
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "ui.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.commands.put(json.loads(line))
            except json.JSONDecodeError:
                pass

    def send(self, msg):
        if self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def poll(self):
        while True:
            try:
                yield self.commands.get_nowait()
            except queue.Empty:
                return

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


class Sim:
    def __init__(self, policies_dir, keep_bam_friction_bug=False):
        paths = {}
        for name, fname in POLICY_FILES.items():
            p = os.path.join(policies_dir, fname)
            if not os.path.exists(p):
                sys.exit(f"Missing policy: {p}")
            paths[name] = p

        bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, 0.0)
        self.model, self.data, self.bam, _ = ip.load_mujoco_with_bam(
            ip.MICRODUCK_BALL_XML, bam_model, TIMESTEP, 0.1, ip.BAM_VIN_MIN)
        if not keep_bam_friction_bug:
            # bam.mujoco.MujocoController matches the DOF-friction constraint
            # rows (efc_id = DOF index) against JOINT indices, off by 5 because
            # of the floating base, so each servo's friction is read from the
            # wrong joint. Training (bam.mjlab) matches by DOF. With the bug the
            # sitstand policy can't stand back up; with this fix it does.
            # joint_indexes is only used for that match after __init__.
            self.bam.joint_indexes = [int(i) for i in self.bam.dof_indexes]
        self.policy = ip.PolicyInference(
            self.model, self.data, bam_ctrl=self.bam,
            walking_onnx_path=paths["walking"],
            standing_onnx_path=paths["standing"],
            sitstand_onnx_path=paths["sitstand"],
            ground_pick_onnx_path=paths["ground_pick"],
            kick_left_onnx_path=paths["kick_left"],
            kick_right_onnx_path=paths["kick_right"],
            roulade_onnx_path=paths["roulade"],
            use_projected_gravity=True, new_cmd_obs=True,
        )
        m = self.model
        self.n = m.nu
        self.joint_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0]))
            for i in range(self.n)
        ]
        self.ranges = [
            [float(v) for v in m.jnt_range[int(m.actuator_trnid[i, 0])]] for i in range(self.n)
        ]
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.qadr = int(m.jnt_qposadr[jid])
        self.vadr = int(m.jnt_dofadr[jid])
        self.jq = np.array(self.policy.joint_qpos_indices)

        self.mode = "policy"          # "policy" | "motors"
        self.hang = True
        self.motor_targets = self.policy.default_pose.copy()
        self.sweep = None             # (joint index, start time) while sweeping
        self.hang_pose = None
        self.reset(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ state
    def trunk_xy_yaw(self):
        q = self.data.qpos
        return float(q[self.qadr]), float(q[self.qadr + 1]), yaw_of(q[self.qadr + 3:self.qadr + 7])

    def reset(self, x=None, y=None, yaw=None):
        cx, cy, cyaw = self.trunk_xy_yaw()
        x, y, yaw = (cx if x is None else x), (cy if y is None else y), (cyaw if yaw is None else yaw)
        d, p = self.data, self.policy
        d.qvel[:] = 0
        d.qpos[self.qadr:self.qadr + 3] = [x, y, STAND_Z]
        d.qpos[self.qadr + 3:self.qadr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qpos[self.jq] = p.default_pose
        self.bam.reset(d.qpos)
        p.set_position_targets(p.default_pose)
        # Policy state back to plain standing.
        p.sit_mode = p.ground_pick_mode = p.slope_mode = False
        p.behavior_mode = None
        p.last_action[:] = 0
        p.vel_cmd[:] = 0
        p.current_policy, p.ort_session = "standing", p.standing_session
        p._update_command()
        mujoco.mj_forward(self.model, d)

    def set_mode(self, mode):
        if mode == self.mode:
            return
        self.mode = mode
        self.sweep = None
        if mode == "motors":
            self.motor_targets = self.data.qpos[self.jq].copy()
            self._grab_hang_pose()
            print("Motors mode: policy paused, servos follow the sliders")
        else:
            self.reset()
            print("Policy mode: duck reset standing")

    def _grab_hang_pose(self):
        x, y, yaw = self.trunk_xy_yaw()
        self.hang_pose = np.array([x, y, HANG_Z, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])

    # --------------------------------------------------------------- commands
    def handle(self, c):
        p = self.policy
        t = c.get("type")
        if t == "vel":
            # Same as PolicyInference.set_vel_cmd, without the print per tick.
            if self.mode == "policy" and not (p.behavior_mode or p.ground_pick_mode or p.sit_mode):
                p.vel_cmd = np.array(c["v"], dtype=np.float32)
                p._update_policy_session()
                p._update_command()
        elif t == "head":
            p.head_offset[:] = c["v"]
            p._update_command()
        elif t == "body":
            p.body_cmd[:] = c["v"]
            p._update_command()
        elif t == "sit":
            if self.mode == "policy":
                p.toggle_sit()
        elif t == "ground_pick":
            if self.mode == "policy":
                p.trigger_ground_pick()
        elif t in ("kick_left", "kick_right", "roulade"):
            if self.mode == "policy":
                p.trigger_behavior(t)
        elif t == "push":
            a = np.random.uniform(0, 2 * np.pi)
            self.data.qvel[self.vadr:self.vadr + 2] = [PUSH_SPEED * np.cos(a), PUSH_SPEED * np.sin(a)]
        elif t == "reset":
            if self.mode == "motors":
                self.motor_targets = p.default_pose.copy()
                self.sweep = None
            else:
                self.reset()
        elif t == "mode":
            self.set_mode(c["mode"])
        elif t == "motor":
            self.set_mode("motors")
            self.sweep = None
            i = int(c["i"])
            lo, hi = self.ranges[i]
            self.motor_targets[i] = float(np.clip(c["q"], lo, hi))
        elif t == "default_pose":
            self.set_mode("motors")
            self.sweep = None
            self.motor_targets = p.default_pose.copy()
        elif t == "hang":
            self.hang = bool(c["on"])
            if self.hang:
                self._grab_hang_pose()
        elif t == "sweep":
            self.set_mode("motors")
            self.motor_targets = p.default_pose.copy()
            self.sweep = (int(c.get("i", 0)), self.data.time, bool(c.get("all", True)))

    def _advance_sweep(self):
        i, t0, all_joints = self.sweep
        s = (self.data.time - t0) / SWEEP_SECONDS
        if s >= 1.0:
            self.motor_targets[i] = self.policy.default_pose[i]
            if all_joints and i + 1 < self.n:
                self.sweep = (i + 1, self.data.time, True)
            else:
                self.sweep = None
            return
        d = self.policy.default_pose[i]
        lo, hi = self.ranges[i]
        # default -> max -> min -> default, eased between keyframes
        k = s * 3
        keys = [d, hi, lo, d]
        seg = min(int(k), 2)
        self.motor_targets[i] = smoothstep(keys[seg], keys[seg + 1], k - seg)

    # ------------------------------------------------------------------- step
    def step(self):
        p = self.policy
        if self.mode == "policy":
            p.update_ground_pick_phase(CONTROL_DT)
            p.update_behavior(CONTROL_DT)
            p.apply_action(p.infer())
        else:
            if self.sweep:
                self._advance_sweep()
            p.set_position_targets(self.motor_targets)

        for _ in range(DECIMATION):
            if self.mode == "motors" and self.hang:
                self.data.qpos[self.qadr:self.qadr + 7] = self.hang_pose
                self.data.qvel[self.vadr:self.vadr + 6] = 0
            self.bam.update()
            mujoco.mj_step(self.model, self.data)

    def state(self):
        p = self.policy
        return {
            "type": "state",
            "mode": self.mode,
            "policy": p.current_policy,
            "sit": bool(p.sit_mode),
            "z": float(self.data.qpos[self.qadr + 2]),
            "t": float(self.data.time),
            "q": [float(v) for v in self.data.qpos[self.jq]],
            "target": [float(v) for v in self.motor_targets],
            "sweep": self.sweep[0] if self.sweep else None,
            "hang": self.hang,
        }

    def info(self):
        p = self.policy
        return {
            "type": "info",
            "joints": self.joint_names,
            "ranges": self.ranges,
            "default": [float(v) for v in p.default_pose],
            "vel_max": [p.vel_max_x, p.vel_max_y, p.vel_max_ang],
            "head_max": [1.1, 1.1, 1.4, 0.31],
            "body_max": [ip.BODY_CMD_MAX_XY, ip.BODY_CMD_MAX_XY, ip.BODY_CMD_MAX_Z,
                         ip.BODY_CMD_MAX_ANGLE, ip.BODY_CMD_MAX_ANGLE, ip.BODY_CMD_MAX_ANGLE],
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", default=os.path.join(ROOT, "policies"),
                    help="folder holding the 7 ONNX policies (default: ../policies)")
    ap.add_argument("--bam-joint-friction", action="store_true",
                    help="keep bam.mujoco's joint-index friction matching (what infer_policy.py "
                         "does) instead of the DOF matching used in training")
    args = ap.parse_args()
    policies_dir = os.path.abspath(args.policies)

    os.chdir(RL_DIR)  # infer_policy's scene paths are relative to microduck_rl
    sim = Sim(policies_dir, keep_bam_friction_bug=args.bam_joint_friction)
    # Velocity limits as in infer_policy.main() for the walking robot.
    sim.policy.vel_max_x, sim.policy.vel_max_y, sim.policy.vel_max_ang = 0.3, 0.2, 1.5

    panel = Panel()
    panel.send(sim.info())
    print("\nControl panel open. Close the MuJoCo viewer (or Ctrl+C here) to quit.\n")

    state_every = max(1, round(1.0 / (STATE_HZ * CONTROL_DT)))
    steps = 0
    try:
        with mujoco.viewer.launch_passive(sim.model, sim.data,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            while viewer.is_running():
                t0 = time.time()
                for c in panel.poll():
                    if c.get("type") == "quit":
                        viewer.close()
                        break
                    with viewer.lock():
                        sim.handle(c)
                with viewer.lock():
                    sim.step()
                viewer.sync()
                steps += 1
                if steps % state_every == 0:
                    panel.send(sim.state())
                time.sleep(max(0.0, CONTROL_DT - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        panel.close()


if __name__ == "__main__":
    main()
