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
  * Choreography: save the motor pose as a keyframe (one per beat) and play
    the keyframes back open-loop, hanging or on the floor. See choreo.py.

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
from choreo import BPM_RANGE, Choreo  # noqa: E402

POLICY_FILES = {
    "walking": "alpha_walking.onnx",
    "standing": "alpha_stand.onnx",
    "sitstand": "alpha_sitstand.onnx",
    "ground_pick": "alpha_ground_pick.onnx",
    "roulade": "roulade.onnx",
    "kick_left": "ball_kick_left.onnx",
    "kick_right": "ball_kick_right.onnx",
    "flamingo": "flamingo_cycle.onnx",
    "salsa": "salsa.onnx",
    "salsa_basic": "salsa_basic.onnx",
}

DECIMATION = 4
TIMESTEP = 0.005
CONTROL_DT = DECIMATION * TIMESTEP
STAND_Z = 0.125
HANG_Z = 0.26
PUSH_SPEED = 1.0
SWEEP_SECONDS = 3.0
LEAD_IN_SECONDS = 1.0  # ease into the first keyframe when playback starts
STATE_HZ = 20
FLAMINGO_LOWER_SECONDS = 2.0  # foot back down (~1.5 s) before standing takes over
SALSA_PERIOD = 3.4  # seconds per loop; the policy was trained at 8.0
SALSA_BASIC_PERIOD = 5.0  # as trained; its choreography only works near this tempo
DANCES = ("salsa", "salsa_basic")
# MuJoCo's default of 1 lets a planted foot creep under any twisting force, so
# the duck slowly pivots on it. Same value as the salsa_basic training.
IMPRATIO = 10.0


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
    def __init__(self, policies_dir, choreo_path, keep_bam_friction_bug=False):
        paths = {}
        for name, fname in POLICY_FILES.items():
            p = os.path.join(policies_dir, fname)
            if not os.path.exists(p):
                sys.exit(f"Missing policy: {p}")
            paths[name] = p

        bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, 0.0)
        self.model, self.data, self.bam, _ = ip.load_mujoco_with_bam(
            ip.MICRODUCK_BALL_XML, bam_model, TIMESTEP, 0.1, ip.BAM_VIN_MIN)
        self.model.opt.impratio = IMPRATIO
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
        # infer_policy.py doesn't know these. They run as behaviors with no
        # time limit, which block the other commands like a kick does.
        for name in ("flamingo", *DANCES):
            self.policy.behavior_sessions[name] = ip.ort.InferenceSession(paths[name])
            self.policy.behavior_durations[name] = math.inf
        self.flamingo = [0.0, 0.0]    # [flag: 1 = leg up, side: +1 left / -1 right leg]
        self.salsa_phase = 0.0        # 0..1 through the current dance's loop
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
        self.play = None              # {"from", "t0", "beat"} during playback
        try:
            self.choreo = Choreo(choreo_path, self.joint_names, self.ranges)
        except (ValueError, KeyError, TypeError) as e:
            sys.exit(f"Can't read choreography {choreo_path}: {e!r}")
        self.choreo_changed = True    # tell the panel about the keyframes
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
        self.sweep = self.play = None
        if mode == "motors":
            self.policy.behavior_mode = None  # a dance or a lifted leg ends here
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
        elif t == "flamingo":
            if self.mode == "policy":
                self.toggle_flamingo(1.0 if c["leg"] == "left" else -1.0)
        elif t in DANCES:
            if self.mode == "policy":
                self.toggle_dance(t)
        elif t == "push":
            a = np.random.uniform(0, 2 * np.pi)
            self.data.qvel[self.vadr:self.vadr + 2] = [PUSH_SPEED * np.cos(a), PUSH_SPEED * np.sin(a)]
        elif t == "reset":
            if self.mode == "motors":
                self.motor_targets = p.default_pose.copy()
                self.sweep = self.play = None
            else:
                self.reset()
        elif t == "mode":
            self.set_mode(c["mode"])
        elif t == "motor":
            self.set_mode("motors")
            self.sweep = self.play = None
            i = int(c["i"])
            lo, hi = self.ranges[i]
            self.motor_targets[i] = float(np.clip(c["q"], lo, hi))
        elif t == "default_pose":
            self.set_mode("motors")
            self.sweep = self.play = None
            self.motor_targets = p.default_pose.copy()
        elif t == "hang":
            self.hang = bool(c["on"])
            if self.hang:
                self._grab_hang_pose()
            if self.play:
                self.start_play()  # restart, from standing if now on the floor
        elif t == "sweep":
            self.set_mode("motors")
            self.play = None
            self.motor_targets = p.default_pose.copy()
            self.sweep = (int(c.get("i", 0)), self.data.time, bool(c.get("all", True)))
        elif t == "play":
            self.start_play()
        elif t == "stop_play":
            self.play = None
        elif t == "bpm":
            self.choreo.set_bpm(c["v"])
        elif t in ("kf_save", "kf_replace", "kf_delete", "kf_show"):
            self._edit_keyframes(t, c.get("i"))

    # ----------------------------------------------------------- choreography
    def _edit_keyframes(self, t, i):
        frames = self.choreo.keyframes
        if t != "kf_save" and not (isinstance(i, int) and 0 <= i < len(frames)):
            return
        if t == "kf_show":
            self.set_mode("motors")
            self.sweep = self.play = None
            self.motor_targets = frames[i].copy()
            return
        if t == "kf_delete":
            self.play = None
            del frames[i]
        else:
            if self.play or self.sweep:
                return
            # In motors mode save what was asked for, not the sagging servos.
            q = self.motor_targets if self.mode == "motors" else self.data.qpos[self.jq]
            q = np.clip(q, self.choreo.lo, self.choreo.hi)
            if t == "kf_save":
                frames.append(q)
            else:
                frames[i] = q
        self.save_choreo()
        self.choreo_changed = True

    def save_choreo(self):
        try:
            self.choreo.save()
        except OSError as e:
            self.choreo.unsaved = True
            print(f"Could not save the choreography: {e}")

    def start_play(self):
        if len(self.choreo.keyframes) < 2:
            return
        self.set_mode("motors")
        self.sweep = None
        if not self.hang:
            self.reset()  # back on its feet, then ease into the first keyframe
            self.motor_targets = self.policy.default_pose.copy()
        self.play = {"from": self.motor_targets.copy(), "t0": self.data.time, "beat": 0.0}

    def _advance_play(self):
        pl = self.play
        s = (self.data.time - pl["t0"]) / LEAD_IN_SECONDS
        if s < 1.0:
            self.motor_targets = smoothstep(pl["from"], self.choreo.keyframes[0], s)
            return
        self.motor_targets = self.choreo.sample(pl["beat"])
        # Accumulated, so changing the BPM mid-dance doesn't jump.
        pl["beat"] = (pl["beat"] + CONTROL_DT * self.choreo.bpm / 60) % len(self.choreo.keyframes)

    def choreo_msg(self):
        return {"type": "choreo", "file": os.path.basename(self.choreo.path),
                "keyframes": [[float(v) for v in k] for k in self.choreo.keyframes]}

    def toggle_flamingo(self, side):
        """Lift a leg, or lower whichever one is up. Pressed again while the
        leg is coming down, it goes back up (the side can't change mid-way)."""
        p = self.policy
        if p.behavior_mode != "flamingo":
            p.trigger_behavior("flamingo")
            if p.behavior_mode == "flamingo":
                self.flamingo = [1.0, side]
        elif self.flamingo[0]:
            self.flamingo[0] = 0.0
            p.behavior_time_left = FLAMINGO_LOWER_SECONDS
        else:
            self.flamingo[0] = 1.0
            p.behavior_time_left = math.inf

    def toggle_dance(self, name):
        """Start a dance or stop it. The other dance has to be stopped first."""
        p = self.policy
        if p.behavior_mode == name:
            p.behavior_time_left = 0.0
        elif p.behavior_mode is None:
            p.trigger_behavior(name)
            self.salsa_phase = 0.0

    def _command_behavior(self, was):
        """Commands of the behaviors infer_policy.py doesn't know. ``was`` is
        the behavior that ran on the previous step."""
        p = self.policy
        if p.behavior_mode == "flamingo":
            # Every step: PolicyInference zeroes a behavior's command.
            p.command[:] = 0
            p.command[:2] = self.flamingo
        elif p.behavior_mode in DANCES:
            period = SALSA_PERIOD if p.behavior_mode == "salsa" else SALSA_BASIC_PERIOD
            a = 2 * math.pi * self.salsa_phase
            p.command[:] = 0
            p.command[:2] = math.cos(a), math.sin(a)
            self.salsa_phase = (self.salsa_phase + CONTROL_DT / period) % 1.0
        elif was in ("flamingo", *DANCES):
            p._update_policy_session()  # behaviors end on walking; go to standing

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
            was = p.behavior_mode
            p.update_behavior(CONTROL_DT)
            self._command_behavior(was)
            p.apply_action(p.infer())
        else:
            if self.sweep:
                self._advance_sweep()
            elif self.play:
                self._advance_play()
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
            "leg_up": p.behavior_mode == "flamingo" and bool(self.flamingo[0]),
            "dancing": p.behavior_mode if p.behavior_mode in DANCES else None,
            "z": float(self.data.qpos[self.qadr + 2]),
            "t": float(self.data.time),
            "q": [float(v) for v in self.data.qpos[self.jq]],
            "target": [float(v) for v in self.motor_targets],
            "sweep": self.sweep[0] if self.sweep else None,
            "hang": self.hang,
            "beat": int(self.play["beat"]) if self.play else None,
        }

    def info(self):
        p = self.policy
        return {
            "type": "info",
            "joints": self.joint_names,
            "ranges": self.ranges,
            "default": [float(v) for v in p.default_pose],
            "bpm": self.choreo.bpm,
            "bpm_range": BPM_RANGE,
            "vel_max": [p.vel_max_x, p.vel_max_y, p.vel_max_ang],
            "head_max": [1.1, 1.1, 1.4, 0.31],
            "body_max": [ip.BODY_CMD_MAX_XY, ip.BODY_CMD_MAX_XY, ip.BODY_CMD_MAX_Z,
                         ip.BODY_CMD_MAX_ANGLE, ip.BODY_CMD_MAX_ANGLE, ip.BODY_CMD_MAX_ANGLE],
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", default=os.path.join(ROOT, "policies"),
                    help="folder holding the 10 ONNX policies (default: ../policies)")
    ap.add_argument("--choreo", default=os.path.join(ROOT, "choreographies", "salsa.json"),
                    help="choreography file to edit and play, created on the first saved "
                         "keyframe (default: ../choreographies/salsa.json)")
    ap.add_argument("--bam-joint-friction", action="store_true",
                    help="keep bam.mujoco's joint-index friction matching (what infer_policy.py "
                         "does) instead of the DOF matching used in training")
    args = ap.parse_args()
    policies_dir = os.path.abspath(args.policies)
    choreo_path = os.path.abspath(args.choreo)

    os.chdir(RL_DIR)  # infer_policy's scene paths are relative to microduck_rl
    sim = Sim(policies_dir, choreo_path, keep_bam_friction_bug=args.bam_joint_friction)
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
                if sim.choreo_changed:
                    sim.choreo_changed = False
                    panel.send(sim.choreo_msg())
                steps += 1
                if steps % state_every == 0:
                    panel.send(sim.state())
                time.sleep(max(0.0, CONTROL_DT - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        if sim.choreo.unsaved and sim.choreo.keyframes:  # BPM moved since the last save
            sim.save_choreo()
        panel.close()


if __name__ == "__main__":
    main()
