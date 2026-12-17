#!/usr/bin/env python3
"""Headless deterministic rollout with infer_policy.py's own classes (BAM on).

Produces tools/reference_rollout.json: trunk qpos + first observation at every
50 Hz control step under a fixed command schedule. tools/check_js_sim.mjs runs
the JS port on the same schedule and compares, so the web sim is checked
against the Python deployment rehearsal rather than eyeballed.

Run from the repo root:  .venv/bin/python microduck_xr/tools/reference_rollout.py
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RL = ROOT / "microduck_rl"
sys.path.insert(0, str(RL / "scripts"))
import infer_policy as ip  # noqa: E402

POL = ROOT / "policies"
# (start time [s], vel cmd) — standing, walk forward, turn, stop.
SCHEDULE = [(0.0, (0.0, 0.0, 0.0)), (1.0, (0.3, 0.0, 0.0)), (3.0, (0.0, 0.0, 1.5)),
            (4.0, (0.0, 0.0, 0.0))]
DURATION = 5.0


def main():
    bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, None)
    model, data, bam_ctrl, _ = ip.load_mujoco_with_bam(
        str(RL / ip.MICRODUCK_BALL_XML), bam_model, 0.005, 0.1, ip.BAM_VIN_MIN)
    policy = ip.PolicyInference(
        model, data, walking_onnx_path=str(POL / "alpha_walking.onnx"), bam_ctrl=bam_ctrl,
        standing_onnx_path=str(POL / "alpha_stand.onnx"), use_projected_gravity=True,
        new_cmd_obs=True)

    adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")]
    data.qpos[adr:adr + 3] = [0, 0, 0.125]
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    for i, q in enumerate(policy.joint_qpos_indices):
        data.qpos[q] = policy.default_pose[i]
    bam_ctrl.reset(data.qpos)
    policy.set_position_targets(policy.default_pose)
    mujoco.mj_forward(model, data)

    steps = []
    n = int(round(DURATION / 0.02))
    sched = list(SCHEDULE)
    for k in range(n):
        t = k * 0.02
        while sched and t >= sched[0][0] - 1e-9:
            policy.set_vel_cmd(*sched.pop(0)[1])
        obs = policy.get_observations()
        action = policy.infer()
        policy.apply_action(action)
        steps.append({"t": t, "policy": policy.current_policy, "obs": obs.tolist(),
                      "action": action.tolist(), "qpos": data.qpos[adr:adr + 7].tolist()})
        for _ in range(4):
            bam_ctrl.update()
            mujoco.mj_step(model, data)

    out = Path(__file__).with_name("reference_rollout.json")
    out.write_text(json.dumps({"schedule": SCHEDULE, "steps": steps}))
    last = steps[-1]["qpos"]
    print(f"wrote {out}: {n} steps, final trunk xyz=({last[0]:.3f}, {last[1]:.3f}, {last[2]:.3f})")


if __name__ == "__main__":
    main()
