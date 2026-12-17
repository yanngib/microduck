#!/usr/bin/env python3
"""Bake the microduck scene into a self-contained model for the WebXR sim.

Mirrors scripts/infer_policy.py::load_mujoco_with_bam (what the policies are
trained against): the 14 servo position actuators become torque motors with the
BAM voltage-bounded forcerange, joint damping/frictionloss are zeroed (the JS
BAM controller rewrites them every physics step), the stiff friction constraint
is applied and the XL330 armature is set. Timestep 5 ms (decimation 4 -> 50 Hz).

Uses scene_ball.xml (robot + 70 mm kick ball). The floor plane stays for
collision; the web app hides it so the real floor shows through passthrough.

Also writes bam.json: the constants the JS BAM controller needs, read from the
installed bam package so they can't drift from the Python rehearsal.

Run from the repo root:  .venv/bin/python microduck_xr/tools/build_model.py
"""

import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RL = ROOT / "microduck_rl"
sys.path.insert(0, str(RL / "scripts"))
import infer_policy as ip  # noqa: E402  (constants only, no side effects)

SCENE = RL / "src/mjlab_microduck/robot/microduck/scene_ball.xml"
OUT = ROOT / "microduck_xr/public/model"


def main():
    bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, None)
    act = bam_model.actuator
    kt, R = bam_model.kt.value, bam_model.R.value
    force_limit = act.vin * kt / R
    armature = act.get_extra_inertia()

    spec = mujoco.MjSpec.from_file(str(SCENE))
    names = []
    for a in spec.actuators:
        tgt = a.target
        if tgt.startswith("passive_"):
            continue
        a.set_to_motor()
        a.forcelimited = True
        a.forcerange = (-force_limit, force_limit)
        a.ctrllimited = False
        a.gear = [1.0, 0, 0, 0, 0, 0]
        names.append(a.name)
        j = spec.joint(tgt)
        j.damping = np.zeros((3, 1))
        j.frictionloss = 0.0
        j.solref_friction = ip.BAM_STIFF_SOLREF_FRICTION
        j.solimp_friction = ip.BAM_STIFF_SOLIMP_FRICTION
        j.armature = armature  # MujocoController sets dof_armature at runtime

    spec.option.timestep = 0.005
    model = spec.compile()

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "assets").mkdir(parents=True)
    spec.meshdir = "assets"
    for m in spec.meshes:
        src = SCENE.parent / "assets" / Path(m.file).name
        shutil.copy(src, OUT / "assets" / src.name)
        m.file = src.name
    (OUT / "microduck.xml").write_text(spec.to_xml())

    # Sanity: the exported XML must compile to the same model.
    reloaded = mujoco.MjModel.from_xml_path(str(OUT / "microduck.xml"))
    assert reloaded.nu == model.nu == 14, reloaded.nu
    assert np.allclose(reloaded.dof_armature, model.dof_armature)

    bam = {
        "actuators": names,
        "kt": kt,
        "R": R,
        "vin": act.vin,
        "kp_fw": act.kp,
        "error_gain": act.error_gain,
        "max_pwm": act.max_pwm,
        "vin_drop_gain": 0.1,  # infer_policy --vin-drop-gain default
        "vin_min": ip.BAM_VIN_MIN,
        "friction": {k: p.value for k, p in bam_model.get_parameters().items()},
        "default_pose": ip.DEFAULT_POSE.tolist(),
        "init_trunk_z": 0.125,
        "ball": {"offset_x": ip.BALL_OFFSET_X, "offset_abs_y": ip.BALL_OFFSET_ABS_Y,
                 "radius": ip.BALL_RADIUS},
    }
    (OUT / "bam.json").write_text(json.dumps(bam, indent=2))
    meshes = sorted(p.name for p in (OUT / "assets").iterdir())
    (OUT / "meshes.json").write_text(json.dumps(meshes))
    size = sum(p.stat().st_size for p in (OUT / "assets").iterdir()) / 1e6
    print(f"wrote {OUT}: nu={model.nu} nq={model.nq} meshes={len(meshes)} ({size:.1f} MB) "
          f"forcerange=±{force_limit:.3f} armature={armature:.2e}")


if __name__ == "__main__":
    main()
