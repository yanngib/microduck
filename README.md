# microduck

Personal playground around Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck),
a ~25 cm bipedal robot. It has two ways to run the trained policies:

- `run.sh` drives the robot in MuJoCo's desktop viewer, with keyboard control.
- [`microduck_xr/`](microduck_xr/) puts the robot in passthrough AR on a Meta Quest (WebXR).
  On a desktop browser it runs Meta's IWER emulator instead.

## Layout

| Path | What | In git |
|---|---|---|
| `run.sh` | Runs `microduck_rl/scripts/infer_policy.py` with every policy loaded | yes |
| `microduck_xr/` | Quest AR app (MuJoCo WASM, BAM actuators in JS, onnxruntime-web, three.js). See its [README](microduck_xr/README.md) | yes |
| `microduck_rl/` | Clone of [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl): robot model, training and the inference script | no |
| `policies/` | The ONNX policies | no |
| `.venv/` | Python environment for `run.sh` and the XR model build | no |

## Setup

```bash
git clone https://github.com/yanngib/microduck
cd microduck
git clone https://github.com/pollen-robotics/microduck_rl
```

**Policies.** Put these files in `policies/`:

- `alpha_walking.onnx`
- `alpha_stand.onnx`
- `alpha_sitstand.onnx`
- `alpha_ground_pick.onnx`
- `roulade.onnx`
- `ball_kick_left.onnx`
- `ball_kick_right.onnx`

Pollen publishes policies on the Hugging Face Hub (see `microduck_rl/README.md`, "Publishing a
policy").

**Python environment.** Use Python 3.12 (BAM requires < 3.13). It needs `mujoco`,
`onnxruntime`, `numpy` and BAM (`better-actuator-models`):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mujoco onnxruntime numpy
uv pip install --python .venv/bin/python --no-deps \
  "better-actuator-models @ git+https://github.com/Rhoban/bam.git@mjlab_frictionloss"
```

The BAM branch is the one `microduck_rl/pyproject.toml` pins. `--no-deps` skips BAM's
protobuf/zmq pins, which are only needed for hardware messaging (the same thing that
`pyproject.toml` works around).

## Desktop simulation

```bash
./run.sh
```

Commands are typed in the terminal, not in the viewer window:

| Key | Action |
|---|---|
| ↑ ↓ ← → | Walk / strafe |
| A / E | Turn |
| Space | Stop |
| K / L | Kick left / right |
| R | Forward roll |
| G | Ground pick |
| Y | Sit / stand |
| H | Head mode |
| B | Body-pose mode |
| P | Push |
| T | Pause the policy |
| Q | Quit |

## Quest AR

```bash
cd microduck_xr
npm install
npm run build-model   # bakes the model from microduck_rl (needs .venv)
npm run dev           # https://<this-mac>:5173
```

Open `https://<this-mac>:5173` in the Quest Browser and tap **Enter AR**. Point the right
controller at the floor and pull the trigger to place the duck. All controls, the emulator
and the checks against the Python simulation are in [microduck_xr/README.md](microduck_xr/README.md).

To record what you see in the headset, press the Meta button, then **Camera** → **Record
video**. On a Quest 3 the recording includes the passthrough. The files are in
`Oculus/VideoShots` on the headset; copy them over USB, or sync them with the Meta Horizon app.

## License

The robot model, training code and policies are Pollen Robotics'. See the licenses in
`microduck_rl` (`LICENSE`, `LICENSE-MODELS.md`). This repo holds only glue code and the AR
app, and does not redistribute their CAD files or policies.
