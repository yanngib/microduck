# microduck

Personal playground around Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck),
a ~25 cm bipedal robot. It has two ways to run the trained policies:

- `run.sh` drives the robot in MuJoCo's desktop viewer, from a control panel with one slider
  per motor.
- [`microduck_xr/`](microduck_xr/) puts the robot in passthrough AR on a Meta Quest (WebXR).
  On a desktop browser it runs Meta's IWER emulator instead.

## Layout

| Path | What | In git |
|---|---|---|
| `run.sh` | Starts the desktop sim with its control panel (`--keys`: the original `infer_policy.py`) | yes |
| `sim_panel/` | Desktop sim (reuses `infer_policy.py`'s policy code) and its Tk control panel | yes |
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
- `flamingo_cycle.onnx`
- `salsa.onnx`
- `salsa_basic.onnx`

Pollen publishes policies on the Hugging Face Hub (see `microduck_rl/README.md`, "Publishing a
policy"). `flamingo_cycle.onnx` is
[RemiFabre/microduck-flamingo-cycle](https://huggingface.co/RemiFabre/microduck-flamingo-cycle)
(Apache-2.0), renamed:

```bash
curl -fL -o policies/flamingo_cycle.onnx \
  https://huggingface.co/RemiFabre/microduck-flamingo-cycle/resolve/a69e4f6103a70e355983eb5d4e919da76778a40f/policy.onnx
```

`salsa.onnx` is our own, trained on the `Mjlab-Salsa-Flat-MicroDuck` task. Its Hugging Face repo is
private, so this needs `hf auth login` with an account that can read it:

```bash
hf download yanngib/mjlab-salsa-flat-microduck-20261226-225803 exported/policy.onnx \
  --revision cb53f7bd40ead0391ab2f012886e745744e797f2 --local-dir /tmp/salsa
cp /tmp/salsa/exported/policy.onnx policies/salsa.onnx
```

`salsa_basic.onnx` is ours too, trained on `Mjlab-SalsaBasic-Flat-MicroDuck` to dance
`choreographies/salsa_basic_steps.json`. Its repo is also private:

```bash
hf download yanngib/mjlab-salsabasic-flat-microduck-20261228-102341 exported/policy.onnx \
  --revision c0537de5bc2003f1ee98c49981fb19c85e1232af --local-dir /tmp/salsa_basic
cp /tmp/salsa_basic/exported/policy.onnx policies/salsa_basic.onnx
```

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

This opens the MuJoCo viewer and a **Microduck control** window next to it.

**Duck side:**

- **Mode.** Policy (the trained policies drive the duck) or Motors (the sliders drive the servos).
- **Actions.** Sit / Stand up, Ground pick, Roulade, Kick left / right (a ball appears in front
  of the foot), Push, Lift left / right leg, Salsa, Basic step, Reset. The duck stands on one leg until you press
  **Lower leg**. Its author reports that it holds pushes up to about 0.15 m/s; the Push button
  gives 1 m/s, so expect a fall. **Salsa** loops a 3.4 s
  dance until you press **Stop salsa**. The policy was trained at 8 s per loop (`SALSA_PERIOD` in
  `sim_panel/sim.py`). At 3.4 s, in simulation, it held pushes of 0.15 m/s, fell in 4 of 12 at
  0.3 m/s and mostly fell at 0.5 m/s. **Basic step** loops the basic salsa step, 5 s per loop as
  trained, until you press **Stop basic step**. In simulation it fell in 5 of 24 pushes at 0.3 m/s
  and mostly fell at 0.5 m/s. Stop one dance before starting the other.
- **Walk.** Forward, sideways and turn sliders, plus Stop.
- **Head.** Neck pitch, head pitch, yaw and roll. These are commands to the policy, which moves
  the head itself.
- **Body pose.** x, y, height, roll, pitch, yaw. The standing policy follows them.

**Motors side:** one slider per servo (14), each spanning that joint's full range from the
model's joint limits, with the live angle on the right.

- In Policy mode the sliders follow the joints as the duck moves.
- Dragging a slider switches to Motors mode: the policy pauses and the servo goes where you put
  it. With **Hang in air** on (the default), the trunk is held 26 cm up so the legs swing freely.
- **↔** sweeps one joint default → max → min → default. **Sweep all joints** does each of the 14
  in turn (about 42 s).
- **Default pose** puts every servo back to the standing pose. Switching back to Policy mode
  puts the duck on its feet.

**Choreography** (below the motors): build a dance as one keyframe per beat.

- **Save keyframe** appends the current motor pose. Click a keyframe to load it back into the
  sliders, then **Replace** or **Delete** it.
- **Play** loops the keyframes with a smooth curve through them, at the **tempo** slider's BPM.
  The servos just follow the curve: no policy balances the duck. With Hang in air off, playback
  starts from standing on the floor, and the duck may well fall.
- Every edit is saved to `choreographies/salsa.json`. Use `./run.sh --choreo FILE` for another
  dance. `sim_panel/choreo.py` reads the file and samples the curve.

Quit by closing the viewer, closing the panel or pressing Ctrl+C.

`sim_panel/sim.py` fixes one difference from `infer_policy.py`. `bam/mujoco.py` matches each
servo's friction constraint by joint index rather than DOF index, so it reads the wrong joint's
friction. Training matches by DOF, and so does `sim.py`. Without the fix the duck often stays
seated after Stand up (4 in 10 tries stood up in a test, against 9 in 10 with it). Pass
`--bam-joint-friction` to keep the original behaviour.

It also sets MuJoCo's `impratio` to 10 (`IMPRATIO`). At the default of 1, a planted foot creeps
under any twisting force and the duck slowly pivots on it.

`./run.sh --keys` runs the original script (no flamingo, salsa or choreography), with commands typed in the terminal:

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
