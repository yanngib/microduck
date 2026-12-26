# Microduck AR

This app runs the microduck in passthrough AR in the Meta Quest Browser (WebXR).
It uses the same physics and policies as `run.sh`:

- MuJoCo (the official WebAssembly build) with the BAM XL330 actuator model ported to JS.
- The ONNX policies in `../policies`, run with onnxruntime-web at 50 Hz.

On a desktop browser it runs Meta's IWER emulator instead: a Quest 3 in a synthetic room, with
DevUI controls.

## Setup

Requires `../microduck_rl`, `../policies` and `../.venv` (the same ones `run.sh` uses).

```bash
npm install
npm run build-model   # bake the model from microduck_rl into public/model (BAM edits + simplified render meshes)
npm run dev           # https://<this-mac>:5173 (self-signed certificate)
```

- **On your Mac:** open https://localhost:5173 in Chrome. The emulated Quest 3 starts
  automatically. Click **Enter AR**, then use the DevUI to aim the right controller at the
  floor and pull the trigger. Before entering AR, the page is a 3D preview you can drive with
  the keyboard.
- **On the Quest:** open `https://<mac-ip>:5173` in the Quest Browser, accept the
  certificate warning, and tap **Enter AR**. To use the plain http URL instead, connect the
  headset over USB, run `adb reverse tcp:5173 tcp:5173` and `HTTP=1 npm run dev`, then open
  http://localhost:5173 on the Quest.

URL options:

- `?emulate=1` forces the emulator.
- `?emulate=0` turns the emulator off.
- `?room=kitchen` picks another synthetic room (the full list is in `node_modules/@iwer/sem/README.md`).

## Controls

| Quest | Keyboard | Action |
|---|---|---|
| Right trigger | | Place the duck on the surface under the ring (floor or table) |
| Left stick | Arrow keys | Walk forward and back, strafe |
| Right stick ←→ | A / E | Turn |
| Hold left grip + left stick | | Head pitch and yaw |
| X / A | K / L | Kick left / right (the ball appears in front of the foot) |
| B | R | Forward roll |
| Y | G | Ground pick |
| Left trigger | Y | Sit / stand |
| Left stick click | F | Flamingo: lift a leg, press again to lower it (left and right alternate) |
| Right grip | P | Push |
| Right stick click | X | Reset in place |

The duck resets itself after it has been down for 3 s.

## Checks

```bash
npm run reference   # Python rehearsal rollout using infer_policy.py's own classes (BAM on)
npm run check       # JS sim against that rollout + every trick headless
```

`check_js_sim.mjs --joint` reproduces the CPU `bam.mujoco.MujocoController`. With it, the JS
sim matches the Python rehearsal to about 1e-6 in observations and 3 mm over a 5 s walk.

By default the app scans friction constraints by DOF index, as the training actuator
(`bam.mjlab`) does. The CPU controller compares against joint ids, which are off by 5 on this
floating-base robot. The walk is the same either way, ending about 1 cm apart.

## Differences from `run.sh`

- Battery voltage is fixed at 7.4 V with a 0.1 V/Nm sag, the `infer_policy.py` defaults. There
  is no domain randomization and no action delay.
- The physics floor is an infinite plane at the height where you place the duck. If you put the
  duck on a table, it can walk off the edge into thin air.
