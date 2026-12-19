#!/bin/bash
# ./run.sh          MuJoCo viewer + control panel (sim_panel/)
# ./run.sh --keys   original infer_policy.py, driven from the terminal keyboard
cd "$(dirname "$0")"

if [ "$1" = "--keys" ]; then
  shift
  cd microduck_rl
  exec ../.venv/bin/mjpython scripts/infer_policy.py \
    --walking ../policies/alpha_walking.onnx \
    --standing ../policies/alpha_stand.onnx \
    --sitstand ../policies/alpha_sitstand.onnx \
    --ground-pick ../policies/alpha_ground_pick.onnx \
    --roulade ../policies/roulade.onnx \
    --kick-left ../policies/ball_kick_left.onnx \
    --kick-right ../policies/ball_kick_right.onnx \
    --new-cmd-obs "$@"
fi

exec .venv/bin/mjpython sim_panel/sim.py "$@"
