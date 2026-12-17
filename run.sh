#!/bin/bash
cd "$(dirname "$0")/microduck_rl"

../.venv/bin/mjpython scripts/infer_policy.py \
  --walking ../policies/alpha_walking.onnx \
  --standing ../policies/alpha_stand.onnx \
  --sitstand ../policies/alpha_sitstand.onnx \
  --ground-pick ../policies/alpha_ground_pick.onnx \
  --roulade ../policies/roulade.onnx \
  --kick-left ../policies/ball_kick_left.onnx \
  --kick-right ../policies/ball_kick_right.onnx \
  --new-cmd-obs
