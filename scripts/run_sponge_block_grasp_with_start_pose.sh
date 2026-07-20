#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [ -f ".venv/bin/activate" ]; then
  source ".venv/bin/activate"
fi

echo "=== Move to saved start pose ==="
PYTHONPATH=src uv run python \
  scripts/move_so101_to_saved_pose.py \
  --config_path configs/so101_lab/vla_demo/mac_robot_client_sponge_block_1000step_v0.json \
  --pose_path configs/so101_lab/vla_demo/sponge_block_success_start_pose.json \
  --seconds 4 \
  --fps 10

sleep 1

echo "=== Run SmolVLA grasp ==="
PYTHONPATH=src uv run python \
  scripts/run_so101_smolvla_async_robot_client_mixed_zmq.py \
  --config_path configs/so101_lab/vla_demo/mac_robot_client_sponge_block_1000step_v0.json
