from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from lerobot.research.so101_smolvla_grasp_dataset import managed_local_zmq_workers


def strip_robot_client_only_fields(cfg: dict) -> dict:
    cleaned = deepcopy(cfg)

    # Fields used only by our mixed_zmq wrapper, not by LeRobot's SOFollowerRobotConfig.
    cleaned.get("robot", {}).pop("camera_mode", None)

    cameras = cleaned.get("robot", {}).get("cameras", {})
    for camera_cfg in cameras.values():
        if isinstance(camera_cfg, dict):
            camera_cfg.pop("source", None)
            camera_cfg.pop("local_capture", None)

    return cleaned


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument(
        "--clean_config_path",
        default="results/so101_lab/vla_demo/tmp_robot_client_sponge_block_1000step_clean.json",
    )
    parser.add_argument(
        "--worker_output_root",
        default="results/so101_lab/vla_demo/mixed_zmq_async_client_workers",
    )
    args = parser.parse_args()

    config_path = Path(args.config_path)
    clean_config_path = Path(args.clean_config_path)
    worker_output_root = Path(args.worker_output_root)

    cfg = json.loads(config_path.read_text())
    clean_cfg = strip_robot_client_only_fields(cfg)

    clean_config_path.parent.mkdir(parents=True, exist_ok=True)
    worker_output_root.mkdir(parents=True, exist_ok=True)
    clean_config_path.write_text(json.dumps(clean_cfg, ensure_ascii=False, indent=2))

    worker_cfg = SimpleNamespace(
        robot=cfg["robot"],
        output_root=str(worker_output_root),
    )

    cmd = [
        sys.executable,
        "-m",
        "lerobot.async_inference.robot_client",
        "--config_path",
        str(clean_config_path),
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = "src" + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    print("Starting local mixed ZMQ workers for side/wrist...")
    print("Clean robot_client config:", clean_config_path)
    print("Running:", " ".join(cmd))

    with managed_local_zmq_workers(worker_cfg):
        return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
