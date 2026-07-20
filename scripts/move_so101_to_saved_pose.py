from __future__ import annotations

import argparse
import importlib
import json
import time
import sys
from copy import deepcopy
from pathlib import Path

from lerobot.configs.parser import draccus
from lerobot.async_inference.configs import RobotClientConfig
from lerobot.robots import make_robot_from_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--pose_path", required=True)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()

    # Register robot/camera subclasses.
    importlib.import_module("lerobot.async_inference.robot_client")
    importlib.import_module("lerobot.cameras.zmq")

    cfg = json.loads(Path(args.config_path).read_text())
    pose = json.loads(Path(args.pose_path).read_text())

    clean = deepcopy(cfg)
    clean["robot"].pop("camera_mode", None)
    clean["robot"]["cameras"] = {}
    clean["robot"]["disable_torque_on_disconnect"] = False

    tmp = Path("results/so101_lab/vla_demo/tmp_move_to_start_pose_robot_only.json")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2))

    # draccus reads sys.argv by default, so hide this script's own arguments.
    old_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]]
        parsed = draccus.parse(RobotClientConfig, config_path=str(tmp))
    finally:
        sys.argv = old_argv

    robot = make_robot_from_config(parsed.robot)

    robot.connect()
    obs = robot.get_observation()

    keys = list(robot.action_features.keys())

    current = {}
    for k in keys:
        if k in obs:
            current[k] = float(obs[k])

    if not current and "observation.state" in obs:
        vals = obs["observation.state"]
        current = {k: float(vals[i]) for i, k in enumerate(keys)}

    target = {k: float(pose[k]) for k in keys if k in pose}

    print("Moving to saved start pose...")
    print("current:", json.dumps(current, ensure_ascii=False, indent=2))
    print("target:", json.dumps(target, ensure_ascii=False, indent=2))

    steps = max(1, int(args.seconds * args.fps))
    dt = 1.0 / args.fps

    for i in range(steps):
        a = (i + 1) / steps
        action = {}
        for k in keys:
            if k in target and k in current:
                action[k] = current[k] + (target[k] - current[k]) * a
            elif k in target:
                action[k] = target[k]
        robot.send_action(action)
        time.sleep(dt)

    print("Reached saved start pose.")

    try:
        robot.disconnect()
    except Exception as e:
        print("disconnect warning:", e)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
