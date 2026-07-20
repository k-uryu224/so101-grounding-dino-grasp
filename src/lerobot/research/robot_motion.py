#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


SPEED_SCALE = {"low": 1.0, "medium": 1.6, "high": 2.2}
DEFAULT_ACTION_DELTAS: dict[str, dict[str, float]] = {
    "left": {"shoulder_pan.pos": -4.0},
    "right": {"shoulder_pan.pos": 4.0},
    "forward": {
        "shoulder_lift.pos": 2.5,
        "elbow_flex.pos": -2.5,
        "wrist_flex.pos": 1.5,
    },
}


@dataclass(frozen=True)
class FixedMotionSpec:
    action: str
    deltas: dict[str, float]


def move_left_fixed(robot, speed: str = "low"):
    if hasattr(robot, "move_left_fixed"):
        return robot.move_left_fixed(speed=speed)
    return _send_relative_joint_action(robot, DEFAULT_ACTION_DELTAS["left"], speed=speed)


def move_right_fixed(robot, speed: str = "low"):
    if hasattr(robot, "move_right_fixed"):
        return robot.move_right_fixed(speed=speed)
    return _send_relative_joint_action(robot, DEFAULT_ACTION_DELTAS["right"], speed=speed)


def move_forward_fixed(robot, speed: str = "low"):
    if hasattr(robot, "move_forward_fixed"):
        return robot.move_forward_fixed(speed=speed)
    return _send_relative_joint_action(robot, DEFAULT_ACTION_DELTAS["forward"], speed=speed)


def stop_motion(robot, speed: str = "low"):
    del speed
    if hasattr(robot, "stop_motion"):
        return robot.stop_motion()
    if hasattr(robot, "get_observation") and hasattr(robot, "send_action"):
        current = build_stop_action_template(robot)
        if current:
            return robot.send_action(current)
    return "stop"


def build_stop_action_template(robot) -> dict[str, float]:
    if not hasattr(robot, "get_observation"):
        return {}
    try:
        observation = robot.get_observation()
    except Exception:  # noqa: BLE001
        return {}
    return {key: float(value) for key, value in observation.items() if key.endswith(".pos")}


def build_relative_joint_action(robot, action: str, speed: str = "low") -> dict[str, float]:
    if action not in DEFAULT_ACTION_DELTAS:
        raise ValueError(f"Unsupported relative motion action: {action}")
    if not hasattr(robot, "get_observation"):
        raise RuntimeError("Robot does not expose get_observation(), cannot build a relative fixed motion")

    current = build_stop_action_template(robot)
    scale = SPEED_SCALE.get(speed, SPEED_SCALE["low"])
    for key, delta in DEFAULT_ACTION_DELTAS[action].items():
        current[key] = float(current.get(key, 0.0) + delta * scale)
    return current


def _send_relative_joint_action(robot, deltas: dict[str, float], speed: str = "low") -> Any:
    if not hasattr(robot, "get_observation") or not hasattr(robot, "send_action"):
        raise NotImplementedError("Robot must expose get_observation and send_action for relative fixed motions")
    current = build_stop_action_template(robot)
    scale = SPEED_SCALE.get(speed, SPEED_SCALE["low"])
    for key, delta in deltas.items():
        current[key] = float(current.get(key, 0.0) + delta * scale)
    return robot.send_action(current)


ACTION_PRIMITIVES = {
    "left": move_left_fixed,
    "right": move_right_fixed,
    "forward": move_forward_fixed,
    "stop": stop_motion,
}


class TrajectoryCandidateGenerator:
    def generate(self, grid_state, retrieved_memories):
        raise NotImplementedError(
            "Trajectory candidate generation is reserved for the next phase."
        )


class VLAController:
    def predict_action_chunk(self, observation):
        raise NotImplementedError("VLA control is reserved for future work.")
