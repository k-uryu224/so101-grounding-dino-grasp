#!/usr/bin/env python

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lerobot.research.robot_motion import ACTION_PRIMITIVES, build_stop_action_template


class RobotActionExecutor(ABC):
    @abstractmethod
    def execute(self, action: str) -> str:
        raise NotImplementedError


class DryRunRobotExecutor(RobotActionExecutor):
    def execute(self, action: str) -> str:
        message = f"[DRY RUN] execute action: {action}"
        print(message)
        return message


@dataclass
class RobotWiringInspection:
    robot_backend: str
    executor_class: str
    robot_class: str
    robot_config: dict[str, Any]
    connected: bool
    has_get_observation: bool
    has_send_action: bool
    observation_keys: list[str]
    action_space_or_action_features: list[str]
    action_primitives_mapping: dict[str, str]
    move_left_fixed_implementation_status: str
    move_right_fixed_implementation_status: str
    move_forward_fixed_implementation_status: str
    stop_motion_implementation_status: str
    example_stop_action_template: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LeRobotSOARMExecutor(RobotActionExecutor):
    def __init__(
        self,
        enable_robot: bool,
        speed: str = "low",
        robot=None,
        *,
        robot_port: str | None = None,
        robot_id: str = "so101_route_demo",
        robot_type: str = "so101_follower",
        connect_robot: bool = True,
        max_relative_target: float = 4.0,
        skip_motor_check: bool = False,
        camera_configs: dict[str, Any] | None = None,
        calibration_dir: str | Path | None = None,
        calibrate_on_connect: bool = False,
    ) -> None:
        if not enable_robot:
            raise RuntimeError(
                "LeRobotSOARMExecutor requires --enable-robot. Use dry-run by default."
            )
        self.enable_robot = enable_robot
        self.speed = speed
        self.robot = robot
        self.robot_port = robot_port or os.environ.get("LEROBOT_SO101_PORT")
        self.robot_id = robot_id
        self.robot_type = robot_type
        self.connect_robot = connect_robot
        self.max_relative_target = max_relative_target
        self.skip_motor_check = skip_motor_check
        self.camera_configs = camera_configs or {}
        self.calibration_dir = Path(calibration_dir) if calibration_dir else None
        self.calibrate_on_connect = calibrate_on_connect
        self._owns_robot = robot is None
        try:
            import lerobot  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "LeRobot is not installed. Install LeRobot or run with --dry-run."
            ) from exc

        if self.robot is None and connect_robot:
            self.robot = self._build_robot()
            self.robot.connect(calibrate=self.calibrate_on_connect)

    def _build_robot(self):
        if not self.robot_port:
            raise RuntimeError(
                "A robot port is required for real SO-ARM101 execution. Pass --robot-port or set LEROBOT_SO101_PORT."
            )
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots.utils import make_robot_from_config

        config = SOFollowerRobotConfig(
            port=self.robot_port,
            id=self.robot_id,
            calibration_dir=self.calibration_dir,
            max_relative_target=self.max_relative_target,
            skip_motor_check=self.skip_motor_check,
            cameras=self.camera_configs,
            use_degrees=True,
        )
        return make_robot_from_config(config)

    def ensure_connected(self):
        if self.robot is None:
            self.robot = self._build_robot()
        if not getattr(self.robot, "is_connected", False):
            self.robot.connect(calibrate=self.calibrate_on_connect)
        return self.robot

    def execute(self, action: str) -> str:
        if action not in ACTION_PRIMITIVES:
            raise ValueError(f"Unsupported robot action: {action}")
        robot = self.ensure_connected()
        ACTION_PRIMITIVES[action](robot, speed=self.speed)
        return f"executed:{action}"

    def inspect_wiring(self, read_observation: bool = False) -> RobotWiringInspection:
        robot = self.robot
        observation_keys: list[str] = []
        example_stop_action_template: dict[str, float] = {}
        connected = False
        if read_observation:
            robot = self.ensure_connected()
            connected = bool(getattr(robot, "is_connected", False))
            if hasattr(robot, "get_observation"):
                observation = robot.get_observation()
                observation_keys = sorted(observation.keys())
                example_stop_action_template = build_stop_action_template(robot)
        elif robot is not None:
            connected = bool(getattr(robot, "is_connected", False))

        config = getattr(robot, "config", None)
        action_features = []
        if robot is not None and hasattr(robot, "action_features"):
            action_features = sorted(getattr(robot, "action_features").keys())

        return RobotWiringInspection(
            robot_backend="lerobot",
            executor_class=self.__class__.__name__,
            robot_class=robot.__class__.__name__ if robot is not None else "uninitialized",
            robot_config=_config_to_dict(config),
            connected=connected,
            has_get_observation=bool(robot is not None and hasattr(robot, "get_observation")),
            has_send_action=bool(robot is not None and hasattr(robot, "send_action")),
            observation_keys=observation_keys,
            action_space_or_action_features=action_features,
            action_primitives_mapping={name: func.__name__ for name, func in ACTION_PRIMITIVES.items()},
            move_left_fixed_implementation_status=_primitive_status(robot, "move_left_fixed"),
            move_right_fixed_implementation_status=_primitive_status(robot, "move_right_fixed"),
            move_forward_fixed_implementation_status=_primitive_status(robot, "move_forward_fixed"),
            stop_motion_implementation_status=_primitive_status(robot, "stop_motion"),
            example_stop_action_template=example_stop_action_template,
        )

    def disconnect(self) -> None:
        if self.robot is not None and getattr(self.robot, "is_connected", False) and self._owns_robot:
            self.robot.disconnect()


def _primitive_status(robot, attribute: str) -> str:
    if robot is None:
        return "uninitialized"
    return "custom_method" if hasattr(robot, attribute) else "relative_joint_action_fallback"


def _config_to_dict(config) -> dict[str, Any]:
    if config is None:
        return {}
    if hasattr(config, "__dict__"):
        return {key: value for key, value in vars(config).items() if not key.startswith("_")}
    return {"repr": repr(config)}
