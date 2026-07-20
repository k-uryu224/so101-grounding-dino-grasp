#!/usr/bin/env python

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from lerobot.research.robot_camera import DummyCameraCapture, LeRobotCameraCapture, OpenCVCameraCapture, RobotCamera
from lerobot.research.robot_motion import DEFAULT_ACTION_DELTAS, SPEED_SCALE, build_stop_action_template
from lerobot.research.robot_runtime import DryRunRobotExecutor, LeRobotSOARMExecutor, RobotActionExecutor
from lerobot.research.robot_safety import VALID_ACTIONS


DEFAULT_TEMPLATE_PATH = Path("configs/so101_lab/template.json")
DEFAULT_OUTPUT_ROOT = Path("results/so101_lab")
VALID_ROBOT_BACKENDS = {"dryrun", "lerobot"}
VALID_CAMERA_BACKENDS = {"dummy", "opencv", "lerobot"}
VALID_EXPERIMENT_MODES = {"motion_sequence", "replay_episode"}
GRIPPER_ACTIONS = {"open_gripper", "close_gripper"}
ABSOLUTE_TARGET_ACTIONS = {"reach_object_pose", "approach_pregrasp_absolute", "approach_reach_absolute"}
LAB_ALLOWED_ACTIONS = set(VALID_ACTIONS) | GRIPPER_ACTIONS | ABSOLUTE_TARGET_ACTIONS
REPO_ROOT = Path(__file__).resolve().parents[3]
EPISODE_QUALITY_TABLE_COLUMNS = (
    "set_id",
    "set_status",
    "baseline_id",
    "status",
    "superseded_by",
    "superseded_reason",
    "task_type",
    "task_instruction",
    "target_condition_enabled",
    "target_label",
    "target_instruction",
    "target_condition_type",
    "distractor_labels_json",
    "multi_object_scene",
    "wrong_object_evaluation",
    "target_condition_note",
    "visual_target_grasp_result",
    "target_grasp_quality_note",
    "dataset_repo_id",
    "dataset_root",
    "episode",
    "wrapper_run_id",
    "wrapper_output_dir",
    "success",
    "overall_status",
    "motion_verification_status",
    "replay_return_code",
    "cleanup_success",
    "replay_arm_only",
    "replay_gripper_action_is_task_objective",
    "replay_action_filter_requested",
    "replay_action_filter_enforced",
    "pre_grasp_enabled",
    "pre_grasp_gripper_expected_state",
    "pre_grasp_gripper_close_intended",
    "pre_grasp_grasp_intended",
    "pre_grasp_contact_intended",
    "grasp_enabled",
    "grasp_trial",
    "gripper_close_intended",
    "grasp_intended",
    "lift_intended",
    "lift_enabled",
    "lift_trial",
    "minimal_lift_intended",
    "lifted_hold_intended",
    "end_lifted_intended",
    "large_translation_intended",
    "place_intended",
    "bin_insertion_intended",
    "hold_briefly_intended",
    "place_enabled",
    "place_trial",
    "minimal_place_intended",
    "nearby_place_intended",
    "short_transport_intended",
    "gripper_open_intended",
    "release_intended",
    "post_release_hold_intended",
    "visual_grasp_result",
    "visual_lift_result",
    "visual_place_result",
    "camera_quality_note",
    "lift_quality_note",
    "place_quality_note",
    "scene_before",
    "scene_after",
    "side_by_side",
    "diff",
    "operator_note",
)


@dataclass(frozen=True)
class SO101RobotSettings:
    backend: str = "dryrun"
    enable_robot: bool = False
    robot_port: str = ""
    robot_id: str = "so101_research"
    robot_type: str = "so101_follower"
    speed: str = "low"
    max_relative_target: float | None = 4.0
    calibrate_on_connect: bool = False
    skip_motor_check: bool = False
    disable_torque_on_disconnect: bool = True
    robot_calibration_dir: str = ""
    gripper_open_value: float = 60.0
    gripper_closed_value: float = 5.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101CameraSettings:
    enabled: bool = False
    backend: str = "dummy"
    camera_index: int = 0
    camera_role: str = "overhead"
    camera_key: str = ""
    source_path: str = ""
    save_before_each_step: bool = True
    save_after_each_step: bool = True
    save_comparison_artifacts: bool = True
    motion_pixel_threshold: float = 3.0
    require_motion_detection: bool = False
    auto_exposure: float | None = None
    exposure: float | None = None
    brightness: float | None = None
    contrast: float | None = None
    focus: float | None = None
    auto_focus: float | None = None
    white_balance_blue_u: float | None = None
    warmup_frames: int = 5
    capture_delay_sec: float = 0.03

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101MotionStep:
    name: str
    action: str
    repeat: int = 1
    settle_time_sec: float = 0.8
    command_scale: float | None = None
    relative_deltas: dict[str, float] | None = None
    absolute_targets: dict[str, float] | None = None
    max_relative_target: float | None = None
    observation_checkpoints_sec: tuple[float, ...] | None = None
    capture_before: bool | None = None
    capture_after: bool | None = None
    expect_motion: bool | None = None
    motion_threshold: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101ObjectSettings:
    present: bool = False
    description: str = ""
    placement_notes: str = ""
    operator_visual_check_required: bool = False
    operator_visual_check: bool = False
    operator_visual_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101TargetConditionSettings:
    enabled: bool = False
    target_label: str = ""
    target_instruction: str = ""
    distractor_labels: tuple[str, ...] = ()
    target_condition_type: str = ""
    multi_object_scene: bool = False
    wrong_object_evaluation: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101MidReplayCaptureSettings:
    enabled: bool = False
    count: int = 3
    timing: str = "evenly_spaced_during_replay"
    fractions: tuple[float, ...] = ()
    start_delay_s: float = 0.0
    capture_interval_s: float = 0.5
    max_candidates: int = 30
    timeout_s: float = 60.0
    roles: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101ReplaySettings:
    enabled: bool = False
    dataset_repo_id: str = ""
    episode_index: int = 0
    local_dataset_path: str = ""
    fps: int = 30
    source: str = "lerobot_replay"
    capture_before: bool = True
    capture_after: bool = True
    save_replay_stdout: bool = True
    save_replay_stderr: bool = True
    play_sounds: bool = False
    requires_gripper: bool = False
    arm_only: bool = False
    exclude_action_keys: tuple[str, ...] = ()
    mid_replay_capture: SO101MidReplayCaptureSettings = field(default_factory=SO101MidReplayCaptureSettings)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101CameraRuntime:
    settings: SO101CameraSettings
    camera: RobotCamera


@dataclass(frozen=True)
class SO101LabExperimentConfig:
    experiment_name: str
    task_instruction: str
    mode: str = "motion_sequence"
    output_root: str = str(DEFAULT_OUTPUT_ROOT)
    notes: str = ""
    observation_settle_time_sec: float = 0.0
    after_action_capture_delay_sec: float = 0.0
    joint_motion_tolerance: float = 0.0
    aggressive_approach_enabled: bool = False
    operator_reached_target: bool = False
    target_reached_notes: str = ""
    robot: SO101RobotSettings = field(default_factory=SO101RobotSettings)
    camera: SO101CameraSettings = field(default_factory=SO101CameraSettings)
    cameras: tuple[SO101CameraSettings, ...] = ()
    primary_camera_role: str = ""
    object: SO101ObjectSettings = field(default_factory=SO101ObjectSettings)
    target_condition: SO101TargetConditionSettings = field(default_factory=SO101TargetConditionSettings)
    replay: SO101ReplaySettings = field(default_factory=SO101ReplaySettings)
    steps: tuple[SO101MotionStep, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "task_instruction": self.task_instruction,
            "mode": self.mode,
            "output_root": self.output_root,
            "notes": self.notes,
            "observation_settle_time_sec": self.observation_settle_time_sec,
            "after_action_capture_delay_sec": self.after_action_capture_delay_sec,
            "joint_motion_tolerance": self.joint_motion_tolerance,
            "aggressive_approach_enabled": self.aggressive_approach_enabled,
            "operator_reached_target": self.operator_reached_target,
            "target_reached_notes": self.target_reached_notes,
            "robot": self.robot.to_dict(),
            "camera": self.camera.to_dict(),
            **({"cameras": [camera.to_dict() for camera in self.cameras]} if self.cameras else {}),
            **({"primary_camera_role": self.primary_camera_role} if self.primary_camera_role else {}),
            "object": self.object.to_dict(),
            "target_condition": self.target_condition.to_dict(),
            "replay": self.replay.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class SO101RunRow:
    run_id: str
    step_index: int
    repeat_index: int
    step_name: str
    action: str
    status: str
    message: str
    started_at: str
    finished_at: str
    duration_sec: float
    settle_time_sec: float
    before_image_path: str
    after_image_path: str
    side_by_side_image_path: str
    diff_image_path: str
    expected_motion: bool
    motion_threshold: float | None
    estimated_pixel_displacement: float | None
    motion_detected: bool | None
    motion_verification_passed: bool | None
    motion_verification_reason: str
    joint_motion_tolerance: float | None
    joint_motion_detected: bool | None
    joint_motion_verification_passed: bool | None
    joint_motion_verification_reason: str
    command_target_value: float | None
    command_scale: float | None
    command_max_relative_target: float | None
    clamp_applied: bool | None
    requested_relative_deltas_json: str
    clamped_relative_deltas_json: str
    requested_absolute_targets_json: str
    clamped_absolute_targets_json: str
    command_payload_json: str
    observation_before_json: str
    observation_after_json: str
    observation_delta_json: str
    observation_delta_abs_sum: float | None
    observation_delta_abs_max: float | None
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SO101RunSummary:
    run_id: str
    experiment_name: str
    success: bool
    started_at: str
    finished_at: str
    output_dir: str
    config_path: str
    csv_path: str
    summary_path: str
    robot_id: str
    robot_type: str
    robot_port: str
    initial_capture_path: str
    final_capture_path: str
    starting_observation_json: str
    robot_backend: str
    camera_enabled: bool
    camera_setup: str
    camera_backend: str
    camera_index: int | None
    camera_role: str
    camera_key: str
    primary_camera_role: str
    primary_camera_index: int | None
    camera_roles_json: str
    camera_artifacts_json: str
    camera_diagnostics_json: str
    require_motion_detection: bool
    motion_pixel_threshold: float
    observation_settle_time_sec: float
    after_action_capture_delay_sec: float
    joint_motion_tolerance: float
    gripper_open_value: float
    gripper_closed_value: float
    object_present: bool
    object_description: str
    object_placement_notes: str
    operator_visual_check_required: bool
    operator_visual_check: bool
    operator_visual_notes: str
    aggressive_approach_enabled: bool
    approach_stage_count: int
    approach_command_scales_json: str
    operator_reached_target: bool
    target_reached_notes: str
    target_condition_enabled: bool
    target_label: str
    target_instruction: str
    target_condition_type: str
    distractor_labels_json: str
    multi_object_scene: bool
    wrong_object_evaluation: bool
    target_condition_note: str
    visual_target_grasp_result: str
    target_grasp_quality_note: str
    current_observation_json: str
    forward_command_scales_json: str
    replay_enabled: bool
    replay_source: str
    replay_dataset_repo_id: str
    replay_local_dataset_path: str
    replay_episode_index: int | None
    replay_resolved_dataset_repo_id: str
    replay_resolved_dataset_root: str
    replay_resolved_episode: int | None
    replay_resolved_fps: int | None
    replay_arm_only: bool
    replay_excluded_action_keys: tuple[str, ...]
    replay_gripper_action_is_task_objective: bool
    replay_gripper_action_present: bool | None
    replay_action_filter_requested: bool
    replay_action_filter_enforced: bool
    replay_action_filter_note: str
    mid_replay_capture_enabled: bool
    mid_replay_capture_count: int
    mid_replay_capture_timing: str
    mid_replay_capture_fractions_json: str
    mid_replay_capture_start_delay_s: float
    mid_replay_capture_max_candidates: int
    mid_replay_capture_candidate_count: int
    mid_replay_capture_interval_s: float
    mid_replay_capture_timeout_s: float
    mid_replay_capture_timed_out: bool
    mid_replay_capture_warning: str
    mid_replay_capture_roles_json: str
    mid_replay_artifacts_json: str
    replay_stdout_path: str
    replay_stderr_path: str
    replay_return_code: int | None
    replay_command_json: str
    configured_step_count: int
    executed_rows: int
    successful_rows: int
    failed_rows: int
    execution_phase_success: bool
    cleanup_success: bool
    motion_verification_status: str
    overall_status: str
    camera_motion_verified_steps: int
    camera_motion_unverified_steps: int
    disconnect_error: str = ""
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def create_default_experiment_config(
    *,
    experiment_name: str = "so101_baseline",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a small fixed-motion SO101 validation sequence for lab setup checks.",
        output_root=str(output_root),
        notes=(
            "Start with dryrun. After confirming port/calibration/camera, switch "
            "robot.enable_robot=true and robot.backend=lerobot."
        ),
        robot=SO101RobotSettings(),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(
                name="stabilize",
                action="stop",
                repeat=1,
                settle_time_sec=1.0,
                expect_motion=False,
                notes="Initial no-op",
            ),
            SO101MotionStep(name="check_left", action="left", repeat=1, settle_time_sec=1.0),
            SO101MotionStep(name="check_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="check_right", action="right", repeat=1, settle_time_sec=1.0),
            SO101MotionStep(name="check_stop_again", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="check_forward", action="forward", repeat=1, settle_time_sec=1.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=1.0, expect_motion=False),
        ),
    )


def create_replay_episode_experiment_config(
    *,
    experiment_name: str = "so101_replay_episode",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Wrap a LeRobot replay episode with SO101 lab logging, captures, and summary artifacts.",
        mode="replay_episode",
        output_root=str(output_root),
        notes=(
            "Primary research path: teleop -> record -> replay. "
            "This config wraps lerobot-replay and stores captures, stdout/stderr, and summary metadata."
        ),
        observation_settle_time_sec=0.4,
        after_action_capture_delay_sec=0.3,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(
            backend="lerobot",
            enable_robot=True,
            robot_port="/dev/cu.usbmodem5C4C1285061",
            robot_id="so101_follower",
            robot_type="so101_follower",
            max_relative_target=None,
            calibrate_on_connect=False,
            skip_motor_check=True,
            gripper_open_value=32.0,
            gripper_closed_value=25.0,
        ),
        camera=SO101CameraSettings(
            enabled=True,
            backend="opencv",
            camera_index=0,
            motion_pixel_threshold=4.0,
            require_motion_detection=False,
            warmup_frames=12,
            capture_delay_sec=0.05,
        ),
        replay=SO101ReplaySettings(
            enabled=True,
            dataset_repo_id="user/so101-arm-only-demo",
            episode_index=0,
            local_dataset_path="",
            fps=30,
            source="lerobot_replay",
            capture_before=True,
            capture_after=True,
            save_replay_stdout=True,
            save_replay_stderr=True,
            play_sounds=False,
            requires_gripper=False,
            mid_replay_capture=SO101MidReplayCaptureSettings(),
            notes="Fill dataset_repo_id and optional local_dataset_path before use.",
        ),
        steps=(),
    )


def create_grasp_experiment_config(
    *,
    experiment_name: str = "so101_grasp_check",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a simple SO101 pre-grasp and gripper validation sequence.",
        output_root=str(output_root),
        notes=(
            "Tune robot.gripper_open_value and robot.gripper_closed_value for your hardware. "
            "Use staged forward steps for pregrasp approach, and review the per-step diff images before using objects."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=2.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="stabilize", action="stop", repeat=1, settle_time_sec=1.0, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=1.0),
            SO101MotionStep(name="approach_pregrasp_stage_1", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.4, motion_threshold=4.0),
            SO101MotionStep(name="approach_pregrasp_stage_2", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="close_gripper_check", action="close_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="hold_check", action="stop", repeat=1, settle_time_sec=1.0, expect_motion=False),
            SO101MotionStep(name="reopen_gripper", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=1.0, expect_motion=False),
        ),
    )


def create_open_gripper_only_experiment_config(
    *,
    experiment_name: str = "so101_open_gripper_only",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a conservative SO101 open-gripper-only validation sequence.",
        output_root=str(output_root),
        notes=(
            "This template is for real-hardware gripper-only checks. Start with small gripper values, "
            "keep the workspace empty, and treat stop steps as connection/logging preflight rather than braking tests."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(
                name="open_gripper_check",
                action="open_gripper",
                repeat=1,
                settle_time_sec=1.0,
                motion_threshold=3.0,
                notes="Start with a conservative opening value and verify only the gripper moves.",
            ),
            SO101MotionStep(name="post_open_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_close_gripper_only_experiment_config(
    *,
    experiment_name: str = "so101_close_gripper_only",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a conservative SO101 close-gripper-only validation sequence.",
        output_root=str(output_root),
        notes=(
            "This template is for real-hardware gripper-only checks. Start with a gentle close target, "
            "keep the workspace empty, and stop immediately if the gripper sounds strained."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(
                name="close_gripper_check",
                action="close_gripper",
                repeat=1,
                settle_time_sec=1.0,
                motion_threshold=3.0,
                notes="Use a conservative close target before trying a larger closure.",
            ),
            SO101MotionStep(name="post_close_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_open_close_gripper_experiment_config(
    *,
    experiment_name: str = "so101_open_close_gripper",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a conservative SO101 open-then-close gripper validation sequence.",
        output_root=str(output_root),
        notes=(
            "Use this only after the single open and single close checks both look safe. "
            "Keep the workspace empty and review the per-step captures afterward."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=1.0),
            SO101MotionStep(name="close_gripper_check", action="close_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_forward_only_experiment_config(
    *,
    experiment_name: str = "so101_forward_only",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a conservative SO101 forward-only validation sequence.",
        output_root=str(output_root),
        notes=(
            "Use this to verify a single forward move in empty space. Treat stop rows as preflight/baseline checks, "
            "and confirm the end effector stays clear of the desk, camera, and cables."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=2.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(
                name="forward_check",
                action="forward",
                repeat=1,
                settle_time_sec=1.0,
                command_scale=0.4,
                motion_threshold=4.0,
                notes="Single conservative forward move.",
            ),
            SO101MotionStep(name="post_forward_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_forward_calibration_experiment_config(
    *,
    experiment_name: str = "so101_forward_calibration",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run staged SO101 forward calibration in empty space.",
        output_root=str(output_root),
        notes=(
            "Calibrate forward in stages. Review every capture and abort future levels if any level moves too close "
            "to the desk, camera, cables, or frame edge."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=2.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="forward_small", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.4, motion_threshold=4.0),
            SO101MotionStep(name="stop_after_small", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="forward_medium", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="stop_after_medium", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="forward_candidate", action="forward", repeat=1, settle_time_sec=1.0, command_scale=1.0, motion_threshold=8.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_approach_only_experiment_config(
    *,
    experiment_name: str = "so101_approach_only",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run an object-free staged pregrasp approach sequence.",
        output_root=str(output_root),
        notes=(
            "Use an empty workspace. The visible pen or another safe visual marker may be used only as a reference point; "
            "do not attempt a grasp. Stage the approach with clamp-free forward scales before adding close_gripper."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=2.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(
                name="approach_pregrasp_stage_1",
                action="forward",
                repeat=1,
                settle_time_sec=1.0,
                command_scale=0.4,
                motion_threshold=4.0,
                notes="Stage 1 of a clamp-free approach toward the planned pregrasp target.",
            ),
            SO101MotionStep(
                name="approach_pregrasp_stage_2",
                action="forward",
                repeat=1,
                settle_time_sec=1.0,
                command_scale=0.7,
                motion_threshold=6.0,
                notes="Stage 2 of a clamp-free approach toward the planned pregrasp target.",
            ),
            SO101MotionStep(name="post_approach_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_grasp_check_no_object_targeted_experiment_config(
    *,
    experiment_name: str = "so101_grasp_check_no_object_targeted",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run an object-free staged pregrasp approach followed by a no-object close.",
        output_root=str(output_root),
        notes=(
            "This sequence is only for object-free hardware validation after staged approach succeeds. "
            "Use a visual target reference only; do not place a grasp target object in the workspace yet."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=2.0),
        camera=SO101CameraSettings(),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="approach_pregrasp_stage_1", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.4, motion_threshold=4.0),
            SO101MotionStep(name="approach_pregrasp_stage_2", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="close_gripper_check", action="close_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_grasp_check_object_experiment_config(
    *,
    experiment_name: str = "so101_grasp_check_object",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a single object-present staged grasp check after direct operator visual preflight.",
        output_root=str(output_root),
        notes=(
            "Use only after approach_only and grasp_check_no_object_targeted both look safe. "
            "Do not run until the operator has directly confirmed the object position, approach path, and close clearance."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=2.0),
        camera=SO101CameraSettings(),
        object=SO101ObjectSettings(
            present=True,
            description="small soft object",
            placement_notes=(
                "Place a light, non-fragile object near the validated pregrasp target and keep all hands/cables clear."
            ),
            operator_visual_check_required=True,
            operator_visual_check=False,
            operator_visual_notes="Set this to true only after direct operator visual confirmation.",
        ),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="approach_pregrasp_stage_1", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.4, motion_threshold=4.0),
            SO101MotionStep(name="approach_pregrasp_stage_2", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="close_gripper_check", action="close_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_grasp_check_object_aggressive_experiment_config(
    *,
    experiment_name: str = "so101_grasp_check_object_aggressive",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run an aggressive object-present staged approach without closing the gripper.",
        output_root=str(output_root),
        notes=(
            "Use this to reach the object clearly before attempting a close. The operator must directly monitor the run "
            "and stop immediately if the arm approaches the desk, camera, cables, or frame edge too aggressively."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        aggressive_approach_enabled=True,
        operator_reached_target=False,
        target_reached_notes="Update after the run if the end effector reaches the object or its immediate pregrasp zone.",
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=2.0),
        camera=SO101CameraSettings(),
        object=SO101ObjectSettings(
            present=True,
            description="small soft object",
            placement_notes="Place the object at the intended grasp point with the workspace clear for a multi-stage approach.",
            operator_visual_check_required=True,
            operator_visual_check=False,
            operator_visual_notes="Set this to true only after direct operator visual confirmation.",
        ),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="approach_pregrasp_stage_1", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="approach_pregrasp_stage_2", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="approach_pregrasp_stage_3", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="approach_pregrasp_stage_4", action="forward", repeat=1, settle_time_sec=1.0, command_scale=0.7, motion_threshold=6.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_grasp_check_object_aggressive_close_experiment_config(
    *,
    experiment_name: str = "so101_grasp_check_object_aggressive_close",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    base = create_grasp_check_object_aggressive_experiment_config(experiment_name=experiment_name, output_root=output_root)
    return SO101LabExperimentConfig(
        experiment_name=base.experiment_name,
        task_instruction="Run an aggressive object-present staged approach followed by a single close.",
        output_root=base.output_root,
        notes=(
            "Use this only after the aggressive approach-only run visibly reaches the object or its immediate pregrasp zone."
        ),
        observation_settle_time_sec=base.observation_settle_time_sec,
        after_action_capture_delay_sec=base.after_action_capture_delay_sec,
        joint_motion_tolerance=base.joint_motion_tolerance,
        aggressive_approach_enabled=True,
        operator_reached_target=base.operator_reached_target,
        target_reached_notes=base.target_reached_notes,
        robot=base.robot,
        camera=base.camera,
        object=base.object,
        steps=base.steps[:-1]
        + (
            SO101MotionStep(name="close_gripper_check", action="close_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_grasp_check_object_big_approach_experiment_config(
    *,
    experiment_name: str = "so101_grasp_check_object_big_approach",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a single large object-present approach with directly specified joint deltas.",
        output_root=str(output_root),
        notes=(
            "This config is intended to produce a clearly visible approach. Judge success by whether the gripper visibly "
            "reaches the object zone, not by motion verification alone."
        ),
        observation_settle_time_sec=0.2,
        after_action_capture_delay_sec=0.2,
        joint_motion_tolerance=1.0,
        aggressive_approach_enabled=True,
        operator_reached_target=False,
        target_reached_notes="Update after the run with the operator's direct visual assessment of whether the gripper reached the object zone.",
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=8.0),
        camera=SO101CameraSettings(),
        object=SO101ObjectSettings(
            present=True,
            description="small soft object",
            placement_notes="Place the object at the intended grasp point with the workspace fully cleared for a larger single-step approach.",
            operator_visual_check_required=True,
            operator_visual_check=False,
            operator_visual_notes="Set this to true only after direct operator visual confirmation.",
        ),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(
                name="approach_pregrasp_big",
                action="forward",
                repeat=1,
                settle_time_sec=1.0,
                relative_deltas={
                    "elbow_flex.pos": -6.0,
                    "shoulder_lift.pos": 6.0,
                    "wrist_flex.pos": 3.5,
                },
                max_relative_target=8.0,
                motion_threshold=8.0,
                notes="Single larger approach command with directly specified relative joint deltas.",
            ),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_grasp_check_object_big_approach_close_experiment_config(
    *,
    experiment_name: str = "so101_grasp_check_object_big_approach_close",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    base = create_grasp_check_object_big_approach_experiment_config(experiment_name=experiment_name, output_root=output_root)
    return SO101LabExperimentConfig(
        experiment_name=base.experiment_name,
        task_instruction="Run a large object-present approach followed by a single close.",
        output_root=base.output_root,
        notes="Use this only after the big approach-only run visibly reaches the object zone.",
        observation_settle_time_sec=base.observation_settle_time_sec,
        after_action_capture_delay_sec=base.after_action_capture_delay_sec,
        joint_motion_tolerance=base.joint_motion_tolerance,
        aggressive_approach_enabled=base.aggressive_approach_enabled,
        operator_reached_target=base.operator_reached_target,
        target_reached_notes=base.target_reached_notes,
        robot=base.robot,
        camera=base.camera,
        object=base.object,
        steps=(
            base.steps[0],
            base.steps[1],
            base.steps[2],
            SO101MotionStep(name="close_gripper_check", action="close_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            base.steps[3],
        ),
    )


def _absolute_reach_demo_targets() -> dict[str, float]:
    return {
        "shoulder_pan.pos": 0.5,
        "shoulder_lift.pos": -96.0,
        "elbow_flex.pos": 92.0,
        "wrist_flex.pos": 71.5,
        "wrist_roll.pos": 3.5,
        "gripper.pos": 32.0,
    }


def create_reach_object_absolute_experiment_config(
    *,
    experiment_name: str = "so101_reach_object_absolute",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a single large absolute-target motion demo for the SO101 arm.",
        output_root=str(output_root),
        notes=(
            "This template sends absolute joint targets so the robot makes one clearly visible motion. "
            "It is intended as a quick demo rather than a grasp-quality calibration."
        ),
        observation_settle_time_sec=0.4,
        after_action_capture_delay_sec=0.3,
        joint_motion_tolerance=1.0,
        aggressive_approach_enabled=True,
        operator_reached_target=False,
        target_reached_notes="Update after the run if the target pose is clearly reached.",
        robot=SO101RobotSettings(gripper_open_value=32.0, gripper_closed_value=25.0, max_relative_target=70.0),
        camera=SO101CameraSettings(
            enabled=True,
            backend="opencv",
            camera_index=0,
            motion_pixel_threshold=4.0,
            require_motion_detection=True,
            warmup_frames=12,
            capture_delay_sec=0.05,
        ),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(name="open_gripper_check", action="open_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(
                name="reach_object_pose",
                action="reach_object_pose",
                repeat=1,
                settle_time_sec=2.5,
                absolute_targets=_absolute_reach_demo_targets(),
                max_relative_target=70.0,
                motion_threshold=8.0,
                observation_checkpoints_sec=(0.5, 1.0, 2.0),
                notes="Single large absolute-target motion for a visible demo.",
            ),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_reach_object_absolute_close_experiment_config(
    *,
    experiment_name: str = "so101_reach_object_absolute_close",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    base = create_reach_object_absolute_experiment_config(experiment_name=experiment_name, output_root=output_root)
    return SO101LabExperimentConfig(
        experiment_name=base.experiment_name,
        task_instruction="Run the absolute-target motion demo followed by a close-gripper check.",
        output_root=base.output_root,
        notes="Use this only after the absolute-target motion demo visibly reaches the intended pose.",
        observation_settle_time_sec=base.observation_settle_time_sec,
        after_action_capture_delay_sec=base.after_action_capture_delay_sec,
        joint_motion_tolerance=base.joint_motion_tolerance,
        aggressive_approach_enabled=base.aggressive_approach_enabled,
        operator_reached_target=base.operator_reached_target,
        target_reached_notes=base.target_reached_notes,
        robot=base.robot,
        camera=base.camera,
        object=base.object,
        steps=base.steps[:-1]
        + (
            SO101MotionStep(name="close_gripper_check", action="close_gripper", repeat=1, settle_time_sec=1.0, motion_threshold=3.0),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def create_reach_object_absolute_move_experiment_config(
    *,
    experiment_name: str = "so101_reach_object_absolute_move",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> SO101LabExperimentConfig:
    return SO101LabExperimentConfig(
        experiment_name=experiment_name,
        task_instruction="Run a single large absolute-target arm motion demo without using the gripper.",
        output_root=str(output_root),
        notes=(
            "This template is meant for a quick visible demo when the gripper motor is unavailable. "
            "It skips gripper actions and sends only arm joint targets."
        ),
        observation_settle_time_sec=0.4,
        after_action_capture_delay_sec=0.3,
        joint_motion_tolerance=1.0,
        aggressive_approach_enabled=True,
        operator_reached_target=False,
        target_reached_notes="Update after the run if the target pose is clearly reached.",
        robot=SO101RobotSettings(
            gripper_open_value=32.0,
            gripper_closed_value=25.0,
            max_relative_target=None,
            skip_motor_check=True,
        ),
        camera=SO101CameraSettings(
            enabled=True,
            backend="opencv",
            camera_index=0,
            motion_pixel_threshold=4.0,
            require_motion_detection=True,
            warmup_frames=12,
            capture_delay_sec=0.05,
        ),
        steps=(
            SO101MotionStep(name="preflight_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
            SO101MotionStep(
                name="reach_object_pose",
                action="reach_object_pose",
                repeat=1,
                settle_time_sec=2.5,
                absolute_targets={
                    "shoulder_pan.pos": 0.5,
                    "shoulder_lift.pos": -96.0,
                    "elbow_flex.pos": 92.0,
                    "wrist_flex.pos": 71.5,
                    "wrist_roll.pos": 3.5,
                },
                max_relative_target=None,
                motion_threshold=8.0,
                notes="Single large absolute-target motion for a visible arm-only demo.",
            ),
            SO101MotionStep(name="final_stop", action="stop", repeat=1, settle_time_sec=0.8, expect_motion=False),
        ),
    )


def save_experiment_config(path: str | Path, config: SO101LabExperimentConfig) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def load_experiment_config(path: str | Path) -> SO101LabExperimentConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    replay_issues = _validate_replay_payload_aliases(payload.get("replay"))
    if replay_issues:
        raise ValueError("Invalid SO101 replay config:\n- " + "\n- ".join(replay_issues))
    return SO101LabExperimentConfig(
        experiment_name=str(payload.get("experiment_name", "so101_baseline")),
        task_instruction=str(payload.get("task_instruction", "")),
        mode=str(payload.get("mode", "motion_sequence")),
        output_root=str(payload.get("output_root", DEFAULT_OUTPUT_ROOT)),
        notes=str(payload.get("notes", "")),
        observation_settle_time_sec=float(payload.get("observation_settle_time_sec", 0.0)),
        after_action_capture_delay_sec=float(payload.get("after_action_capture_delay_sec", 0.0)),
        joint_motion_tolerance=float(payload.get("joint_motion_tolerance", 0.0)),
        aggressive_approach_enabled=bool(payload.get("aggressive_approach_enabled", False)),
        operator_reached_target=bool(payload.get("operator_reached_target", False)),
        target_reached_notes=str(payload.get("target_reached_notes", "")),
        robot=_load_robot_settings(payload.get("robot")),
        camera=_load_camera_settings(payload.get("camera")),
        cameras=_load_camera_settings_list(payload.get("cameras")),
        primary_camera_role=str(payload.get("primary_camera_role", "")),
        object=_load_object_settings(payload.get("object")),
        target_condition=_load_target_condition_settings(payload.get("target_condition")),
        replay=_load_replay_settings(payload.get("replay")),
        steps=tuple(_load_motion_step(step) for step in payload.get("steps", [])),
    )


def validate_experiment_config(config: SO101LabExperimentConfig) -> list[str]:
    issues: list[str] = []
    if not config.experiment_name.strip():
        issues.append("experiment_name must not be empty")
    if config.mode not in VALID_EXPERIMENT_MODES:
        issues.append(f"mode must be one of {sorted(VALID_EXPERIMENT_MODES)}")
    if config.robot.backend not in VALID_ROBOT_BACKENDS:
        issues.append(f"robot.backend must be one of {sorted(VALID_ROBOT_BACKENDS)}")
    if config.robot.enable_robot and config.robot.backend != "lerobot":
        issues.append("robot.enable_robot=true requires robot.backend=lerobot")
    if config.robot.enable_robot and not config.robot.robot_port.strip():
        issues.append("robot.robot_port is required when robot.enable_robot=true")
    if config.camera.enabled and config.camera.backend not in VALID_CAMERA_BACKENDS:
        issues.append(f"camera.backend must be one of {sorted(VALID_CAMERA_BACKENDS)}")
    if config.camera.enabled and config.camera.backend == "lerobot" and not config.robot.enable_robot:
        issues.append("camera.backend=lerobot requires robot.enable_robot=true")
    if config.cameras:
        enabled_cameras = [camera for camera in config.cameras if camera.enabled]
        if not enabled_cameras:
            issues.append("at least one enabled camera is required when cameras is provided")
        seen_roles: set[str] = set()
        duplicate_roles: set[str] = set()
        for index, camera in enumerate(config.cameras):
            if camera.backend not in VALID_CAMERA_BACKENDS:
                issues.append(f"cameras[{index}].backend must be one of {sorted(VALID_CAMERA_BACKENDS)}")
            if camera.enabled and camera.backend == "lerobot" and not config.robot.enable_robot:
                issues.append(f"cameras[{index}].backend=lerobot requires robot.enable_robot=true")
            role = camera.camera_role.strip()
            if role:
                if role in seen_roles:
                    duplicate_roles.add(role)
                seen_roles.add(role)
        if duplicate_roles:
            issues.append(f"cameras roles must be unique: {sorted(duplicate_roles)}")
        if config.primary_camera_role.strip() and config.primary_camera_role.strip() not in seen_roles:
            issues.append(
                f"primary_camera_role={config.primary_camera_role!r} must match one of the enabled cameras: {sorted(seen_roles)}"
            )
    if config.mode == "motion_sequence":
        if not config.steps:
            issues.append("at least one motion step is required")
        for index, step in enumerate(config.steps):
            if not step.name.strip():
                issues.append(f"steps[{index}].name must not be empty")
            if step.action not in LAB_ALLOWED_ACTIONS:
                issues.append(f"steps[{index}].action must be one of {sorted(LAB_ALLOWED_ACTIONS)}")
            if step.repeat < 1:
                issues.append(f"steps[{index}].repeat must be >= 1")
            if step.settle_time_sec < 0:
                issues.append(f"steps[{index}].settle_time_sec must be >= 0")
            if step.command_scale is not None and step.command_scale <= 0:
                issues.append(f"steps[{index}].command_scale must be > 0")
            if step.relative_deltas is not None and not step.relative_deltas:
                issues.append(f"steps[{index}].relative_deltas must not be empty when provided")
            if step.max_relative_target is not None and step.max_relative_target <= 0:
                issues.append(f"steps[{index}].max_relative_target must be > 0")
            if step.motion_threshold is not None and step.motion_threshold < 0:
                issues.append(f"steps[{index}].motion_threshold must be >= 0")
    if config.camera.motion_pixel_threshold < 0:
        issues.append("camera.motion_pixel_threshold must be >= 0")
    if config.camera.warmup_frames < 1:
        issues.append("camera.warmup_frames must be >= 1")
    if config.camera.capture_delay_sec < 0:
        issues.append("camera.capture_delay_sec must be >= 0")
    if config.observation_settle_time_sec < 0:
        issues.append("observation_settle_time_sec must be >= 0")
    if config.after_action_capture_delay_sec < 0:
        issues.append("after_action_capture_delay_sec must be >= 0")
    if config.joint_motion_tolerance < 0:
        issues.append("joint_motion_tolerance must be >= 0")
    if config.operator_reached_target and not config.object.present:
        issues.append("operator_reached_target=true requires object.present=true")
    if not 0.0 <= config.robot.gripper_open_value <= 100.0:
        issues.append("robot.gripper_open_value must be within [0, 100]")
    if not 0.0 <= config.robot.gripper_closed_value <= 100.0:
        issues.append("robot.gripper_closed_value must be within [0, 100]")
    if config.robot.gripper_open_value == config.robot.gripper_closed_value:
        issues.append("robot.gripper_open_value and robot.gripper_closed_value must differ")
    if config.object.present and not config.object.description.strip():
        issues.append("object.description is required when object.present=true")
    if config.object.present and config.object.operator_visual_check_required and not config.object.operator_visual_check:
        issues.append("object.operator_visual_check must be true before running an object-present experiment")
    if config.target_condition.enabled:
        if not config.target_condition.target_label.strip():
            issues.append("target_condition.target_label must not be empty when target_condition.enabled=true")
        if not config.target_condition.target_instruction.strip():
            issues.append("target_condition.target_instruction must not be empty when target_condition.enabled=true")
        if not config.target_condition.target_condition_type.strip():
            issues.append("target_condition.target_condition_type must not be empty when target_condition.enabled=true")
    if config.mode == "motion_sequence":
        for index, step in enumerate(config.steps):
            if step.absolute_targets is not None and not step.absolute_targets:
                issues.append(f"steps[{index}].absolute_targets must not be empty when provided")
            if step.action in ABSOLUTE_TARGET_ACTIONS and step.absolute_targets is None:
                issues.append(f"steps[{index}].absolute_targets is required for action '{step.action}'")
            if step.action not in ABSOLUTE_TARGET_ACTIONS and step.absolute_targets is not None:
                issues.append(f"steps[{index}].absolute_targets is only valid for absolute-target actions")
    if config.mode == "replay_episode":
        if config.steps:
            issues.append("steps must be empty when mode=replay_episode")
        if not config.replay.enabled:
            issues.append("replay.enabled must be true when mode=replay_episode")
        if not config.robot.enable_robot:
            issues.append("robot.enable_robot must be true when mode=replay_episode")
        if config.robot.backend != "lerobot":
            issues.append("robot.backend must be lerobot when mode=replay_episode")
        if not config.replay.dataset_repo_id.strip():
            issues.append("replay.dataset_repo_id is required when mode=replay_episode")
        if config.replay.episode_index < 0:
            issues.append("replay.episode_index must be >= 0")
        if config.replay.fps <= 0:
            issues.append("replay.fps must be > 0")
        if config.replay.requires_gripper and config.robot.skip_motor_check:
            issues.append("replay.requires_gripper=true is not allowed while robot.skip_motor_check=true")
        if config.replay.mid_replay_capture.enabled:
            if config.replay.mid_replay_capture.count <= 0:
                issues.append("replay.mid_replay_capture.count must be > 0 when enabled")
            if config.replay.mid_replay_capture.timing not in {
                "evenly_spaced_during_replay",
                "fractional_replay_time",
            }:
                issues.append(
                    "replay.mid_replay_capture.timing must be evenly_spaced_during_replay or fractional_replay_time when enabled"
                )
            if config.replay.mid_replay_capture.start_delay_s < 0:
                issues.append("replay.mid_replay_capture.start_delay_s must be >= 0")
            if config.replay.mid_replay_capture.capture_interval_s <= 0:
                issues.append("replay.mid_replay_capture.capture_interval_s must be > 0")
            if config.replay.mid_replay_capture.max_candidates <= 0:
                issues.append("replay.mid_replay_capture.max_candidates must be > 0")
            if config.replay.mid_replay_capture.timeout_s <= 0:
                issues.append("replay.mid_replay_capture.timeout_s must be > 0")
    return issues


def run_experiment(
    config: SO101LabExperimentConfig,
    *,
    run_id: str | None = None,
) -> SO101RunSummary:
    issues = validate_experiment_config(config)
    if issues:
        raise ValueError("Invalid SO101 experiment config:\n- " + "\n- ".join(issues))

    if config.mode == "replay_episode":
        return _run_replay_experiment(config, run_id=run_id)

    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    started_at = _timestamp()
    output_dir = Path(config.output_root) / config.experiment_name / resolved_run_id
    captures_dir = output_dir / "captures"
    logs_dir = output_dir / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    captures_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    config_path = save_experiment_config(output_dir / "config.json", config)
    csv_path = logs_dir / "steps.csv"
    summary_path = logs_dir / "summary.json"
    rows: list[SO101RunRow] = []
    executor: RobotActionExecutor | None = None
    camera: RobotCamera | None = None
    error_message = ""
    disconnect_error = ""
    initial_capture_path = ""
    final_capture_path = ""
    success = False
    execution_phase_success = False
    verified_motion_steps = 0
    unverified_motion_steps = 0
    motion_warning_rows = 0
    motion_failure_detected = False
    camera_diagnostics: dict[str, Any] = {}
    forward_command_scales: list[dict[str, Any]] = []
    approach_command_scales: list[dict[str, Any]] = []
    starting_observation: dict[str, float] = {}
    current_observation: dict[str, float] = {}

    try:
        executor = _build_executor(config.robot)
        camera = _build_camera(config.camera, executor) if config.camera.enabled else None
        camera_diagnostics = _camera_diagnostics(camera)

        if camera is not None:
            initial_capture_path = _capture_image(camera, captures_dir / "scene_before_run.png")
            camera_diagnostics = _camera_diagnostics(camera)
        starting_observation = _read_joint_positions_from_executor(executor)
        current_observation = dict(starting_observation)

        for step_index, step in enumerate(config.steps):
            for repeat_index in range(1, step.repeat + 1):
                before_image_path = ""
                after_image_path = ""
                side_by_side_image_path = ""
                diff_image_path = ""
                estimated_pixel_displacement = None
                motion_detected = None
                motion_verification_passed = None
                motion_verification_reason = ""
                step_had_nonfatal_verification_warning = False
                command_target_value = _command_target_value(step, config.robot)
                command_scale = _command_scale(step)
                command_max_relative_target = step.max_relative_target if step.max_relative_target is not None else config.robot.max_relative_target
                clamp_applied = None
                requested_relative_deltas_json = ""
                clamped_relative_deltas_json = ""
                requested_absolute_targets_json = ""
                clamped_absolute_targets_json = ""
                command_payload_json = ""
                expected_motion = _expected_motion(step)
                motion_threshold = _motion_threshold(step, config.camera)
                observation_before = _read_joint_positions_from_executor(executor)
                observation_after: dict[str, float] = {}
                observation_delta: dict[str, float] = {}
                observation_delta_abs_sum = None
                observation_delta_abs_max = None
                joint_motion_detected = None
                joint_motion_verification_passed = None
                joint_motion_verification_reason = ""
                if camera is not None and _should_capture_before(config.camera, step):
                    before_image_path = _capture_image(
                        camera,
                        captures_dir / f"{step_index:02d}_{_slugify(step.name)}_r{repeat_index}_before.png",
                    )
                    camera_diagnostics = _camera_diagnostics(camera)

                started_step = time.perf_counter()
                started_step_at = _timestamp()
                status = "success"
                message = ""
                try:
                    message, command_metadata = _execute_step_action(executor, step, config.robot)
                    command_payload_json = command_metadata["command_payload_json"]
                    clamp_applied = command_metadata["clamp_applied"]
                    requested_relative_deltas_json = command_metadata["requested_relative_deltas_json"]
                    clamped_relative_deltas_json = command_metadata["clamped_relative_deltas_json"]
                    requested_absolute_targets_json = command_metadata["requested_absolute_targets_json"]
                    clamped_absolute_targets_json = command_metadata["clamped_absolute_targets_json"]
                    if step.settle_time_sec > 0:
                        time.sleep(step.settle_time_sec)
                    if config.observation_settle_time_sec > 0:
                        time.sleep(config.observation_settle_time_sec)
                except Exception as exc:  # noqa: BLE001
                    status = "error"
                    message = str(exc)
                    error_message = message
                finished_step_at = _timestamp()
                duration_sec = round(time.perf_counter() - started_step, 4)
                observation_after = _read_joint_positions_from_executor(executor)
                observation_delta = _build_observation_delta(observation_before, observation_after)
                observation_delta_abs_sum = (
                    round(sum(abs(value) for value in observation_delta.values()), 4) if observation_delta else None
                )
                observation_delta_abs_max = (
                    round(max(abs(value) for value in observation_delta.values()), 4) if observation_delta else None
                )
                current_observation = dict(observation_after)
                if observation_delta_abs_max is not None:
                    joint_motion_detected = observation_delta_abs_max > config.joint_motion_tolerance
                    joint_motion_verification_passed = (not joint_motion_detected) if not expected_motion else True
                    joint_motion_verification_reason = (
                        f"max_joint_delta={observation_delta_abs_max}, tolerance={config.joint_motion_tolerance}, "
                        f"expected_motion={str(expected_motion).lower()}"
                    )
                else:
                    joint_motion_detected = None
                    joint_motion_verification_passed = None
                    joint_motion_verification_reason = "joint observation was unavailable"

                if config.after_action_capture_delay_sec > 0 and camera is not None and _should_capture_after(config.camera, step):
                    time.sleep(config.after_action_capture_delay_sec)

                if camera is not None and _should_capture_after(config.camera, step):
                    after_image_path = _capture_image(
                        camera,
                        captures_dir / f"{step_index:02d}_{_slugify(step.name)}_r{repeat_index}_after.png",
                    )
                    camera_diagnostics = _camera_diagnostics(camera)
                if before_image_path and after_image_path:
                    estimated_pixel_displacement = _estimate_pixel_displacement(before_image_path, after_image_path)
                    motion_detected = (
                        estimated_pixel_displacement is not None and motion_threshold is not None and estimated_pixel_displacement >= motion_threshold
                    )
                    if estimated_pixel_displacement is not None and motion_threshold is not None:
                        motion_verification_passed = motion_detected if expected_motion else not motion_detected
                        motion_verification_reason = (
                            f"pixel_displacement={estimated_pixel_displacement}, threshold={motion_threshold}, "
                            f"expected_motion={str(expected_motion).lower()}"
                        )
                    else:
                        motion_verification_passed = False
                        motion_verification_reason = "pixel displacement was unavailable"
                    if config.camera.save_comparison_artifacts:
                        side_by_side_image_path = str(
                            captures_dir / f"{step_index:02d}_{_slugify(step.name)}_r{repeat_index}_side_by_side.png"
                        )
                        diff_image_path = str(
                            captures_dir / f"{step_index:02d}_{_slugify(step.name)}_r{repeat_index}_diff.png"
                        )
                        _create_motion_comparison_artifacts(
                            before_image_path=before_image_path,
                            after_image_path=after_image_path,
                            side_by_side_path=side_by_side_image_path,
                            diff_image_path=diff_image_path,
                            overlay_lines=[
                                f"action={step.action}",
                                f"repeat_index={repeat_index}",
                                f"expected_motion={str(expected_motion).lower()}",
                                f"pixel_displacement={estimated_pixel_displacement}",
                            ],
                        )
                    if motion_verification_passed:
                        verified_motion_steps += 1
                    else:
                        unverified_motion_steps += 1
                        if status == "success" and config.camera.require_motion_detection and _should_enforce_verification_failure(expected_motion):
                            if expected_motion:
                                message = (
                                    f"camera verification did not detect enough motion for '{step.action}' "
                                    f"(pixel_displacement={estimated_pixel_displacement}, threshold={motion_threshold})"
                                )
                            else:
                                message = (
                                    f"camera verification detected unexpected motion for '{step.action}' "
                                    f"(pixel_displacement={estimated_pixel_displacement}, threshold={motion_threshold})"
                                )
                            status = "error"
                            error_message = message
                            motion_failure_detected = True
                        elif config.camera.require_motion_detection:
                            step_had_nonfatal_verification_warning = True
                else:
                    motion_verification_reason = "camera captures were unavailable for verification"
                    if config.camera.require_motion_detection:
                        motion_verification_passed = False
                        unverified_motion_steps += 1
                        if _should_enforce_verification_failure(expected_motion):
                            status = "error"
                            message = f"camera captures were unavailable for verification on '{step.action}'"
                            error_message = message
                            motion_failure_detected = True
                        else:
                            step_had_nonfatal_verification_warning = True
                if status == "success" and not expected_motion and joint_motion_verification_passed is False:
                    if _should_enforce_verification_failure(expected_motion):
                        status = "error"
                        message = (
                            f"joint verification detected unexpected motion for '{step.action}' "
                            f"(max_joint_delta={observation_delta_abs_max}, tolerance={config.joint_motion_tolerance})"
                        )
                        error_message = message
                        motion_failure_detected = True
                    else:
                        step_had_nonfatal_verification_warning = True
                        if not message:
                            message = (
                                f"warning: baseline settling remained visible for '{step.action}' "
                                f"(max_joint_delta={observation_delta_abs_max}, tolerance={config.joint_motion_tolerance})"
                            )
                if step_had_nonfatal_verification_warning:
                    motion_warning_rows += 1
                    if not message:
                        message = (
                            f"warning: baseline settling remained visible for '{step.action}' "
                            f"(motion_reason={motion_verification_reason}; joint_reason={joint_motion_verification_reason})"
                        )

                if step.action == "forward":
                    payload = {
                        "step_name": step.name,
                        "command_scale": command_scale,
                        "command_payload_json": command_payload_json,
                    }
                    forward_command_scales.append(payload)
                    if step.name.startswith("approach_pregrasp"):
                        approach_command_scales.append(payload)

                rows.append(
                    SO101RunRow(
                        run_id=resolved_run_id,
                        step_index=step_index,
                        repeat_index=repeat_index,
                        step_name=step.name,
                        action=step.action,
                        status=status,
                        message=message,
                        started_at=started_step_at,
                        finished_at=finished_step_at,
                        duration_sec=duration_sec,
                        settle_time_sec=step.settle_time_sec,
                        before_image_path=before_image_path,
                        after_image_path=after_image_path,
                        side_by_side_image_path=side_by_side_image_path,
                        diff_image_path=diff_image_path,
                        expected_motion=expected_motion,
                        motion_threshold=motion_threshold,
                        estimated_pixel_displacement=estimated_pixel_displacement,
                        motion_detected=motion_detected,
                        motion_verification_passed=motion_verification_passed,
                        motion_verification_reason=motion_verification_reason,
                        joint_motion_tolerance=config.joint_motion_tolerance,
                        joint_motion_detected=joint_motion_detected,
                        joint_motion_verification_passed=joint_motion_verification_passed,
                        joint_motion_verification_reason=joint_motion_verification_reason,
                        command_target_value=command_target_value,
                        command_scale=command_scale,
                        command_max_relative_target=command_max_relative_target,
                        clamp_applied=clamp_applied,
                        requested_relative_deltas_json=requested_relative_deltas_json,
                        clamped_relative_deltas_json=clamped_relative_deltas_json,
                        requested_absolute_targets_json=requested_absolute_targets_json,
                        clamped_absolute_targets_json=clamped_absolute_targets_json,
                        command_payload_json=command_payload_json,
                        observation_before_json=_json_dumps_compact(observation_before),
                        observation_after_json=_json_dumps_compact(observation_after),
                        observation_delta_json=_json_dumps_compact(observation_delta),
                        observation_delta_abs_sum=observation_delta_abs_sum,
                        observation_delta_abs_max=observation_delta_abs_max,
                        notes=step.notes,
                    )
                )
                if status != "success":
                    raise RuntimeError(message)

        if camera is not None:
            final_capture_path = _capture_image(camera, captures_dir / "scene_after_run.png")
            camera_diagnostics = _camera_diagnostics(camera)
        current_observation = _read_joint_positions_from_executor(executor)
        success = True
        execution_phase_success = True
    except Exception as exc:  # noqa: BLE001
        if not error_message:
            error_message = str(exc)
    finally:
        _write_rows(csv_path, rows)
        if executor is not None and hasattr(executor, "disconnect"):
            try:
                executor.disconnect()
            except Exception as exc:  # noqa: BLE001
                disconnect_error = str(exc)
                success = False
                error_message = f"{error_message}\nDisconnect error: {disconnect_error}".strip()

    finished_at = _timestamp()
    motion_verification_status = _summary_motion_verification_status(
        failure_detected=motion_failure_detected,
        warning_rows=motion_warning_rows,
        verified_steps=verified_motion_steps,
        unverified_steps=unverified_motion_steps,
    )
    overall_status = _summary_overall_status(
        execution_phase_success=execution_phase_success,
        cleanup_success=(disconnect_error == ""),
        motion_verification_status=motion_verification_status,
    )
    approach_stage_count = sum(1 for step in config.steps if step.name.startswith("approach_pregrasp"))
    summary = SO101RunSummary(
        run_id=resolved_run_id,
        experiment_name=config.experiment_name,
        success=success,
        started_at=started_at,
        finished_at=finished_at,
        output_dir=str(output_dir),
        config_path=str(config_path),
        csv_path=str(csv_path),
        summary_path=str(summary_path),
        robot_id=config.robot.robot_id,
        robot_type=config.robot.robot_type,
        robot_port=config.robot.robot_port,
        initial_capture_path=initial_capture_path,
        final_capture_path=final_capture_path,
        starting_observation_json=_json_dumps_any(starting_observation),
        robot_backend=config.robot.backend,
        camera_enabled=config.camera.enabled,
        camera_setup="single_camera",
        camera_backend=config.camera.backend if config.camera.enabled else "",
        camera_index=config.camera.camera_index if config.camera.enabled else None,
        camera_role=config.camera.camera_role if config.camera.enabled else "",
        camera_key=config.camera.camera_key if config.camera.enabled else "",
        primary_camera_role=config.camera.camera_role if config.camera.enabled else "",
        primary_camera_index=config.camera.camera_index if config.camera.enabled else None,
        camera_roles_json=_json_dumps_any(
            {
                config.camera.camera_role or "camera": {
                    "index": config.camera.camera_index if config.camera.enabled else None,
                    "backend": config.camera.backend if config.camera.enabled else "",
                    "enabled": config.camera.enabled,
                    "primary": True,
                }
            }
            if config.camera.enabled
            else {}
        ),
        camera_artifacts_json=_json_dumps_any(
            {
                config.camera.camera_role or "camera": {
                    "index": config.camera.camera_index if config.camera.enabled else None,
                    "backend": config.camera.backend if config.camera.enabled else "",
                    "scene_before": initial_capture_path,
                    "scene_after": final_capture_path,
                    "side_by_side": "",
                    "diff": "",
                }
            }
            if config.camera.enabled
            else {}
        ),
        camera_diagnostics_json=_json_dumps_any(camera_diagnostics),
        require_motion_detection=config.camera.require_motion_detection,
        motion_pixel_threshold=config.camera.motion_pixel_threshold,
        observation_settle_time_sec=config.observation_settle_time_sec,
        after_action_capture_delay_sec=config.after_action_capture_delay_sec,
        joint_motion_tolerance=config.joint_motion_tolerance,
        gripper_open_value=config.robot.gripper_open_value,
        gripper_closed_value=config.robot.gripper_closed_value,
        object_present=config.object.present,
        object_description=config.object.description,
        object_placement_notes=config.object.placement_notes,
        operator_visual_check_required=config.object.operator_visual_check_required,
        operator_visual_check=config.object.operator_visual_check,
        operator_visual_notes=config.object.operator_visual_notes,
        aggressive_approach_enabled=config.aggressive_approach_enabled,
        approach_stage_count=approach_stage_count,
        approach_command_scales_json=_json_dumps_any(approach_command_scales),
        operator_reached_target=config.operator_reached_target,
        target_reached_notes=config.target_reached_notes,
        target_condition_enabled=config.target_condition.enabled,
        target_label=config.target_condition.target_label,
        target_instruction=config.target_condition.target_instruction,
        target_condition_type=config.target_condition.target_condition_type,
        distractor_labels_json=_json_dumps_list(config.target_condition.distractor_labels),
        multi_object_scene=config.target_condition.multi_object_scene,
        wrong_object_evaluation=config.target_condition.wrong_object_evaluation,
        target_condition_note=config.target_condition.note,
        visual_target_grasp_result="",
        target_grasp_quality_note="",
        current_observation_json=_json_dumps_any(current_observation),
        forward_command_scales_json=_json_dumps_any(forward_command_scales),
        replay_enabled=False,
        replay_source="",
        replay_dataset_repo_id="",
        replay_local_dataset_path="",
        replay_episode_index=None,
        replay_resolved_dataset_repo_id="",
        replay_resolved_dataset_root="",
        replay_resolved_episode=None,
        replay_resolved_fps=None,
        replay_arm_only=False,
        replay_excluded_action_keys=(),
        replay_gripper_action_is_task_objective=False,
        replay_gripper_action_present=None,
        replay_action_filter_requested=False,
        replay_action_filter_enforced=False,
        replay_action_filter_note="",
        mid_replay_capture_enabled=False,
        mid_replay_capture_count=0,
        mid_replay_capture_timing="",
        mid_replay_capture_fractions_json="",
        mid_replay_capture_start_delay_s=0.0,
        mid_replay_capture_max_candidates=0,
        mid_replay_capture_candidate_count=0,
        mid_replay_capture_interval_s=0.0,
        mid_replay_capture_timeout_s=0.0,
        mid_replay_capture_timed_out=False,
        mid_replay_capture_warning="",
        mid_replay_capture_roles_json="",
        mid_replay_artifacts_json="",
        replay_stdout_path="",
        replay_stderr_path="",
        replay_return_code=None,
        replay_command_json="",
        configured_step_count=len(config.steps),
        executed_rows=len(rows),
        successful_rows=sum(1 for row in rows if row.status == "success"),
        failed_rows=sum(1 for row in rows if row.status != "success"),
        execution_phase_success=execution_phase_success,
        cleanup_success=(disconnect_error == ""),
        motion_verification_status=motion_verification_status,
        overall_status=overall_status,
        camera_motion_verified_steps=verified_motion_steps,
        camera_motion_unverified_steps=unverified_motion_steps,
        disconnect_error=disconnect_error,
        error_message=error_message,
    )
    summary_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _run_replay_experiment(
    config: SO101LabExperimentConfig,
    *,
    run_id: str | None = None,
) -> SO101RunSummary:
    if config.cameras:
        return _run_multi_camera_replay_experiment(config, run_id=run_id)

    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    started_at = _timestamp()
    output_dir = Path(config.output_root) / config.experiment_name / resolved_run_id
    captures_dir = output_dir / "captures"
    logs_dir = output_dir / "logs"
    replay_dir = output_dir / "replay"
    output_dir.mkdir(parents=True, exist_ok=True)
    captures_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)

    config_path = save_experiment_config(output_dir / "config.json", config)
    csv_path = logs_dir / "steps.csv"
    summary_path = logs_dir / "summary.json"

    executor: RobotActionExecutor | None = None
    camera: RobotCamera | None = None
    rows: list[SO101RunRow] = []
    error_message = ""
    disconnect_error = ""
    initial_capture_path = ""
    final_capture_path = ""
    camera_diagnostics: dict[str, Any] = {}
    starting_observation: dict[str, float] = {}
    current_observation: dict[str, float] = {}
    replay_stdout_path = str(replay_dir / "stdout.txt")
    replay_stderr_path = str(replay_dir / "stderr.txt")
    replay_return_code: int | None = None
    replay_command = _build_replay_command(config)
    replay_gripper_action_present = _detect_replay_gripper_action_present(config.replay)
    replay_action_filter_requested = bool(config.replay.exclude_action_keys)
    replay_action_filter_enforced = False
    replay_action_filter_note = (
        "Current wrapper uses lerobot-replay subprocess; gripper.pos exclusion is recorded as metadata but not enforced during replay."
        if replay_action_filter_requested
        else ""
    )
    mid_replay_capture_enabled = config.replay.mid_replay_capture.enabled
    mid_replay_capture_fractions = _resolve_mid_replay_capture_fraction_values(config) if mid_replay_capture_enabled else ()
    mid_replay_capture_count = len(mid_replay_capture_fractions) if mid_replay_capture_fractions else (
        config.replay.mid_replay_capture.count if mid_replay_capture_enabled else 0
    )
    mid_replay_capture_roles: list[str] = []
    mid_replay_artifacts_payload: dict[str, list[str]] = {}
    mid_replay_capture_timing = config.replay.mid_replay_capture.timing if mid_replay_capture_enabled else ""
    mid_replay_capture_fractions_json = (
        _json_dumps_any(list(mid_replay_capture_fractions)) if mid_replay_capture_fractions else ""
    )
    mid_replay_capture_start_delay_s = (
        config.replay.mid_replay_capture.start_delay_s if mid_replay_capture_enabled else 0.0
    )
    mid_replay_capture_max_candidates = config.replay.mid_replay_capture.max_candidates if mid_replay_capture_enabled else 0
    mid_replay_capture_candidate_count = 0
    mid_replay_capture_interval_s = config.replay.mid_replay_capture.capture_interval_s if mid_replay_capture_enabled else 0.0
    mid_replay_capture_timeout_s = config.replay.mid_replay_capture.timeout_s if mid_replay_capture_enabled else 0.0
    mid_replay_capture_timed_out = False
    mid_replay_capture_warning = ""
    mid_replay_capture_roles_json = ""
    mid_replay_artifacts_json = ""
    success = False
    execution_phase_success = False
    verified_motion_steps = 0
    unverified_motion_steps = 0
    motion_failure_detected = False
    primary_camera_runtime: SO101CameraRuntime | None = None
    camera_roles_payload: dict[str, Any] = {}
    camera_artifacts_payload: dict[str, dict[str, Any]] = {}

    try:
        # In replay mode, the subprocess should own the robot connection. The wrapper
        # only connects directly when a LeRobot-backed camera needs robot observations.
        needs_wrapper_robot = config.camera.enabled and config.camera.backend == "lerobot"
        executor = _build_executor(config.robot) if needs_wrapper_robot else None
        camera = _build_camera(config.camera, executor) if config.camera.enabled else None
        camera_diagnostics = _camera_diagnostics(camera)

        if camera is not None and config.replay.capture_before:
            initial_capture_path = _capture_image(camera, captures_dir / "scene_before_run.png")
            camera_diagnostics = _camera_diagnostics(camera)

        starting_observation = _read_joint_positions_from_executor(executor)
        current_observation = dict(starting_observation)
        mid_replay_capture_roles = _resolve_mid_replay_capture_roles(
            config,
            [SO101CameraRuntime(settings=config.camera, camera=camera)] if camera is not None else [],
        )
        mid_replay_capture_roles_json = _json_dumps_any(mid_replay_capture_roles) if mid_replay_capture_roles else ""

        before_image_path = initial_capture_path
        if not before_image_path and camera is not None:
            before_image_path = _capture_image(camera, captures_dir / "00_replay_wrapper_before.png")

        step_started_at = _timestamp()
        mid_replay_candidate_records: list[dict[str, Any]] = []

        if (
            mid_replay_capture_enabled
            and mid_replay_capture_timing == "fractional_replay_time"
            and mid_replay_capture_fractions
        ):
            def capture_mid_frame(mid_capture_index: int, timestamp_sec: float) -> dict[str, str]:
                if camera is None or not mid_replay_capture_roles:
                    return {}
                runtime = SO101CameraRuntime(settings=config.camera, camera=camera)
                return _capture_mid_replay_candidate_artifacts(
                    camera_runtimes=[runtime],
                    captures_dir=captures_dir,
                    candidate_index=mid_capture_index,
                    mid_capture_roles=mid_replay_capture_roles,
                )

            (
                replay_return_code,
                stdout,
                stderr,
                duration_sec,
                mid_replay_candidate_records,
                mid_replay_capture_timed_out,
                mid_replay_capture_warning,
                mid_replay_capture_candidate_count,
            ) = _run_replay_subprocess_with_fractional_mid_captures(
                replay_command=replay_command,
                on_mid_capture=capture_mid_frame,
                start_delay_s=mid_replay_capture_start_delay_s,
                capture_poll_interval_sec=mid_replay_capture_interval_s,
                max_candidates=mid_replay_capture_max_candidates,
                timeout_s=mid_replay_capture_timeout_s,
            )
        else:
            def capture_mid_frame(mid_capture_index: int) -> None:
                nonlocal mid_replay_artifacts_payload
                if not mid_replay_capture_enabled:
                    return
                if camera is None:
                    return
                runtime = SO101CameraRuntime(settings=config.camera, camera=camera)
                role_artifacts = _capture_mid_replay_artifacts(
                    config=config,
                    camera_runtimes=[runtime],
                    primary_camera_runtime=runtime,
                    captures_dir=captures_dir,
                    mid_capture_index=mid_capture_index,
                    mid_capture_roles=mid_replay_capture_roles,
                )
                for role, paths in role_artifacts.items():
                    if paths:
                        mid_replay_artifacts_payload.setdefault(role, []).extend(paths)

            replay_return_code, stdout, stderr, duration_sec, _ = _run_replay_subprocess_with_mid_captures(
                replay_command=replay_command,
                on_mid_capture=capture_mid_frame if mid_replay_capture_enabled else None,
                mid_capture_count=mid_replay_capture_count,
                mid_capture_spacing_sec=max(0.25, config.after_action_capture_delay_sec or 0.25),
            )
        step_finished_at = _timestamp()

        if config.replay.save_replay_stdout:
            Path(replay_stdout_path).write_text(stdout, encoding="utf-8")
        else:
            replay_stdout_path = ""
        if config.replay.save_replay_stderr:
            Path(replay_stderr_path).write_text(stderr, encoding="utf-8")
        else:
            replay_stderr_path = ""

        if config.after_action_capture_delay_sec > 0 and camera is not None and config.replay.capture_after:
            time.sleep(config.after_action_capture_delay_sec)

        after_image_path = ""
        side_by_side_image_path = ""
        diff_image_path = ""
        estimated_pixel_displacement = None
        motion_detected = None
        motion_verification_passed = None
        motion_verification_reason = ""

        if camera is not None and config.replay.capture_after:
            final_capture_path = _capture_image(camera, captures_dir / "scene_after_run.png")
            after_image_path = final_capture_path
            camera_diagnostics = _camera_diagnostics(camera)

        current_observation = _read_joint_positions_from_executor(executor)
        observation_delta = _build_observation_delta(starting_observation, current_observation)
        observation_delta_abs_sum = (
            round(sum(abs(value) for value in observation_delta.values()), 4) if observation_delta else None
        )
        observation_delta_abs_max = (
            round(max(abs(value) for value in observation_delta.values()), 4) if observation_delta else None
        )
        if before_image_path and after_image_path:
            estimated_pixel_displacement = _estimate_pixel_displacement(before_image_path, after_image_path)
            threshold = config.camera.motion_pixel_threshold
            motion_detected = (
                estimated_pixel_displacement is not None and estimated_pixel_displacement >= threshold
            )
            if estimated_pixel_displacement is not None:
                motion_verification_passed = motion_detected
                motion_verification_reason = (
                    f"pixel_displacement={estimated_pixel_displacement}, threshold={threshold}, expected_motion=true"
                )
                if motion_verification_passed:
                    verified_motion_steps += 1
                else:
                    unverified_motion_steps += 1
                    if config.camera.require_motion_detection:
                        motion_failure_detected = True
            else:
                motion_verification_passed = False
                motion_verification_reason = "pixel displacement was unavailable"
                unverified_motion_steps += 1

            if config.camera.save_comparison_artifacts:
                side_by_side_image_path = str(captures_dir / "00_replay_wrapper_side_by_side.png")
                diff_image_path = str(captures_dir / "00_replay_wrapper_diff.png")
                _create_motion_comparison_artifacts(
                    before_image_path=before_image_path,
                    after_image_path=after_image_path,
                    side_by_side_path=side_by_side_image_path,
                    diff_image_path=diff_image_path,
                    overlay_lines=[
                        "action=replay_episode",
                        f"episode_index={config.replay.episode_index}",
                        f"return_code={replay_return_code}",
                        f"pixel_displacement={estimated_pixel_displacement}",
                    ],
                )
        else:
            motion_verification_reason = "camera captures were unavailable for verification"

        if (
            mid_replay_capture_enabled
            and mid_replay_capture_timing == "fractional_replay_time"
            and mid_replay_capture_fractions
            and mid_replay_candidate_records
            and mid_replay_capture_roles
        ):
            mid_replay_artifacts_payload = _select_fractional_mid_replay_artifacts(
                candidate_records=mid_replay_candidate_records,
                fractions=mid_replay_capture_fractions,
                duration_sec=duration_sec,
                start_delay_s=mid_replay_capture_start_delay_s,
                captures_dir=captures_dir,
                primary_camera_runtime=SO101CameraRuntime(settings=config.camera, camera=camera) if camera is not None else None,
            )
        if mid_replay_capture_enabled and mid_replay_capture_roles:
            mid_replay_artifacts_json = _json_dumps_any(mid_replay_artifacts_payload) if mid_replay_artifacts_payload else ""

        status = "success" if replay_return_code == 0 else "error"
        message = f"replay_return_code={replay_return_code}"
        if replay_return_code != 0:
            error_message = (
                f"lerobot-replay exited with return code {replay_return_code}. "
                f"See replay stdout/stderr artifacts for details."
            )
            message = error_message
        elif config.camera.require_motion_detection and motion_verification_passed is False:
            status = "error"
            error_message = (
                f"camera verification did not detect enough motion during replay "
                f"(pixel_displacement={estimated_pixel_displacement}, threshold={config.camera.motion_pixel_threshold})"
            )
            message = error_message

        rows.append(
            SO101RunRow(
                run_id=resolved_run_id,
                step_index=0,
                repeat_index=1,
                step_name="replay_episode",
                action="replay_episode",
                status=status,
                message=message,
                started_at=step_started_at,
                finished_at=step_finished_at,
                duration_sec=duration_sec,
                settle_time_sec=0.0,
                before_image_path=before_image_path,
                after_image_path=after_image_path,
                side_by_side_image_path=side_by_side_image_path,
                diff_image_path=diff_image_path,
                expected_motion=True,
                motion_threshold=config.camera.motion_pixel_threshold if config.camera.enabled else None,
                estimated_pixel_displacement=estimated_pixel_displacement,
                motion_detected=motion_detected,
                motion_verification_passed=motion_verification_passed,
                motion_verification_reason=motion_verification_reason,
                joint_motion_tolerance=config.joint_motion_tolerance,
                joint_motion_detected=(
                    observation_delta_abs_max > config.joint_motion_tolerance
                    if observation_delta_abs_max is not None
                    else None
                ),
                joint_motion_verification_passed=(
                    observation_delta_abs_max > config.joint_motion_tolerance
                    if observation_delta_abs_max is not None
                    else None
                ),
                joint_motion_verification_reason=(
                    f"max_joint_delta={observation_delta_abs_max}, tolerance={config.joint_motion_tolerance}, expected_motion=true"
                    if observation_delta_abs_max is not None
                    else "joint observation was unavailable"
                ),
                command_target_value=None,
                command_scale=None,
                command_max_relative_target=config.robot.max_relative_target,
                clamp_applied=None,
                requested_relative_deltas_json="",
                clamped_relative_deltas_json="",
                requested_absolute_targets_json="",
                clamped_absolute_targets_json="",
                command_payload_json=_json_dumps_any(
                    {
                        "replay_command": replay_command,
                        "replay_source": config.replay.source,
                        "return_code": replay_return_code,
                    }
                ),
                observation_before_json=_json_dumps_compact(starting_observation),
                observation_after_json=_json_dumps_compact(current_observation),
                observation_delta_json=_json_dumps_compact(observation_delta),
                observation_delta_abs_sum=observation_delta_abs_sum,
                observation_delta_abs_max=observation_delta_abs_max,
                notes=config.replay.notes,
            )
        )

        success = replay_return_code == 0 and (not config.camera.require_motion_detection or motion_verification_passed is not False)
        execution_phase_success = success
    except Exception as exc:  # noqa: BLE001
        error_message = str(exc)
    finally:
        _write_rows(csv_path, rows)
        if executor is not None and hasattr(executor, "disconnect"):
            try:
                executor.disconnect()
            except Exception as exc:  # noqa: BLE001
                disconnect_error = str(exc)

    if disconnect_error:
        success = False
        if error_message:
            error_message = f"{error_message}\nDisconnect error: {disconnect_error}"
        else:
            error_message = f"Disconnect error: {disconnect_error}"

    finished_at = _timestamp()
    motion_verification_status = _summary_motion_verification_status(
        failure_detected=motion_failure_detected,
        warning_rows=0,
        verified_steps=verified_motion_steps,
        unverified_steps=unverified_motion_steps,
    )
    overall_status = _summary_overall_status(
        execution_phase_success=execution_phase_success,
        cleanup_success=(disconnect_error == ""),
        motion_verification_status=motion_verification_status,
    )
    summary = SO101RunSummary(
        run_id=resolved_run_id,
        experiment_name=config.experiment_name,
        success=success,
        started_at=started_at,
        finished_at=finished_at,
        output_dir=str(output_dir),
        config_path=str(config_path),
        csv_path=str(csv_path),
        summary_path=str(summary_path),
        robot_id=config.robot.robot_id,
        robot_type=config.robot.robot_type,
        robot_port=config.robot.robot_port,
        initial_capture_path=initial_capture_path,
        final_capture_path=final_capture_path,
        starting_observation_json=_json_dumps_any(starting_observation),
        robot_backend=config.robot.backend,
        camera_enabled=config.camera.enabled,
        camera_setup="single_camera",
        camera_backend=config.camera.backend if config.camera.enabled else "",
        camera_index=config.camera.camera_index if config.camera.enabled else None,
        camera_role=config.camera.camera_role if config.camera.enabled else "",
        camera_key=config.camera.camera_key if config.camera.enabled else "",
        primary_camera_role=config.camera.camera_role if config.camera.enabled else "",
        primary_camera_index=config.camera.camera_index if config.camera.enabled else None,
        camera_roles_json=_json_dumps_any(
            {
                config.camera.camera_role or "camera": {
                    "index": config.camera.camera_index if config.camera.enabled else None,
                    "backend": config.camera.backend if config.camera.enabled else "",
                    "enabled": config.camera.enabled,
                    "primary": True,
                }
            }
            if config.camera.enabled
            else {}
        ),
        camera_artifacts_json=_json_dumps_any(
            {
                config.camera.camera_role or "camera": {
                    "index": config.camera.camera_index if config.camera.enabled else None,
                    "backend": config.camera.backend if config.camera.enabled else "",
                    "scene_before": initial_capture_path,
                    "scene_after": final_capture_path,
                    "side_by_side": "",
                    "diff": "",
                }
            }
            if config.camera.enabled
            else {}
        ),
        camera_diagnostics_json=_json_dumps_any(camera_diagnostics),
        require_motion_detection=config.camera.require_motion_detection,
        motion_pixel_threshold=config.camera.motion_pixel_threshold,
        observation_settle_time_sec=config.observation_settle_time_sec,
        after_action_capture_delay_sec=config.after_action_capture_delay_sec,
        joint_motion_tolerance=config.joint_motion_tolerance,
        gripper_open_value=config.robot.gripper_open_value,
        gripper_closed_value=config.robot.gripper_closed_value,
        object_present=config.object.present,
        object_description=config.object.description,
        object_placement_notes=config.object.placement_notes,
        operator_visual_check_required=config.object.operator_visual_check_required,
        operator_visual_check=config.object.operator_visual_check,
        operator_visual_notes=config.object.operator_visual_notes,
        aggressive_approach_enabled=config.aggressive_approach_enabled,
        approach_stage_count=0,
        approach_command_scales_json="",
        operator_reached_target=config.operator_reached_target,
        target_reached_notes=config.target_reached_notes,
        target_condition_enabled=config.target_condition.enabled,
        target_label=config.target_condition.target_label,
        target_instruction=config.target_condition.target_instruction,
        target_condition_type=config.target_condition.target_condition_type,
        distractor_labels_json=_json_dumps_list(config.target_condition.distractor_labels),
        multi_object_scene=config.target_condition.multi_object_scene,
        wrong_object_evaluation=config.target_condition.wrong_object_evaluation,
        target_condition_note=config.target_condition.note,
        visual_target_grasp_result="",
        target_grasp_quality_note="",
        current_observation_json=_json_dumps_any(current_observation),
        forward_command_scales_json="",
        replay_enabled=config.replay.enabled,
        replay_source=config.replay.source,
        replay_dataset_repo_id=config.replay.dataset_repo_id,
        replay_local_dataset_path=config.replay.local_dataset_path,
        replay_episode_index=config.replay.episode_index,
        replay_resolved_dataset_repo_id=config.replay.dataset_repo_id,
        replay_resolved_dataset_root=config.replay.local_dataset_path,
        replay_resolved_episode=config.replay.episode_index,
        replay_resolved_fps=config.replay.fps,
        replay_arm_only=config.replay.arm_only,
        replay_excluded_action_keys=config.replay.exclude_action_keys,
        replay_gripper_action_is_task_objective=(
            not config.replay.arm_only and "gripper.pos" not in config.replay.exclude_action_keys
        ),
        replay_gripper_action_present=replay_gripper_action_present,
        replay_action_filter_requested=replay_action_filter_requested,
        replay_action_filter_enforced=replay_action_filter_enforced,
        replay_action_filter_note=replay_action_filter_note,
        mid_replay_capture_enabled=mid_replay_capture_enabled,
        mid_replay_capture_count=mid_replay_capture_count,
        mid_replay_capture_timing=mid_replay_capture_timing,
        mid_replay_capture_fractions_json=mid_replay_capture_fractions_json,
        mid_replay_capture_start_delay_s=mid_replay_capture_start_delay_s,
        mid_replay_capture_max_candidates=mid_replay_capture_max_candidates,
        mid_replay_capture_candidate_count=mid_replay_capture_candidate_count,
        mid_replay_capture_interval_s=mid_replay_capture_interval_s,
        mid_replay_capture_timeout_s=mid_replay_capture_timeout_s,
        mid_replay_capture_timed_out=mid_replay_capture_timed_out,
        mid_replay_capture_warning=mid_replay_capture_warning,
        mid_replay_capture_roles_json=mid_replay_capture_roles_json,
        mid_replay_artifacts_json=mid_replay_artifacts_json,
        replay_stdout_path=replay_stdout_path,
        replay_stderr_path=replay_stderr_path,
        replay_return_code=replay_return_code,
        replay_command_json=_json_dumps_any({"argv": replay_command}),
        configured_step_count=0,
        executed_rows=len(rows),
        successful_rows=sum(1 for row in rows if row.status == "success"),
        failed_rows=sum(1 for row in rows if row.status != "success"),
        execution_phase_success=execution_phase_success,
        cleanup_success=(disconnect_error == ""),
        motion_verification_status=motion_verification_status,
        overall_status=overall_status,
        camera_motion_verified_steps=verified_motion_steps,
        camera_motion_unverified_steps=unverified_motion_steps,
        disconnect_error=disconnect_error,
        error_message=error_message,
    )
    summary_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _run_multi_camera_replay_experiment(
    config: SO101LabExperimentConfig,
    *,
    run_id: str | None = None,
) -> SO101RunSummary:
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    started_at = _timestamp()
    output_dir = Path(config.output_root) / config.experiment_name / resolved_run_id
    captures_dir = output_dir / "captures"
    logs_dir = output_dir / "logs"
    replay_dir = output_dir / "replay"
    output_dir.mkdir(parents=True, exist_ok=True)
    captures_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)

    config_path = save_experiment_config(output_dir / "config.json", config)
    csv_path = logs_dir / "steps.csv"
    summary_path = logs_dir / "summary.json"

    camera_settings_list, camera_setup = _resolve_replay_camera_settings(config)
    primary_camera_settings = _select_primary_camera_settings(camera_settings_list, config.primary_camera_role)
    camera_runtimes: list[SO101CameraRuntime] = []
    executor: RobotActionExecutor | None = None
    rows: list[SO101RunRow] = []
    error_message = ""
    disconnect_error = ""
    initial_capture_path = ""
    final_capture_path = ""
    camera_diagnostics: dict[str, Any] = {}
    starting_observation: dict[str, float] = {}
    current_observation: dict[str, float] = {}
    replay_stdout_path = str(replay_dir / "stdout.txt")
    replay_stderr_path = str(replay_dir / "stderr.txt")
    replay_return_code: int | None = None
    replay_command = _build_replay_command(config)
    replay_gripper_action_present = _detect_replay_gripper_action_present(config.replay)
    replay_action_filter_requested = bool(config.replay.exclude_action_keys)
    replay_action_filter_enforced = False
    replay_action_filter_note = (
        "Current wrapper uses lerobot-replay subprocess; gripper.pos exclusion is recorded as metadata but not enforced during replay."
        if replay_action_filter_requested
        else ""
    )
    mid_replay_capture_enabled = config.replay.mid_replay_capture.enabled
    mid_replay_capture_fractions = _resolve_mid_replay_capture_fraction_values(config) if mid_replay_capture_enabled else ()
    mid_replay_capture_count = len(mid_replay_capture_fractions) if mid_replay_capture_fractions else (
        config.replay.mid_replay_capture.count if mid_replay_capture_enabled else 0
    )
    mid_replay_capture_roles: list[str] = []
    mid_replay_artifacts_payload: dict[str, list[str]] = {}
    mid_replay_capture_timing = config.replay.mid_replay_capture.timing if mid_replay_capture_enabled else ""
    mid_replay_capture_fractions_json = (
        _json_dumps_any(list(mid_replay_capture_fractions)) if mid_replay_capture_fractions else ""
    )
    mid_replay_capture_start_delay_s = (
        config.replay.mid_replay_capture.start_delay_s if mid_replay_capture_enabled else 0.0
    )
    mid_replay_capture_max_candidates = config.replay.mid_replay_capture.max_candidates if mid_replay_capture_enabled else 0
    mid_replay_capture_candidate_count = 0
    mid_replay_capture_interval_s = config.replay.mid_replay_capture.capture_interval_s if mid_replay_capture_enabled else 0.0
    mid_replay_capture_timeout_s = config.replay.mid_replay_capture.timeout_s if mid_replay_capture_enabled else 0.0
    mid_replay_capture_timed_out = False
    mid_replay_capture_warning = ""
    mid_replay_capture_roles_json = ""
    mid_replay_artifacts_json = ""
    success = False
    execution_phase_success = False
    verified_motion_steps = 0
    unverified_motion_steps = 0
    motion_failure_detected = False

    try:
        needs_wrapper_robot = any(settings.backend == "lerobot" for settings in camera_settings_list)
        executor = _build_executor(config.robot) if needs_wrapper_robot else None
        camera_runtimes = [SO101CameraRuntime(settings=settings, camera=_build_camera(settings, executor)) for settings in camera_settings_list]
        primary_camera_runtime = _select_primary_camera_runtime(camera_runtimes, primary_camera_settings)
        if primary_camera_runtime is not None:
            camera_diagnostics = _camera_diagnostics(primary_camera_runtime.camera)

        camera_roles_payload = {
            runtime.settings.camera_role: {
                "index": runtime.settings.camera_index,
                "backend": runtime.settings.backend,
                "enabled": runtime.settings.enabled,
                "primary": bool(
                    primary_camera_runtime is not None
                    and runtime.settings.camera_role == primary_camera_runtime.settings.camera_role
                ),
            }
            for runtime in camera_runtimes
        }
        camera_artifacts_payload: dict[str, dict[str, Any]] = {
            runtime.settings.camera_role: {
                "index": runtime.settings.camera_index,
                "backend": runtime.settings.backend,
                "scene_before": "",
                "scene_after": "",
                "side_by_side": "",
                "diff": "",
            }
            for runtime in camera_runtimes
        }

        for runtime in camera_runtimes:
            if not config.replay.capture_before:
                continue
            before_path = _capture_camera_frame(
                camera_runtime=runtime,
                captures_dir=captures_dir,
                use_role_directory=True,
                filename="scene_before_run.png",
            )
            camera_artifacts_payload[runtime.settings.camera_role]["scene_before"] = before_path
            if primary_camera_runtime is not None and runtime.settings.camera_role == primary_camera_runtime.settings.camera_role:
                initial_capture_path = _copy_camera_artifact(before_path, captures_dir / "scene_before_run.png")

        starting_observation = _read_joint_positions_from_executor(executor)
        current_observation = dict(starting_observation)
        mid_replay_capture_roles = _resolve_mid_replay_capture_roles(config, camera_runtimes)
        mid_replay_capture_roles_json = _json_dumps_any(mid_replay_capture_roles) if mid_replay_capture_roles else ""

        step_started_at = _timestamp()
        mid_replay_candidate_records: list[dict[str, Any]] = []
        if (
            mid_replay_capture_enabled
            and mid_replay_capture_timing == "fractional_replay_time"
            and mid_replay_capture_fractions
        ):
            def capture_mid_frame(mid_capture_index: int, timestamp_sec: float) -> dict[str, str]:
                if not mid_replay_capture_roles:
                    return {}
                return _capture_mid_replay_candidate_artifacts(
                    camera_runtimes=camera_runtimes,
                    captures_dir=captures_dir,
                    candidate_index=mid_capture_index,
                    mid_capture_roles=mid_replay_capture_roles,
                )

            (
                replay_return_code,
                stdout,
                stderr,
                duration_sec,
                mid_replay_candidate_records,
                mid_replay_capture_timed_out,
                mid_replay_capture_warning,
                mid_replay_capture_candidate_count,
            ) = _run_replay_subprocess_with_fractional_mid_captures(
                replay_command=replay_command,
                on_mid_capture=capture_mid_frame if mid_replay_capture_enabled else None,
                start_delay_s=mid_replay_capture_start_delay_s,
                capture_poll_interval_sec=mid_replay_capture_interval_s,
                max_candidates=mid_replay_capture_max_candidates,
                timeout_s=mid_replay_capture_timeout_s,
            )
        else:
            def capture_mid_frame(mid_capture_index: int) -> None:
                nonlocal mid_replay_artifacts_payload
                if not mid_replay_capture_enabled or not mid_replay_capture_roles:
                    return
                role_artifacts = _capture_mid_replay_artifacts(
                    config=config,
                    camera_runtimes=camera_runtimes,
                    primary_camera_runtime=primary_camera_runtime,
                    captures_dir=captures_dir,
                    mid_capture_index=mid_capture_index,
                    mid_capture_roles=mid_replay_capture_roles,
                )
                for role, paths in role_artifacts.items():
                    if paths:
                        mid_replay_artifacts_payload.setdefault(role, []).extend(paths)

            replay_return_code, stdout, stderr, duration_sec, _ = _run_replay_subprocess_with_mid_captures(
                replay_command=replay_command,
                on_mid_capture=capture_mid_frame if mid_replay_capture_enabled else None,
                mid_capture_count=mid_replay_capture_count,
                mid_capture_spacing_sec=max(0.25, config.after_action_capture_delay_sec or 0.25),
            )
        step_finished_at = _timestamp()

        if config.replay.save_replay_stdout:
            Path(replay_stdout_path).write_text(stdout, encoding="utf-8")
        else:
            replay_stdout_path = ""
        if config.replay.save_replay_stderr:
            Path(replay_stderr_path).write_text(stderr, encoding="utf-8")
        else:
            replay_stderr_path = ""

        if config.after_action_capture_delay_sec > 0 and camera_runtimes and config.replay.capture_after:
            time.sleep(config.after_action_capture_delay_sec)

        for runtime in camera_runtimes:
            if not config.replay.capture_after:
                continue
            after_path = _capture_camera_frame(
                camera_runtime=runtime,
                captures_dir=captures_dir,
                use_role_directory=True,
                filename="scene_after_run.png",
            )
            camera_artifacts_payload[runtime.settings.camera_role]["scene_after"] = after_path
            if primary_camera_runtime is not None and runtime.settings.camera_role == primary_camera_runtime.settings.camera_role:
                final_capture_path = _copy_camera_artifact(after_path, captures_dir / "scene_after_run.png")
                camera_diagnostics = _camera_diagnostics(runtime.camera)

        before_image_path = initial_capture_path
        after_image_path = final_capture_path
        side_by_side_image_path = ""
        diff_image_path = ""
        estimated_pixel_displacement = None
        motion_detected = None
        motion_verification_passed = None
        motion_verification_reason = ""

        observation_delta = _build_observation_delta(starting_observation, current_observation)
        observation_delta_abs_sum = (
            round(sum(abs(value) for value in observation_delta.values()), 4) if observation_delta else None
        )
        observation_delta_abs_max = (
            round(max(abs(value) for value in observation_delta.values()), 4) if observation_delta else None
        )

        for runtime in camera_runtimes:
            role = runtime.settings.camera_role
            before_path = camera_artifacts_payload.get(role, {}).get("scene_before", "")
            after_path = camera_artifacts_payload.get(role, {}).get("scene_after", "")
            if before_path and after_path and config.camera.save_comparison_artifacts:
                comparison = _write_camera_comparison_artifacts(
                    camera_runtime=runtime,
                    captures_dir=captures_dir,
                    use_role_directory=True,
                    before_image_path=before_path,
                    after_image_path=after_path,
                )
                camera_artifacts_payload[role]["side_by_side"] = comparison["side_by_side"]
                camera_artifacts_payload[role]["diff"] = comparison["diff"]
                if primary_camera_runtime is not None and role == primary_camera_runtime.settings.camera_role:
                    _copy_camera_artifact(comparison["side_by_side"], captures_dir / "00_replay_wrapper_side_by_side.png")
                    _copy_camera_artifact(comparison["diff"], captures_dir / "00_replay_wrapper_diff.png")

        if primary_camera_runtime is not None:
            primary_role = primary_camera_runtime.settings.camera_role
            primary_before = camera_artifacts_payload.get(primary_role, {}).get("scene_before", "")
            primary_after = camera_artifacts_payload.get(primary_role, {}).get("scene_after", "")
            if primary_before and primary_after:
                estimated_pixel_displacement = _estimate_pixel_displacement(primary_before, primary_after)
                threshold = config.camera.motion_pixel_threshold
                motion_detected = (
                    estimated_pixel_displacement is not None and estimated_pixel_displacement >= threshold
                )
                if estimated_pixel_displacement is not None:
                    motion_verification_passed = motion_detected
                    motion_verification_reason = (
                        f"pixel_displacement={estimated_pixel_displacement}, threshold={threshold}, expected_motion=true"
                    )
                    if motion_verification_passed:
                        verified_motion_steps += 1
                    else:
                        unverified_motion_steps += 1
                        if config.camera.require_motion_detection:
                            motion_failure_detected = True
                else:
                    motion_verification_passed = False
                    motion_verification_reason = "pixel displacement was unavailable"
                    unverified_motion_steps += 1
            else:
                motion_verification_reason = "camera captures were unavailable for verification"
        else:
            motion_verification_reason = "camera captures were unavailable for verification"

        if (
            mid_replay_capture_enabled
            and mid_replay_capture_timing == "fractional_replay_time"
            and mid_replay_capture_fractions
            and mid_replay_candidate_records
            and mid_replay_capture_roles
        ):
            mid_replay_artifacts_payload = _select_fractional_mid_replay_artifacts(
                candidate_records=mid_replay_candidate_records,
                fractions=mid_replay_capture_fractions,
                duration_sec=duration_sec,
                start_delay_s=mid_replay_capture_start_delay_s,
                captures_dir=captures_dir,
                primary_camera_runtime=primary_camera_runtime,
            )
            if len(mid_replay_candidate_records) < len(mid_replay_capture_fractions):
                missing_count = len(mid_replay_capture_fractions) - len(mid_replay_candidate_records)
                warning_suffix = f"fractional mid replay captured only {len(mid_replay_candidate_records)} of {len(mid_replay_capture_fractions)} requested candidates ({missing_count} missing)."
                mid_replay_capture_warning = (
                    f"{mid_replay_capture_warning}; {warning_suffix}" if mid_replay_capture_warning else warning_suffix
                )
        if mid_replay_capture_enabled and mid_replay_capture_timing == "fractional_replay_time":
            if mid_replay_capture_candidate_count == 0:
                mid_replay_capture_candidate_count = len(mid_replay_candidate_records)
        if mid_replay_capture_enabled and mid_replay_capture_roles:
            mid_replay_artifacts_json = _json_dumps_any(mid_replay_artifacts_payload) if mid_replay_artifacts_payload else ""

        status = "success" if replay_return_code == 0 else "error"
        message = f"replay_return_code={replay_return_code}"
        if replay_return_code != 0:
            error_message = (
                f"lerobot-replay exited with return code {replay_return_code}. "
                f"See replay stdout/stderr artifacts for details."
            )
            message = error_message
        elif config.camera.require_motion_detection and motion_verification_passed is False:
            status = "error"
            error_message = (
                f"camera verification did not detect enough motion during replay "
                f"(pixel_displacement={estimated_pixel_displacement}, threshold={config.camera.motion_pixel_threshold})"
            )
            message = error_message

        rows.append(
            SO101RunRow(
                run_id=resolved_run_id,
                step_index=0,
                repeat_index=1,
                step_name="replay_episode",
                action="replay_episode",
                status=status,
                message=message,
                started_at=step_started_at,
                finished_at=step_finished_at,
                duration_sec=duration_sec,
                settle_time_sec=0.0,
                before_image_path=before_image_path,
                after_image_path=after_image_path,
                side_by_side_image_path=side_by_side_image_path,
                diff_image_path=diff_image_path,
                expected_motion=True,
                motion_threshold=config.camera.motion_pixel_threshold if config.camera.enabled else None,
                estimated_pixel_displacement=estimated_pixel_displacement,
                motion_detected=motion_detected,
                motion_verification_passed=motion_verification_passed,
                motion_verification_reason=motion_verification_reason,
                joint_motion_tolerance=config.joint_motion_tolerance,
                joint_motion_detected=(
                    observation_delta_abs_max > config.joint_motion_tolerance
                    if observation_delta_abs_max is not None
                    else None
                ),
                joint_motion_verification_passed=(
                    observation_delta_abs_max > config.joint_motion_tolerance
                    if observation_delta_abs_max is not None
                    else None
                ),
                joint_motion_verification_reason=(
                    f"max_joint_delta={observation_delta_abs_max}, tolerance={config.joint_motion_tolerance}, expected_motion=true"
                    if observation_delta_abs_max is not None
                    else "joint observation was unavailable"
                ),
                command_target_value=None,
                command_scale=None,
                command_max_relative_target=config.robot.max_relative_target,
                clamp_applied=None,
                requested_relative_deltas_json="",
                clamped_relative_deltas_json="",
                requested_absolute_targets_json="",
                clamped_absolute_targets_json="",
                command_payload_json=_json_dumps_any(
                    {
                        "replay_command": replay_command,
                        "replay_source": config.replay.source,
                        "return_code": replay_return_code,
                    }
                ),
                observation_before_json=_json_dumps_compact(starting_observation),
                observation_after_json=_json_dumps_compact(current_observation),
                observation_delta_json=_json_dumps_compact(observation_delta),
                observation_delta_abs_sum=observation_delta_abs_sum,
                observation_delta_abs_max=observation_delta_abs_max,
                notes=config.replay.notes,
            )
        )

        success = replay_return_code == 0 and (not config.camera.require_motion_detection or motion_verification_passed is not False)
        execution_phase_success = success
    except Exception as exc:  # noqa: BLE001
        error_message = str(exc)
    finally:
        _write_rows(csv_path, rows)
        if executor is not None and hasattr(executor, "disconnect"):
            try:
                executor.disconnect()
            except Exception as exc:  # noqa: BLE001
                disconnect_error = str(exc)

    if disconnect_error:
        success = False
        if error_message:
            error_message = f"{error_message}\nDisconnect error: {disconnect_error}"
        else:
            error_message = f"Disconnect error: {disconnect_error}"

    finished_at = _timestamp()
    motion_verification_status = _summary_motion_verification_status(
        failure_detected=motion_failure_detected,
        warning_rows=0,
        verified_steps=verified_motion_steps,
        unverified_steps=unverified_motion_steps,
    )
    overall_status = _summary_overall_status(
        execution_phase_success=execution_phase_success,
        cleanup_success=(disconnect_error == ""),
        motion_verification_status=motion_verification_status,
    )
    summary = SO101RunSummary(
        run_id=resolved_run_id,
        experiment_name=config.experiment_name,
        success=success,
        started_at=started_at,
        finished_at=finished_at,
        output_dir=str(output_dir),
        config_path=str(config_path),
        csv_path=str(csv_path),
        summary_path=str(summary_path),
        robot_id=config.robot.robot_id,
        robot_type=config.robot.robot_type,
        robot_port=config.robot.robot_port,
        initial_capture_path=initial_capture_path,
        final_capture_path=final_capture_path,
        starting_observation_json=_json_dumps_any(starting_observation),
        robot_backend=config.robot.backend,
        camera_enabled=bool(camera_runtimes),
        camera_setup=camera_setup,
        camera_backend=primary_camera_runtime.settings.backend if primary_camera_runtime is not None else "",
        camera_index=primary_camera_runtime.settings.camera_index if primary_camera_runtime is not None else None,
        camera_role=primary_camera_runtime.settings.camera_role if primary_camera_runtime is not None else "",
        camera_key=primary_camera_runtime.settings.camera_key if primary_camera_runtime is not None else "",
        primary_camera_role=primary_camera_runtime.settings.camera_role if primary_camera_runtime is not None else "",
        primary_camera_index=primary_camera_runtime.settings.camera_index if primary_camera_runtime is not None else None,
        camera_roles_json=_json_dumps_any(camera_roles_payload) if camera_runtimes else "",
        camera_artifacts_json=_json_dumps_any(camera_artifacts_payload) if camera_artifacts_payload else "",
        camera_diagnostics_json=_json_dumps_any(camera_diagnostics),
        require_motion_detection=config.camera.require_motion_detection,
        motion_pixel_threshold=config.camera.motion_pixel_threshold,
        observation_settle_time_sec=config.observation_settle_time_sec,
        after_action_capture_delay_sec=config.after_action_capture_delay_sec,
        joint_motion_tolerance=config.joint_motion_tolerance,
        gripper_open_value=config.robot.gripper_open_value,
        gripper_closed_value=config.robot.gripper_closed_value,
        object_present=config.object.present,
        object_description=config.object.description,
        object_placement_notes=config.object.placement_notes,
        operator_visual_check_required=config.object.operator_visual_check_required,
        operator_visual_check=config.object.operator_visual_check,
        operator_visual_notes=config.object.operator_visual_notes,
        aggressive_approach_enabled=config.aggressive_approach_enabled,
        approach_stage_count=0,
        approach_command_scales_json="",
        operator_reached_target=config.operator_reached_target,
        target_reached_notes=config.target_reached_notes,
        target_condition_enabled=config.target_condition.enabled,
        target_label=config.target_condition.target_label,
        target_instruction=config.target_condition.target_instruction,
        target_condition_type=config.target_condition.target_condition_type,
        distractor_labels_json=_json_dumps_list(config.target_condition.distractor_labels),
        multi_object_scene=config.target_condition.multi_object_scene,
        wrong_object_evaluation=config.target_condition.wrong_object_evaluation,
        target_condition_note=config.target_condition.note,
        visual_target_grasp_result="",
        target_grasp_quality_note="",
        current_observation_json=_json_dumps_any(current_observation),
        forward_command_scales_json="",
        replay_enabled=config.replay.enabled,
        replay_source=config.replay.source,
        replay_dataset_repo_id=config.replay.dataset_repo_id,
        replay_local_dataset_path=config.replay.local_dataset_path,
        replay_episode_index=config.replay.episode_index,
        replay_resolved_dataset_repo_id=config.replay.dataset_repo_id,
        replay_resolved_dataset_root=config.replay.local_dataset_path,
        replay_resolved_episode=config.replay.episode_index,
        replay_resolved_fps=config.replay.fps,
        replay_arm_only=config.replay.arm_only,
        replay_excluded_action_keys=config.replay.exclude_action_keys,
        replay_gripper_action_is_task_objective=(
            not config.replay.arm_only and "gripper.pos" not in config.replay.exclude_action_keys
        ),
        replay_gripper_action_present=replay_gripper_action_present,
        replay_action_filter_requested=replay_action_filter_requested,
        replay_action_filter_enforced=replay_action_filter_enforced,
        replay_action_filter_note=replay_action_filter_note,
        mid_replay_capture_enabled=mid_replay_capture_enabled,
        mid_replay_capture_count=mid_replay_capture_count,
        mid_replay_capture_timing=mid_replay_capture_timing,
        mid_replay_capture_fractions_json=mid_replay_capture_fractions_json,
        mid_replay_capture_start_delay_s=mid_replay_capture_start_delay_s,
        mid_replay_capture_max_candidates=mid_replay_capture_max_candidates,
        mid_replay_capture_candidate_count=mid_replay_capture_candidate_count,
        mid_replay_capture_interval_s=mid_replay_capture_interval_s,
        mid_replay_capture_timeout_s=mid_replay_capture_timeout_s,
        mid_replay_capture_timed_out=mid_replay_capture_timed_out,
        mid_replay_capture_warning=mid_replay_capture_warning,
        mid_replay_capture_roles_json=mid_replay_capture_roles_json,
        mid_replay_artifacts_json=mid_replay_artifacts_json,
        replay_stdout_path=replay_stdout_path,
        replay_stderr_path=replay_stderr_path,
        replay_return_code=replay_return_code,
        replay_command_json=_json_dumps_any({"argv": replay_command}),
        configured_step_count=0,
        executed_rows=len(rows),
        successful_rows=sum(1 for row in rows if row.status == "success"),
        failed_rows=sum(1 for row in rows if row.status != "success"),
        execution_phase_success=execution_phase_success,
        cleanup_success=(disconnect_error == ""),
        motion_verification_status=motion_verification_status,
        overall_status=overall_status,
        camera_motion_verified_steps=verified_motion_steps,
        camera_motion_unverified_steps=unverified_motion_steps,
        disconnect_error=disconnect_error,
        error_message=error_message,
    )
    summary_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main_init_so101_lab(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a starter SO101 lab experiment config.")
    parser.add_argument("--out", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--experiment-name", default="so101_baseline")
    parser.add_argument(
        "--template",
        choices=(
            "baseline",
            "grasp_check",
            "gripper_open_only",
            "gripper_close_only",
            "gripper_open_close",
            "forward_only",
            "forward_calibration",
            "approach_only",
            "grasp_check_no_object_targeted",
            "grasp_check_object",
            "grasp_check_object_aggressive",
            "grasp_check_object_aggressive_close",
            "grasp_check_object_big_approach",
            "grasp_check_object_big_approach_close",
            "reach_object_absolute",
            "reach_object_absolute_close",
            "reach_object_absolute_move",
            "replay_episode",
        ),
        default="baseline",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--enable-camera", action="store_true")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        raise FileExistsError(f"Config already exists: {args.out}. Re-run with --force to overwrite it.")

    if args.template == "grasp_check":
        config = create_grasp_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "gripper_open_only":
        config = create_open_gripper_only_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "gripper_close_only":
        config = create_close_gripper_only_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "gripper_open_close":
        config = create_open_close_gripper_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "forward_only":
        config = create_forward_only_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "forward_calibration":
        config = create_forward_calibration_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "approach_only":
        config = create_approach_only_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "grasp_check_no_object_targeted":
        config = create_grasp_check_no_object_targeted_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "grasp_check_object":
        config = create_grasp_check_object_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "grasp_check_object_aggressive":
        config = create_grasp_check_object_aggressive_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "grasp_check_object_aggressive_close":
        config = create_grasp_check_object_aggressive_close_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "grasp_check_object_big_approach":
        config = create_grasp_check_object_big_approach_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "grasp_check_object_big_approach_close":
        config = create_grasp_check_object_big_approach_close_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "reach_object_absolute":
        config = create_reach_object_absolute_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "reach_object_absolute_close":
        config = create_reach_object_absolute_close_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "reach_object_absolute_move":
        config = create_reach_object_absolute_move_experiment_config(experiment_name=args.experiment_name)
    elif args.template == "replay_episode":
        config = create_replay_episode_experiment_config(experiment_name=args.experiment_name)
    else:
        config = create_default_experiment_config(experiment_name=args.experiment_name)
    if args.enable_camera:
        config = SO101LabExperimentConfig(
            experiment_name=config.experiment_name,
            task_instruction=config.task_instruction,
            output_root=config.output_root,
            notes=config.notes,
            observation_settle_time_sec=config.observation_settle_time_sec,
            after_action_capture_delay_sec=config.after_action_capture_delay_sec,
            joint_motion_tolerance=config.joint_motion_tolerance,
            aggressive_approach_enabled=config.aggressive_approach_enabled,
            operator_reached_target=config.operator_reached_target,
            target_reached_notes=config.target_reached_notes,
            robot=config.robot,
            camera=SO101CameraSettings(enabled=True, backend="dummy"),
            object=config.object,
            target_condition=config.target_condition,
            replay=config.replay,
            steps=config.steps,
        )
    output_path = save_experiment_config(args.out, config)
    print(output_path)
    return 0


def main_run_so101_lab(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a fixed-motion SO101 lab experiment from a JSON config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", default="")
    args = parser.parse_args(argv)

    config = load_experiment_config(args.config)
    summary = run_experiment(config, run_id=args.run_id or None)
    print(summary.summary_path)
    return 0 if summary.success else 1


def _load_robot_settings(payload: dict[str, Any] | None) -> SO101RobotSettings:
    payload = payload or {}
    return SO101RobotSettings(
        backend=str(payload.get("backend", "dryrun")),
        enable_robot=bool(payload.get("enable_robot", False)),
        robot_port=str(payload.get("robot_port", "")),
        robot_id=str(payload.get("robot_id", "so101_research")),
        robot_type=str(payload.get("robot_type", "so101_follower")),
        speed=str(payload.get("speed", "low")),
        max_relative_target=(
            float(payload["max_relative_target"]) if payload.get("max_relative_target") is not None else None
        ),
        calibrate_on_connect=bool(payload.get("calibrate_on_connect", False)),
        skip_motor_check=bool(payload.get("skip_motor_check", False)),
        disable_torque_on_disconnect=bool(payload.get("disable_torque_on_disconnect", True)),
        robot_calibration_dir=str(payload.get("robot_calibration_dir", "")),
        gripper_open_value=float(payload.get("gripper_open_value", 60.0)),
        gripper_closed_value=float(payload.get("gripper_closed_value", 5.0)),
    )


def _load_camera_settings(payload: dict[str, Any] | None) -> SO101CameraSettings:
    payload = payload or {}
    return SO101CameraSettings(
        enabled=bool(payload.get("enabled", False)),
        backend=str(payload.get("backend", "dummy")),
        camera_index=int(_coalesce(payload.get("camera_index"), payload.get("index"), 0)),
        camera_role=str(_coalesce(payload.get("camera_role"), payload.get("role"), "overhead")),
        camera_key=str(payload.get("camera_key", "")),
        source_path=str(payload.get("source_path", "")),
        save_before_each_step=bool(payload.get("save_before_each_step", True)),
        save_after_each_step=bool(payload.get("save_after_each_step", True)),
        save_comparison_artifacts=bool(payload.get("save_comparison_artifacts", True)),
        motion_pixel_threshold=float(payload.get("motion_pixel_threshold", 3.0)),
        require_motion_detection=bool(payload.get("require_motion_detection", False)),
        auto_exposure=(float(payload["auto_exposure"]) if payload.get("auto_exposure") is not None else None),
        exposure=(float(payload["exposure"]) if payload.get("exposure") is not None else None),
        brightness=(float(payload["brightness"]) if payload.get("brightness") is not None else None),
        contrast=(float(payload["contrast"]) if payload.get("contrast") is not None else None),
        focus=(float(payload["focus"]) if payload.get("focus") is not None else None),
        auto_focus=(float(payload["auto_focus"]) if payload.get("auto_focus") is not None else None),
        white_balance_blue_u=(
            float(payload["white_balance_blue_u"]) if payload.get("white_balance_blue_u") is not None else None
        ),
        warmup_frames=int(payload.get("warmup_frames", 5)),
        capture_delay_sec=float(payload.get("capture_delay_sec", 0.03)),
    )


def _load_camera_settings_list(payload: Any) -> tuple[SO101CameraSettings, ...]:
    if not isinstance(payload, list):
        return ()
    return tuple(_load_camera_settings(item) for item in payload if isinstance(item, dict))


def _load_object_settings(payload: dict[str, Any] | None) -> SO101ObjectSettings:
    payload = payload or {}
    return SO101ObjectSettings(
        present=bool(payload.get("present", False)),
        description=str(payload.get("description", "")),
        placement_notes=str(payload.get("placement_notes", "")),
        operator_visual_check_required=bool(payload.get("operator_visual_check_required", False)),
        operator_visual_check=bool(payload.get("operator_visual_check", False)),
        operator_visual_notes=str(payload.get("operator_visual_notes", "")),
    )


def _load_target_condition_settings(payload: dict[str, Any] | None) -> SO101TargetConditionSettings:
    payload = payload or {}
    return SO101TargetConditionSettings(
        enabled=bool(payload.get("enabled", False)),
        target_label=str(payload.get("target_label", "")),
        target_instruction=str(payload.get("target_instruction", "")),
        distractor_labels=tuple(str(value) for value in payload.get("distractor_labels", ()) or ()),
        target_condition_type=str(payload.get("target_condition_type", "")),
        multi_object_scene=bool(payload.get("multi_object_scene", False)),
        wrong_object_evaluation=bool(payload.get("wrong_object_evaluation", False)),
        note=str(payload.get("note", "")),
    )


def _load_replay_settings(payload: dict[str, Any] | None) -> SO101ReplaySettings:
    payload = payload or {}
    resolved_dataset_repo_id = _resolve_replay_string_alias(payload, "dataset_repo_id", "repo_id")
    resolved_dataset_root = _resolve_replay_string_alias(payload, "local_dataset_path", "root", "dataset_root")
    resolved_episode = _resolve_replay_int_alias(payload, "episode_index", "episode", default=0)
    mid_replay_capture_payload = payload.get("mid_replay_capture", {})
    mid_replay_capture_payload = mid_replay_capture_payload if isinstance(mid_replay_capture_payload, dict) else {}
    mid_replay_capture_fractions = tuple(
        float(value) for value in mid_replay_capture_payload.get("fractions", ()) or ()
    )
    mid_replay_capture_timing = str(mid_replay_capture_payload.get("timing", "evenly_spaced_during_replay"))
    mid_replay_capture_count = int(mid_replay_capture_payload.get("count", 3))
    if not mid_replay_capture_fractions and mid_replay_capture_timing == "fractional_replay_time":
        mid_replay_capture_fractions = tuple((index + 1) / (mid_replay_capture_count + 1) for index in range(mid_replay_capture_count))
    return SO101ReplaySettings(
        enabled=bool(payload.get("enabled", False)),
        dataset_repo_id=resolved_dataset_repo_id,
        episode_index=resolved_episode,
        local_dataset_path=resolved_dataset_root,
        fps=int(payload.get("fps", 30)),
        source=str(payload.get("source", "lerobot_replay")),
        capture_before=bool(payload.get("capture_before", True)),
        capture_after=bool(payload.get("capture_after", True)),
        save_replay_stdout=bool(payload.get("save_replay_stdout", True)),
        save_replay_stderr=bool(payload.get("save_replay_stderr", True)),
        play_sounds=bool(payload.get("play_sounds", False)),
        requires_gripper=bool(payload.get("requires_gripper", False)),
        arm_only=bool(payload.get("arm_only", False)),
        exclude_action_keys=tuple(str(value) for value in payload.get("exclude_action_keys", ()) or ()),
        mid_replay_capture=SO101MidReplayCaptureSettings(
            enabled=bool(mid_replay_capture_payload.get("enabled", False)),
            count=mid_replay_capture_count,
            timing=mid_replay_capture_timing,
            fractions=mid_replay_capture_fractions,
            start_delay_s=float(mid_replay_capture_payload.get("start_delay_s", 0.0)),
            capture_interval_s=float(mid_replay_capture_payload.get("capture_interval_s", 0.5)),
            max_candidates=int(mid_replay_capture_payload.get("max_candidates", 30)),
            timeout_s=float(mid_replay_capture_payload.get("timeout_s", 60.0)),
            roles=tuple(str(value) for value in mid_replay_capture_payload.get("roles", ()) or ()),
        ),
        notes=str(payload.get("notes", "")),
    )


def _detect_replay_gripper_action_present(settings: SO101ReplaySettings) -> bool | None:
    if not settings.local_dataset_path.strip():
        return None

    info_path = Path(settings.local_dataset_path) / "meta" / "info.json"
    if not info_path.exists():
        return None

    try:
        payload = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None

    action_names = payload.get("features", {}).get("action", {}).get("names")
    if not isinstance(action_names, list):
        return None
    return "gripper.pos" in action_names


def _validate_replay_payload_aliases(payload: dict[str, Any] | None) -> list[str]:
    payload = payload or {}
    issues: list[str] = []
    issues.extend(
        _collect_replay_string_alias_mismatch(
            payload,
            ("local_dataset_path", "root", "dataset_root"),
            "replay dataset root keys mismatch",
        )
    )
    issues.extend(
        _collect_replay_string_alias_mismatch(
            payload,
            ("dataset_repo_id", "repo_id"),
            "replay dataset repo keys mismatch",
        )
    )
    issues.extend(
        _collect_replay_int_alias_mismatch(
            payload,
            ("episode_index", "episode"),
            "replay episode keys mismatch",
        )
    )
    return issues


def _collect_replay_string_alias_mismatch(
    payload: dict[str, Any],
    keys: tuple[str, ...],
    label: str,
) -> list[str]:
    present = {
        key: str(payload[key]).strip()
        for key in keys
        if key in payload and payload[key] is not None and str(payload[key]).strip()
    }
    if len(set(present.values())) <= 1:
        return []
    details = ", ".join(f"{key}={value!r}" for key, value in present.items())
    return [f"{label}: {details}"]


def _collect_replay_int_alias_mismatch(
    payload: dict[str, Any],
    keys: tuple[str, ...],
    label: str,
) -> list[str]:
    present: dict[str, int] = {}
    for key in keys:
        if key not in payload or payload[key] is None:
            continue
        present[key] = int(payload[key])
    if len(set(present.values())) <= 1:
        return []
    details = ", ".join(f"{key}={value!r}" for key, value in present.items())
    return [f"{label}: {details}"]


def _resolve_replay_string_alias(payload: dict[str, Any], *keys: str) -> str:
    for key in keys:
        if key in payload and payload[key] is not None:
            value = str(payload[key]).strip()
            if value:
                return value
    return ""


def _resolve_replay_int_alias(payload: dict[str, Any], *keys: str, default: int) -> int:
    for key in keys:
        if key in payload and payload[key] is not None:
            return int(payload[key])
    return default


def _load_motion_step(payload: dict[str, Any]) -> SO101MotionStep:
    return SO101MotionStep(
        name=str(payload.get("name", "")),
        action=str(payload.get("action", "")),
        repeat=int(payload.get("repeat", 1)),
        settle_time_sec=float(payload.get("settle_time_sec", 0.8)),
        command_scale=(float(payload["command_scale"]) if payload.get("command_scale") is not None else None),
        relative_deltas=(
            {str(key): float(value) for key, value in payload.get("relative_deltas", {}).items()}
            if payload.get("relative_deltas") is not None
            else None
        ),
        absolute_targets=(
            {str(key): float(value) for key, value in payload.get("absolute_targets", {}).items()}
            if payload.get("absolute_targets") is not None
            else None
        ),
        max_relative_target=(float(payload["max_relative_target"]) if payload.get("max_relative_target") is not None else None),
        observation_checkpoints_sec=(
            tuple(float(value) for value in payload.get("observation_checkpoints_sec", ()))
            if payload.get("observation_checkpoints_sec") is not None
            else None
        ),
        capture_before=payload.get("capture_before"),
        capture_after=payload.get("capture_after"),
        expect_motion=payload.get("expect_motion"),
        motion_threshold=(float(payload["motion_threshold"]) if payload.get("motion_threshold") is not None else None),
        notes=str(payload.get("notes", "")),
    )


def _build_replay_command(config: SO101LabExperimentConfig) -> list[str]:
    command = [
        "uv",
        "run",
        "lerobot-replay",
        f"--robot.type={config.robot.robot_type}",
        f"--robot.port={config.robot.robot_port}",
        f"--robot.id={config.robot.robot_id}",
        f"--robot.disable_torque_on_disconnect={str(config.robot.disable_torque_on_disconnect).lower()}",
        f"--robot.skip_motor_check={str(config.robot.skip_motor_check).lower()}",
        f"--dataset.repo_id={config.replay.dataset_repo_id}",
        f"--dataset.episode={config.replay.episode_index}",
        f"--dataset.fps={config.replay.fps}",
        f"--play_sounds={str(config.replay.play_sounds).lower()}",
    ]
    if config.replay.local_dataset_path.strip():
        command.append(f"--dataset.root={config.replay.local_dataset_path}")
    if config.robot.robot_calibration_dir.strip():
        command.append(f"--robot.calibration_dir={config.robot.robot_calibration_dir}")
    return command


def _build_executor(settings: SO101RobotSettings) -> RobotActionExecutor:
    if not settings.enable_robot or settings.backend == "dryrun":
        return DryRunRobotExecutor()
    return LeRobotSOARMExecutor(
        enable_robot=settings.enable_robot,
        speed=settings.speed,
        robot_port=settings.robot_port,
        robot_id=settings.robot_id,
        robot_type=settings.robot_type,
        connect_robot=True,
        max_relative_target=settings.max_relative_target,
        skip_motor_check=settings.skip_motor_check,
        calibration_dir=settings.robot_calibration_dir or None,
        calibrate_on_connect=settings.calibrate_on_connect,
    )


def _build_camera(settings: SO101CameraSettings, executor: RobotActionExecutor | None) -> RobotCamera:
    if settings.backend == "dummy":
        return DummyCameraCapture(
            source_path=settings.source_path or None,
            camera_role=settings.camera_role,
        )
    if settings.backend == "opencv":
        return OpenCVCameraCapture(
            device_index=settings.camera_index,
            camera_role=settings.camera_role,
            auto_exposure=settings.auto_exposure,
            exposure=settings.exposure,
            brightness=settings.brightness,
            contrast=settings.contrast,
            focus=settings.focus,
            auto_focus=settings.auto_focus,
            white_balance_blue_u=settings.white_balance_blue_u,
            warmup_frames=settings.warmup_frames,
            capture_delay_sec=settings.capture_delay_sec,
        )
    if settings.backend == "lerobot":
        if not isinstance(executor, LeRobotSOARMExecutor):
            raise RuntimeError("camera.backend=lerobot requires a LeRobot executor")
        robot = executor.ensure_connected()
        return LeRobotCameraCapture(
            robot,
            camera_key=settings.camera_key or None,
            camera_role=settings.camera_role,
        )
    raise ValueError(f"Unsupported camera backend: {settings.backend}")


def _should_capture_before(camera: SO101CameraSettings, step: SO101MotionStep) -> bool:
    return camera.save_before_each_step if step.capture_before is None else step.capture_before


def _should_capture_after(camera: SO101CameraSettings, step: SO101MotionStep) -> bool:
    return camera.save_after_each_step if step.capture_after is None else step.capture_after


def _capture_image(camera: RobotCamera, path: Path) -> str:
    return camera.capture(str(path))


def _resolve_replay_camera_settings(config: SO101LabExperimentConfig) -> tuple[list[SO101CameraSettings], str]:
    if config.cameras:
        camera_settings = [camera for camera in config.cameras if camera.enabled]
        if camera_settings:
            return camera_settings, "multi_camera"
    if config.camera.enabled:
        return [config.camera], "single_camera"
    return [], "single_camera"


def _select_primary_camera_settings(
    camera_settings: list[SO101CameraSettings],
    primary_camera_role: str,
) -> SO101CameraSettings | None:
    if not camera_settings:
        return None
    if primary_camera_role.strip():
        for camera in camera_settings:
            if camera.camera_role == primary_camera_role:
                return camera
    return camera_settings[0]


def _select_primary_camera_runtime(
    camera_runtimes: list[SO101CameraRuntime],
    primary_camera_settings: SO101CameraSettings | None,
) -> SO101CameraRuntime | None:
    if not camera_runtimes:
        return None
    if primary_camera_settings is not None:
        for runtime in camera_runtimes:
            if runtime.settings.camera_role == primary_camera_settings.camera_role:
                return runtime
    return camera_runtimes[0]


def _camera_role_path(role: str) -> str:
    return _slugify(role or "camera")


def _copy_camera_artifact(source_path: str, destination_path: Path) -> str:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, destination_path)
    return str(destination_path)


def _capture_camera_frame(
    *,
    camera_runtime: SO101CameraRuntime,
    captures_dir: Path,
    use_role_directory: bool,
    filename: str,
) -> str:
    role_dir = captures_dir / _camera_role_path(camera_runtime.settings.camera_role) if use_role_directory else captures_dir
    role_dir.mkdir(parents=True, exist_ok=True)
    return _capture_image(camera_runtime.camera, role_dir / filename)


def _write_camera_comparison_artifacts(
    *,
    camera_runtime: SO101CameraRuntime,
    captures_dir: Path,
    use_role_directory: bool,
    before_image_path: str,
    after_image_path: str,
) -> dict[str, str]:
    role_dir = captures_dir / _camera_role_path(camera_runtime.settings.camera_role) if use_role_directory else captures_dir
    role_dir.mkdir(parents=True, exist_ok=True)
    side_by_side_path = role_dir / "00_replay_wrapper_side_by_side.png"
    diff_path = role_dir / "00_replay_wrapper_diff.png"
    _create_motion_comparison_artifacts(
        before_image_path=before_image_path,
        after_image_path=after_image_path,
        side_by_side_path=str(side_by_side_path),
        diff_image_path=str(diff_path),
        overlay_lines=[
            f"camera_role={camera_runtime.settings.camera_role}",
            f"camera_index={camera_runtime.settings.camera_index}",
        f"camera_backend={camera_runtime.settings.backend}",
        ],
    )
    return {
        "side_by_side": str(side_by_side_path),
        "diff": str(diff_path),
    }


def _resolve_mid_replay_capture_roles(
    config: SO101LabExperimentConfig,
    camera_runtimes: list[SO101CameraRuntime],
) -> list[str]:
    if not config.replay.mid_replay_capture.enabled:
        return []
    available_roles = [runtime.settings.camera_role for runtime in camera_runtimes]
    if config.replay.mid_replay_capture.roles:
        requested_roles = [role for role in config.replay.mid_replay_capture.roles if role in available_roles]
        if requested_roles:
            return requested_roles
    return available_roles


def _resolve_mid_replay_capture_fraction_values(config: SO101LabExperimentConfig) -> tuple[float, ...]:
    fractions = tuple(
        float(value)
        for value in config.replay.mid_replay_capture.fractions
        if isinstance(value, (int, float))
    )
    if fractions:
        return fractions
    if config.replay.mid_replay_capture.timing == "fractional_replay_time":
        count = max(config.replay.mid_replay_capture.count, 1)
        return tuple((index + 1) / (count + 1) for index in range(count))
    return ()


def _capture_mid_replay_artifacts(
    *,
    config: SO101LabExperimentConfig,
    camera_runtimes: list[SO101CameraRuntime],
    primary_camera_runtime: SO101CameraRuntime | None,
    captures_dir: Path,
    mid_capture_index: int,
    mid_capture_roles: list[str],
) -> dict[str, list[str]]:
    artifacts: dict[str, list[str]] = {}
    if not mid_capture_roles:
        return artifacts
    filename = f"mid_replay_{mid_capture_index:02d}.png"
    for runtime in camera_runtimes:
        role = runtime.settings.camera_role
        if role not in mid_capture_roles:
            continue
        path = _capture_camera_frame(
            camera_runtime=runtime,
            captures_dir=captures_dir,
            use_role_directory=True,
            filename=filename,
        )
        artifacts.setdefault(role, []).append(path)
        if primary_camera_runtime is not None and role == primary_camera_runtime.settings.camera_role:
            _copy_camera_artifact(path, captures_dir / filename)
    return artifacts


def _capture_mid_replay_candidate_artifacts(
    *,
    camera_runtimes: list[SO101CameraRuntime],
    captures_dir: Path,
    candidate_index: int,
    mid_capture_roles: list[str],
) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    if not mid_capture_roles:
        return artifacts
    filename = f"mid_replay_candidate_{candidate_index:02d}.png"
    for runtime in camera_runtimes:
        role = runtime.settings.camera_role
        if role not in mid_capture_roles:
            continue
        path = _capture_camera_frame(
            camera_runtime=runtime,
            captures_dir=captures_dir,
            use_role_directory=True,
            filename=filename,
        )
        artifacts[role] = path
    return artifacts


def _select_fractional_mid_replay_artifacts(
    *,
    candidate_records: list[dict[str, Any]],
    fractions: tuple[float, ...],
    duration_sec: float,
    start_delay_s: float,
    captures_dir: Path,
    primary_camera_runtime: SO101CameraRuntime | None,
) -> dict[str, list[str]]:
    if not candidate_records or not fractions:
        return {}

    effective_duration = max(duration_sec, start_delay_s)
    target_times = [
        start_delay_s + max(effective_duration - start_delay_s, 0.0) * float(fraction)
        for fraction in fractions
    ]
    remaining_records = list(candidate_records)
    selected_records: list[dict[str, Any]] = []
    for target_time in target_times:
        if not remaining_records:
            break
        best_index = min(
            range(len(remaining_records)),
            key=lambda index: (
                abs(float(remaining_records[index]["timestamp_sec"]) - target_time),
                float(remaining_records[index]["timestamp_sec"]),
            ),
        )
        selected_records.append(remaining_records.pop(best_index))

    artifacts: dict[str, list[str]] = {}
    for mid_capture_index, record in enumerate(selected_records, start=1):
        role_artifacts = record.get("role_artifacts", {})
        if not isinstance(role_artifacts, dict):
            continue
        for role, source_path in role_artifacts.items():
            if not isinstance(source_path, str) or not source_path:
                continue
            final_path = captures_dir / _camera_role_path(role) / f"mid_replay_{mid_capture_index:02d}.png"
            final_path_str = _copy_camera_artifact(source_path, final_path)
            artifacts.setdefault(role, []).append(final_path_str)
            if primary_camera_runtime is not None and role == primary_camera_runtime.settings.camera_role:
                _copy_camera_artifact(final_path_str, captures_dir / f"mid_replay_{mid_capture_index:02d}.png")
    return artifacts


def _terminate_replay_process(process: subprocess.Popen[str]) -> None:
    try:
        if hasattr(process, "terminate"):
            process.terminate()
        else:
            process.kill()
    except Exception:  # noqa: BLE001
        try:
            process.kill()
        except Exception:  # noqa: BLE001
            pass


def _safe_communicate(process: subprocess.Popen[str]) -> tuple[str, str]:
    try:
        return process.communicate()
    except Exception:  # noqa: BLE001
        _terminate_replay_process(process)
        try:
            return process.communicate()
        except Exception:  # noqa: BLE001
            return "", ""


def _run_replay_subprocess_with_fractional_mid_captures(
    *,
    replay_command: list[str],
    on_mid_capture: Callable[[int, float], dict[str, str]] | None,
    start_delay_s: float,
    capture_poll_interval_sec: float,
    max_candidates: int,
    timeout_s: float,
) -> tuple[int, str, str, float, list[dict[str, Any]], bool, str, int]:
    start = time.perf_counter()
    completed = subprocess.Popen(
        replay_command,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    next_capture_at = start + max(start_delay_s, 0.0)
    candidate_index = 0
    candidate_records: list[dict[str, Any]] = []
    timed_out = False
    warning = ""
    capture_interval = max(capture_poll_interval_sec, 0.05)
    max_candidates = max(max_candidates, 0)
    try:
        while True:
            poll_result = completed.poll()
            if poll_result is not None:
                break
            now = time.perf_counter()
            elapsed = now - start
            if timeout_s > 0 and elapsed >= timeout_s:
                timed_out = True
                warning = f"mid replay capture timed out after {timeout_s} seconds"
                _terminate_replay_process(completed)
                break
            if on_mid_capture is not None and candidate_index < max_candidates and now >= next_capture_at:
                candidate_index += 1
                role_artifacts = on_mid_capture(candidate_index, elapsed)
                if role_artifacts:
                    candidate_records.append(
                        {
                            "timestamp_sec": round(elapsed, 4),
                            "role_artifacts": role_artifacts,
                        }
                    )
                next_capture_at += capture_interval
                continue
            if candidate_index >= max_candidates and not warning:
                warning = f"mid replay capture reached max_candidates={max_candidates}"
            time.sleep(min(0.05, capture_interval))
        stdout, stderr = _safe_communicate(completed)
    except Exception:
        _terminate_replay_process(completed)
        stdout, stderr = _safe_communicate(completed)
        raise
    duration_sec = round(time.perf_counter() - start, 4)
    return int(completed.returncode or 0), stdout, stderr, duration_sec, candidate_records, timed_out, warning, candidate_index


def _run_replay_subprocess_with_mid_captures(
    *,
    replay_command: list[str],
    on_mid_capture: Callable[[int], None] | None,
    mid_capture_count: int,
    mid_capture_spacing_sec: float,
) -> tuple[int, str, str, float, int]:
    start = time.perf_counter()
    completed = subprocess.Popen(
        replay_command,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    next_capture_at = start + mid_capture_spacing_sec
    mid_capture_index = 0
    try:
        while completed.poll() is None:
            if on_mid_capture is not None and mid_capture_index < mid_capture_count:
                now = time.perf_counter()
                while mid_capture_index < mid_capture_count and now >= next_capture_at:
                    on_mid_capture(mid_capture_index + 1)
                    mid_capture_index += 1
                    next_capture_at = start + (mid_capture_index + 1) * mid_capture_spacing_sec
                    now = time.perf_counter()
            time.sleep(0.05)
        stdout, stderr = completed.communicate()
    except Exception:
        completed.kill()
        stdout, stderr = completed.communicate()
        raise
    duration_sec = round(time.perf_counter() - start, 4)
    return int(completed.returncode or 0), stdout, stderr, duration_sec, mid_capture_index


def _execute_step_action(
    executor: RobotActionExecutor,
    step: SO101MotionStep,
    robot_settings: SO101RobotSettings,
) -> tuple[str, dict[str, Any]]:
    if step.action in ABSOLUTE_TARGET_ACTIONS:
        return _execute_absolute_target_step(executor, step)
    if step.action not in GRIPPER_ACTIONS and step.action != "forward":
        message = executor.execute(step.action)
        return message, _command_metadata()
    if step.action == "forward":
        return _execute_forward_step(executor, step)
    target_value = _command_target_value(step, robot_settings)
    if isinstance(executor, DryRunRobotExecutor):
        message = f"[DRY RUN] execute action: {step.action} target={target_value}"
        print(message)
        return message, _command_metadata(command_payload={"target_value": target_value})
    if not isinstance(executor, LeRobotSOARMExecutor):
        raise RuntimeError(f"Unsupported executor for gripper action: {type(executor)}")
    robot = executor.ensure_connected()
    if not hasattr(robot, "get_observation"):
        raise RuntimeError("Robot does not expose get_observation(); cannot send gripper command")
    observation = robot.get_observation()
    if "gripper.pos" not in observation:
        raise RuntimeError("Robot observation does not expose gripper.pos")
    if hasattr(robot, "bus") and hasattr(robot.bus, "sync_write"):
        robot.bus.sync_write("Goal_Position", {"gripper": float(target_value)})
        return f"executed:{step.action}:{target_value}", _command_metadata(command_payload={"target_value": target_value})
    action = {key: float(value) for key, value in observation.items() if key.endswith(".pos")}
    action["gripper.pos"] = float(target_value)
    robot.send_action(action)
    return f"executed:{step.action}:{target_value}", _command_metadata(command_payload={"target_value": target_value})


def _execute_absolute_target_step(executor: RobotActionExecutor, step: SO101MotionStep) -> tuple[str, dict[str, Any]]:
    absolute_targets = step.absolute_targets or {}
    payload: dict[str, Any] = {
        "absolute_targets": absolute_targets,
        "max_relative_target": step.max_relative_target,
    }
    if isinstance(executor, DryRunRobotExecutor):
        message = f"[DRY RUN] execute action: {step.action}"
        print(message)
        payload["actual_action"] = absolute_targets
        payload["clamp_applied"] = False
        return message, _command_metadata(
            clamp_applied=False,
            requested_absolute_targets=absolute_targets,
            clamped_absolute_targets=absolute_targets,
            command_payload=payload,
        )
    if not isinstance(executor, LeRobotSOARMExecutor):
        raise RuntimeError(f"Unsupported executor for absolute target action: {type(executor)}")
    robot = executor.ensure_connected()
    if not hasattr(robot, "get_observation") or not hasattr(robot, "send_action"):
        raise RuntimeError("Robot does not expose get_observation/send_action for absolute target motion")
    present_action = build_stop_action_template(robot)
    if not present_action:
        raise RuntimeError("Robot observation was unavailable; cannot build absolute target action")
    requested_action = dict(present_action)
    requested_action.update({key: float(value) for key, value in absolute_targets.items()})
    actual_action = _send_action_with_optional_max_relative_target(robot, requested_action, step.max_relative_target)
    clamped_absolute_targets = {
        key: round(float(actual_action.get(key, present_action.get(key, 0.0))), 4)
        for key in absolute_targets
    }
    clamp_applied = any(
        abs(clamped_absolute_targets.get(key, 0.0) - absolute_targets.get(key, 0.0)) > 1e-4
        for key in absolute_targets
    )
    payload["actual_action"] = {
        key: round(float(value), 4) for key, value in actual_action.items() if key.endswith(".pos")
    }
    payload["clamp_applied"] = clamp_applied
    payload["clamped_absolute_targets"] = clamped_absolute_targets
    return (
        f"executed:{step.action}",
        _command_metadata(
            clamp_applied=clamp_applied,
            requested_absolute_targets=absolute_targets,
            clamped_absolute_targets=clamped_absolute_targets,
            command_payload=payload,
        ),
    )


def _command_target_value(step: SO101MotionStep, robot_settings: SO101RobotSettings) -> float | None:
    if step.action == "open_gripper":
        return robot_settings.gripper_open_value
    if step.action == "close_gripper":
        return robot_settings.gripper_closed_value
    return None


def _command_scale(step: SO101MotionStep) -> float | None:
    if step.action == "forward":
        return step.command_scale if step.command_scale is not None else 1.0
    return step.command_scale


def _expected_motion(step: SO101MotionStep) -> bool:
    if step.expect_motion is not None:
        return step.expect_motion
    return step.action != "stop"


def _motion_threshold(step: SO101MotionStep, camera_settings: SO101CameraSettings) -> float | None:
    return step.motion_threshold if step.motion_threshold is not None else camera_settings.motion_pixel_threshold


def _should_enforce_verification_failure(expected_motion: bool) -> bool:
    return expected_motion


def _summary_motion_verification_status(
    *,
    failure_detected: bool,
    warning_rows: int,
    verified_steps: int,
    unverified_steps: int,
) -> str:
    if failure_detected:
        return "failed"
    if warning_rows > 0:
        return "warning"
    if (verified_steps + unverified_steps) > 0:
        return "passed"
    return "not_requested"


def _summary_overall_status(*, execution_phase_success: bool, cleanup_success: bool, motion_verification_status: str) -> str:
    if not execution_phase_success:
        return "error"
    if not cleanup_success:
        return "error"
    if motion_verification_status == "warning":
        return "warning"
    return "success"


def _execute_forward_step(executor: RobotActionExecutor, step: SO101MotionStep) -> tuple[str, dict[str, Any]]:
    scale = step.command_scale if step.command_scale is not None else 1.0
    requested_relative_deltas = _step_relative_deltas(step)
    payload: dict[str, Any] = {
        "command_scale": scale,
        "requested_relative_deltas": requested_relative_deltas,
        "max_relative_target": step.max_relative_target,
    }
    if isinstance(executor, DryRunRobotExecutor):
        message = f"[DRY RUN] execute action: forward scale={scale}"
        print(message)
        payload["relative_deltas"] = requested_relative_deltas
        payload["clamp_applied"] = False
        payload["clamped_relative_deltas"] = requested_relative_deltas
        return message, _command_metadata(
            clamp_applied=False,
            requested_relative_deltas=requested_relative_deltas,
            clamped_relative_deltas=requested_relative_deltas,
            command_payload=payload,
        )
    if not isinstance(executor, LeRobotSOARMExecutor):
        raise RuntimeError(f"Unsupported executor for forward action: {type(executor)}")
    robot = executor.ensure_connected()
    if not hasattr(robot, "get_observation") or not hasattr(robot, "send_action"):
        raise RuntimeError("Robot does not expose get_observation/send_action for scaled forward motion")
    present_action = build_stop_action_template(robot)
    if not present_action:
        raise RuntimeError("Robot observation was unavailable; cannot build scaled forward action")
    requested_action = dict(present_action)
    for key, delta in requested_relative_deltas.items():
        requested_action[key] = float(requested_action.get(key, 0.0) + delta)
    actual_action = _send_action_with_optional_max_relative_target(robot, requested_action, step.max_relative_target)
    clamped_relative_deltas = {
        key: round(float(actual_action.get(key, present_action.get(key, 0.0)) - present_action.get(key, 0.0)), 4)
        for key in requested_relative_deltas
    }
    clamp_applied = any(
        abs(clamped_relative_deltas.get(key, 0.0) - requested_relative_deltas.get(key, 0.0)) > 1e-4
        for key in requested_relative_deltas
    )
    payload["relative_deltas"] = requested_relative_deltas
    payload["clamp_applied"] = clamp_applied
    payload["clamped_relative_deltas"] = clamped_relative_deltas
    payload["actual_action"] = {
        key: round(float(value), 4) for key, value in actual_action.items() if key.endswith(".pos")
    }
    return (
        f"executed:forward:{scale}",
        _command_metadata(
            clamp_applied=clamp_applied,
            requested_relative_deltas=requested_relative_deltas,
            clamped_relative_deltas=clamped_relative_deltas,
            command_payload=payload,
        ),
    )


def _scaled_forward_deltas(scale: float, speed: str = "low") -> dict[str, float]:
    speed_scale = SPEED_SCALE.get(speed, SPEED_SCALE["low"])
    return {
        key: round(float(delta) * speed_scale * scale, 4)
        for key, delta in DEFAULT_ACTION_DELTAS["forward"].items()
    }


def _step_relative_deltas(step: SO101MotionStep, speed: str = "low") -> dict[str, float]:
    if step.relative_deltas is not None:
        return {key: round(float(value), 4) for key, value in step.relative_deltas.items()}
    scale = step.command_scale if step.command_scale is not None else 1.0
    return _scaled_forward_deltas(scale, speed=speed)


def _send_action_with_optional_max_relative_target(robot: Any, action: dict[str, float], max_relative_target: float | None) -> dict[str, float]:
    if max_relative_target is None or not hasattr(robot, "config"):
        result = robot.send_action(action)
    else:
        original = getattr(robot.config, "max_relative_target", None)
        try:
            robot.config.max_relative_target = max_relative_target
            result = robot.send_action(action)
        finally:
            robot.config.max_relative_target = original
    return {key: float(value) for key, value in result.items() if key.endswith(".pos")}


def _command_metadata(
    *,
    clamp_applied: bool | None = None,
    requested_relative_deltas: dict[str, float] | None = None,
    clamped_relative_deltas: dict[str, float] | None = None,
    requested_absolute_targets: dict[str, float] | None = None,
    clamped_absolute_targets: dict[str, float] | None = None,
    command_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "clamp_applied": clamp_applied,
        "requested_relative_deltas_json": _json_dumps_compact(requested_relative_deltas or {}),
        "clamped_relative_deltas_json": _json_dumps_compact(clamped_relative_deltas or {}),
        "requested_absolute_targets_json": _json_dumps_compact(requested_absolute_targets or {}),
        "clamped_absolute_targets_json": _json_dumps_compact(clamped_absolute_targets or {}),
        "command_payload_json": _json_dumps_compact(command_payload or {}),
    }


def _read_joint_positions_from_executor(executor: RobotActionExecutor | None) -> dict[str, float]:
    robot = getattr(executor, "robot", None)
    if robot is None or not hasattr(robot, "get_observation"):
        return {}
    try:
        observation = robot.get_observation()
    except Exception:  # noqa: BLE001
        return {}
    result: dict[str, float] = {}
    for key, value in observation.items():
        if key.endswith(".pos"):
            try:
                result[key] = float(value)
            except (TypeError, ValueError):
                continue
    return result


def _build_observation_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    if not before or not after:
        return {}
    keys = sorted(set(before) & set(after))
    delta = {key: round(float(after[key] - before[key]), 4) for key in keys}
    return {key: value for key, value in delta.items() if value != 0.0}


def _write_rows(path: Path, rows: list[SO101RunRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(SO101RunRow.__dataclass_fields__.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def _slugify(name: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "_" for char in name.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "step"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps_compact(payload: dict[str, float]) -> str:
    if not payload:
        return ""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _json_dumps_any(payload: dict[str, Any]) -> str:
    if not payload:
        return ""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _json_dumps_list(payload: list[Any] | tuple[Any, ...]) -> str:
    if not payload:
        return ""
    return json.dumps(list(payload), ensure_ascii=False)


def _camera_diagnostics(camera: RobotCamera | None) -> dict[str, Any]:
    if camera is None or not hasattr(camera, "diagnostics"):
        return {}
    try:
        return camera.diagnostics()
    except Exception:  # noqa: BLE001
        return {}


def build_episode_quality_row_from_baseline(
    baseline_payload: dict[str, Any],
    *,
    summary_payload: dict[str, Any] | None = None,
    episode_metadata_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dataset = baseline_payload.get("dataset", {}) if isinstance(baseline_payload.get("dataset"), dict) else {}
    wrapper_run = baseline_payload.get("wrapper_run", {}) if isinstance(baseline_payload.get("wrapper_run"), dict) else {}
    validation = baseline_payload.get("validation", {}) if isinstance(baseline_payload.get("validation"), dict) else {}
    artifacts = baseline_payload.get("artifacts", {}) if isinstance(baseline_payload.get("artifacts"), dict) else {}
    gripper = baseline_payload.get("gripper", {}) if isinstance(baseline_payload.get("gripper"), dict) else {}

    row = _empty_episode_quality_row()
    row.update(
        {
            "baseline_id": str(baseline_payload.get("baseline_id", "")),
            "status": str(baseline_payload.get("status", "")),
            "task_type": str(baseline_payload.get("task_type", "")),
            "task_instruction": str(baseline_payload.get("task_instruction", "")),
            "target_condition_enabled": _coalesce(
                _summary_value(summary_payload, "target_condition_enabled"),
                (episode_metadata_payload or {}).get("target_condition_enabled"),
            ),
            "target_label": str(
                _coalesce(
                    _summary_value(summary_payload, "target_label"),
                    (episode_metadata_payload or {}).get("target_label", ""),
                )
            ),
            "target_instruction": str(
                _coalesce(
                    _summary_value(summary_payload, "target_instruction"),
                    (episode_metadata_payload or {}).get("target_instruction", ""),
                )
            ),
            "target_condition_type": str(
                _coalesce(
                    _summary_value(summary_payload, "target_condition_type"),
                    (episode_metadata_payload or {}).get("target_condition_type", ""),
                )
            ),
            "distractor_labels_json": str(
                _coalesce(
                    _summary_value(summary_payload, "distractor_labels_json"),
                    (episode_metadata_payload or {}).get("distractor_labels_json", ""),
                )
            ),
            "multi_object_scene": _coalesce(
                _summary_value(summary_payload, "multi_object_scene"),
                (episode_metadata_payload or {}).get("multi_object_scene"),
            ),
            "wrong_object_evaluation": _coalesce(
                _summary_value(summary_payload, "wrong_object_evaluation"),
                (episode_metadata_payload or {}).get("wrong_object_evaluation"),
            ),
            "target_condition_note": str(
                _coalesce(
                    _summary_value(summary_payload, "target_condition_note"),
                    (episode_metadata_payload or {}).get("target_condition_note", ""),
                )
            ),
            "visual_target_grasp_result": str(
                _coalesce(
                    _summary_value(summary_payload, "visual_target_grasp_result"),
                    (episode_metadata_payload or {}).get("visual_target_grasp_result", ""),
                )
            ),
            "target_grasp_quality_note": str(
                _coalesce(
                    _summary_value(summary_payload, "target_grasp_quality_note"),
                    (episode_metadata_payload or {}).get("target_grasp_quality_note", ""),
                )
            ),
            "dataset_repo_id": str(dataset.get("repo_id", "")),
            "dataset_root": str(dataset.get("root", "")),
            "episode": dataset.get("episode", ""),
            "wrapper_run_id": str(wrapper_run.get("run_id", "")),
            "wrapper_output_dir": str(wrapper_run.get("output_dir", "")),
            "success": _coalesce(
                _summary_value(summary_payload, "success"),
                validation.get("wrapper_replay_result") == "success" if validation.get("wrapper_replay_result") is not None else None,
            ),
            "overall_status": _coalesce(_summary_value(summary_payload, "overall_status"), validation.get("overall_status", "")),
            "motion_verification_status": _coalesce(
                _summary_value(summary_payload, "motion_verification_status"),
                validation.get("motion_verification_status", ""),
            ),
            "replay_return_code": _coalesce(
                _summary_value(summary_payload, "replay_return_code"),
                validation.get("wrapper_replay_return_code", ""),
            ),
            "cleanup_success": _coalesce(_summary_value(summary_payload, "cleanup_success"), validation.get("cleanup_success", "")),
            "replay_arm_only": _coalesce(
                _summary_value(summary_payload, "replay_arm_only"),
                not bool(gripper.get("intended_use", False)) if gripper else None,
            ),
            "replay_gripper_action_is_task_objective": _coalesce(
                _summary_value(summary_payload, "replay_gripper_action_is_task_objective"),
                bool(gripper.get("intended_use")) if gripper else None,
            ),
            "replay_action_filter_requested": _summary_value(summary_payload, "replay_action_filter_requested"),
            "replay_action_filter_enforced": _summary_value(summary_payload, "replay_action_filter_enforced"),
            "scene_before": _coalesce(artifacts.get("scene_before", ""), _summary_value(summary_payload, "initial_capture_path"), ""),
            "scene_after": _coalesce(artifacts.get("scene_after", ""), _summary_value(summary_payload, "final_capture_path"), ""),
            "side_by_side": _coalesce(
                artifacts.get("side_by_side", ""),
                _derive_replay_artifact_path(summary_payload, "00_replay_wrapper_side_by_side.png"),
                "",
            ),
            "diff": _coalesce(
                artifacts.get("diff", ""),
                _derive_replay_artifact_path(summary_payload, "00_replay_wrapper_diff.png"),
                "",
            ),
            "operator_note": str(
                baseline_payload.get("operator_note", "")
                or (episode_metadata_payload or {}).get("operator_note", "")
            ),
        }
    )
    return _normalize_episode_quality_row(row)


def build_episode_quality_row_from_summary(
    summary_payload: dict[str, Any],
    *,
    episode_metadata_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    episode_metadata_payload = episode_metadata_payload or {}
    dataset = episode_metadata_payload.get("dataset", {}) if isinstance(episode_metadata_payload.get("dataset"), dict) else {}

    row = _empty_episode_quality_row()
    row.update(
        {
            "baseline_id": str(episode_metadata_payload.get("baseline_id", "")),
            "status": str(episode_metadata_payload.get("status", "")),
            "task_type": str(episode_metadata_payload.get("task_type", "")),
            "task_instruction": str(
                episode_metadata_payload.get("task_instruction", "") or summary_payload.get("task_instruction", "")
            ),
            "target_condition_enabled": _coalesce(
                summary_payload.get("target_condition_enabled"),
                episode_metadata_payload.get("target_condition_enabled"),
            ),
            "target_label": str(
                _coalesce(
                    summary_payload.get("target_label", ""),
                    episode_metadata_payload.get("target_label", ""),
                )
            ),
            "target_instruction": str(
                _coalesce(
                    summary_payload.get("target_instruction", ""),
                    episode_metadata_payload.get("target_instruction", ""),
                )
            ),
            "target_condition_type": str(
                _coalesce(
                    summary_payload.get("target_condition_type", ""),
                    episode_metadata_payload.get("target_condition_type", ""),
                )
            ),
            "distractor_labels_json": str(
                _coalesce(
                    summary_payload.get("distractor_labels_json", ""),
                    episode_metadata_payload.get("distractor_labels_json", ""),
                )
            ),
            "multi_object_scene": _coalesce(
                summary_payload.get("multi_object_scene"),
                episode_metadata_payload.get("multi_object_scene"),
            ),
            "wrong_object_evaluation": _coalesce(
                summary_payload.get("wrong_object_evaluation"),
                episode_metadata_payload.get("wrong_object_evaluation"),
            ),
            "target_condition_note": str(
                _coalesce(
                    summary_payload.get("target_condition_note", ""),
                    episode_metadata_payload.get("target_condition_note", ""),
                )
            ),
            "visual_target_grasp_result": str(
                _coalesce(
                    summary_payload.get("visual_target_grasp_result", ""),
                    episode_metadata_payload.get("visual_target_grasp_result", ""),
                )
            ),
            "target_grasp_quality_note": str(
                _coalesce(
                    summary_payload.get("target_grasp_quality_note", ""),
                    episode_metadata_payload.get("target_grasp_quality_note", ""),
                )
            ),
            "dataset_repo_id": str(
                _coalesce(
                    summary_payload.get("replay_resolved_dataset_repo_id", ""),
                    summary_payload.get("replay_dataset_repo_id", ""),
                    dataset.get("repo_id", ""),
                )
            ),
            "dataset_root": str(
                _coalesce(
                    summary_payload.get("replay_resolved_dataset_root", ""),
                    summary_payload.get("replay_local_dataset_path", ""),
                    dataset.get("root", ""),
                )
            ),
            "episode": _coalesce(
                summary_payload.get("replay_resolved_episode"),
                summary_payload.get("replay_episode_index"),
                dataset.get("episode", ""),
            ),
            "wrapper_run_id": str(summary_payload.get("run_id", "")),
            "wrapper_output_dir": str(summary_payload.get("output_dir", "")),
            "success": summary_payload.get("success"),
            "overall_status": str(summary_payload.get("overall_status", "")),
            "motion_verification_status": str(summary_payload.get("motion_verification_status", "")),
            "replay_return_code": summary_payload.get("replay_return_code", ""),
            "cleanup_success": summary_payload.get("cleanup_success"),
            "replay_arm_only": summary_payload.get("replay_arm_only"),
            "replay_gripper_action_is_task_objective": summary_payload.get("replay_gripper_action_is_task_objective"),
            "replay_action_filter_requested": summary_payload.get("replay_action_filter_requested"),
            "replay_action_filter_enforced": summary_payload.get("replay_action_filter_enforced"),
            "scene_before": str(summary_payload.get("initial_capture_path", "")),
            "scene_after": str(summary_payload.get("final_capture_path", "")),
            "side_by_side": _derive_replay_artifact_path(summary_payload, "00_replay_wrapper_side_by_side.png"),
            "diff": _derive_replay_artifact_path(summary_payload, "00_replay_wrapper_diff.png"),
            "operator_note": str(episode_metadata_payload.get("operator_note", "")),
        }
    )
    return _normalize_episode_quality_row(row)


def generate_episode_quality_table(
    *,
    baseline_dir: str | Path = Path("configs/so101_lab/baselines"),
    results_root: str | Path = Path("results/so101_lab"),
) -> tuple[list[dict[str, Any]], Path, Path]:
    baseline_dir = Path(baseline_dir)
    results_root = Path(results_root)
    csv_path = results_root / "episode_quality_table.csv"
    json_path = results_root / "episode_quality_table.json"

    rows: list[dict[str, Any]] = []
    matched_summary_paths: set[str] = set()
    set_metadata_payloads: list[dict[str, Any]] = []

    for baseline_path in sorted(baseline_dir.glob("*.json")):
        baseline_payload = _read_json_file(baseline_path)
        if _is_episode_set_metadata(baseline_payload):
            set_metadata_payloads.append(baseline_payload)
            continue
        wrapper_run = baseline_payload.get("wrapper_run", {}) if isinstance(baseline_payload.get("wrapper_run"), dict) else {}
        summary_path = Path(str(wrapper_run.get("summary_path", ""))) if wrapper_run.get("summary_path") else None
        summary_payload = _read_json_file(summary_path) if summary_path and summary_path.exists() else None
        episode_metadata_path = _derive_episode_metadata_path(summary_path, wrapper_run)
        episode_metadata_payload = _read_json_file(episode_metadata_path) if episode_metadata_path and episode_metadata_path.exists() else None
        if summary_path and summary_path.exists():
            matched_summary_paths.add(str(summary_path.resolve()))
        rows.append(
            build_episode_quality_row_from_baseline(
                baseline_payload,
                summary_payload=summary_payload,
                episode_metadata_payload=episode_metadata_payload,
            )
        )

    for summary_path in sorted(results_root.glob("*/*/logs/summary.json")):
        resolved = str(summary_path.resolve())
        if resolved in matched_summary_paths:
            continue
        summary_payload = _read_json_file(summary_path)
        episode_metadata_path = summary_path.with_name("episode_metadata.json")
        episode_metadata_payload = _read_json_file(episode_metadata_path) if episode_metadata_path.exists() else None
        rows.append(build_episode_quality_row_from_summary(summary_payload, episode_metadata_payload=episode_metadata_payload))

    set_annotations = _build_episode_set_annotations(set_metadata_payloads)
    rows = [_apply_episode_set_annotation(row, set_annotations) for row in rows]
    rows.sort(key=_episode_quality_sort_key)
    _write_episode_quality_table_csv(csv_path, rows)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, csv_path, json_path


def run_summarize_so101_episodes(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize SO101 baseline and replay quality into CSV/JSON tables.")
    parser.add_argument("--baseline-dir", type=Path, default=Path("configs/so101_lab/baselines"))
    parser.add_argument("--results-root", type=Path, default=Path("results/so101_lab"))
    args = parser.parse_args(argv)

    _, csv_path, json_path = generate_episode_quality_table(
        baseline_dir=args.baseline_dir,
        results_root=args.results_root,
    )
    print(csv_path)
    print(json_path)
    return 0


def _empty_episode_quality_row() -> dict[str, Any]:
    return {key: "" for key in EPISODE_QUALITY_TABLE_COLUMNS}


def _normalize_episode_quality_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: ("" if value is None else value) for key, value in row.items()}


def _summary_value(payload: dict[str, Any] | None, key: str) -> Any:
    if not payload:
        return None
    return payload.get(key)


def _target_condition_value(
    *payloads: dict[str, Any] | None,
    key: str,
) -> Any:
    for payload in payloads:
        if not payload:
            continue
        if key in payload and payload.get(key) not in {None, ""}:
            return payload.get(key)
    return None


def _target_condition_json_list(*payloads: dict[str, Any] | None, key: str) -> str:
    for payload in payloads:
        if not payload:
            continue
        value = payload.get(key)
        if isinstance(value, list) and value:
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, tuple) and value:
            return json.dumps(list(value), ensure_ascii=False)
    return ""


def _coalesce(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and value == "":
            continue
        return value
    return ""


def _derive_replay_artifact_path(summary_payload: dict[str, Any] | None, filename: str) -> str:
    if not summary_payload:
        return ""
    output_dir = str(summary_payload.get("output_dir", "")).strip()
    if not output_dir:
        return ""
    candidate = Path(output_dir) / "captures" / filename
    return str(candidate) if candidate.exists() else ""


def _derive_episode_metadata_path(summary_path: Path | None, wrapper_run: dict[str, Any]) -> Path | None:
    if summary_path is not None:
        candidate = summary_path.with_name("episode_metadata.json")
        if candidate.exists():
            return candidate
    output_dir = str(wrapper_run.get("output_dir", "")).strip()
    if not output_dir:
        return None
    candidate = Path(output_dir) / "logs" / "episode_metadata.json"
    return candidate


def _read_json_file(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _episode_quality_sort_key(row: dict[str, Any]) -> tuple[int, int, str, str]:
    status = str(row.get("status", ""))
    baseline_id = str(row.get("baseline_id", ""))
    wrapper_run_id = str(row.get("wrapper_run_id", ""))
    accepted_rank = 0 if status == "accepted" else 1
    baseline_rank = 0 if baseline_id else 1
    return (accepted_rank, baseline_rank, baseline_id or wrapper_run_id, wrapper_run_id)


def _is_episode_set_metadata(payload: dict[str, Any]) -> bool:
    return bool(payload.get("set_id")) and isinstance(payload.get("episodes"), list)


def _build_episode_set_annotations(set_metadata_payloads: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    annotations: dict[tuple[str, str, str], dict[str, Any]] = {}
    for payload in set_metadata_payloads:
        set_id = str(payload.get("set_id", ""))
        set_status = str(payload.get("status", ""))
        task_type = str(payload.get("task_type", ""))
        task_instruction = str(payload.get("task_instruction", ""))
        gripper = payload.get("gripper", {}) if isinstance(payload.get("gripper"), dict) else {}
        pre_grasp = payload.get("pre_grasp", {}) if isinstance(payload.get("pre_grasp"), dict) else {}
        grasp = payload.get("grasp", {}) if isinstance(payload.get("grasp"), dict) else {}
        lift = payload.get("lift", {}) if isinstance(payload.get("lift"), dict) else {}
        place = payload.get("place", {}) if isinstance(payload.get("place"), dict) else {}
        camera = payload.get("camera", {}) if isinstance(payload.get("camera"), dict) else {}
        for episode_payload in payload.get("episodes", []):
            if not isinstance(episode_payload, dict):
                continue
            validation = episode_payload.get("validation", {}) if isinstance(episode_payload.get("validation"), dict) else {}
            key = _episode_set_annotation_key(
                dataset_repo_id=episode_payload.get("dataset_repo_id"),
                episode=episode_payload.get("episode"),
                wrapper_run_id=episode_payload.get("wrapper_run_id"),
            )
            annotations[key] = {
                "set_id": set_id,
                "set_status": set_status,
                "baseline_id": str(episode_payload.get("baseline_id", "")),
                "status": str(episode_payload.get("status", "")),
                "task_type": task_type,
                "task_instruction": task_instruction,
                "target_condition_enabled": _coalesce(
                    episode_payload.get("target_condition_enabled"),
                    validation.get("target_condition_enabled"),
                ),
                "target_label": str(
                    _coalesce(episode_payload.get("target_label", ""), validation.get("target_label", ""))
                ),
                "target_instruction": str(
                    _coalesce(
                        episode_payload.get("target_instruction", ""),
                        validation.get("target_instruction", ""),
                    )
                ),
                "target_condition_type": str(
                    _coalesce(
                        episode_payload.get("target_condition_type", ""),
                        validation.get("target_condition_type", ""),
                    )
                ),
                "distractor_labels_json": str(
                    _coalesce(
                        episode_payload.get("distractor_labels_json", ""),
                        validation.get("distractor_labels_json", ""),
                    )
                ),
                "multi_object_scene": _coalesce(
                    episode_payload.get("multi_object_scene"),
                    validation.get("multi_object_scene"),
                ),
                "wrong_object_evaluation": _coalesce(
                    episode_payload.get("wrong_object_evaluation"),
                    validation.get("wrong_object_evaluation"),
                ),
                "target_condition_note": str(
                    _coalesce(episode_payload.get("target_condition_note", ""), validation.get("target_condition_note", ""))
                ),
                "visual_target_grasp_result": _coalesce(
                    episode_payload.get("visual_target_grasp_result"),
                    validation.get("visual_target_grasp_result"),
                    "",
                ),
                "target_grasp_quality_note": str(
                    _coalesce(
                        episode_payload.get("target_grasp_quality_note", ""),
                        validation.get("target_grasp_quality_note", ""),
                    )
                ),
                "replay_arm_only": _coalesce(gripper.get("replay_arm_only"), ""),
                "replay_gripper_action_is_task_objective": _coalesce(gripper.get("replay_gripper_action_is_task_objective"), ""),
                "replay_action_filter_requested": _coalesce(gripper.get("replay_action_filter_requested"), ""),
                "replay_action_filter_enforced": _coalesce(gripper.get("replay_action_filter_enforced"), ""),
                "pre_grasp_enabled": _coalesce(pre_grasp.get("enabled"), ""),
                "pre_grasp_gripper_expected_state": _coalesce(pre_grasp.get("gripper_expected_state"), ""),
                "pre_grasp_gripper_close_intended": _coalesce(pre_grasp.get("gripper_close_intended"), ""),
                "pre_grasp_grasp_intended": _coalesce(pre_grasp.get("grasp_intended"), ""),
                "pre_grasp_contact_intended": _coalesce(pre_grasp.get("contact_intended"), ""),
                "grasp_enabled": _coalesce(grasp.get("enabled"), ""),
                "grasp_trial": _coalesce(grasp.get("trial"), ""),
                "gripper_close_intended": _coalesce(grasp.get("gripper_close_intended"), ""),
                "grasp_intended": _coalesce(grasp.get("grasp_intended"), ""),
                "lift_intended": _coalesce(grasp.get("lift_intended"), ""),
                "lift_enabled": _coalesce(lift.get("enabled"), ""),
                "lift_trial": _coalesce(lift.get("trial"), ""),
                "minimal_lift_intended": _coalesce(lift.get("minimal_lift_intended"), ""),
                "lifted_hold_intended": _coalesce(lift.get("lifted_hold_intended"), ""),
                "end_lifted_intended": _coalesce(lift.get("end_lifted_intended"), ""),
                "large_translation_intended": _coalesce(lift.get("large_translation_intended"), ""),
                "place_intended": _coalesce(place.get("place_intended"), grasp.get("place_intended"), lift.get("place_intended"), ""),
                "bin_insertion_intended": _coalesce(place.get("bin_insertion_intended"), lift.get("bin_insertion_intended"), ""),
                "hold_briefly_intended": _coalesce(grasp.get("hold_briefly_intended"), ""),
                "visual_grasp_result": _coalesce(episode_payload.get("visual_grasp_result"), validation.get("visual_grasp_result"), ""),
                "visual_lift_result": _coalesce(episode_payload.get("visual_lift_result"), validation.get("visual_lift_result"), ""),
                "place_enabled": _coalesce(place.get("enabled"), ""),
                "place_trial": _coalesce(place.get("trial"), ""),
                "minimal_place_intended": _coalesce(place.get("minimal_place_intended"), ""),
                "nearby_place_intended": _coalesce(place.get("nearby_place_intended"), ""),
                "short_transport_intended": _coalesce(place.get("short_transport_intended"), ""),
                "gripper_open_intended": _coalesce(place.get("gripper_open_intended"), ""),
                "release_intended": _coalesce(place.get("release_intended"), ""),
                "post_release_hold_intended": _coalesce(place.get("post_release_hold_intended"), ""),
                "visual_place_result": _coalesce(episode_payload.get("visual_place_result"), validation.get("visual_place_result"), ""),
                "camera_quality_note": _coalesce(episode_payload.get("camera_quality_note"), camera.get("note"), ""),
                "lift_quality_note": _coalesce(episode_payload.get("lift_quality_note"), episode_payload.get("note"), ""),
                "place_quality_note": _coalesce(episode_payload.get("place_quality_note"), episode_payload.get("note"), ""),
                "operator_note": str(episode_payload.get("note", "")),
            }
        for superseded_payload in payload.get("superseded_runs", []):
            if not isinstance(superseded_payload, dict):
                continue
            key = _episode_set_annotation_key(
                dataset_repo_id=superseded_payload.get("dataset_repo_id"),
                episode=superseded_payload.get("episode"),
                wrapper_run_id=superseded_payload.get("superseded_run"),
            )
            annotations[key] = {
                "set_id": set_id,
                "set_status": set_status,
                "status": "superseded",
                "task_type": task_type,
                "task_instruction": task_instruction,
                "target_condition_enabled": _coalesce(
                    superseded_payload.get("target_condition_enabled"),
                    "",
                ),
                "target_label": str(_coalesce(superseded_payload.get("target_label", ""), "")),
                "target_instruction": str(_coalesce(superseded_payload.get("target_instruction", ""), "")),
                "target_condition_type": str(_coalesce(superseded_payload.get("target_condition_type", ""), "")),
                "distractor_labels_json": str(_coalesce(superseded_payload.get("distractor_labels_json", ""), "")),
                "multi_object_scene": _coalesce(superseded_payload.get("multi_object_scene"), ""),
                "wrong_object_evaluation": _coalesce(superseded_payload.get("wrong_object_evaluation"), ""),
                "target_condition_note": str(_coalesce(superseded_payload.get("target_condition_note", ""), "")),
                "visual_target_grasp_result": _coalesce(superseded_payload.get("visual_target_grasp_result"), ""),
                "target_grasp_quality_note": str(_coalesce(superseded_payload.get("target_grasp_quality_note", ""), "")),
                "replay_arm_only": _coalesce(gripper.get("replay_arm_only"), ""),
                "replay_gripper_action_is_task_objective": _coalesce(gripper.get("replay_gripper_action_is_task_objective"), ""),
                "replay_action_filter_requested": _coalesce(gripper.get("replay_action_filter_requested"), ""),
                "replay_action_filter_enforced": _coalesce(gripper.get("replay_action_filter_enforced"), ""),
                "pre_grasp_enabled": _coalesce(pre_grasp.get("enabled"), ""),
                "pre_grasp_gripper_expected_state": _coalesce(pre_grasp.get("gripper_expected_state"), ""),
                "pre_grasp_gripper_close_intended": _coalesce(pre_grasp.get("gripper_close_intended"), ""),
                "pre_grasp_grasp_intended": _coalesce(pre_grasp.get("grasp_intended"), ""),
                "pre_grasp_contact_intended": _coalesce(pre_grasp.get("contact_intended"), ""),
                "grasp_enabled": _coalesce(grasp.get("enabled"), ""),
                "grasp_trial": _coalesce(grasp.get("trial"), ""),
                "gripper_close_intended": _coalesce(grasp.get("gripper_close_intended"), ""),
                "grasp_intended": _coalesce(grasp.get("grasp_intended"), ""),
                "lift_intended": _coalesce(grasp.get("lift_intended"), ""),
                "lift_enabled": _coalesce(lift.get("enabled"), ""),
                "lift_trial": _coalesce(lift.get("trial"), ""),
                "minimal_lift_intended": _coalesce(lift.get("minimal_lift_intended"), ""),
                "lifted_hold_intended": _coalesce(lift.get("lifted_hold_intended"), ""),
                "end_lifted_intended": _coalesce(lift.get("end_lifted_intended"), ""),
                "large_translation_intended": _coalesce(lift.get("large_translation_intended"), ""),
                "place_intended": _coalesce(place.get("place_intended"), grasp.get("place_intended"), lift.get("place_intended"), ""),
                "bin_insertion_intended": _coalesce(place.get("bin_insertion_intended"), lift.get("bin_insertion_intended"), ""),
                "hold_briefly_intended": _coalesce(grasp.get("hold_briefly_intended"), ""),
                "visual_grasp_result": _coalesce(superseded_payload.get("visual_grasp_result"), ""),
                "visual_lift_result": _coalesce(superseded_payload.get("visual_lift_result"), ""),
                "place_enabled": _coalesce(place.get("enabled"), ""),
                "place_trial": _coalesce(place.get("trial"), ""),
                "minimal_place_intended": _coalesce(place.get("minimal_place_intended"), ""),
                "nearby_place_intended": _coalesce(place.get("nearby_place_intended"), ""),
                "short_transport_intended": _coalesce(place.get("short_transport_intended"), ""),
                "gripper_open_intended": _coalesce(place.get("gripper_open_intended"), ""),
                "release_intended": _coalesce(place.get("release_intended"), ""),
                "post_release_hold_intended": _coalesce(place.get("post_release_hold_intended"), ""),
                "visual_place_result": _coalesce(superseded_payload.get("visual_place_result"), ""),
                "camera_quality_note": _coalesce(superseded_payload.get("camera_quality_note"), camera.get("note"), ""),
                "lift_quality_note": _coalesce(superseded_payload.get("lift_quality_note"), superseded_payload.get("note"), ""),
                "place_quality_note": _coalesce(superseded_payload.get("place_quality_note"), superseded_payload.get("note"), ""),
                "superseded_by": str(superseded_payload.get("superseded_by", "")),
                "superseded_reason": str(superseded_payload.get("reason", "")),
                "operator_note": str(superseded_payload.get("reason", "")),
            }
    return annotations


def _apply_episode_set_annotation(
    row: dict[str, Any],
    annotations: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    key = _episode_set_annotation_key(
        dataset_repo_id=row.get("dataset_repo_id"),
        episode=row.get("episode"),
        wrapper_run_id=row.get("wrapper_run_id"),
    )
    annotation = annotations.get(key)
    if not annotation:
        return row
    merged = dict(row)
    for field, value in annotation.items():
        if merged.get(field, "") in {"", None}:
            merged[field] = value
    return merged


def _episode_set_annotation_key(
    *,
    dataset_repo_id: Any,
    episode: Any,
    wrapper_run_id: Any,
) -> tuple[str, str, str]:
    return (str(dataset_repo_id or ""), str(episode if episode is not None else ""), str(wrapper_run_id or ""))


def _write_episode_quality_table_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EPISODE_QUALITY_TABLE_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _stringify_episode_quality_value(row.get(key, "")) for key in EPISODE_QUALITY_TABLE_COLUMNS})


def _stringify_episode_quality_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _estimate_pixel_displacement(before_image_path: str, after_image_path: str) -> float | None:
    try:
        from PIL import Image, ImageChops, ImageStat

        before = Image.open(before_image_path).convert("RGB")
        after = Image.open(after_image_path).convert("RGB")
    except Exception:  # noqa: BLE001
        return None
    if before.size != after.size:
        return None
    diff = ImageChops.difference(before, after).convert("L")
    return round(float(ImageStat.Stat(diff).mean[0]), 3)


def _create_motion_comparison_artifacts(
    *,
    before_image_path: str,
    after_image_path: str,
    side_by_side_path: str,
    diff_image_path: str,
    overlay_lines: list[str],
) -> tuple[str, str]:
    try:
        from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps
    except Exception:  # noqa: BLE001
        return side_by_side_path, diff_image_path

    before = Image.open(before_image_path).convert("RGB")
    after = Image.open(after_image_path).convert("RGB")
    width = before.width + after.width
    height = max(before.height, after.height) + 70
    canvas = Image.new("RGB", (width, height), color=(248, 248, 248))
    canvas.paste(before, (0, 70))
    canvas.paste(after, (before.width, 70))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((12, 10), "before", fill=(0, 0, 0), font=font)
    draw.text((before.width + 12, 10), "after", fill=(0, 0, 0), font=font)
    for index, line in enumerate(overlay_lines):
        draw.text((12, 28 + index * 12), line, fill=(0, 0, 0), font=font)
    canvas.save(side_by_side_path)

    if before.size != after.size:
        return side_by_side_path, diff_image_path
    diff = ImageChops.difference(before, after)
    diff = ImageOps.autocontrast(diff.convert("RGB"))
    diff.save(diff_image_path)
    return side_by_side_path, diff_image_path


__all__ = [
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_TEMPLATE_PATH",
    "EPISODE_QUALITY_TABLE_COLUMNS",
    "SO101CameraSettings",
    "SO101LabExperimentConfig",
    "SO101MotionStep",
    "SO101MidReplayCaptureSettings",
    "SO101ReplaySettings",
    "SO101RobotSettings",
    "SO101TargetConditionSettings",
    "SO101RunSummary",
    "build_episode_quality_row_from_baseline",
    "build_episode_quality_row_from_summary",
    "create_default_experiment_config",
    "create_grasp_experiment_config",
    "create_replay_episode_experiment_config",
    "create_reach_object_absolute_experiment_config",
    "create_reach_object_absolute_close_experiment_config",
    "create_reach_object_absolute_move_experiment_config",
    "generate_episode_quality_table",
    "load_experiment_config",
    "main_init_so101_lab",
    "main_run_so101_lab",
    "run_experiment",
    "run_summarize_so101_episodes",
    "save_experiment_config",
    "validate_experiment_config",
]
