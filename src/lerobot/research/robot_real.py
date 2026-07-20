#!/usr/bin/env python

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS
from lerobot.research.image_experiment import prepare_visual_step
from lerobot.research.local_llm_grid import DEFAULT_SCENARIOS, GridScenario, OllamaVLMActionPolicy, parse_bool_arg, save_csv
from lerobot.research.object_memory import (
    ObjectMemoryRecord,
    append_object_memory,
    extract_target_object,
    find_latest_object_memory,
    load_object_memory,
)
from lerobot.research.robot_camera import (
    DummyCameraCapture,
    ImageFileOrDirectoryCameraCapture,
    LeRobotCameraCapture,
    OpenCVCameraCapture,
    VLAReceiverCameraCapture,
)
from lerobot.research.robot_runtime import DryRunRobotExecutor, LeRobotSOARMExecutor
from lerobot.research.robot_safety import (
    count_safe_motion_calibration_rows,
    find_safe_motion_calibration_row,
    validate_calibration_for_actions_with_count,
    validate_hidden_action_execution,
    validate_robot_command,
    validate_route_action_sequence,
)
from lerobot.research.route_candidates import (
    RouteCandidate,
    RouteMemoryScore,
    parse_hidden_object_action_output,
    parse_route_output,
    route_candidates_to_json,
    route_id_to_action_sequence,
)
from lerobot.research.task_points import (
    TaskPointsConfig,
    build_task_points_config,
    load_task_points_config,
    save_task_points_config,
)
from lerobot.research.vlm_prompts import (
    DEFAULT_TASK_INSTRUCTION,
    build_hidden_object_action_system_prompt,
    build_hidden_object_action_user_prompt,
    build_vlm_route_system_prompt,
    build_vlm_route_user_prompt,
    build_vlm_system_prompt,
    build_vlm_user_prompt,
)
from lerobot.research.grid_renderer import GridRenderState, GridRenderer
from lerobot.research.episodic_memory import HeuristicEpisodicMemoryStore


CAMERA_ROLES = ("overhead", "wrist", "side", "unknown")
CAMERA_ROLE_DESCRIPTIONS = {
    "overhead": "top-down camera for route selection and VLM input",
    "wrist": "near-hand camera for local motion/contact observation",
    "side": "side camera for safety and trajectory review",
    "unknown": "unlabeled camera",
}
ROBOT_CAMERA_ROUTE_ACTIONS: dict[str, list[str]] = {
    "A": ["forward", "forward", "forward"],
    "B": ["right", "right", "forward", "forward", "left"],
    "C": ["left", "left", "forward", "forward", "right"],
}
ROBOT_CAMERA_ROUTE_NAMES = {
    "A": "straight",
    "B": "detour_right",
    "C": "detour_left",
}
ROUTE_COLORS = {"A": (130, 130, 130), "B": (55, 116, 224), "C": (33, 145, 80)}
ROUTE_ICON_OFFSETS = {"A": (-18, -42), "B": (16, -42), "C": (16, 18)}
ROUTE_LABEL_OFFSETS = {"A": (-18, -18), "B": (14, -18), "C": (14, 14)}


@dataclass(frozen=True)
class RobotRouteMemoryRecord:
    memory_id: str
    route_id: str
    route_name: str
    selected_route_actions: list[str]
    result: str
    failure_type: str = ""
    operator_motion_visible: bool | None = None
    operator_direction_correct: bool | None = None
    operator_safe: bool | None = None
    operator_note: str = ""
    observation_source: str = "camera"
    camera_role: str = "unknown"
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not payload["created_at"]:
            payload["created_at"] = datetime.now(timezone.utc).isoformat()
        return payload


@dataclass(frozen=True)
class TargetObservation:
    target_object: str
    x: int | None
    y: int | None
    norm_x: float | None
    norm_y: float | None
    source: str
    visible: bool
    visibility_state: str
    occluder_type: str | None
    confidence: float
    object_memory_id: str = ""


@dataclass(frozen=True)
class ObservationPreparation:
    raw_image_path: str
    annotated_image_path: str
    route_candidates: list[RouteCandidate]
    route_scores: dict[str, RouteMemoryScore]
    annotation_types: tuple[str, ...]
    target_observation: TargetObservation | None
    route_start_x: int
    route_start_y: int
    route_start_norm_x: float
    route_start_norm_y: float
    memory_text: str = ""
    object_memory_used: bool = False
    object_memory_path: str = ""


@dataclass
class CameraScanRow:
    camera_index: int
    opened: bool
    read_success: bool
    frame_shape: str
    width: int
    height: int
    fps: float
    preview_image_path: str
    camera_role: str
    camera_note: str
    error_message: str

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RobotDemoCsvRow:
    timestamp: str
    demo_id: str
    selection_mode: str
    condition: str
    task_instruction: str
    target_object: str
    target_x: int | None
    target_y: int | None
    target_norm_x: float | None
    target_norm_y: float | None
    target_source: str
    target_visible: bool
    visibility_state: str
    occluder_type: str
    object_memory_path: str
    object_memory_used: bool
    object_memory_id: str
    object_memory_confidence: float | None
    memory_presentation: str
    memory_marker_type: str
    prompt_ablation_mode: str
    candidate_goal_mode: str
    memory_text: str
    route_start_x: int | None
    route_start_y: int | None
    route_start_norm_x: float | None
    route_start_norm_y: float | None
    model_name: str
    robot_backend: str
    robot_port: str
    robot_id: str
    robot_calibration_loaded: bool
    robot_calibration_dir: str
    camera_backend: str
    camera_index: int
    camera_role: str
    observation_source: str
    enable_robot: bool
    connected: bool
    dry_run: bool
    speed: str
    forced_action: str
    forced_route: str
    raw_image_path: str
    annotated_image_path: str
    prompt_path: str
    response_path: str
    prompt_text: str
    vlm_output: str
    raw_response: str
    dry_run_vlm: bool
    selected_route_id: str
    selected_route_name: str
    route_selection_valid: bool
    selected_route_actions: str
    selected_target_id: str
    selected_action_type: str
    hidden_action_valid: bool
    hidden_action_parse_error: str
    execute_hidden_action: bool
    intended_primitive_actions: str
    intended_primitive_repeat_count: str
    executed_primitive_actions: str
    executed_primitive_repeat_count: str
    executed_actions: str
    max_actions: int
    max_route_actions: int
    max_primitive_actions: int
    require_confirmation: bool
    operator_confirmed: bool
    safety_passed: bool
    safety_block_reason: str
    execution_result: str
    calibration_csv: str
    calibration_required: bool
    calibration_safe_rows: int
    motion_calibration_csv: str
    motion_calibration_required: bool
    motion_calibration_safe_rows: int
    motion_calibration_selected_repeat_count: int
    hidden_action_before_image_path: str
    hidden_action_after_image_path: str
    hidden_action_side_by_side_path: str
    hidden_action_diff_path: str
    operator_motion_visible: str
    operator_direction_correct: str
    operator_safe: str
    operator_note: str
    annotation_types: str
    latency_capture_sec: float
    latency_image_annotation_sec: float
    latency_vlm_sec: float
    latency_execution_sec: float
    error_message: str

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


def build_macro_route_candidates() -> list[RouteCandidate]:
    return build_macro_route_candidates_for_goal(
        start_norm=(0.50, 0.88),
        goal_norm=(0.50, 0.16),
        image_size=(1000, 1000),
        candidate_goal_mode="memory_target",
    )


def build_macro_route_candidates_for_goal(
    *,
    start_norm: tuple[float, float],
    goal_norm: tuple[float, float],
    image_size: tuple[int, int],
    candidate_goal_mode: str = "memory_target",
) -> list[RouteCandidate]:
    width, height = image_size
    route_points = (
        build_fixed_camera_route_points(start_norm=start_norm)
        if candidate_goal_mode == "fixed"
        else build_camera_route_points(start_norm=start_norm, goal_norm=goal_norm)
    )
    route_name_map = (
        {"A": "upper_straight", "B": "left_search", "C": "right_search"}
        if candidate_goal_mode == "fixed"
        else ROBOT_CAMERA_ROUTE_NAMES
    )
    candidates: list[RouteCandidate] = []
    for route_id, actions in ROBOT_CAMERA_ROUTE_ACTIONS.items():
        cells = [(int(px * width), int(py * height)) for px, py in route_points[route_id]]
        candidates.append(
            RouteCandidate(
                route_id=route_id,
                name=route_name_map[route_id],
                actions=list(actions),
                cells=cells,
                description=f"Route {route_id}: {route_name_map[route_id]}",
            )
        )
    return candidates


def _clamp01(value: float) -> float:
    return max(0.02, min(0.98, value))


def _lerp_point(start: tuple[float, float], goal: tuple[float, float], t: float) -> tuple[float, float]:
    return (start[0] + (goal[0] - start[0]) * t, start[1] + (goal[1] - start[1]) * t)


def build_camera_route_points(
    *,
    start_norm: tuple[float, float],
    goal_norm: tuple[float, float],
) -> dict[str, list[tuple[float, float]]]:
    sx, sy = start_norm
    gx, gy = goal_norm
    dx = gx - sx
    dy = gy - sy
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    perp_x = -dy / length
    perp_y = dx / length
    detour_scale = min(0.18, max(0.08, length * 0.22))
    start = (_clamp01(sx), _clamp01(sy))
    goal = (_clamp01(gx), _clamp01(gy))
    route_points = {
        "A": [
            start,
            _lerp_point(start, goal, 0.35),
            _lerp_point(start, goal, 0.68),
            goal,
        ],
        "B": [
            start,
            (_clamp01(_lerp_point(start, goal, 0.22)[0] + perp_x * detour_scale), _clamp01(_lerp_point(start, goal, 0.22)[1] + perp_y * detour_scale)),
            (_clamp01(_lerp_point(start, goal, 0.60)[0] + perp_x * detour_scale * 0.85), _clamp01(_lerp_point(start, goal, 0.60)[1] + perp_y * detour_scale * 0.85)),
            goal,
        ],
        "C": [
            start,
            (_clamp01(_lerp_point(start, goal, 0.22)[0] - perp_x * detour_scale), _clamp01(_lerp_point(start, goal, 0.22)[1] - perp_y * detour_scale)),
            (_clamp01(_lerp_point(start, goal, 0.60)[0] - perp_x * detour_scale * 0.85), _clamp01(_lerp_point(start, goal, 0.60)[1] - perp_y * detour_scale * 0.85)),
            goal,
        ],
    }
    return route_points


def build_fixed_camera_route_points(
    *,
    start_norm: tuple[float, float],
) -> dict[str, list[tuple[float, float]]]:
    sx, sy = start_norm
    start = (_clamp01(sx), _clamp01(sy))
    return {
        "A": [
            start,
            (_clamp01(sx), _clamp01(sy - 0.24)),
            (_clamp01(sx), _clamp01(sy - 0.48)),
            (_clamp01(0.50), _clamp01(0.20)),
        ],
        "B": [
            start,
            (_clamp01(sx - 0.10), _clamp01(sy - 0.10)),
            (_clamp01(sx - 0.16), _clamp01(sy - 0.34)),
            (_clamp01(0.28), _clamp01(0.32)),
        ],
        "C": [
            start,
            (_clamp01(sx + 0.10), _clamp01(sy - 0.10)),
            (_clamp01(sx + 0.16), _clamp01(sy - 0.34)),
            (_clamp01(0.72), _clamp01(0.32)),
        ],
    }


def build_camera(route_backend: str, camera_index: int, camera_role: str, *, robot=None, camera_key: str | None = None):
    if route_backend == "dummy":
        return DummyCameraCapture(camera_role=camera_role)
    if route_backend == "opencv":
        return OpenCVCameraCapture(device_index=camera_index, camera_role=camera_role)
    if route_backend == "lerobot":
        return LeRobotCameraCapture(robot, camera_key=camera_key, camera_role=camera_role)
    raise ValueError(f"Unsupported camera backend: {route_backend}")


def build_executor(args: argparse.Namespace, *, connect_robot: bool = True):
    if args.robot_backend == "dryrun" or not args.enable_robot:
        return DryRunRobotExecutor(), True
    if args.robot_backend != "lerobot":
        raise ValueError(f"Unsupported robot backend: {args.robot_backend}")
    return (
        LeRobotSOARMExecutor(
            enable_robot=args.enable_robot,
            speed=args.speed,
            robot_port=getattr(args, "robot_port", None),
            robot_id=getattr(args, "robot_id", "so101_route_demo"),
            robot_type=getattr(args, "robot_type", "so101_follower"),
            connect_robot=connect_robot,
            max_relative_target=getattr(args, "max_relative_target", 4.0),
            calibration_dir=getattr(args, "robot_calibration_dir", None),
            calibrate_on_connect=parse_bool_arg(getattr(args, "calibrate_on_connect", "false")),
        ),
        False,
    )


def _resolve_robot_storage_name(robot_type: str) -> str:
    if robot_type in {"so101_follower", "so100_follower"}:
        return "so_follower"
    return robot_type


def _collect_robot_calibration_info(
    args: argparse.Namespace,
    *,
    executor=None,
    robot=None,
) -> dict[str, Any]:
    robot_id = str(getattr(args, "robot_id", "so101_route_demo") or "so101_route_demo")
    robot_type = str(getattr(args, "robot_type", "so101_follower") or "so101_follower")
    storage_name = _resolve_robot_storage_name(robot_type)
    requested_dir_raw = str(getattr(args, "robot_calibration_dir", "") or "").strip()
    requested_dir = Path(requested_dir_raw).expanduser() if requested_dir_raw else None
    default_dir = HF_LEROBOT_CALIBRATION / ROBOTS / storage_name
    default_path = default_dir / f"{robot_id}.json"
    alternate_type_dir = HF_LEROBOT_CALIBRATION / ROBOTS / robot_type
    alternate_type_path = alternate_type_dir / f"{robot_id}.json"

    expected_paths: list[Path] = []
    if requested_dir is not None:
        expected_paths.append(requested_dir / f"{robot_id}.json")
    expected_paths.append(default_path)
    if alternate_type_path not in expected_paths:
        expected_paths.append(alternate_type_path)

    target_robot = robot if robot is not None else getattr(executor, "robot", None)
    actual_dir = requested_dir if requested_dir is not None else default_dir
    actual_path = actual_dir / f"{robot_id}.json"
    calibration_loaded = False
    if target_robot is not None:
        actual_dir = Path(getattr(target_robot, "calibration_dir", actual_dir))
        actual_path = Path(getattr(target_robot, "calibration_fpath", actual_path))
        calibration_loaded = bool(getattr(target_robot, "calibration", {}))
    calibration_exists = actual_path.exists()
    available_files = sorted(str(path) for path in actual_dir.glob("*.json")) if actual_dir.exists() else []

    return {
        "robot_id": robot_id,
        "robot_type": robot_type,
        "robot_calibration_dir": str(actual_dir),
        "expected_calibration_paths": [str(path) for path in expected_paths],
        "calibration_exists": calibration_exists,
        "calibration_loaded": calibration_loaded,
        "available_calibration_files": available_files,
        "connect_calibrate_flag": parse_bool_arg(getattr(args, "calibrate_on_connect", "false")),
    }


def _format_robot_calibration_guidance(error_message: str) -> str:
    lowered = str(error_message).lower()
    if "eof when reading a line" in lowered:
        return (
            "LeRobot motor calibration/connect requested interactive input, but no interactive terminal was "
            "available. Re-run in a TTY and press ENTER to use the existing calibration file, or type 'c' to "
            "run a new motor calibration."
        )
    if "no calibration registered" not in lowered and "calibration is not loaded" not in lowered:
        return error_message
    return (
        "Robot connected, but motor calibration is not loaded. "
        "Only stop/no-op actions are allowed until calibration is available. "
        "Try:\n"
        "  --calibrate-on-connect true\n"
        "  or set --robot-calibration-dir ...\n"
        "  or set --robot-id ...\n"
        f"Original error: {error_message}"
    )


def resolve_camera_index(camera_index: int | None, camera_role: str, camera_config_path: str | None) -> int:
    if camera_index is not None:
        return camera_index
    config = load_camera_config(camera_config_path)
    role_entry = config.get(camera_role, {})
    if isinstance(role_entry, dict) and "camera_index" in role_entry:
        return int(role_entry["camera_index"])
    return 0


def load_camera_config(camera_config_path: str | None) -> dict[str, Any]:
    if not camera_config_path:
        return {}
    path = Path(camera_config_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def load_camera_profiles(camera_profiles_path: str | None) -> dict[str, Any]:
    if not camera_profiles_path:
        return {}
    path = Path(camera_profiles_path)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def resolve_camera_source_entry(
    *,
    camera_index: int | None,
    camera_role: str,
    camera_config_path: str | None,
    camera_profile: str | None = None,
    camera_profiles_path: str | None = None,
) -> dict[str, Any]:
    if camera_profile:
        profiles = load_camera_profiles(camera_profiles_path)
        profile_payload = profiles.get(camera_profile, {})
        if not isinstance(profile_payload, dict):
            raise ValueError(f"Camera profile '{camera_profile}' was not found.")
        cameras = profile_payload.get("cameras", {})
        role_entry = cameras.get(camera_role, {})
        if not isinstance(role_entry, dict):
            raise ValueError(f"Camera role '{camera_role}' was not found in profile '{camera_profile}'.")
        resolved = dict(role_entry)
        if camera_index is not None:
            resolved["camera_index"] = camera_index
        resolved.setdefault("source_type", "opencv")
        resolved.setdefault("enabled", True)
        resolved["camera_role"] = camera_role
        return resolved

    resolved_index = resolve_camera_index(camera_index, camera_role, camera_config_path)
    return {
        "source_type": "opencv",
        "camera_index": resolved_index,
        "enabled": True,
        "camera_role": camera_role,
    }


def build_camera_from_source_entry(
    source_entry: dict[str, Any],
    *,
    route_backend: str,
    camera_role: str,
    robot=None,
    camera_key: str | None = None,
):
    if route_backend == "dummy":
        return DummyCameraCapture(camera_role=camera_role)
    if route_backend == "lerobot":
        return LeRobotCameraCapture(robot, camera_key=camera_key, camera_role=camera_role)

    source_type = str(source_entry.get("source_type", "opencv") or "opencv").strip().lower()
    if source_type in {"opencv", "opencv_or_stream", "stream"}:
        stream_url = str(source_entry.get("stream_url", "") or "").strip()
        device_or_url: int | str
        if source_type == "stream" and not stream_url:
            raise ValueError(f"stream_url is required for stream camera role '{camera_role}'")
        if stream_url:
            device_or_url = stream_url
        else:
            device_or_url = int(source_entry.get("camera_index", 0))
        return OpenCVCameraCapture(device_index=device_or_url, camera_role=camera_role)
    if source_type == "image_file_or_directory":
        image_path = str(source_entry.get("image_path") or source_entry.get("image_directory") or "").strip()
        if not image_path:
            raise ValueError(f"image_path or image_directory is required for camera role '{camera_role}'")
        return ImageFileOrDirectoryCameraCapture(image_path, camera_role=camera_role)
    if source_type in {"vla_receiver", "remote_mac_receiver"}:
        server_address = str(source_entry.get("server_address") or "").strip()
        if not server_address:
            raise ValueError(f"server_address is required for camera role '{camera_role}'")
        camera_name = str(
            source_entry.get("camera_name")
            or source_entry.get("remote_role")
            or source_entry.get("role")
            or camera_role
            or "zmq_camera"
        ).strip()
        return VLAReceiverCameraCapture(
            server_address=server_address,
            port=int(source_entry.get("port", 5555)),
            camera_name=camera_name,
            camera_role=camera_role,
            timeout_ms=int(source_entry.get("timeout_ms", 5000)),
            warmup_s=int(source_entry.get("warmup_s", 1)),
        )
    raise ValueError(f"Unsupported camera source_type: {source_type}")


def parse_camera_role_map(raw: str) -> dict[int, str]:
    mapping: dict[int, str] = {}
    if not raw.strip():
        return mapping
    for fragment in raw.split(","):
        left, sep, right = fragment.partition("=")
        if not sep:
            continue
        role = right.strip() or "unknown"
        if role not in CAMERA_ROLES:
            role = "unknown"
        mapping[int(left.strip())] = role
    return mapping


def _bool_or_blank(value: bool | None) -> str:
    if value is None:
        return ""
    return "true" if value else "false"


def _read_yes_no(prompt: str) -> bool:
    return input(prompt).strip().lower() in {"y", "yes"}


def _read_operator_feedback(enabled: bool) -> tuple[bool | None, bool | None, bool | None, str]:
    if not enabled or not sys.stdin.isatty():
        return None, None, None, ""
    visible = _read_yes_no("Did the robot move? [y/n] ")
    correct = _read_yes_no("Did it move in the intended direction? [y/n] ")
    safe = _read_yes_no("Was the motion safe? [y/n] ")
    note = input("Operator note: ").strip()
    return visible, correct, safe, note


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


def _resolve_point(
    *,
    x: int | None,
    y: int | None,
    norm_x: float | None,
    norm_y: float | None,
    image_size: tuple[int, int],
) -> tuple[int, int, float, float] | None:
    width, height = image_size
    if norm_x is not None and norm_y is not None:
        px = int(round(norm_x * width))
        py = int(round(norm_y * height))
        return px, py, float(norm_x), float(norm_y)
    if x is not None and y is not None:
        return int(x), int(y), float(x) / float(width), float(y) / float(height)
    return None


def _format_confidence(confidence: float) -> str:
    return f"{confidence:.2f}".rstrip("0").rstrip(".")


def _load_task_points_config_if_any(path: str | None) -> TaskPointsConfig | None:
    if not path:
        return None
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Task points config was not found: {config_path}")
    return load_task_points_config(config_path)


def build_object_memory_text(record: ObjectMemoryRecord) -> str:
    base = f"The {record.object_name} was last seen near the remembered workspace position."
    if record.occluder_type and record.occluder_type not in {"", "unknown"}:
        base += f" It may now be hidden by or behind the {record.occluder_type}."
    if record.confidence < 0.999:
        base += f" Memory confidence is {_format_confidence(record.confidence)}."
    return base


def validate_hidden_object_action_choice(
    *,
    selected_target_id: str,
    selected_action_type: str,
    target_observation: TargetObservation | None,
    robot_backend: str,
    enable_robot: bool,
) -> tuple[bool, str]:
    if not selected_target_id or not selected_action_type:
        return False, "hidden-object action selection is empty"
    if selected_target_id == "T" and (target_observation is None or not target_observation.visible):
        return False, "target_id T requires a visible target"
    if selected_target_id == "M" and (target_observation is None or target_observation.visible):
        return False, "target_id M requires a remembered hidden target"
    if selected_target_id == "unknown" and selected_action_type != "ask_for_observation":
        return False, "target_id unknown must be paired with ask_for_observation"
    return True, ""


def _write_text_artifact(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


def resolve_target_observation(
    *,
    task_instruction: str,
    camera_role: str,
    image_size: tuple[int, int],
    target_x: int | None,
    target_y: int | None,
    target_norm_x: float | None,
    target_norm_y: float | None,
    visibility_state: str,
    occluder_type: str | None,
    use_object_memory: bool,
    object_memory_path: str,
    memory_presentation: str,
) -> tuple[TargetObservation | None, str, bool]:
    target_object = extract_target_object(task_instruction)
    resolved = _resolve_point(
        x=target_x,
        y=target_y,
        norm_x=target_norm_x,
        norm_y=target_norm_y,
        image_size=image_size,
    )
    if resolved is not None:
        px, py, nx, ny = resolved
        target = TargetObservation(
            target_object=target_object,
            x=px,
            y=py,
            norm_x=nx,
            norm_y=ny,
            source="visible_target",
            visible=True,
            visibility_state=visibility_state or "visible",
            occluder_type=occluder_type,
            confidence=1.0,
        )
        return target, "", False

    if use_object_memory:
        records = load_object_memory(object_memory_path)
        record = find_latest_object_memory(records, object_name=target_object, camera_role=camera_role)
        if record is not None:
            record_resolved = _resolve_point(
                x=record.last_seen_x,
                y=record.last_seen_y,
                norm_x=record.last_seen_norm_x,
                norm_y=record.last_seen_norm_y,
                image_size=image_size,
            )
            if record_resolved is not None:
                px, py, nx, ny = record_resolved
                target = TargetObservation(
                    target_object=target_object,
                    x=px,
                    y=py,
                    norm_x=nx,
                    norm_y=ny,
                    source="object_memory",
                    visible=False,
                    visibility_state="occluded",
                    occluder_type=record.occluder_type if record.occluder_type else (occluder_type if occluder_type != "unknown" else None),
                    confidence=record.confidence,
                    object_memory_id=record.memory_id,
                )
                return target, build_object_memory_text(record) if memory_presentation == "text" else "", True

    return None, "", False


def scan_cameras(max_index: int, save_preview: bool, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[CameraScanRow] = []
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for camera scanning.") from exc

    for index in range(max_index + 1):
        preview_path = out_dir / f"camera_{index}_preview.png"
        error_message = ""
        frame_shape = ""
        width = 0
        height = 0
        fps = 0.0
        opened = False
        read_success = False

        camera = cv2.VideoCapture(index)
        try:
            opened = bool(camera.isOpened())
            if opened:
                ok, frame = camera.read()
                read_success = bool(ok and frame is not None)
                if read_success:
                    height = int(frame.shape[0])
                    width = int(frame.shape[1])
                    frame_shape = "x".join(str(dim) for dim in frame.shape)
                    fps = float(camera.get(cv2.CAP_PROP_FPS) or 0.0)
                    if save_preview:
                        cv2.imwrite(str(preview_path), frame)
                else:
                    error_message = f"camera index {index} opened but read() failed"
            else:
                error_message = f"camera index {index} did not open"
        except Exception as exc:  # noqa: BLE001
            error_message = str(exc)
        finally:
            camera.release()

        rows.append(
            CameraScanRow(
                camera_index=index,
                opened=opened,
                read_success=read_success,
                frame_shape=frame_shape,
                width=width,
                height=height,
                fps=fps,
                preview_image_path=str(preview_path) if save_preview and read_success else "",
                camera_role="unknown",
                camera_note="",
                error_message=error_message,
            )
        )

    csv_path = out_dir / "camera_scan.csv"
    save_csv(csv_path, [row.to_row() for row in rows])
    return csv_path


def label_cameras(scan_csv: Path, role_map: dict[int, str], out_csv: Path, config_out: Path) -> tuple[Path, Path]:
    with scan_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labeled_rows: list[dict[str, Any]] = []
    config_payload: dict[str, Any] = {}
    for row in rows:
        index = int(row.get("camera_index", 0))
        role = role_map.get(index, row.get("camera_role", "unknown") or "unknown")
        row["camera_role"] = role
        if role and role != "unknown":
            row["camera_note"] = CAMERA_ROLE_DESCRIPTIONS.get(role, row.get("camera_note", ""))
            config_payload[role] = {
                "camera_index": index,
                "description": CAMERA_ROLE_DESCRIPTIONS.get(role, ""),
            }
        labeled_rows.append(row)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    save_csv(out_csv, labeled_rows)
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    return out_csv, config_out


def draw_adjustment_overlay(frame, *, show_grid: bool, show_center: bool, grid_rows: int, grid_cols: int):
    import cv2

    canvas = frame.copy()
    height, width = canvas.shape[:2]
    if show_grid:
        for row in range(1, grid_rows):
            y = int(height * row / grid_rows)
            cv2.line(canvas, (0, y), (width, y), (180, 180, 180), 1)
        for col in range(1, grid_cols):
            x = int(width * col / grid_cols)
            cv2.line(canvas, (x, 0), (x, height), (180, 180, 180), 1)
    if show_center:
        cv2.line(canvas, (width // 2, 0), (width // 2, height), (0, 255, 255), 1)
        cv2.line(canvas, (0, height // 2), (width, height // 2), (0, 255, 255), 1)
    return canvas


def adjust_camera_position(args: argparse.Namespace) -> int:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for camera adjustment.") from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    camera = OpenCVCameraCapture(device_index=args.camera_index, camera_role=args.camera_role)
    while True:
        frame = camera.capture_frame()
        overlay = draw_adjustment_overlay(
            frame,
            show_grid=parse_bool_arg(args.show_grid),
            show_center=parse_bool_arg(args.show_center),
            grid_rows=args.grid_rows,
            grid_cols=args.grid_cols,
        )
        cv2.imshow(f"camera-adjust:{args.camera_role}", overlay)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            path = out_dir / f"{args.camera_role}_{args.camera_index}_{timestamp}.png"
            cv2.imwrite(str(path), overlay)
            print(f"saved snapshot: {path}")
    cv2.destroyAllWindows()
    return 0


def _write_scene_metadata(
    *,
    image_path: Path,
    metadata_path: Path,
    scene_name: str,
    camera_index: int | None,
    camera_role: str,
    task_instruction: str,
    source_entry: dict[str, Any] | None = None,
) -> None:
    source_entry = source_entry or {}
    metadata = {
        "scene_name": scene_name,
        "camera_index": camera_index,
        "camera_role": camera_role,
        "source_type": source_entry.get("source_type", "opencv"),
        "stream_url": source_entry.get("stream_url"),
        "image_path_source": source_entry.get("image_path") or source_entry.get("image_directory"),
        "server_address": source_entry.get("server_address"),
        "port": source_entry.get("port"),
        "camera_name": source_entry.get("camera_name"),
        "timeout_ms": source_entry.get("timeout_ms"),
        "warmup_s": source_entry.get("warmup_s"),
        "task_instruction": task_instruction,
        "target_object": extract_target_object(task_instruction),
        "image_path": str(image_path),
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def capture_task_scene(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for task-scene capture.") from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = out_dir / f"{args.scene_name}.png"
    metadata_path = out_dir / f"{args.scene_name}.json"
    source_entry = resolve_camera_source_entry(
        camera_index=getattr(args, "camera_index", None),
        camera_role=args.camera_role,
        camera_config_path=getattr(args, "camera_config", None),
        camera_profile=getattr(args, "camera_profile", None),
        camera_profiles_path=getattr(args, "camera_profiles_path", None),
    )
    if getattr(args, "stream_url", None):
        source_entry["stream_url"] = getattr(args, "stream_url")
        source_entry["source_type"] = "stream"
    if getattr(args, "image_path", None):
        source_entry["image_path"] = getattr(args, "image_path")
        source_entry["source_type"] = "image_file_or_directory"
    camera_index = source_entry.get("camera_index")
    camera = build_camera_from_source_entry(
        source_entry,
        route_backend="opencv",
        camera_role=args.camera_role,
    )
    save_immediately = parse_bool_arg(getattr(args, "save_immediately", "false"))
    headless = parse_bool_arg(getattr(args, "headless", "false"))

    def _save_frame(frame) -> tuple[Path, Path]:
        cv2.imwrite(str(image_path), frame)
        _write_scene_metadata(
            image_path=image_path,
            metadata_path=metadata_path,
            scene_name=args.scene_name,
            camera_index=camera_index,
            camera_role=args.camera_role,
            task_instruction=args.task_instruction,
            source_entry=source_entry,
        )
        print(f"saved scene image: {image_path}")
        print(f"saved scene metadata: {metadata_path}")
        return image_path, metadata_path

    if headless or save_immediately:
        return _save_frame(camera.capture_frame())

    saved_paths: tuple[Path | None, Path | None] = (None, None)
    while True:
        frame = camera.capture_frame()
        overlay = frame.copy()
        cv2.putText(overlay, f"scene={args.scene_name}", (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(overlay, "s: save   q: quit", (24, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(f"capture-task-scene:{args.camera_role}", overlay)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            saved_paths = _save_frame(frame)
        if key == ord("q"):
            break
    cv2.destroyAllWindows()
    return saved_paths


def _parse_xy_fragment(value: str) -> tuple[int, int]:
    left, sep, right = value.partition(",")
    if not sep:
        raise ValueError(f"Point must be given as x,y but received: {value}")
    return int(left.strip()), int(right.strip())


def select_task_points(args: argparse.Namespace) -> Path:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for task-point selection.") from exc

    image_path = Path(args.input_image)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image was not found: {image_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    height, width = image.shape[:2]
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    manual_route_start = None
    manual_target = None
    manual_obstacles: list[tuple[int, int]] = []
    if getattr(args, "route_start_x", None) is not None and getattr(args, "route_start_y", None) is not None:
        manual_route_start = (int(args.route_start_x), int(args.route_start_y))
    if getattr(args, "target_x", None) is not None and getattr(args, "target_y", None) is not None:
        manual_target = (int(args.target_x), int(args.target_y))
    for fragment in getattr(args, "obstacle_point", []) or []:
        manual_obstacles.append(_parse_xy_fragment(fragment))

    if manual_route_start is not None and manual_target is not None:
        config = build_task_points_config(
            camera_role=args.camera_role,
            task_instruction=args.task_instruction,
            image_size=(width, height),
            route_start_xy=manual_route_start,
            target_xy=manual_target,
            obstacle_xys=manual_obstacles,
        )
        return save_task_points_config(output_path, config)

    points: list[tuple[int, int]] = []

    def _draw_overlay() -> None:
        canvas = image.copy()
        cv2.putText(canvas, "1: route start  2: target  3+: occluder candidates", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(canvas, "s: save   q: quit", (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for index, (px, py) in enumerate(points):
            if index == 0:
                label = "S"
                color = (40, 40, 40)
            elif index == 1:
                label = "T"
                color = (45, 170, 80)
            else:
                label = f"O{index - 1}"
                color = (240, 180, 30)
            cv2.circle(canvas, (px, py), 14, color, -1)
            cv2.circle(canvas, (px, py), 14, (255, 255, 255), 2)
            cv2.putText(canvas, label, (px - 8, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("select-task-points", canvas)

    def _on_mouse(event, x, y, flags, param) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((int(x), int(y)))
            _draw_overlay()

    cv2.namedWindow("select-task-points")
    cv2.setMouseCallback("select-task-points", _on_mouse)
    _draw_overlay()
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            if len(points) < 2:
                raise RuntimeError("At least two clicks are required: route_start and target.")
            config = build_task_points_config(
                camera_role=args.camera_role,
                task_instruction=args.task_instruction,
                image_size=(width, height),
                route_start_xy=points[0],
                target_xy=points[1],
                obstacle_xys=points[2:],
            )
            cv2.destroyAllWindows()
            return save_task_points_config(output_path, config)
    cv2.destroyAllWindows()
    raise RuntimeError("Task-point selection exited before saving.")


def load_robot_route_memory(memory_path: Path) -> list[RobotRouteMemoryRecord]:
    if not memory_path.exists():
        return []
    records: list[RobotRouteMemoryRecord] = []
    for line in memory_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        records.append(RobotRouteMemoryRecord(**payload))
    return records


def append_robot_route_memory(memory_path: Path, record: RobotRouteMemoryRecord) -> None:
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    with memory_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def compute_camera_route_scores(records: list[RobotRouteMemoryRecord]) -> dict[str, RouteMemoryScore]:
    scores = {route_id: RouteMemoryScore(route_id=route_id) for route_id in ROBOT_CAMERA_ROUTE_ACTIONS}
    for record in records:
        score = scores.setdefault(record.route_id, RouteMemoryScore(route_id=record.route_id))
        failure_type = record.failure_type.strip().lower()
        if record.result == "success" or (record.operator_direction_correct and record.operator_safe):
            score.success_count += 1
        elif "loop" in failure_type:
            score.failure_count += 1
            score.loop_count += 1
        elif record.result == "timeout" or "timeout" in failure_type:
            score.failure_count += 1
            score.timeout_count += 1
        elif any(token in failure_type for token in ("risk", "unsafe", "uncertain", "warning")):
            score.collision_risk_count += 1
        else:
            score.failure_count += 1
            score.collision_risk_count += 1
        if record.operator_motion_visible is False:
            score.timeout_count += 1
        if record.operator_safe is False:
            score.collision_risk_count += 1
        score.source_memory_ids.append(record.memory_id)
    for score in scores.values():
        score.score = float(score.success_count - score.failure_count - score.collision_risk_count - score.timeout_count - score.loop_count)
    return scores


def build_default_camera_route_scores() -> dict[str, RouteMemoryScore]:
    scores = {route_id: RouteMemoryScore(route_id=route_id) for route_id in ROBOT_CAMERA_ROUTE_ACTIONS}
    scores["A"].failure_count = 1
    scores["A"].score = -1.0
    scores["B"].success_count = 1
    scores["B"].score = 1.0
    scores["C"].collision_risk_count = 1
    scores["C"].score = -0.5
    return scores


def _icon_for_score(score: RouteMemoryScore) -> str | None:
    if score.failure_count > 0:
        return "fail"
    if score.loop_count > 0:
        return "loop"
    if score.timeout_count > 0:
        return "timeout"
    if score.collision_risk_count > 0:
        return "risk"
    if score.success_count > 0 or score.score > 0:
        return "success"
    return None


def _color_for_icon(icon: str) -> tuple[int, int, int]:
    return {
        "fail": (214, 64, 69),
        "success": (33, 145, 80),
        "risk": (224, 177, 30),
        "loop": (224, 177, 30),
        "timeout": (224, 177, 30),
    }.get(icon, (55, 116, 224))


def annotate_camera_routes(
    raw_image_path: str,
    annotated_image_path: str,
    *,
    selection_mode: str,
    condition: str,
    memory_records: list[RobotRouteMemoryRecord],
    route_start_norm: tuple[float, float],
    target_observation: TargetObservation | None,
    memory_presentation: str,
    memory_marker_type: str,
    candidate_goal_mode: str,
) -> tuple[list[RouteCandidate], dict[str, RouteMemoryScore], tuple[str, ...], int, int]:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.open(raw_image_path).convert("RGBA")
    width, height = image.size
    overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    route_start_x = int(round(route_start_norm[0] * width))
    route_start_y = int(round(route_start_norm[1] * height))
    goal_norm = (
        target_observation.norm_x if target_observation and target_observation.norm_x is not None else 0.50,
        target_observation.norm_y if target_observation and target_observation.norm_y is not None else 0.16,
    )
    candidates = build_macro_route_candidates_for_goal(
        start_norm=route_start_norm,
        goal_norm=goal_norm,
        image_size=(width, height),
        candidate_goal_mode=candidate_goal_mode,
    )
    if condition == "memory_guided_route_candidates":
        scores = compute_camera_route_scores(memory_records) if memory_records else build_default_camera_route_scores()
    else:
        scores = compute_camera_route_scores([])
    show_route_candidates = selection_mode == "route"
    annotation_types = ["route_start_marker"] if not show_route_candidates else ["route_polyline", "route_label", "legend", "route_name_legend", "route_start_marker"]

    target_center = None
    if target_observation is not None:
        if target_observation.x is not None and target_observation.y is not None:
            target_center = (target_observation.x, target_observation.y)
        elif target_observation.norm_x is not None and target_observation.norm_y is not None:
            target_center = (int(round(target_observation.norm_x * width)), int(round(target_observation.norm_y * height)))

    if target_observation and target_observation.visible and target_center is not None:
        _draw_target_marker(draw, target_center, "T", (18, 138, 72), width)
        annotation_types.append("visible_target_marker")
    elif target_observation and memory_presentation == "visual" and target_center is not None:
        _draw_memory_marker(
            overlay_draw=overlay_draw,
            draw=draw,
            center=target_center,
            color=(147, 51, 234),
            width=width,
            marker_type=memory_marker_type,
            confidence=target_observation.confidence,
            occluder_type=target_observation.occluder_type or "unknown",
        )
        annotation_types.append(f"memory_marker_{memory_marker_type}")

    _draw_target_marker(draw, (route_start_x, route_start_y), "S", (39, 39, 42), width)
    if show_route_candidates:
        for candidate in candidates:
            color = ROUTE_COLORS[candidate.route_id]
            points = candidate.cells
            draw.line(points, fill=color, width=max(4, width // 160))
            for point in points:
                r = max(4, width // 180)
                draw.ellipse((point[0] - r, point[1] - r, point[0] + r, point[1] + r), fill=color)
            label_center = (points[0][0] + ROUTE_LABEL_OFFSETS[candidate.route_id][0], points[0][1] + ROUTE_LABEL_OFFSETS[candidate.route_id][1])
            radius = max(12, width // 35)
            draw.ellipse((label_center[0] - radius, label_center[1] - radius, label_center[0] + radius, label_center[1] + radius), fill=color)
            text_box = draw.textbbox((0, 0), candidate.route_id, font=font)
            text_w = text_box[2] - text_box[0]
            text_h = text_box[3] - text_box[1]
            draw.text((label_center[0] - text_w / 2, label_center[1] - text_h / 2 - 1), candidate.route_id, fill=(255, 255, 255), font=font)
            route_name = candidate.name
            route_name_box = draw.textbbox((0, 0), route_name, font=font)
            route_name_w = route_name_box[2] - route_name_box[0]
            route_name_h = route_name_box[3] - route_name_box[1]
            name_left = min(max(6, label_center[0] + radius + 8), max(6, width - route_name_w - 12))
            name_top = min(max(6, label_center[1] - route_name_h // 2 - 3), max(6, height - route_name_h - 10))
            draw.rounded_rectangle(
                (name_left - 4, name_top - 2, name_left + route_name_w + 4, name_top + route_name_h + 2),
                radius=4,
                fill=(255, 255, 255),
                outline=color,
            )
            draw.text((name_left, name_top), route_name, fill=(50, 50, 50), font=font)

            if condition == "memory_guided_route_candidates":
                icon = _icon_for_score(scores.get(candidate.route_id, RouteMemoryScore(route_id=candidate.route_id)))
                if icon:
                    annotation_types.append("route_symbol")
                    icon_center = (points[0][0] + ROUTE_ICON_OFFSETS[candidate.route_id][0], points[0][1] + ROUTE_ICON_OFFSETS[candidate.route_id][1])
                    _draw_icon(draw, icon_center, icon, _color_for_icon(icon), width)

        _draw_legend(draw, image.size, font, width)
    else:
        _draw_hidden_object_legend(draw, image.size, font, width, target_observation, memory_presentation, memory_marker_type)
    image = Image.alpha_composite(image, overlay)
    Path(annotated_image_path).parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(annotated_image_path)
    return candidates, scores, tuple(sorted(set(annotation_types))), route_start_x, route_start_y


def _draw_target_marker(draw, center: tuple[int, int], label: str, color: tuple[int, int, int], width: int) -> None:
    radius = max(14, width // 34)
    cx, cy = center
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color, outline=(255, 255, 255), width=max(2, width // 220))
    text_box = draw.textbbox((0, 0), label)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    draw.text((cx - text_w / 2, cy - text_h / 2 - 1), label, fill=(255, 255, 255))


def _draw_memory_marker(
    *,
    overlay_draw,
    draw,
    center: tuple[int, int],
    color: tuple[int, int, int],
    width: int,
    marker_type: str,
    confidence: float,
    occluder_type: str,
) -> None:
    if marker_type == "point":
        _draw_target_marker(draw, center, "M", color, width)
        return
    if marker_type == "uncertainty":
        radius = max(20, int(width * (0.05 + (1.0 - confidence) * 0.14)))
        overlay_draw.ellipse(
            (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius),
            fill=(color[0], color[1], color[2], 58),
            outline=(color[0], color[1], color[2], 160),
            width=max(2, width // 220),
        )
        _draw_target_marker(draw, center, "M", color, width)
    elif marker_type == "occlusion":
        label = "under cloth" if occluder_type == "cloth" else (f"behind {occluder_type}" if occluder_type not in {"", "unknown"} else "hidden target area")
        if occluder_type == "cloth":
            radius_x = max(34, width // 16)
            radius_y = max(24, width // 22)
            _draw_faded_memory_marker(draw, center, color, width)
            _draw_dashed_ellipse(
                draw,
                (center[0] - radius_x, center[1] - radius_y, center[0] + radius_x, center[1] + radius_y),
                color,
                max(2, width // 220),
            )
            overlay_draw.ellipse(
                (center[0] - radius_x - 18, center[1] - radius_y - 10, center[0] + radius_x + 18, center[1] + radius_y + 10),
                fill=(195, 46, 58, 82),
                outline=(166, 33, 44, 170),
                width=max(2, width // 220),
            )
        else:
            box_w = max(96, width // 7)
            box_h = max(54, width // 11)
            _draw_faded_memory_marker(draw, center, color, width)
            _draw_dashed_ellipse(
                draw,
                (center[0] - box_w // 3, center[1] - box_h // 3, center[0] + box_w // 3, center[1] + box_h // 3),
                color,
                max(2, width // 220),
            )
            overlay_draw.rounded_rectangle(
                (center[0] - box_w // 2, center[1] - box_h // 2, center[0] + box_w // 2, center[1] + box_h // 2),
                radius=6,
                fill=(195, 46, 58, 88),
                outline=(166, 33, 44, 185),
                width=max(2, width // 220),
            )
        _draw_inline_label(draw, (center[0] + 18, center[1] + 18), f"M {label}", (166, 33, 44))
    else:
        _draw_target_marker(draw, center, "M", color, width)


def _draw_inline_label(draw, position: tuple[int, int], text: str, color: tuple[int, int, int]) -> None:
    text_box = draw.textbbox((0, 0), text)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    left, top = position
    draw.rounded_rectangle((left - 3, top - 2, left + text_w + 4, top + text_h + 2), radius=4, fill=(255, 255, 255), outline=color)
    draw.text((left, top), text, fill=(45, 45, 45))


def _draw_faded_memory_marker(draw, center: tuple[int, int], color: tuple[int, int, int], width: int) -> None:
    radius = max(14, width // 34)
    cx, cy = center
    faded_fill = (color[0] + 50, color[1] + 35, min(255, color[2] + 10), 130)
    draw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        fill=faded_fill,
        outline=(255, 255, 255, 150),
        width=max(1, width // 260),
    )
    text_box = draw.textbbox((0, 0), "M")
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    draw.text((cx - text_w / 2, cy - text_h / 2 - 1), "M", fill=(255, 255, 255, 145))


def _draw_dashed_ellipse(draw, bounds: tuple[int, int, int, int], color: tuple[int, int, int], width: int) -> None:
    left, top, right, bottom = bounds
    for start in range(0, 360, 28):
        end = min(start + 16, 360)
        draw.arc(bounds, start=start, end=end, fill=color, width=width)


def _draw_icon(draw, center: tuple[int, int], icon: str, color: tuple[int, int, int], width: int) -> None:
    half = max(10, width // 45)
    cx, cy = center
    if icon == "fail":
        draw.line((cx - half, cy - half, cx + half, cy + half), fill=color, width=max(3, width // 180))
        draw.line((cx - half, cy + half, cx + half, cy - half), fill=color, width=max(3, width // 180))
        return
    if icon == "success":
        draw.line((cx - half, cy, cx - half // 4, cy + half), fill=color, width=max(3, width // 180))
        draw.line((cx - half // 4, cy + half, cx + half, cy - half), fill=color, width=max(3, width // 180))
        return
    if icon == "timeout":
        draw.rectangle((cx - half // 2, cy - half, cx + half // 2, cy - half // 4), outline=color, width=max(2, width // 200))
        draw.rectangle((cx - half // 2, cy + half // 4, cx + half // 2, cy + half), outline=color, width=max(2, width // 200))
        return
    draw.polygon([(cx, cy - half), (cx - half, cy + half), (cx + half, cy + half)], outline=color, width=max(2, width // 200))


def _draw_legend(draw, image_size: tuple[int, int], font, width: int) -> None:
    w, h = image_size
    box_w = min(w - 16, max(320, min(560, int(width * 0.72))))
    box_h = 90
    left = 8
    top = 8
    draw.rounded_rectangle((left, top, left + box_w, top + box_h), radius=8, fill=(255, 255, 255), outline=(180, 180, 180))
    route_text = "Routes: A=straight  B=detour_right  C=detour_left"
    draw.text((left + 12, top + 10), route_text, fill=(60, 60, 60), font=font)
    items = [
        ("fail", "A fail"),
        ("success", "B useful"),
        ("risk", "C risk"),
        ("loop", "loop"),
        ("timeout", "timeout"),
    ]
    cursor = left + 12
    row_y = top + 42
    step = max(56, min(110, (box_w - 24) // len(items)))
    for icon, label in items:
        _draw_icon(draw, (cursor + 8, row_y + 8), icon, _color_for_icon(icon), width)
        draw.text((cursor + 20, row_y + 1), label, fill=(60, 60, 60), font=font)
        cursor += step


def _draw_hidden_object_legend(
    draw,
    image_size: tuple[int, int],
    font,
    width: int,
    target_observation: TargetObservation | None,
    memory_presentation: str,
    memory_marker_type: str,
) -> None:
    w, _ = image_size
    box_w = min(w - 16, max(220, min(360, int(width * 0.42))))
    box_h = 44
    left = 8
    top = 8
    draw.rounded_rectangle((left, top, left + box_w, top + box_h), radius=8, fill=(255, 255, 255), outline=(180, 180, 180))
    parts = ["S hand"]
    if target_observation is not None and target_observation.visible:
        parts.append("T visible")
    elif memory_presentation == "visual":
        parts.append("M remembered")
        if target_observation is not None and not target_observation.visible:
            if memory_marker_type == "uncertainty":
                parts.append("U zone")
            elif memory_marker_type == "occlusion":
                parts.append("O cover")
            if target_observation.occluder_type not in {"", None, "unknown"}:
                parts.append(f"occ {target_observation.occluder_type}")
            elif target_observation.source == "object_memory":
                parts.append("memory cue")
    elif memory_presentation == "text":
        parts.append("text memory")
    else:
        parts.append("no memory")
    draw.text((left + 10, top + 13), " | ".join(parts), fill=(60, 60, 60), font=font)


def prepare_camera_observation(
    *,
    camera,
    output_dir: Path,
    demo_id: str,
    selection_mode: str,
    condition: str,
    memory_records: list[RobotRouteMemoryRecord],
    route_start_norm: tuple[float, float],
    target_observation: TargetObservation | None,
    memory_presentation: str,
    memory_marker_type: str,
    candidate_goal_mode: str,
) -> ObservationPreparation:
    raw_image_path = output_dir / "images" / f"{demo_id}_raw.png"
    annotated_image_path = output_dir / "images" / f"{demo_id}_annotated.png"
    camera.capture(str(raw_image_path))
    candidates, scores, annotation_types, route_start_x, route_start_y = annotate_camera_routes(
        str(raw_image_path),
        str(annotated_image_path),
        selection_mode=selection_mode,
        condition=condition,
        memory_records=memory_records,
        route_start_norm=route_start_norm,
        target_observation=target_observation,
        memory_presentation=memory_presentation,
        memory_marker_type=memory_marker_type,
        candidate_goal_mode=candidate_goal_mode,
    )
    return ObservationPreparation(
        raw_image_path=str(raw_image_path),
        annotated_image_path=str(annotated_image_path),
        route_candidates=candidates,
        route_scores=scores,
        annotation_types=annotation_types,
        target_observation=target_observation,
        route_start_x=route_start_x,
        route_start_y=route_start_y,
        route_start_norm_x=route_start_norm[0],
        route_start_norm_y=route_start_norm[1],
    )


def prepare_image_file_observation(
    *,
    input_image: str,
    output_dir: Path,
    demo_id: str,
    selection_mode: str,
    condition: str,
    memory_records: list[RobotRouteMemoryRecord],
    route_start_norm: tuple[float, float],
    target_observation: TargetObservation | None,
    memory_presentation: str,
    memory_marker_type: str,
    candidate_goal_mode: str,
) -> ObservationPreparation:
    if not input_image.strip():
        raise ValueError("--input-image is required when --observation-source image_file")
    source_path = Path(input_image)
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(f"Input image was not found: {source_path}")
    suffix = source_path.suffix or ".png"
    raw_image_path = output_dir / "images" / f"{demo_id}_raw{suffix}"
    annotated_image_path = output_dir / "images" / f"{demo_id}_annotated.png"
    raw_image_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, raw_image_path)
    candidates, scores, annotation_types, route_start_x, route_start_y = annotate_camera_routes(
        str(raw_image_path),
        str(annotated_image_path),
        selection_mode=selection_mode,
        condition=condition,
        memory_records=memory_records,
        route_start_norm=route_start_norm,
        target_observation=target_observation,
        memory_presentation=memory_presentation,
        memory_marker_type=memory_marker_type,
        candidate_goal_mode=candidate_goal_mode,
    )
    return ObservationPreparation(
        raw_image_path=str(raw_image_path),
        annotated_image_path=str(annotated_image_path),
        route_candidates=candidates,
        route_scores=scores,
        annotation_types=annotation_types,
        target_observation=target_observation,
        route_start_x=route_start_x,
        route_start_y=route_start_y,
        route_start_norm_x=route_start_norm[0],
        route_start_norm_y=route_start_norm[1],
    )


def _prepare_grid_observation(
    *,
    scenario: GridScenario,
    output_dir: Path,
    condition: str,
    route_start_norm: tuple[float, float],
) -> ObservationPreparation:
    prepared = prepare_visual_step(
        renderer=GridRenderer(),
        grid_state=GridRenderState(
            width=scenario.width,
            height=scenario.height,
            current_position=scenario.start,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            map_id=scenario.map_id,
        ),
        condition=condition,
        output_dir=output_dir,
        trial_id=1,
        step_id=1,
        episodic_memory=HeuristicEpisodicMemoryStore(),
        memory_text="",
        use_memory=False,
    )
    return ObservationPreparation(
        raw_image_path=prepared.raw_image_path,
        annotated_image_path=prepared.annotated_image_path,
        route_candidates=prepared.route_candidates,
        route_scores=prepared.route_memory_scores,
        annotation_types=tuple(annotation.type for annotation in prepared.annotations),
        target_observation=None,
        route_start_x=0,
        route_start_y=0,
        route_start_norm_x=route_start_norm[0],
        route_start_norm_y=route_start_norm[1],
    )


def inspect_robot_wiring(args: argparse.Namespace) -> dict[str, Any]:
    try:
        executor, dry_run = build_executor(args, connect_robot=parse_bool_arg(args.read_observation))
    except Exception as exc:  # noqa: BLE001
        payload = {
            "robot_backend": args.robot_backend,
            "executor_class": "",
            "robot_class": "",
            "robot_config": {},
            "connected": False,
            "has_get_observation": False,
            "has_send_action": False,
            "observation_keys": [],
            "action_space_or_action_features": [],
            "ACTION_PRIMITIVES mapping": {},
            "move_left_fixed implementation status": "unavailable",
            "move_right_fixed implementation status": "unavailable",
            "move_forward_fixed implementation status": "unavailable",
            "stop_motion implementation status": "unavailable",
            "example stop action template": {},
            "error_message": _format_robot_calibration_guidance(str(exc)),
        }
        if parse_bool_arg(getattr(args, "print_calibration_info", "false")):
            payload.update(_collect_robot_calibration_info(args))
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return payload
    if dry_run:
        payload = {
            "robot_backend": args.robot_backend,
            "executor_class": executor.__class__.__name__,
            "robot_class": "dryrun",
            "robot_config": {},
            "connected": False,
            "has_get_observation": False,
            "has_send_action": False,
            "observation_keys": [],
            "action_space_or_action_features": [],
            "ACTION_PRIMITIVES mapping": {},
            "move_left_fixed implementation status": "dryrun",
            "move_right_fixed implementation status": "dryrun",
            "move_forward_fixed implementation status": "dryrun",
            "stop_motion implementation status": "dryrun",
            "example stop action template": {},
        }
    else:
        inspection = executor.inspect_wiring(read_observation=parse_bool_arg(args.read_observation))
        payload = inspection.to_dict()
    if parse_bool_arg(getattr(args, "print_calibration_info", "false")):
        payload.update(_collect_robot_calibration_info(args, executor=executor))
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return payload


def run_robot_connection_check(args: argparse.Namespace) -> str:
    try:
        executor, dry_run = build_executor(args, connect_robot=args.enable_robot and args.robot_backend == "lerobot")
    except Exception as exc:  # noqa: BLE001
        payload = {
            "connection_check_ok": False,
            "robot_backend": args.robot_backend,
            "robot_port": getattr(args, "robot_port", None),
            "config_class": "",
            "robot_class": "",
            "connected": False,
            "observation_keys": [],
            "action_template": {},
            "error_message": _format_robot_calibration_guidance(str(exc)),
        }
        if parse_bool_arg(getattr(args, "print_calibration_info", "false")):
            payload.update(_collect_robot_calibration_info(args))
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if dry_run:
        payload = {
            "connection_check_ok": True,
            "robot_backend": args.robot_backend,
            "robot_port": getattr(args, "robot_port", None),
            "config_class": "",
            "robot_class": executor.__class__.__name__,
            "connected": False,
            "observation_keys": [],
            "action_template": {},
            "error_message": "",
        }
        if parse_bool_arg(getattr(args, "print_calibration_info", "false")):
            payload.update(_collect_robot_calibration_info(args, executor=executor))
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    robot = getattr(executor, "robot", None)
    try:
        inspection = executor.inspect_wiring(read_observation=True)
        payload = inspection.to_dict()
        payload.update(
            {
                "connection_check_ok": True,
                "robot_port": getattr(args, "robot_port", None),
                "config_class": getattr(getattr(robot, "config", None), "__class__", type(None)).__name__ if robot is not None else "",
                "action_template": payload.get("example_stop_action_template", {}),
                "error_message": "",
            }
        )
    except Exception as exc:  # noqa: BLE001
        payload = {
            "connection_check_ok": False,
            "robot_backend": args.robot_backend,
            "robot_port": getattr(args, "robot_port", None),
            "config_class": getattr(getattr(robot, "config", None), "__class__", type(None)).__name__ if robot is not None else "",
            "robot_class": robot.__class__.__name__ if robot is not None else executor.__class__.__name__,
            "connected": bool(getattr(robot, "is_connected", False)),
            "observation_keys": [],
            "action_template": {},
            "error_message": _format_robot_calibration_guidance(str(exc)),
        }
    if parse_bool_arg(getattr(args, "print_calibration_info", "false")):
        payload.update(_collect_robot_calibration_info(args, executor=executor, robot=robot))
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def run_robot_motion_calibration(args: argparse.Namespace) -> Path:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_dir = out_path.parent / "calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)

    camera_index = resolve_camera_index(getattr(args, "camera_index", None), args.camera_role, getattr(args, "camera_config", None))
    executor, _ = build_executor(args, connect_robot=args.enable_robot and args.robot_backend == "lerobot")
    robot = getattr(executor, "robot", None)
    camera = build_camera(args.camera_backend, camera_index, args.camera_role, robot=robot)

    rows: list[dict[str, Any]] = []
    robot_calibration_info = _collect_robot_calibration_info(args, executor=executor, robot=robot)
    robot_calibration_loaded = bool(robot_calibration_info["calibration_loaded"])
    for action in args.actions:
        for repeat_count in args.repeat_counts:
            stem = f"{action}_x{repeat_count}"
            before_image_path = calibration_dir / f"{stem}_before.png"
            after_image_path = calibration_dir / f"{stem}_after.png"
            side_by_side_path = calibration_dir / f"{stem}_side_by_side.png"
            diff_image_path = calibration_dir / f"{stem}_diff.png"
            camera.capture(str(before_image_path))
            error_message = ""
            try:
                if args.robot_backend == "lerobot" and args.enable_robot and action != "stop" and not robot_calibration_loaded:
                    error_message = _format_robot_calibration_guidance(
                        "robot calibration is not loaded; only stop is allowed before calibration is available"
                    )
                elif (
                    args.robot_backend == "lerobot"
                    and args.enable_robot
                    and action != "stop"
                    and sys.stdin.isatty()
                    and not _read_yes_no(f"Execute calibration primitive '{action}' x{repeat_count}? [y/N] ")
                ):
                    error_message = "execution was not confirmed"
                else:
                    for _ in range(repeat_count):
                        executor.execute(action)
            except Exception as exc:  # noqa: BLE001
                error_message = _format_robot_calibration_guidance(str(exc))
            camera.capture(str(after_image_path))
            visible, correct, safe, note = _read_operator_feedback(sys.stdin.isatty())
            estimated_displacement = _estimate_pixel_displacement(str(before_image_path), str(after_image_path))
            _create_motion_comparison_artifacts(
                before_image_path=str(before_image_path),
                after_image_path=str(after_image_path),
                side_by_side_path=str(side_by_side_path),
                diff_image_path=str(diff_image_path),
                overlay_lines=[
                    f"action={action}",
                    f"repeat_count={repeat_count}",
                    f"speed={args.speed}",
                    f"estimated_pixel_displacement={estimated_displacement}",
                    f"operator_visible={_bool_or_blank(visible)}",
                    f"operator_intended_direction={_bool_or_blank(correct)}",
                    f"operator_safe={_bool_or_blank(safe)}",
                ],
            )
            rows.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "action": action,
                    "repeat_count": repeat_count,
                    "robot_backend": args.robot_backend,
                    "robot_port": str(getattr(args, "robot_port", "") or ""),
                    "camera_backend": args.camera_backend,
                    "camera_index": camera_index,
                    "camera_role": args.camera_role,
                    "robot_id": robot_calibration_info["robot_id"],
                    "robot_calibration_dir": robot_calibration_info["robot_calibration_dir"],
                    "robot_calibration_loaded": robot_calibration_loaded,
                    "speed": args.speed,
                    "before_image_path": str(before_image_path),
                    "after_image_path": str(after_image_path),
                    "side_by_side_image_path": str(side_by_side_path),
                    "diff_image_path": str(diff_image_path),
                    "operator_visible": _bool_or_blank(visible),
                    "operator_visible_change": _bool_or_blank(visible),
                    "operator_intended_direction": _bool_or_blank(correct),
                    "operator_direction_correct": _bool_or_blank(correct),
                    "operator_safe": _bool_or_blank(safe),
                    "operator_note": note,
                    "estimated_pixel_displacement": estimated_displacement,
                    "error_message": error_message,
                }
            )
    save_csv(out_path, rows)
    return out_path


def run_robot_vlm_demo(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    memory_path = out_dir / "robot_route_memory.jsonl"
    memory_records = load_robot_route_memory(memory_path)
    camera_index = resolve_camera_index(getattr(args, "camera_index", None), args.camera_role, getattr(args, "camera_config", None))
    executor, dry_run = build_executor(args, connect_robot=args.enable_robot and args.robot_backend == "lerobot")
    demo_id = f"robot_demo_{int(time.time())}"
    scenario = DEFAULT_SCENARIOS[getattr(args, "scenario", "memory_detour_5x5")]
    observation_source = args.observation_source
    task_instruction = getattr(args, "task_instruction", DEFAULT_TASK_INSTRUCTION)
    task_points = _load_task_points_config_if_any(getattr(args, "task_points_config", ""))
    target_object = task_points.target_object if task_points is not None and task_points.target_object else extract_target_object(task_instruction)
    route_start_norm = (
        task_points.route_start.norm_x
        if task_points is not None and task_points.route_start is not None
        else (getattr(args, "route_start_norm_x", None) if getattr(args, "route_start_norm_x", None) is not None else 0.50),
        task_points.route_start.norm_y
        if task_points is not None and task_points.route_start is not None
        else (getattr(args, "route_start_norm_y", None) if getattr(args, "route_start_norm_y", None) is not None else 0.88),
    )
    object_memory_path = getattr(args, "object_memory_path", "") or "results/object_memory.jsonl"
    memory_presentation = getattr(args, "memory_presentation", "none")
    memory_marker_type = getattr(args, "memory_marker_type", "point")
    prompt_ablation_mode = getattr(args, "prompt_ablation_mode", "verbose")
    visibility_state = getattr(args, "visibility_state", "visible")
    occluder_type = getattr(args, "occluder_type", "unknown")
    use_object_memory = parse_bool_arg(getattr(args, "use_object_memory", "false"))
    update_object_memory = parse_bool_arg(getattr(args, "update_object_memory", "false"))
    object_memory_confidence = float(getattr(args, "object_memory_confidence", 1.0))
    object_memory_note = getattr(args, "object_memory_note", "")
    dry_run_vlm = parse_bool_arg(getattr(args, "dry_run_vlm", "false"))
    candidate_goal_mode = getattr(args, "candidate_goal_mode", "memory_target")
    camera_unavailable = parse_bool_arg(getattr(args, "camera_unavailable", "false"))
    execute_hidden_action = parse_bool_arg(getattr(args, "execute_hidden_action", "false"))
    allow_remove_occluder = parse_bool_arg(getattr(args, "allow_remove_occluder", "false"))
    allow_search_motion = parse_bool_arg(getattr(args, "allow_search_motion", "false"))
    require_calibration = parse_bool_arg(getattr(args, "require_calibration", "false"))
    max_primitive_actions = int(getattr(args, "max_primitive_actions", 3))
    forced_hidden_target_id = str(getattr(args, "forced_hidden_target_id", "") or "").strip()
    forced_hidden_action_type = str(getattr(args, "forced_hidden_action_type", "") or "").strip()

    image_size_guess = (480, 270)
    if observation_source == "image_file" and args.input_image:
        from PIL import Image

        with Image.open(args.input_image) as input_image:
            image_size_guess = input_image.size

    resolved_target_x = getattr(args, "target_x", None)
    resolved_target_y = getattr(args, "target_y", None)
    resolved_target_norm_x = getattr(args, "target_norm_x", None)
    resolved_target_norm_y = getattr(args, "target_norm_y", None)
    if (
        task_points is not None
        and task_points.target is not None
        and str(visibility_state).strip().lower() == "visible"
        and not use_object_memory
        and resolved_target_x is None
        and resolved_target_y is None
        and resolved_target_norm_x is None
        and resolved_target_norm_y is None
    ):
        resolved_target_x = task_points.target.x
        resolved_target_y = task_points.target.y
        resolved_target_norm_x = task_points.target.norm_x
        resolved_target_norm_y = task_points.target.norm_y

    target_observation, memory_text, object_memory_used = resolve_target_observation(
        task_instruction=task_instruction,
        camera_role=args.camera_role,
        image_size=image_size_guess,
        target_x=resolved_target_x,
        target_y=resolved_target_y,
        target_norm_x=resolved_target_norm_x,
        target_norm_y=resolved_target_norm_y,
        visibility_state=visibility_state,
        occluder_type=occluder_type,
        use_object_memory=use_object_memory,
        object_memory_path=object_memory_path,
        memory_presentation=memory_presentation,
    )

    capture_start = time.perf_counter()
    if camera_unavailable and observation_source == "camera":
        if getattr(args, "input_image", "").strip():
            observation_source = "image_file"
            print("Warning: camera-unavailable=true, using --input-image instead of opening a camera backend.")
        else:
            raise ValueError(
                "camera-unavailable=true prevents camera capture. Use --observation-source image_file, "
                "--input-image, or a higher-level synthetic fallback."
            )
    if observation_source == "camera":
        robot = getattr(executor, "robot", None)
        camera = build_camera(args.camera_backend, camera_index, args.camera_role, robot=robot)
        prepared = prepare_camera_observation(
            camera=camera,
            output_dir=out_dir,
            demo_id=demo_id,
            selection_mode=args.selection_mode,
            condition=args.condition,
            memory_records=memory_records,
            route_start_norm=route_start_norm,
            target_observation=target_observation,
            memory_presentation=memory_presentation,
            memory_marker_type=memory_marker_type,
            candidate_goal_mode=candidate_goal_mode,
        )
    elif observation_source == "image_file":
        prepared = prepare_image_file_observation(
            input_image=args.input_image,
            output_dir=out_dir,
            demo_id=demo_id,
            selection_mode=args.selection_mode,
            condition=args.condition,
            memory_records=memory_records,
            route_start_norm=route_start_norm,
            target_observation=target_observation,
            memory_presentation=memory_presentation,
            memory_marker_type=memory_marker_type,
            candidate_goal_mode=candidate_goal_mode,
        )
    else:
        prepared = _prepare_grid_observation(
            scenario=scenario,
            output_dir=out_dir,
            condition=args.condition,
            route_start_norm=route_start_norm,
        )
    capture_latency = time.perf_counter() - capture_start

    raw_image_path = prepared.raw_image_path
    annotated_image_path = prepared.annotated_image_path
    route_candidates = prepared.route_candidates
    route_scores = prepared.route_scores
    annotation_types = prepared.annotation_types
    robot = getattr(executor, "robot", None)
    robot_calibration_info = _collect_robot_calibration_info(args, executor=executor, robot=robot)
    robot_calibration_loaded = bool(robot_calibration_info["calibration_loaded"])
    if parse_bool_arg(getattr(args, "print_calibration_info", "false")):
        print(json.dumps({"robot_calibration_info": robot_calibration_info}, ensure_ascii=False, indent=2))

    if target_observation is not None and target_observation.x is None and target_observation.norm_x is not None:
        from PIL import Image

        with Image.open(raw_image_path) as observed_image:
            width, height = observed_image.size
        target_observation = TargetObservation(
            target_object=target_observation.target_object,
            x=int(round(target_observation.norm_x * width)),
            y=int(round(target_observation.norm_y * height)),
            norm_x=target_observation.norm_x,
            norm_y=target_observation.norm_y,
            source=target_observation.source,
            visible=target_observation.visible,
            visibility_state=target_observation.visibility_state,
            occluder_type=target_observation.occluder_type,
            confidence=target_observation.confidence,
            object_memory_id=target_observation.object_memory_id,
        )

    if update_object_memory and target_observation is not None and target_observation.visible:
        append_object_memory(
            object_memory_path,
            ObjectMemoryRecord(
                memory_id=f"{demo_id}_{target_object}",
                object_name=target_object,
                last_seen_x=target_observation.x,
                last_seen_y=target_observation.y,
                last_seen_norm_x=target_observation.norm_x,
                last_seen_norm_y=target_observation.norm_y,
                camera_role=args.camera_role,
                visibility_state=target_observation.visibility_state,
                occluder_type=occluder_type if occluder_type != "unknown" else None,
                confidence=object_memory_confidence,
                source="manual",
                source_image=raw_image_path,
                source_episode=demo_id,
                note=object_memory_note or None,
            ),
        )

    route_candidates_json = route_candidates_to_json(route_candidates or build_macro_route_candidates())
    prompt_text = ""
    prompt_path = ""
    response_path = ""
    vlm_output = ""
    raw_response = ""
    selected_route_id = ""
    selected_route_name = ""
    route_selection_valid = False
    selected_route_actions: list[str] = []
    selected_target_id = ""
    selected_action_type = ""
    hidden_action_valid = False
    hidden_action_parse_error = ""
    planned_execution_actions: list[str] = []
    intended_primitive_actions: list[str] = []
    intended_primitive_repeat_counts: list[int] = []
    executed_primitive_actions: list[str] = []
    executed_primitive_repeat_counts: list[int] = []
    executed_actions: list[str] = []
    safety_passed = False
    safety_block_reason = ""
    calibration_safe_rows = 0
    execution_result = ""
    error_message = ""
    motion_calibration_selected_repeat_count = 0
    hidden_action_before_image_path = ""
    hidden_action_after_image_path = ""
    hidden_action_side_by_side_path = ""
    hidden_action_diff_path = ""
    operator_confirmed = not parse_bool_arg(args.require_confirmation)
    operator_feedback_enabled = parse_bool_arg(args.ask_operator_feedback) if getattr(args, "ask_operator_feedback", None) is not None else (args.enable_robot and args.robot_backend == "lerobot")
    parsed_action = ""
    latency_vlm_sec = 0.0

    if args.selection_mode == "action" and args.forced_action:
        parsed_action = args.forced_action
        safety_passed, error_message = validate_robot_command(action=parsed_action, confidence=None, min_confidence=args.min_confidence)
        planned_execution_actions = [parsed_action]
        intended_primitive_actions = list(planned_execution_actions)
        intended_primitive_repeat_counts = [1]
    elif args.selection_mode == "route":
        candidates = route_candidates or build_macro_route_candidates()
        valid_ids = {candidate.route_id for candidate in candidates}
        if args.forced_route:
            selected_route_id = args.forced_route.strip().upper()
            route_selection_valid = selected_route_id in valid_ids
        else:
            policy = OllamaVLMActionPolicy(model=args.model, endpoint=args.ollama_endpoint, json_mode=parse_bool_arg(args.json_mode))
            prompt_text = build_vlm_route_system_prompt(
                memory_presentation=memory_presentation,
                memory_marker_type=memory_marker_type,
            ) + "\n\n" + build_vlm_route_user_prompt(
                task_instruction=task_instruction,
                condition=args.condition,
                route_candidates_json=route_candidates_json,
                target_object=target_object,
                memory_text=memory_text,
            )
            prompt_path = _write_text_artifact(out_dir / "prompts" / f"{demo_id}_prompt.txt", prompt_text)
            if not dry_run_vlm:
                vlm_start = time.perf_counter()
                decision = policy.select_action_from_image(prompt_text, annotated_image_path)
                latency_vlm_sec = time.perf_counter() - vlm_start
                vlm_output = decision.llm_output
                raw_response = decision.llm_output
                selected_route_id, route_selection_valid, _ = parse_route_output(decision.llm_output, valid_ids)
                error_message = decision.error_message
            else:
                route_selection_valid = False
                error_message = "VLM dry run skipped route selection"
            response_path = _write_text_artifact(out_dir / "responses" / f"{demo_id}_response.txt", vlm_output)
        if route_selection_valid:
            selected_route_actions = route_id_to_action_sequence(selected_route_id, candidates)
            selected_route_name = next(candidate.name for candidate in candidates if candidate.route_id == selected_route_id)
            parsed_action = selected_route_actions[0] if selected_route_actions else "stop"
            safety_passed, error_message = validate_route_action_sequence(selected_route_actions, args.max_route_actions)
            planned_execution_actions = list(selected_route_actions)
            intended_primitive_actions = list(planned_execution_actions)
            intended_primitive_repeat_counts = [1 for _ in planned_execution_actions]
            if safety_passed and require_calibration and args.enable_robot and args.robot_backend == "lerobot":
                safety_passed, error_message, calibration_safe_rows = validate_calibration_for_actions_with_count(selected_route_actions, args.calibration_csv)
        else:
            error_message = error_message or "route_id is not one of the available candidates"
    elif args.selection_mode == "hidden_object_action":
        prompt_text = build_hidden_object_action_system_prompt(
            memory_presentation=memory_presentation,
            memory_marker_type=memory_marker_type,
            prompt_ablation_mode=prompt_ablation_mode,
        ) + "\n\n" + build_hidden_object_action_user_prompt(
            task_instruction=task_instruction,
            condition=args.condition,
            target_object=target_object,
            target_visible=bool(target_observation.visible) if target_observation is not None else False,
            memory_presentation=memory_presentation,
            memory_marker_type=memory_marker_type,
            memory_text=memory_text,
            occluder_type=(target_observation.occluder_type or "") if target_observation is not None else "",
            prompt_ablation_mode=prompt_ablation_mode,
        )
        prompt_path = _write_text_artifact(out_dir / "prompts" / f"{demo_id}_prompt.txt", prompt_text)
        if forced_hidden_target_id or forced_hidden_action_type:
            selected_target_id = forced_hidden_target_id
            selected_action_type = forced_hidden_action_type
            hidden_action_valid = bool(selected_target_id and selected_action_type)
            hidden_action_parse_error = "" if hidden_action_valid else "forced hidden-object action requires both target_id and action_type"
            vlm_output = json.dumps(
                {
                    "target_id": selected_target_id,
                    "action_type": selected_action_type,
                },
                ensure_ascii=False,
            ) if hidden_action_valid else ""
            raw_response = vlm_output
            error_message = hidden_action_parse_error
        else:
            policy = OllamaVLMActionPolicy(model=args.model, endpoint=args.ollama_endpoint, json_mode=parse_bool_arg(args.json_mode))
            if not dry_run_vlm:
                vlm_start = time.perf_counter()
                decision = policy.select_action_from_image(prompt_text, annotated_image_path)
                latency_vlm_sec = time.perf_counter() - vlm_start
                vlm_output = decision.llm_output
                raw_response = decision.llm_output
                (
                    selected_target_id,
                    selected_action_type,
                    hidden_action_valid,
                    _,
                    hidden_action_parse_error,
                ) = parse_hidden_object_action_output(decision.llm_output)
                error_message = decision.error_message or hidden_action_parse_error
            else:
                hidden_action_valid = False
                hidden_action_parse_error = "VLM dry run skipped hidden-object action selection"
                error_message = hidden_action_parse_error
        response_path = _write_text_artifact(out_dir / "responses" / f"{demo_id}_response.txt", vlm_output)
        if hidden_action_valid:
            forced_hidden_debug = bool(forced_hidden_target_id and forced_hidden_action_type)
            if forced_hidden_debug:
                safety_passed, error_message = True, ""
            else:
                safety_passed, error_message = validate_hidden_object_action_choice(
                    selected_target_id=selected_target_id,
                    selected_action_type=selected_action_type,
                    target_observation=target_observation,
                    robot_backend=args.robot_backend,
                    enable_robot=args.enable_robot,
                )
            if safety_passed:
                (
                    intended_primitive_actions,
                    planned_execution_actions,
                    safety_passed,
                    safety_block_reason,
                    calibration_safe_rows,
                ) = validate_hidden_action_execution(
                    selected_target_id=selected_target_id,
                    selected_action_type=selected_action_type,
                    execute_hidden_action=execute_hidden_action,
                    allow_remove_occluder=allow_remove_occluder,
                    allow_search_motion=allow_search_motion,
                    robot_calibration_loaded=robot_calibration_loaded or dry_run or not args.enable_robot or args.robot_backend != "lerobot",
                    require_calibration=require_calibration and args.enable_robot and args.robot_backend == "lerobot",
                    calibration_csv=args.calibration_csv,
                    max_primitive_count=max_primitive_actions,
                )
                if (
                    safety_passed
                    and forced_hidden_target_id
                    and forced_hidden_action_type
                    and execute_hidden_action
                    and not dry_run
                    and args.enable_robot
                    and args.robot_backend == "lerobot"
                    and (
                        not parse_bool_arg(args.require_confirmation)
                        or not require_calibration
                        or max_primitive_actions != 1
                    )
                ):
                    safety_passed = False
                    safety_block_reason = (
                        "forced hidden-object execution requires require_confirmation=true, "
                        "require_calibration=true, and max_primitive_actions=1"
                    )
                    error_message = safety_block_reason
                if not safety_passed and not hidden_action_parse_error:
                    error_message = safety_block_reason
                elif safety_passed:
                    intended_primitive_repeat_counts = [1 for _ in intended_primitive_actions]
                    if (
                        require_calibration
                        and args.enable_robot
                        and args.robot_backend == "lerobot"
                        and len(intended_primitive_actions) == 1
                    ):
                        safe_row = find_safe_motion_calibration_row(
                            intended_primitive_actions[0],
                            args.calibration_csv,
                            speed=args.speed,
                        )
                        if safe_row is not None:
                            motion_calibration_selected_repeat_count = int(str(safe_row.get("repeat_count", "1")).strip() or "1")
                            intended_primitive_repeat_counts = [motion_calibration_selected_repeat_count]
                            calibration_safe_rows = count_safe_motion_calibration_rows(
                                intended_primitive_actions[0],
                                args.calibration_csv,
                                speed=args.speed,
                                repeat_count=motion_calibration_selected_repeat_count,
                            )
            else:
                hidden_action_valid = False
                hidden_action_parse_error = error_message
                selected_target_id = ""
                selected_action_type = ""
        else:
            error_message = hidden_action_parse_error or error_message or "hidden-object action output is invalid"
    else:
        if args.forced_action:
            parsed_action = args.forced_action
            planned_execution_actions = [parsed_action]
            safety_passed, error_message = validate_robot_command(action=parsed_action, confidence=None, min_confidence=args.min_confidence)
            intended_primitive_actions = list(planned_execution_actions)
            intended_primitive_repeat_counts = [1]
        else:
            policy = OllamaVLMActionPolicy(model=args.model, endpoint=args.ollama_endpoint, json_mode=parse_bool_arg(args.json_mode))
            prompt_text = build_vlm_system_prompt() + "\n\n" + build_vlm_user_prompt(task_instruction=task_instruction, condition=args.condition, memory_text=memory_text)
            prompt_path = _write_text_artifact(out_dir / "prompts" / f"{demo_id}_prompt.txt", prompt_text)
            if not dry_run_vlm:
                vlm_start = time.perf_counter()
                decision = policy.select_action_from_image(prompt_text, annotated_image_path)
                latency_vlm_sec = time.perf_counter() - vlm_start
                vlm_output = decision.llm_output
                raw_response = decision.llm_output
                parsed_action = decision.parsed_action
                safety_passed, error_message = validate_robot_command(action=parsed_action, confidence=None, min_confidence=args.min_confidence)
                planned_execution_actions = [parsed_action]
                intended_primitive_actions = list(planned_execution_actions)
                intended_primitive_repeat_counts = [1]
                error_message = error_message or decision.error_message
            else:
                error_message = "VLM dry run skipped action selection"
            response_path = _write_text_artifact(out_dir / "responses" / f"{demo_id}_response.txt", vlm_output)

    if args.selection_mode == "route" and planned_execution_actions:
        print(f"Robot backend: {args.robot_backend}")
        print(f"Enable robot: {args.enable_robot}")
        print(f"Selected route: {selected_route_id}")
        print(f"Route name: {selected_route_name}")
        print(f"Action sequence: {' -> '.join(planned_execution_actions)}")
        print(f"Max route actions: {args.max_route_actions}")
        print(f"Speed: {args.speed}")
    elif args.selection_mode == "hidden_object_action" and planned_execution_actions:
        print(f"Robot backend: {args.robot_backend}")
        print(f"Enable robot: {args.enable_robot}")
        print(f"Selected target: {selected_target_id}")
        print(f"Selected hidden-object action: {selected_action_type}")
        print(f"Intended primitive actions: {' -> '.join(intended_primitive_actions) if intended_primitive_actions else '(none)'}")
        if intended_primitive_repeat_counts:
            print(f"Primitive repeat counts: {' -> '.join(str(count) for count in intended_primitive_repeat_counts)}")
        print(f"Speed: {args.speed}")
    elif planned_execution_actions:
        print(f"Robot backend: {args.robot_backend}")
        print(f"Enable robot: {args.enable_robot}")
        print(f"Forced action: {planned_execution_actions[0]}")
        print(f"Speed: {args.speed}")
        print(f"Max actions: {args.max_actions}")

    needs_confirmation = parse_bool_arg(args.require_confirmation) and safety_passed and bool(planned_execution_actions)
    if needs_confirmation:
        operator_confirmed = sys.stdin.isatty() and _read_yes_no("Execute on SO-ARM101? [y/N] ")
    if not operator_confirmed and needs_confirmation:
        safety_passed = False
        safety_block_reason = safety_block_reason or "execution was not confirmed"
        error_message = error_message or safety_block_reason

    execution_start = time.perf_counter()
    if safety_passed and operator_confirmed and planned_execution_actions:
        try:
            if args.selection_mode == "route":
                max_exec_actions = args.max_route_actions
            elif args.selection_mode == "hidden_object_action":
                max_exec_actions = max_primitive_actions
            else:
                max_exec_actions = args.max_actions
            execution_camera = None
            if args.selection_mode == "hidden_object_action":
                try:
                    execution_camera = build_camera(
                        args.camera_backend,
                        camera_index,
                        args.camera_role,
                        robot=getattr(executor, "robot", None),
                    )
                except Exception:  # noqa: BLE001
                    execution_camera = None
            if execution_camera is not None and args.selection_mode == "hidden_object_action":
                execution_dir = out_dir / "execution"
                execution_dir.mkdir(parents=True, exist_ok=True)
                hidden_action_before_image_path = str(execution_dir / f"{demo_id}_before.png")
                execution_camera.capture(hidden_action_before_image_path)
            for index, action in enumerate(planned_execution_actions[:max_exec_actions]):
                repeat_count = intended_primitive_repeat_counts[index] if index < len(intended_primitive_repeat_counts) else 1
                for _ in range(max(1, repeat_count)):
                    execution_result = executor.execute(action)
                    executed_actions.append(action)
                executed_primitive_actions.append(action)
                executed_primitive_repeat_counts.append(max(1, repeat_count))
            if execution_camera is not None and args.selection_mode == "hidden_object_action":
                execution_dir = out_dir / "execution"
                hidden_action_after_image_path = str(execution_dir / f"{demo_id}_after.png")
                hidden_action_side_by_side_path = str(execution_dir / f"{demo_id}_side_by_side.png")
                hidden_action_diff_path = str(execution_dir / f"{demo_id}_diff.png")
                execution_camera.capture(hidden_action_after_image_path)
                _create_motion_comparison_artifacts(
                    before_image_path=hidden_action_before_image_path,
                    after_image_path=hidden_action_after_image_path,
                    side_by_side_path=hidden_action_side_by_side_path,
                    diff_image_path=hidden_action_diff_path,
                    overlay_lines=[
                        f"target_id={selected_target_id}",
                        f"action_type={selected_action_type}",
                        f"primitive={'|'.join(executed_primitive_actions)}",
                        f"repeat_count={'|'.join(str(count) for count in executed_primitive_repeat_counts)}",
                    ],
                )
        except Exception as exc:  # noqa: BLE001
            safety_passed = False
            error_message = _format_robot_calibration_guidance(str(exc))
    else:
        if args.selection_mode == "hidden_object_action" and hidden_action_valid and not execute_hidden_action:
            execution_result = "log_only"
        elif args.selection_mode == "hidden_object_action" and safety_block_reason:
            execution_result = "blocked"
        elif not error_message:
            error_message = "execution skipped"
    latency_execution_sec = time.perf_counter() - execution_start

    operator_motion_visible, operator_direction_correct, operator_safe, operator_note = _read_operator_feedback(operator_feedback_enabled and bool(executed_actions))
    if not safety_passed and not safety_block_reason:
        safety_block_reason = error_message
    if args.selection_mode == "hidden_object_action" and hidden_action_valid and not execute_hidden_action:
        final_result = "log_only"
    else:
        final_result = "success" if executed_actions and (operator_safe is not False) else ("invalid_output" if not safety_passed else "skipped")
    if args.selection_mode == "route" and selected_route_id:
        append_robot_route_memory(
            memory_path,
            RobotRouteMemoryRecord(
                memory_id=demo_id,
                route_id=selected_route_id,
                route_name=selected_route_name,
                selected_route_actions=selected_route_actions,
                result=final_result,
                failure_type=error_message if final_result != "success" else "",
                operator_motion_visible=operator_motion_visible,
                operator_direction_correct=operator_direction_correct,
                operator_safe=operator_safe,
                operator_note=operator_note,
                observation_source=observation_source,
                camera_role=args.camera_role,
                created_at=datetime.now(timezone.utc).isoformat(),
            ),
        )

    row = RobotDemoCsvRow(
        timestamp=datetime.now(timezone.utc).isoformat(),
        demo_id=demo_id,
        selection_mode=args.selection_mode,
        condition=args.condition,
        task_instruction=task_instruction,
        target_object=target_object,
        target_x=target_observation.x if target_observation is not None else None,
        target_y=target_observation.y if target_observation is not None else None,
        target_norm_x=target_observation.norm_x if target_observation is not None else None,
        target_norm_y=target_observation.norm_y if target_observation is not None else None,
        target_source=target_observation.source if target_observation is not None else "default",
        target_visible=bool(target_observation.visible) if target_observation is not None else False,
        visibility_state=target_observation.visibility_state if target_observation is not None else "unknown",
        occluder_type=(target_observation.occluder_type or "") if target_observation is not None else "",
        object_memory_path=object_memory_path,
        object_memory_used=object_memory_used,
        object_memory_id=target_observation.object_memory_id if target_observation is not None else "",
        object_memory_confidence=target_observation.confidence if target_observation is not None and target_observation.source == "object_memory" else None,
        memory_presentation=memory_presentation,
        memory_marker_type=memory_marker_type,
        prompt_ablation_mode=prompt_ablation_mode,
        candidate_goal_mode=candidate_goal_mode,
        memory_text=memory_text,
        route_start_x=prepared.route_start_x,
        route_start_y=prepared.route_start_y,
        route_start_norm_x=prepared.route_start_norm_x,
        route_start_norm_y=prepared.route_start_norm_y,
        model_name=args.model,
        robot_backend=args.robot_backend,
        robot_port=str(getattr(args, "robot_port", "") or ""),
        robot_id=robot_calibration_info["robot_id"],
        robot_calibration_loaded=robot_calibration_loaded,
        robot_calibration_dir=robot_calibration_info["robot_calibration_dir"],
        camera_backend=args.camera_backend,
        camera_index=camera_index,
        camera_role=args.camera_role,
        observation_source=observation_source,
        enable_robot=args.enable_robot,
        connected=bool(getattr(getattr(executor, "robot", None), "is_connected", False)),
        dry_run=dry_run,
        speed=args.speed,
        forced_action=args.forced_action or "",
        forced_route=args.forced_route or "",
        raw_image_path=raw_image_path,
        annotated_image_path=annotated_image_path,
        prompt_path=prompt_path,
        response_path=response_path,
        prompt_text=prompt_text,
        vlm_output=vlm_output,
        raw_response=raw_response,
        dry_run_vlm=dry_run_vlm,
        selected_route_id=selected_route_id,
        selected_route_name=selected_route_name,
        route_selection_valid=route_selection_valid,
        selected_route_actions="|".join(selected_route_actions),
        selected_target_id=selected_target_id,
        selected_action_type=selected_action_type,
        hidden_action_valid=hidden_action_valid,
        hidden_action_parse_error=hidden_action_parse_error,
        execute_hidden_action=execute_hidden_action,
        intended_primitive_actions="|".join(intended_primitive_actions),
        intended_primitive_repeat_count="|".join(str(count) for count in intended_primitive_repeat_counts),
        executed_primitive_actions="|".join(executed_primitive_actions),
        executed_primitive_repeat_count="|".join(str(count) for count in executed_primitive_repeat_counts),
        executed_actions="|".join(executed_actions),
        max_actions=args.max_actions,
        max_route_actions=args.max_route_actions,
        max_primitive_actions=max_primitive_actions,
        require_confirmation=parse_bool_arg(args.require_confirmation),
        operator_confirmed=operator_confirmed,
        safety_passed=safety_passed,
        safety_block_reason=safety_block_reason,
        execution_result=execution_result,
        calibration_csv=str(getattr(args, "calibration_csv", "") or ""),
        calibration_required=require_calibration,
        calibration_safe_rows=calibration_safe_rows,
        motion_calibration_csv=str(getattr(args, "calibration_csv", "") or ""),
        motion_calibration_required=require_calibration,
        motion_calibration_safe_rows=calibration_safe_rows,
        motion_calibration_selected_repeat_count=motion_calibration_selected_repeat_count,
        hidden_action_before_image_path=hidden_action_before_image_path,
        hidden_action_after_image_path=hidden_action_after_image_path,
        hidden_action_side_by_side_path=hidden_action_side_by_side_path,
        hidden_action_diff_path=hidden_action_diff_path,
        operator_motion_visible=_bool_or_blank(operator_motion_visible),
        operator_direction_correct=_bool_or_blank(operator_direction_correct),
        operator_safe=_bool_or_blank(operator_safe),
        operator_note=operator_note,
        annotation_types="|".join(annotation_types),
        latency_capture_sec=capture_latency,
        latency_image_annotation_sec=0.0,
        latency_vlm_sec=latency_vlm_sec,
        latency_execution_sec=latency_execution_sec,
        error_message=error_message,
    )
    csv_path = out_dir / "robot_vlm_demo.csv"
    save_csv(csv_path, [row.to_row()])
    return csv_path


def main_scan_cameras(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan available camera indices and save preview images.")
    parser.add_argument("--max-index", type=int, default=10)
    parser.add_argument("--save-preview", default="true")
    parser.add_argument("--out-dir", type=Path, default=Path("results/camera_scan"))
    args = parser.parse_args(argv)
    scan_cameras(args.max_index, parse_bool_arg(args.save_preview), args.out_dir)
    return 0


def main_capture_task_scene(argv: list[str] | None = None) -> int:
    parser = build_capture_task_scene_parser()
    capture_task_scene(parser.parse_args(argv))
    return 0


def build_capture_task_scene_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture and save a real task-scene image from a selected camera.")
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--camera-role", choices=CAMERA_ROLES, default="overhead")
    parser.add_argument("--camera-config", default="results/camera_config.json")
    parser.add_argument("--camera-profile", default=None)
    parser.add_argument("--camera-profiles-path", default="configs/so101_lab/vlm_primitive/camera_profiles.json")
    parser.add_argument("--geometry-camera", default="top")
    parser.add_argument("--stream-url", default=None)
    parser.add_argument("--image-path", default=None)
    parser.add_argument("--scene-name", required=True)
    parser.add_argument("--task-instruction", default=DEFAULT_TASK_INSTRUCTION)
    parser.add_argument("--out-dir", type=Path, default=Path("results/task_scenes"))
    parser.add_argument("--save-immediately", default="false")
    parser.add_argument("--headless", default="false")
    return parser


def main_select_task_points(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select route start, target, and occluder candidate points on a task-scene image.")
    parser.add_argument("--input-image", required=True)
    parser.add_argument("--camera-role", choices=CAMERA_ROLES, default="overhead")
    parser.add_argument("--task-instruction", default=DEFAULT_TASK_INSTRUCTION)
    parser.add_argument("--out", required=True)
    parser.add_argument("--route-start-x", type=int, default=None)
    parser.add_argument("--route-start-y", type=int, default=None)
    parser.add_argument("--target-x", type=int, default=None)
    parser.add_argument("--target-y", type=int, default=None)
    parser.add_argument("--obstacle-point", action="append", default=[])
    select_task_points(parser.parse_args(argv))
    return 0


def main_label_cameras(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assign semantic roles to scanned camera indices and save a camera config.")
    parser.add_argument("--scan-csv", type=Path, required=True)
    parser.add_argument("--camera-role-map", default="")
    parser.add_argument("--out", type=Path, default=Path("results/camera_scan/camera_roles.csv"))
    parser.add_argument("--config-out", type=Path, default=Path("results/camera_config.json"))
    args = parser.parse_args(argv)
    label_cameras(args.scan_csv, parse_camera_role_map(args.camera_role_map), args.out, args.config_out)
    return 0


def main_adjust_camera_position(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show a live camera feed with grid/center overlays for camera alignment.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-role", choices=CAMERA_ROLES, default="unknown")
    parser.add_argument("--show-grid", default="true")
    parser.add_argument("--show-center", default="true")
    parser.add_argument("--grid-rows", type=int, default=5)
    parser.add_argument("--grid-cols", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("results/camera_adjustment"))
    args = parser.parse_args(argv)
    return adjust_camera_position(args)


def main_inspect_robot_wiring(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the current SO-ARM101 wiring and action/observation interface without moving the robot.")
    parser.add_argument("--robot-backend", choices=("dryrun", "lerobot"), default="dryrun")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--robot-port", default=None)
    parser.add_argument("--robot-id", default="so101_route_demo")
    parser.add_argument("--robot-type", default="so101_follower")
    parser.add_argument("--robot-calibration-dir", default="")
    parser.add_argument("--calibrate-on-connect", default="false")
    parser.add_argument("--print-calibration-info", default="false")
    parser.add_argument("--speed", default="low")
    parser.add_argument("--read-observation", default="true")
    parser.add_argument("--print-action-template", default="true")
    args = parser.parse_args(argv)
    inspect_robot_wiring(args)
    return 0


def main_robot_vlm_demo(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the route-selection robot VLM demo on grid or real camera observations.")
    parser.add_argument("--model", default="qwen2.5vl")
    parser.add_argument("--task-instruction", default=DEFAULT_TASK_INSTRUCTION)
    parser.add_argument("--condition", choices=("raw_image", "route_candidates", "memory_guided_route_candidates"), default="memory_guided_route_candidates")
    parser.add_argument("--selection-mode", choices=("action", "route", "hidden_object_action"), default="route")
    parser.add_argument("--robot-backend", choices=("dryrun", "lerobot"), default="dryrun")
    parser.add_argument("--camera-backend", choices=("dummy", "opencv", "lerobot"), default="dummy")
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--camera-role", choices=CAMERA_ROLES, default="unknown")
    parser.add_argument("--camera-config", default="results/camera_config.json")
    parser.add_argument("--observation-source", choices=("camera", "grid", "image_file"), default="camera")
    parser.add_argument("--input-image", default="")
    parser.add_argument("--task-points-config", default="")
    parser.add_argument("--target-x", type=int, default=None)
    parser.add_argument("--target-y", type=int, default=None)
    parser.add_argument("--target-norm-x", type=float, default=None)
    parser.add_argument("--target-norm-y", type=float, default=None)
    parser.add_argument("--route-start-norm-x", type=float, default=0.50)
    parser.add_argument("--route-start-norm-y", type=float, default=0.88)
    parser.add_argument("--memory-presentation", choices=("none", "text", "visual"), default="none")
    parser.add_argument("--memory-marker-type", choices=("point", "uncertainty", "occlusion"), default="point")
    parser.add_argument("--prompt-ablation-mode", choices=("verbose", "minimal", "schema_only"), default="verbose")
    parser.add_argument("--candidate-goal-mode", choices=("fixed", "memory_target"), default="memory_target")
    parser.add_argument("--use-object-memory", default="false")
    parser.add_argument("--update-object-memory", default="false")
    parser.add_argument("--dry-run-vlm", default="false")
    parser.add_argument("--camera-unavailable", default="false")
    parser.add_argument("--object-memory-path", default="results/object_memory.jsonl")
    parser.add_argument("--object-memory-confidence", type=float, default=1.0)
    parser.add_argument("--object-memory-note", default="")
    parser.add_argument("--visibility-state", choices=("visible", "occluded", "unknown"), default="visible")
    parser.add_argument("--occluder-type", default="unknown")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--robot-port", default=None)
    parser.add_argument("--robot-id", default="so101_route_demo")
    parser.add_argument("--robot-type", default="so101_follower")
    parser.add_argument("--robot-calibration-dir", default="")
    parser.add_argument("--calibrate-on-connect", default="false")
    parser.add_argument("--speed", default="low")
    parser.add_argument("--max-actions", type=int, default=1)
    parser.add_argument("--max-route-actions", type=int, default=5)
    parser.add_argument("--max-primitive-actions", type=int, default=3)
    parser.add_argument("--forced-action", default="")
    parser.add_argument("--forced-route", default="")
    parser.add_argument("--forced-hidden-target-id", default="")
    parser.add_argument("--forced-hidden-action-type", default="")
    parser.add_argument("--execute-hidden-action", default="false")
    parser.add_argument("--allow-remove-occluder", default="false")
    parser.add_argument("--allow-search-motion", default="false")
    parser.add_argument("--print-calibration-info", default="false")
    parser.add_argument("--require-confirmation", default="false")
    parser.add_argument("--require-calibration", default="false")
    parser.add_argument("--calibration-csv", default="results/robot_motion_calibration.csv")
    parser.add_argument("--ask-operator-feedback", default=None)
    parser.add_argument("--scenario", choices=tuple(DEFAULT_SCENARIOS.keys()), default="memory_detour_5x5")
    parser.add_argument("--ollama-endpoint", default="http://localhost:11434/api/chat")
    parser.add_argument("--json-mode", default="true")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, default=Path("results/robot_vlm_demo"))
    args = parser.parse_args(argv)
    if args.ask_operator_feedback is None:
        args.ask_operator_feedback = "true" if args.enable_robot and args.robot_backend == "lerobot" else "false"
    run_robot_vlm_demo(args)
    return 0


def main_test_robot_connection(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check dry-run or hardware robot executor availability.")
    parser.add_argument("--robot-backend", choices=("dryrun", "lerobot"), default="dryrun")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--robot-port", default=None)
    parser.add_argument("--robot-id", default="so101_route_demo")
    parser.add_argument("--robot-type", default="so101_follower")
    parser.add_argument("--robot-calibration-dir", default="")
    parser.add_argument("--calibrate-on-connect", default="false")
    parser.add_argument("--print-calibration-info", default="false")
    parser.add_argument("--speed", default="low")
    args = parser.parse_args(argv)
    print(run_robot_connection_check(args))
    return 0


def main_calibrate_robot_motions(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exercise fixed motion primitives with before/after camera capture.")
    parser.add_argument("--robot-backend", choices=("dryrun", "lerobot"), default="dryrun")
    parser.add_argument("--camera-backend", choices=("dummy", "opencv", "lerobot"), default="dummy")
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--camera-role", choices=CAMERA_ROLES, default="unknown")
    parser.add_argument("--camera-config", default="results/camera_config.json")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--robot-port", default=None)
    parser.add_argument("--robot-id", default="so101_route_demo")
    parser.add_argument("--robot-type", default="so101_follower")
    parser.add_argument("--robot-calibration-dir", default="")
    parser.add_argument("--calibrate-on-connect", default="false")
    parser.add_argument("--print-calibration-info", default="false")
    parser.add_argument("--speed", default="low")
    parser.add_argument("--actions", nargs="+", default=["left", "right", "forward", "stop"])
    parser.add_argument("--repeat-counts", nargs="+", type=int, default=[1])
    parser.add_argument("--out", default="results/robot_motion_calibration.csv")
    args = parser.parse_args(argv)
    run_robot_motion_calibration(args)
    return 0
