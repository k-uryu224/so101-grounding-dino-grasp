from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from lerobot.research.grounding_dino_detector import (
    detect_grounding_dino_objects,
    resolve_grounding_dino_device,
)
from lerobot.research.robot_real import capture_task_scene, load_camera_profiles, resolve_camera_index
from lerobot.research.robot_motion import build_stop_action_template, stop_motion
from lerobot.research.robot_runtime import LeRobotSOARMExecutor
from lerobot.research.so101_target_condition import TARGET_NAMES
from lerobot.research.so101_vlm_grounded_dry_run import (
    infer_instruction_target_match,
    normalize_grounded_target_name,
    run_so101_vlm_grounded_dry_run,
)
from lerobot.research.so101_vlm_scene_observer import (
    ensure_wrist_motor_block_observation_fields,
    resolve_vlm_endpoint,
    resolve_vlm_model,
    run_vlm_candidate_selector_with_mock,
    run_vlm_candidate_selector_with_ollama,
    run_vlm_scene_observer_with_mock,
    run_vlm_scene_observer_with_ollama,
)
from lerobot.research.vlm_client import OllamaVLMClient
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOG_DIR = REPO_ROOT / "results" / "so101_lab" / "vlm_primitive_reach"
DEFAULT_PRIMITIVE_RECORD_LOG_DIR = REPO_ROOT / "results" / "so101_lab" / "vlm_primitive_recordings"
DEFAULT_PRIMITIVE_PRESET_PATH = REPO_ROOT / "configs" / "so101_lab" / "vlm_primitive" / "primitive_motor_presets.json"
DEFAULT_LEADER_PRIMITIVE_PATH = REPO_ROOT / "configs" / "so101_lab" / "vlm_primitive" / "leader_recorded_primitives.json"
DEFAULT_TARGET_PROFILES_PATH = REPO_ROOT / "configs" / "so101_lab" / "vlm_primitive" / "target_profiles.json"
DEFAULT_CAMERA_PROFILES_PATH = REPO_ROOT / "configs" / "so101_lab" / "vlm_primitive" / "camera_profiles.json"
ALLOWED_PRIMITIVE_MOTORS = {
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
}
STOP_LIKE_PRIMITIVES = {
    "reobserve_or_stop",
    "stop_low_confidence",
    "stop_instruction_target_mismatch",
    "stop",
}
REACH_ALLOWED_MOTORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
)
REACH_EXCLUDED_MOTORS = (
    "gripper",
    "wrist_flex",
    "wrist_roll",
)
DEFAULT_PREGRASP_Y_ALIGN_THRESHOLD_PX = 80
DEFAULT_PREGRASP_X_ALIGN_THRESHOLD_PX = 60
DEFAULT_PREGRASP_OVERLAP_MARGIN_PX = 80
DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX = 80
DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX = 260
DEFAULT_STOP_DX_THRESHOLD_PX = DEFAULT_PREGRASP_X_ALIGN_THRESHOLD_PX
DEFAULT_STOP_DY_THRESHOLD_PX = DEFAULT_PREGRASP_Y_ALIGN_THRESHOLD_PX
DEFAULT_TARGET_PROFILE_NAME = "blue_whiteboard_pen"
DEFAULT_VLM_SELECTION_FREQUENCY = "every_step"
DEFAULT_TARGET_GROUNDING_MODE = "profile_cv"
DEFAULT_VLM_GRID_ANCHOR_ROWS = 6
DEFAULT_VLM_GRID_ANCHOR_COLS = 8
DEFAULT_VLM_GRID_ANCHOR_MIN_CONFIDENCE = 0.5
DEFAULT_VLM_CANDIDATE_ANCHOR_MIN_CONFIDENCE = 0.5
DEFAULT_VLM_CANDIDATE_ANCHOR_TARGET_SEARCH_ROI = [120, 70, 360, 380]
DEFAULT_VLM_CANDIDATE_ANCHOR_IMAGE_MODE = "full_scene_candidates"
DEFAULT_VLM_CANDIDATE_ANCHOR_MAX_CANDIDATES = 10
DEFAULT_GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DEFAULT_GROUNDING_DINO_BOX_THRESHOLD = 0.25
DEFAULT_GROUNDING_DINO_TEXT_THRESHOLD = 0.20
DEFAULT_GROUNDING_DINO_DEVICE = "auto"
DEFAULT_GROUNDING_DINO_MAX_AREA_RATIO = 0.08
DEFAULT_GROUNDING_DINO_MIN_AREA_RATIO = 0.0001
DEFAULT_GROUNDING_DINO_EDGE_MARGIN_PX = 3
DEFAULT_GROUNDING_DINO_MAX_DETECTIONS = 5
DEFAULT_VLM_FINE_GRID_ROWS = 4
DEFAULT_VLM_FINE_GRID_COLS = 4
DEFAULT_VLM_FINE_GRID_EXPAND_SCALE = 1.8
DEFAULT_VLM_FINE_ANCHOR_MIN_CONFIDENCE = 0.4
DEFAULT_VLM_GRID_LABEL_STYLE = "margin"
DEFAULT_MARKER_LOST_REACQUIRE_STEPS = 2
DEFAULT_MARKER_JUMP_THRESHOLD_PX = 250.0
DEFAULT_TRACKING_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_POST_STOP_GRASP_MIN_ABS_DELTA = 0.05
DEFAULT_POST_STOP_GRASP_PRIMITIVES = (
    "grasp_open_v1,grasp_lower_stage1_v1,grasp_lower_stage2_v1,grasp_lower_stage3_v1,grasp_close_v1"
)
SIDE_GAP_FROZEN_NOTE = (
    "side_gap is frozen experimental functionality. It remains in the repository for explicit opt-in reuse "
    "and debugging only, because side-camera lowering was unstable on real hardware."
)
FUTURE_MAINLINE_GRASP_POLICIES = ("mechanical_grasp", "fixed_mechanical_grasp")
SAFETY_GATE_ALLOWED_TARGET_NAMES = {*(name for name in TARGET_NAMES), "blue_marked_sponge", "blue marked sponge"}


def _load_target_profiles_catalog(path: str | Path | None = None) -> dict[str, Any]:
    payload = _read_json_file(path or DEFAULT_TARGET_PROFILES_PATH)
    profiles = payload.get("profiles") if isinstance(payload.get("profiles"), dict) else {}
    default_name = str(payload.get("default_target_profile") or DEFAULT_TARGET_PROFILE_NAME)
    return {"default_target_profile": default_name, "profiles": profiles}


def _is_auto_target_profile_name(profile_name: str | None) -> bool:
    return str(profile_name or "").strip().lower() == "auto"


def _normalize_target_profile(profile: dict[str, Any] | None, *, resolved_name: str) -> dict[str, Any]:
    normalized = dict(profile or {})
    lock_roi = normalized.get("lock_roi") if isinstance(normalized.get("lock_roi"), dict) else {}
    normalized.setdefault("profile_name", resolved_name)
    normalized.setdefault("target_label", "target object")
    normalized.setdefault("color_hint", "blue")
    normalized.setdefault("shape_mode", "elongated")
    normalized.setdefault("use_blue_support", True)
    normalized.setdefault("min_area_px", 200)
    normalized.setdefault("max_area_px", 8000)
    normalized.setdefault("min_aspect_ratio", 1.75)
    normalized.setdefault("max_aspect_ratio", 12.0)
    normalized["lock_roi"] = {
        "x_min_ratio": float(lock_roi.get("x_min_ratio", 0.20)),
        "x_max_ratio": float(lock_roi.get("x_max_ratio", 0.80)),
        "y_min_ratio": float(lock_roi.get("y_min_ratio", 0.15)),
        "y_max_ratio": float(lock_roi.get("y_max_ratio", 0.85)),
    }
    normalized.setdefault("overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX)
    normalized.setdefault("overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX)
    normalized.setdefault("overlap_margin_x_ratio", None)
    normalized.setdefault("overlap_margin_y_ratio", None)
    normalized.setdefault("stop_dx_threshold_px", DEFAULT_STOP_DX_THRESHOLD_PX)
    normalized.setdefault("stop_dy_threshold_px", DEFAULT_STOP_DY_THRESHOLD_PX)
    normalized.setdefault("stop_dx_threshold_ratio", None)
    normalized.setdefault("stop_dy_threshold_ratio", None)
    image_center = normalized.get("image_center_px") if isinstance(normalized.get("image_center_px"), dict) else {}
    normalized["image_center_px"] = {
        "x": image_center.get("x"),
        "y": image_center.get("y"),
    }
    radial_correction = (
        normalized.get("radial_grasp_target_correction")
        if isinstance(normalized.get("radial_grasp_target_correction"), dict)
        else {}
    )
    normalized["radial_grasp_target_correction"] = {
        "enabled": bool(radial_correction.get("enabled", False)),
        "direction": str(radial_correction.get("direction", "toward_image_center") or "toward_image_center"),
        "radius_points": list(radial_correction.get("radius_points", [])),
        "max_offset_px": float(radial_correction.get("max_offset_px", 0.0) or 0.0),
    }
    bbox_shrink = (
        normalized.get("target_bbox_shrink_for_grasp")
        if isinstance(normalized.get("target_bbox_shrink_for_grasp"), dict)
        else {}
    )
    normalized["target_bbox_shrink_for_grasp"] = {
        "enabled": bool(bbox_shrink.get("enabled", False)),
        "scale_x": float(bbox_shrink.get("scale_x", 1.0) or 1.0),
        "scale_y": float(bbox_shrink.get("scale_y", 1.0) or 1.0),
        "anchor": str(bbox_shrink.get("anchor", "center") or "center"),
    }
    return normalized


def _resolve_target_profile(
    profile_name: str | None,
    *,
    config_path: str | Path | None = None,
    profile_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if profile_override is not None:
        resolved_name = str(profile_override.get("profile_name") or profile_name or DEFAULT_TARGET_PROFILE_NAME)
        return _normalize_target_profile(profile_override, resolved_name=resolved_name)
    catalog = _load_target_profiles_catalog(config_path)
    profiles = catalog.get("profiles", {})
    resolved_name = str(profile_name or catalog.get("default_target_profile") or DEFAULT_TARGET_PROFILE_NAME)
    profile = dict(profiles.get(resolved_name) or profiles.get(DEFAULT_TARGET_PROFILE_NAME) or {})
    return _normalize_target_profile(profile, resolved_name=resolved_name)


def _read_image_metrics(image_path: Path) -> dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    mean_brightness = round(float(np.asarray(image, dtype=np.float32).mean()), 3)
    return {
        "frame_width": int(width),
        "frame_height": int(height),
        "mean_brightness": mean_brightness,
    }


def _build_auto_target_bootstrap_profile(
    *,
    target_name: str | None,
    image_width: int | None = None,
    image_height: int | None = None,
) -> dict[str, Any]:
    center_x = int(round(float(image_width or 640) / 2.0))
    center_y = int(round(float(image_height or 480) / 2.0))
    return _normalize_target_profile(
        {
            "profile_name": "auto_bootstrap",
            "target_label": str(target_name or "target object"),
            "color_hint": "unknown",
            "shape_mode": "blob_or_rect",
            "use_blue_support": False,
            "min_area_px": 40,
            "max_area_px": 50000,
            "min_aspect_ratio": 0.2,
            "max_aspect_ratio": 20.0,
            "image_center_px": {"x": center_x, "y": center_y},
            "target_bbox_shrink_for_grasp": {
                "enabled": False,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "anchor": "center",
            },
        },
        resolved_name="auto_bootstrap",
    )


def _parse_bbox_xyxy_arg(
    value: str | list[int] | tuple[int, ...] | None,
    *,
    field_name: str,
) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 4:
            raise ValueError(f"{field_name} must have format x_min,y_min,x_max,y_max")
        return [int(float(part)) for part in parts]
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return [int(float(part)) for part in value]
    raise ValueError(f"{field_name} must be a 4-value string/list/tuple")


def _parse_excluded_regions(
    value: str | list[Any] | tuple[Any, ...] | None,
) -> list[list[int]]:
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        regions: list[list[int]] = []
        for chunk in raw.split(";"):
            parsed = _parse_bbox_xyxy_arg(chunk, field_name="excluded_regions")
            if parsed:
                regions.append(parsed)
        return regions
    if isinstance(value, (list, tuple)):
        regions: list[list[int]] = []
        for item in value:
            parsed = _parse_bbox_xyxy_arg(item, field_name="excluded_regions")
            if parsed:
                regions.append(parsed)
        return regions
    raise ValueError("excluded_regions must be a ';'-separated bbox list or a list of bboxes")


def _expand_bbox_xyxy(
    bbox_xyxy: list[int] | list[float] | None,
    *,
    image_width: int,
    image_height: int,
    scale: float,
) -> list[int] | None:
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        return None
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    half_width = max(0.5, (width * max(1.0, float(scale))) / 2.0)
    half_height = max(0.5, (height * max(1.0, float(scale))) / 2.0)
    return [
        max(0, int(round(center_x - half_width))),
        max(0, int(round(center_y - half_height))),
        min(int(image_width), int(round(center_x + half_width))),
        min(int(image_height), int(round(center_y + half_height))),
    ]


def _clip_bbox_xyxy(
    bbox_xyxy: list[int] | list[float] | None,
    *,
    image_width: int,
    image_height: int,
) -> list[int] | None:
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        return None
    x1, y1, x2, y2 = [int(round(float(value))) for value in bbox_xyxy]
    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(x1 + 1, min(image_width, x2))
    y2 = max(y1 + 1, min(image_height, y2))
    return [x1, y1, x2, y2]


def _bbox_intersection_xyxy(a: list[int] | None, b: list[int] | None) -> list[int] | None:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return None
    x1 = max(int(a[0]), int(b[0]))
    y1 = max(int(a[1]), int(b[1]))
    x2 = min(int(a[2]), int(b[2]))
    y2 = min(int(a[3]), int(b[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _bbox_area_xyxy(bbox_xyxy: list[int] | list[float] | None) -> float:
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        return 0.0
    return float(max(0.0, float(bbox_xyxy[2]) - float(bbox_xyxy[0])) * max(0.0, float(bbox_xyxy[3]) - float(bbox_xyxy[1])))


def _build_auto_target_direct_bbox_prompt(*, task_instruction: str, target_name: str | None) -> str:
    return (
        "You are localizing a single target object in a SO101 top camera image.\n"
        "Return JSON only.\n"
        "Preferred keys:\n"
        '["selected_candidate_id","target_bbox_xyxy","confidence","reason"]\n'
        f"Task instruction: {task_instruction}\n"
        f"Requested target name: {target_name or ''}\n"
        "If you can localize the target, return target_bbox_xyxy as [x1,y1,x2,y2] in original image pixel coordinates.\n"
        "If you cannot localize it reliably, return null for target_bbox_xyxy and low confidence.\n"
        "Do not invent candidate IDs unless one is explicitly shown; otherwise selected_candidate_id should be null.\n"
        'Example: {"selected_candidate_id":null,"target_bbox_xyxy":[210,150,360,280],"confidence":0.82,"reason":"The blue marked sponge occupies this region."}'
    )


def _grid_column_label(index: int) -> str:
    if index < 0:
        raise ValueError("grid column index must be non-negative")
    label = ""
    current = index
    while True:
        current, remainder = divmod(current, 26)
        label = chr(ord("A") + remainder) + label
        if current == 0:
            break
        current -= 1
    return label


def _build_vlm_grid_anchor_prompt(
    *,
    task_instruction: str,
    target_name: str | None,
    rows: int,
    cols: int,
    scoped_to_grid_roi: bool = False,
) -> str:
    scoped_instruction = (
        "The target is inside the highlighted fine-grid frame. Choose only from cells inside that framed region. "
        "Ignore red or pink distractors, the gripper, and the background outside the frame.\n"
        if scoped_to_grid_roi
        else ""
    )
    return (
        "You are grounding a target object in a top-camera image overlaid with a labeled grid.\n"
        "Return JSON only.\n"
        'Schema: {"target_name":"...","selected_cell":"D3","confidence":0.0,"reason":"...","optional_relative_position_in_cell":{"x":0.5,"y":0.5}}\n'
        f"Task instruction: {task_instruction}\n"
        f"Requested target name: {target_name or ''}\n"
        f"Grid columns are labeled A to {_grid_column_label(cols - 1)} and rows are labeled 1 to {rows}.\n"
        f"{scoped_instruction}"
        "Choose exactly one grid cell containing the requested target object.\n"
        "If the target spans multiple cells, choose the cell that best matches the graspable center of the target.\n"
        "optional_relative_position_in_cell is optional and should be normalized within the chosen cell from 0.0 to 1.0.\n"
        "If the target cannot be grounded reliably, set selected_cell to null and confidence low.\n"
    )


def _render_vlm_grid_anchor_image(
    *,
    original_image_path: str | Path,
    output_path: str | Path,
    rows: int,
    cols: int,
    label_style: str = DEFAULT_VLM_GRID_LABEL_STYLE,
    grid_roi_bbox_xyxy: list[int] | None = None,
    highlight_bbox_xyxy: list[int] | None = None,
) -> dict[str, Any]:
    label_style = str(label_style or DEFAULT_VLM_GRID_LABEL_STYLE).strip().lower()
    if label_style not in {"margin", "in_cell", "none"}:
        raise ValueError("label_style must be margin, in_cell, or none")
    image = Image.open(original_image_path).convert("RGB")
    width, height = image.size
    margin_left = 28 if label_style == "margin" else 0
    margin_top = 28 if label_style == "margin" else 0
    canvas = Image.new("RGB", (width + margin_left, height + margin_top), color=(24, 24, 24))
    canvas.paste(image, (margin_left, margin_top))
    roi_bbox = (
        [int(round(float(v))) for v in grid_roi_bbox_xyxy]
        if grid_roi_bbox_xyxy and len(grid_roi_bbox_xyxy) == 4
        else [0, 0, width, height]
    )
    roi_x1, roi_y1, roi_x2, roi_y2 = roi_bbox
    roi_x1 = max(0, min(width, roi_x1))
    roi_y1 = max(0, min(height, roi_y1))
    roi_x2 = max(roi_x1 + 1, min(width, roi_x2))
    roi_y2 = max(roi_y1 + 1, min(height, roi_y2))
    roi_width = roi_x2 - roi_x1
    roi_height = roi_y2 - roi_y1
    cell_width = float(roi_width) / float(cols)
    cell_height = float(roi_height) / float(rows)
    draw = ImageDraw.Draw(canvas)
    for col in range(cols + 1):
        x = int(round(margin_left + roi_x1 + col * cell_width))
        draw.line([(x, margin_top + roi_y1), (x, margin_top + roi_y2)], fill=(255, 255, 255), width=2)
    for row in range(rows + 1):
        y = int(round(margin_top + roi_y1 + row * cell_height))
        draw.line([(margin_left + roi_x1, y), (margin_left + roi_x2, y)], fill=(255, 255, 255), width=2)
    if label_style == "in_cell":
        for row in range(rows):
            for col in range(cols):
                label = f"{_grid_column_label(col)}{row + 1}"
                text_x = int(round(margin_left + roi_x1 + col * cell_width + 8))
                text_y = int(round(margin_top + roi_y1 + row * cell_height + 8))
                draw.rectangle((text_x - 4, text_y - 2, text_x + 36, text_y + 16), fill=(0, 0, 0))
                draw.text((text_x, text_y), label, fill=(255, 220, 0))
    elif label_style == "margin":
        for col in range(cols):
            label = _grid_column_label(col)
            text_x = int(round(margin_left + roi_x1 + col * cell_width + cell_width / 2.0 - 6))
            draw.text((text_x, 6), label, fill=(255, 220, 0))
        for row in range(rows):
            label = str(row + 1)
            text_y = int(round(margin_top + roi_y1 + row * cell_height + cell_height / 2.0 - 7))
            draw.text((8, text_y), label, fill=(255, 220, 0))
    if highlight_bbox_xyxy and len(highlight_bbox_xyxy) == 4:
        hx1, hy1, hx2, hy2 = [int(round(float(v))) for v in highlight_bbox_xyxy]
        draw.rectangle(
            (margin_left + hx1, margin_top + hy1, margin_left + hx2, margin_top + hy2),
            outline=(255, 120, 0),
            width=3,
        )
        draw.text((margin_left + hx1 + 4, max(0, margin_top + hy1 - 18)), "FINE_GRID_FRAME", fill=(255, 120, 0))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return {
        "image_width": int(width),
        "image_height": int(height),
        "cell_width": cell_width,
        "cell_height": cell_height,
        "grid_image_path": str(output_path),
        "grid_margin_left": int(margin_left),
        "grid_margin_top": int(margin_top),
        "grid_label_style": label_style,
        "grid_roi_bbox_xyxy": [roi_x1, roi_y1, roi_x2, roi_y2],
    }


def _parse_vlm_grid_anchor_response(payload: Any) -> dict[str, Any]:
    raw_text = ""
    parse_error = ""
    parsed: dict[str, Any] = {}
    if isinstance(payload, dict):
        raw_text = payload.get("message", {}).get("content", "") or payload.get("response", "") or json.dumps(payload)
    elif isinstance(payload, str):
        raw_text = payload
    if raw_text:
        try:
            parsed = json.loads(raw_text)
        except (json.JSONDecodeError, TypeError) as exc:
            parse_error = str(exc)
    elif isinstance(payload, dict):
        parsed = payload
    return {
        "raw_response": raw_text,
        "parse_error": parse_error,
        "parsed": parsed if isinstance(parsed, dict) else {},
    }


def _call_vlm_for_grid_anchor(
    *,
    prompt: str,
    image_path: str,
    target_name: str | None,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
) -> dict[str, Any]:
    if vlm_backend in {"ollama", "pasaana"}:
        config_payload = _read_json_file(vlm_config_path)
        resolved_endpoint, _ = resolve_vlm_endpoint(ollama_endpoint, config_payload)
        resolved_model, _ = resolve_vlm_model(vlm_model, config_payload)
        client = OllamaVLMClient(model=resolved_model, endpoint=resolved_endpoint, json_mode=True)
        ok, message = client.preflight_check()
        if not ok:
            return {"status": "error", "error": f"vlm_preflight_failed: {message}"}
        return {"status": "success", "payload": client.chat(prompt, [image_path])}
    return {
        "status": "success",
        "payload": {
            "message": {
                "content": json.dumps(
                    {
                        "target_name": target_name or "",
                        "selected_cell": "D3",
                        "confidence": 0.99,
                        "reason": "Mock grounding selected the center-ish grid cell.",
                        "optional_relative_position_in_cell": {"x": 0.5, "y": 0.5},
                    },
                    ensure_ascii=False,
                )
            }
        },
    }


def _crop_image_to_bbox(
    *,
    image_path: str | Path,
    bbox_xyxy: list[int] | None,
    output_path: str | Path,
) -> dict[str, Any]:
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy is required to crop image")
    image = Image.open(image_path).convert("RGB")
    x1, y1, x2, y2 = [int(round(float(value))) for value in bbox_xyxy]
    crop = image.crop((x1, y1, x2, y2))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(output_path)
    return {
        "crop_path": str(output_path),
        "crop_bbox_xyxy": [x1, y1, x2, y2],
        "crop_width": int(crop.size[0]),
        "crop_height": int(crop.size[1]),
    }


def _grid_cell_to_anchor(
    *,
    selected_cell: str | None,
    rows: int,
    cols: int,
    image_width: int,
    image_height: int,
    relative_position_in_cell: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_cell = str(selected_cell or "").strip().upper()
    if not raw_cell:
        return {"valid": False, "error": "selected_cell_missing"}
    index = 0
    while index < len(raw_cell) and raw_cell[index].isalpha():
        index += 1
    column_label = raw_cell[:index]
    row_label = raw_cell[index:]
    if not column_label or not row_label.isdigit():
        return {"valid": False, "error": "selected_cell_invalid"}
    col_index = 0
    for char in column_label:
        if not ("A" <= char <= "Z"):
            return {"valid": False, "error": "selected_cell_invalid"}
        col_index = col_index * 26 + (ord(char) - ord("A") + 1)
    col_index -= 1
    row_index = int(row_label) - 1
    if col_index < 0 or col_index >= cols or row_index < 0 or row_index >= rows:
        return {"valid": False, "error": "selected_cell_out_of_range"}
    cell_width = float(image_width) / float(cols)
    cell_height = float(image_height) / float(rows)
    x1 = int(round(col_index * cell_width))
    y1 = int(round(row_index * cell_height))
    x2 = int(round((col_index + 1) * cell_width))
    y2 = int(round((row_index + 1) * cell_height))
    rel = relative_position_in_cell if isinstance(relative_position_in_cell, dict) else {}
    rel_x = float(rel.get("x", 0.5) if rel.get("x") is not None else 0.5)
    rel_y = float(rel.get("y", 0.5) if rel.get("y") is not None else 0.5)
    rel_x = min(1.0, max(0.0, rel_x))
    rel_y = min(1.0, max(0.0, rel_y))
    center_x = float(x1) + (float(x2 - x1) * rel_x)
    center_y = float(y1) + (float(y2 - y1) * rel_y)
    if center_x < 0 or center_x > image_width or center_y < 0 or center_y > image_height:
        return {"valid": False, "error": "anchor_out_of_bounds"}
    return {
        "valid": True,
        "cell_bbox_xyxy": [x1, y1, x2, y2],
        "anchor_center_xy": [center_x, center_y],
        "selected_cell": raw_cell,
    }


def _run_vlm_grid_anchor_grounding(
    *,
    instruction: str,
    target_name: str | None,
    capture_dir: Path,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    rows: int,
    cols: int,
    min_confidence: float,
    label_style: str = DEFAULT_VLM_GRID_LABEL_STYLE,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "target_grounding_mode": "vlm_grid_anchor",
        "vlm_grid_anchor_valid": False,
        "vlm_grid_anchor_cell": None,
        "vlm_grid_anchor_confidence": 0.0,
        "vlm_grid_anchor_reason": "",
        "vlm_grid_anchor_center_xy": None,
        "vlm_grid_anchor_bbox_xyxy": None,
        "vlm_grid_anchor_debug_image_path": None,
        "vlm_grid_anchor_raw_response": "",
        "vlm_grid_anchor_parse_error": "",
        "target_grounding_failed": None,
        "capture_summary": {},
    }
    try:
        capture_results, camera_warnings = _capture_multiview_frames(
            instruction=instruction,
            capture_dir=capture_dir,
            base_scene_name="vlm_grid_anchor",
            camera_role=camera_role,
            camera_config=camera_config,
            camera_index=camera_index,
            camera_profile=camera_profile,
            camera_profiles_path=camera_profiles_path,
            geometry_camera=geometry_camera,
        )
    except Exception as exc:  # noqa: BLE001
        result["target_grounding_failed"] = f"capture_failed: {exc}"
        return result
    capture_summary = _build_multiview_summary_fields(capture_results)
    capture_summary["camera_warnings"] = camera_warnings
    result["capture_summary"] = capture_summary
    image_path = str(capture_summary.get("original_image_path", "") or "")
    if not image_path:
        result["target_grounding_failed"] = "top_frame_missing"
        return result
    grid_debug_path = capture_dir / "vlm_grid_anchor_debug.png"
    grid_render = _render_vlm_grid_anchor_image(
        original_image_path=image_path,
        output_path=grid_debug_path,
        rows=rows,
        cols=cols,
        label_style=label_style,
    )
    result["vlm_grid_anchor_debug_image_path"] = str(grid_debug_path)
    prompt = _build_vlm_grid_anchor_prompt(
        task_instruction=instruction,
        target_name=target_name,
        rows=rows,
        cols=cols,
    )
    vlm_call = _call_vlm_for_grid_anchor(
        prompt=prompt,
        image_path=str(grid_debug_path),
        target_name=target_name,
        vlm_backend=vlm_backend,
        vlm_config_path=vlm_config_path,
        ollama_endpoint=ollama_endpoint,
        vlm_model=vlm_model,
    )
    if vlm_call.get("status") != "success":
        result["target_grounding_failed"] = str(vlm_call.get("error") or "vlm_call_failed")
        return result
    parsed = _parse_vlm_grid_anchor_response(vlm_call.get("payload"))
    result["vlm_grid_anchor_raw_response"] = parsed["raw_response"]
    result["vlm_grid_anchor_parse_error"] = parsed["parse_error"]
    payload = parsed["parsed"]
    selected_cell = payload.get("selected_cell")
    confidence = float(payload.get("confidence", 0.0) or 0.0)
    result["vlm_grid_anchor_cell"] = selected_cell
    result["vlm_grid_anchor_confidence"] = confidence
    result["vlm_grid_anchor_reason"] = str(payload.get("reason", "") or "")
    if parsed["parse_error"]:
        result["target_grounding_failed"] = "vlm_grid_anchor_parse_failed"
        return result
    if not selected_cell:
        result["target_grounding_failed"] = "bootstrap_no_cell_selected"
        return result
    if confidence < float(min_confidence):
        result["target_grounding_failed"] = "vlm_grid_anchor_confidence_too_low"
        return result
    anchor = _grid_cell_to_anchor(
        selected_cell=selected_cell,
        rows=rows,
        cols=cols,
        image_width=int(grid_render["image_width"]),
        image_height=int(grid_render["image_height"]),
        relative_position_in_cell=payload.get("optional_relative_position_in_cell"),
    )
    if not bool(anchor.get("valid", False)):
        result["target_grounding_failed"] = str(anchor.get("error") or "selected_cell_invalid")
        return result
    result["vlm_grid_anchor_valid"] = True
    result["vlm_grid_anchor_cell"] = anchor["selected_cell"]
    result["vlm_grid_anchor_center_xy"] = anchor["anchor_center_xy"]
    result["vlm_grid_anchor_bbox_xyxy"] = anchor["cell_bbox_xyxy"]
    return result


def _run_vlm_coarse_to_fine_anchor_grounding(
    *,
    instruction: str,
    target_name: str | None,
    capture_dir: Path,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    coarse_rows: int,
    coarse_cols: int,
    fine_rows: int,
    fine_cols: int,
    fine_expand_scale: float,
    coarse_min_confidence: float,
    fine_min_confidence: float,
    label_style: str = DEFAULT_VLM_GRID_LABEL_STYLE,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "target_grounding_mode": "vlm_coarse_to_fine_anchor",
        "target_grounding_failed": None,
        "capture_summary": {},
        "vlm_coarse_anchor_cell": None,
        "vlm_coarse_anchor_confidence": 0.0,
        "vlm_coarse_anchor_center_xy": None,
        "vlm_coarse_anchor_cell_bbox_xyxy": None,
        "vlm_coarse_anchor_debug_image_path": None,
        "vlm_coarse_anchor_raw_response": "",
        "vlm_coarse_anchor_reason": "",
        "vlm_fine_anchor_cell": None,
        "vlm_fine_anchor_confidence": 0.0,
        "vlm_fine_anchor_center_xy": None,
        "vlm_fine_anchor_crop_bbox_xyxy": None,
        "vlm_fine_anchor_context_crop_bbox_xyxy": None,
        "vlm_fine_anchor_grid_roi_bbox_xyxy": None,
        "vlm_fine_anchor_debug_image_path": None,
        "vlm_fine_anchor_raw_response": "",
        "vlm_fine_anchor_reason": "",
        "vlm_fine_anchor_inside_coarse_cell": False,
        "locked_target_center_xy": None,
        "locked_target_bbox_xyxy": None,
        "locked_target_source": "vlm_coarse_to_fine_anchor",
    }
    try:
        capture_results, camera_warnings = _capture_multiview_frames(
            instruction=instruction,
            capture_dir=capture_dir,
            base_scene_name="vlm_coarse_to_fine_anchor",
            camera_role=camera_role,
            camera_config=camera_config,
            camera_index=camera_index,
            camera_profile=camera_profile,
            camera_profiles_path=camera_profiles_path,
            geometry_camera=geometry_camera,
        )
    except Exception as exc:  # noqa: BLE001
        result["target_grounding_failed"] = f"capture_failed: {exc}"
        return result
    capture_summary = _build_multiview_summary_fields(capture_results)
    capture_summary["camera_warnings"] = camera_warnings
    result["capture_summary"] = capture_summary
    image_path = str(capture_summary.get("original_image_path", "") or "")
    if not image_path:
        result["target_grounding_failed"] = "top_frame_missing"
        return result

    coarse_debug_path = capture_dir / "vlm_coarse_anchor_debug.png"
    coarse_render = _render_vlm_grid_anchor_image(
        original_image_path=image_path,
        output_path=coarse_debug_path,
        rows=coarse_rows,
        cols=coarse_cols,
        label_style=label_style,
    )
    result["vlm_coarse_anchor_debug_image_path"] = str(coarse_debug_path)
    coarse_prompt = _build_vlm_grid_anchor_prompt(
        task_instruction=instruction,
        target_name=target_name,
        rows=coarse_rows,
        cols=coarse_cols,
    )
    coarse_call = _call_vlm_for_grid_anchor(
        prompt=coarse_prompt,
        image_path=str(coarse_debug_path),
        target_name=target_name,
        vlm_backend=vlm_backend,
        vlm_config_path=vlm_config_path,
        ollama_endpoint=ollama_endpoint,
        vlm_model=vlm_model,
    )
    if coarse_call.get("status") != "success":
        result["target_grounding_failed"] = "coarse_grid_failed"
        result["vlm_coarse_anchor_reason"] = str(coarse_call.get("error") or "")
        return result
    coarse_parsed = _parse_vlm_grid_anchor_response(coarse_call.get("payload"))
    coarse_payload = coarse_parsed.get("parsed", {})
    result["vlm_coarse_anchor_raw_response"] = coarse_parsed["raw_response"]
    result["vlm_coarse_anchor_cell"] = coarse_payload.get("selected_cell")
    result["vlm_coarse_anchor_confidence"] = float(coarse_payload.get("confidence", 0.0) or 0.0)
    result["vlm_coarse_anchor_reason"] = str(coarse_payload.get("reason", "") or "")
    if coarse_parsed["parse_error"]:
        result["target_grounding_failed"] = "coarse_grid_failed"
        return result
    coarse_anchor = _grid_cell_to_anchor(
        selected_cell=coarse_payload.get("selected_cell"),
        rows=coarse_rows,
        cols=coarse_cols,
        image_width=int(coarse_render["image_width"]),
        image_height=int(coarse_render["image_height"]),
        relative_position_in_cell=coarse_payload.get("optional_relative_position_in_cell"),
    )
    if not bool(coarse_anchor.get("valid", False)) or result["vlm_coarse_anchor_confidence"] < float(coarse_min_confidence):
        result["target_grounding_failed"] = "coarse_grid_failed"
        return result
    result["vlm_coarse_anchor_cell"] = coarse_anchor["selected_cell"]
    result["vlm_coarse_anchor_center_xy"] = coarse_anchor["anchor_center_xy"]
    result["vlm_coarse_anchor_cell_bbox_xyxy"] = coarse_anchor["cell_bbox_xyxy"]

    fine_context_crop_bbox = _expand_bbox_xyxy(
        coarse_anchor["cell_bbox_xyxy"],
        image_width=int(coarse_render["image_width"]),
        image_height=int(coarse_render["image_height"]),
        scale=fine_expand_scale,
    )
    result["vlm_fine_anchor_context_crop_bbox_xyxy"] = fine_context_crop_bbox
    result["vlm_fine_anchor_crop_bbox_xyxy"] = fine_context_crop_bbox
    fine_crop_path = capture_dir / "vlm_fine_anchor_crop.png"
    crop_info = _crop_image_to_bbox(
        image_path=image_path,
        bbox_xyxy=fine_context_crop_bbox,
        output_path=fine_crop_path,
    )
    fine_grid_roi_bbox = [
        int(coarse_anchor["cell_bbox_xyxy"][0] - crop_info["crop_bbox_xyxy"][0]),
        int(coarse_anchor["cell_bbox_xyxy"][1] - crop_info["crop_bbox_xyxy"][1]),
        int(coarse_anchor["cell_bbox_xyxy"][2] - crop_info["crop_bbox_xyxy"][0]),
        int(coarse_anchor["cell_bbox_xyxy"][3] - crop_info["crop_bbox_xyxy"][1]),
    ]
    result["vlm_fine_anchor_grid_roi_bbox_xyxy"] = fine_grid_roi_bbox
    fine_debug_path = capture_dir / "vlm_fine_anchor_debug.png"
    fine_render = _render_vlm_grid_anchor_image(
        original_image_path=crop_info["crop_path"],
        output_path=fine_debug_path,
        rows=fine_rows,
        cols=fine_cols,
        label_style=label_style,
        grid_roi_bbox_xyxy=fine_grid_roi_bbox,
        highlight_bbox_xyxy=fine_grid_roi_bbox,
    )
    result["vlm_fine_anchor_debug_image_path"] = str(fine_debug_path)
    fine_prompt = _build_vlm_grid_anchor_prompt(
        task_instruction=instruction,
        target_name=target_name,
        rows=fine_rows,
        cols=fine_cols,
        scoped_to_grid_roi=True,
    )
    fine_call = _call_vlm_for_grid_anchor(
        prompt=fine_prompt,
        image_path=str(fine_debug_path),
        target_name=target_name,
        vlm_backend=vlm_backend,
        vlm_config_path=vlm_config_path,
        ollama_endpoint=ollama_endpoint,
        vlm_model=vlm_model,
    )
    if fine_call.get("status") != "success":
        result["target_grounding_failed"] = "fine_grid_failed"
        result["vlm_fine_anchor_reason"] = str(fine_call.get("error") or "")
        return result
    fine_parsed = _parse_vlm_grid_anchor_response(fine_call.get("payload"))
    fine_payload = fine_parsed.get("parsed", {})
    result["vlm_fine_anchor_raw_response"] = fine_parsed["raw_response"]
    result["vlm_fine_anchor_cell"] = fine_payload.get("selected_cell")
    result["vlm_fine_anchor_confidence"] = float(fine_payload.get("confidence", 0.0) or 0.0)
    result["vlm_fine_anchor_reason"] = str(fine_payload.get("reason", "") or "")
    if fine_parsed["parse_error"]:
        result["target_grounding_failed"] = "fine_grid_failed"
        return result
    fine_anchor = _grid_cell_to_anchor(
        selected_cell=fine_payload.get("selected_cell"),
        rows=fine_rows,
        cols=fine_cols,
        image_width=int(fine_grid_roi_bbox[2] - fine_grid_roi_bbox[0]),
        image_height=int(fine_grid_roi_bbox[3] - fine_grid_roi_bbox[1]),
        relative_position_in_cell=fine_payload.get("optional_relative_position_in_cell"),
    )
    if not bool(fine_anchor.get("valid", False)) or result["vlm_fine_anchor_confidence"] < float(fine_min_confidence):
        result["target_grounding_failed"] = "fine_grid_failed"
        return result
    result["vlm_fine_anchor_cell"] = fine_anchor["selected_cell"]
    fine_center = [
        float(crop_info["crop_bbox_xyxy"][0]) + float(fine_grid_roi_bbox[0]) + float(fine_anchor["anchor_center_xy"][0]),
        float(crop_info["crop_bbox_xyxy"][1]) + float(fine_grid_roi_bbox[1]) + float(fine_anchor["anchor_center_xy"][1]),
    ]
    fine_bbox = [
        int(round(crop_info["crop_bbox_xyxy"][0] + fine_grid_roi_bbox[0] + fine_anchor["cell_bbox_xyxy"][0])),
        int(round(crop_info["crop_bbox_xyxy"][1] + fine_grid_roi_bbox[1] + fine_anchor["cell_bbox_xyxy"][1])),
        int(round(crop_info["crop_bbox_xyxy"][0] + fine_grid_roi_bbox[0] + fine_anchor["cell_bbox_xyxy"][2])),
        int(round(crop_info["crop_bbox_xyxy"][1] + fine_grid_roi_bbox[1] + fine_anchor["cell_bbox_xyxy"][3])),
    ]
    inside_coarse = (
        coarse_anchor["cell_bbox_xyxy"][0] <= fine_center[0] <= coarse_anchor["cell_bbox_xyxy"][2]
        and coarse_anchor["cell_bbox_xyxy"][1] <= fine_center[1] <= coarse_anchor["cell_bbox_xyxy"][3]
    )
    result["vlm_fine_anchor_inside_coarse_cell"] = bool(inside_coarse)
    if not inside_coarse:
        result["target_grounding_failed"] = "fine_anchor_outside_coarse_cell"
        return result
    result["vlm_fine_anchor_center_xy"] = fine_center
    result["locked_target_center_xy"] = fine_center
    result["locked_target_bbox_xyxy"] = fine_bbox
    return result


def _parse_target_name_color_hint(target_name: str | None) -> str:
    name = str(target_name or "").strip().lower()
    for color in ("blue", "red", "yellow", "green", "white", "black"):
        if color in name:
            return color
    return ""


def _strip_color_words(text: str | None) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = raw
    for token in (
        "blue_marked_",
        "blue marked ",
        "blue ",
        "red ",
        "yellow ",
        "green ",
        "white ",
        "black ",
        "pink ",
        "purple ",
    ):
        cleaned = cleaned.replace(token, "")
        cleaned = cleaned.replace(token.title(), "")
        cleaned = cleaned.replace(token.upper(), "")
    return " ".join(cleaned.replace("_", " ").split()).strip()


def _run_vlm_candidate_anchor_grounding(
    *,
    instruction: str,
    target_name: str | None,
    capture_dir: Path,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    target_search_roi: list[int] | None,
    excluded_regions: list[list[int]],
    min_confidence: float,
    image_mode: str = DEFAULT_VLM_CANDIDATE_ANCHOR_IMAGE_MODE,
    candidate_source: str = "generic_object_proposals",
    max_candidates: int = DEFAULT_VLM_CANDIDATE_ANCHOR_MAX_CANDIDATES,
) -> dict[str, Any]:
    resolved_target_search_roi = list(target_search_roi) if target_search_roi else list(DEFAULT_VLM_CANDIDATE_ANCHOR_TARGET_SEARCH_ROI)
    result: dict[str, Any] = {
        "target_grounding_mode": "vlm_candidate_anchor",
        "target_search_roi": resolved_target_search_roi,
        "excluded_regions": excluded_regions,
        "candidate_ids": [],
        "candidate_bboxes": [],
        "candidate_centers": [],
        "candidate_features": [],
        "candidate_color_candidates": [],
        "candidate_merge_info": [],
        "candidate_count_total": 0,
        "candidate_count_sent_to_vlm": 0,
        "candidate_ids_sent_to_vlm": [],
        "vlm_prompt_token_estimate": 0,
        "vlm_candidate_anchor_raw_response": "",
        "vlm_candidate_anchor_parse_error": "",
        "candidate_anchor_debug_image_path": None,
        "full_scene_candidate_image_path": None,
        "candidate_crop_contact_sheet_path": None,
        "vlm_candidate_anchor_image_paths_requested": [],
        "vlm_candidate_anchor_image_paths_used": [],
        "vlm_candidate_anchor_image_file_sizes": {},
        "vlm_candidate_anchor_prompt_text_path": None,
        "vlm_candidate_anchor_error": "",
        "selected_candidate_id": None,
        "selected_candidate_confidence": 0.0,
        "selected_candidate_target_match": False,
        "selected_candidate_center_xy": None,
        "selected_candidate_bbox_xyxy": None,
        "vlm_candidate_anchor_confidence": 0.0,
        "vlm_candidate_anchor_reason": "",
        "vlm_candidate_anchor_target_match": False,
        "vlm_candidate_anchor_selected_object_description": "",
        "vlm_candidate_anchor_debug_image_path": None,
        "locked_target_center_xy": None,
        "locked_target_bbox_xyxy": None,
        "locked_target_source": "vlm_candidate_anchor",
        "target_grounding_failed": None,
    }
    capture_results, camera_warnings = _capture_multiview_frames(
        instruction=instruction,
        capture_dir=capture_dir,
        base_scene_name="vlm_candidate_anchor",
        camera_role=camera_role,
        camera_config=camera_config,
        camera_index=camera_index,
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        geometry_camera=geometry_camera,
        append_role_original_suffix=False,
    )
    capture_summary = _build_multiview_summary_fields(capture_results)
    result["capture_summary"] = capture_summary
    result["camera_warnings"] = camera_warnings
    image_path_raw = str(capture_summary.get("top_frame_path") or capture_summary.get("original_image_path") or "").strip()
    if not image_path_raw:
        result["target_grounding_failed"] = "candidate_anchor_capture_failed"
        return result
    image_path = Path(image_path_raw)
    bootstrap_profile = _build_auto_target_bootstrap_profile(
        target_name=target_name,
        image_width=int(capture_summary.get("top_frame_width", 0) or 0),
        image_height=int(capture_summary.get("top_frame_height", 0) or 0),
    )
    visual_inputs = _create_scene_observer_visual_inputs(
        image_path,
        scene_name="vlm_candidate_anchor_bootstrap",
        output_dir=capture_dir,
        target_profile=bootstrap_profile,
    )
    existing_candidates = list(visual_inputs.get("cv_target_candidates", []))
    generic_candidates, generic_rejected = _generate_generic_object_proposals(
        image_path,
        candidate_prefix="target_candidate",
        roi_xyxy=resolved_target_search_roi,
        excluded_regions=excluded_regions,
    )
    candidates = _merge_auto_target_candidates(
        existing_candidates=existing_candidates,
        generic_candidates=generic_candidates,
        candidate_source=candidate_source,
    )
    candidates, candidate_merge_info = _merge_overlapping_candidates(candidates)
    candidates = _normalize_candidate_ids(_deduplicate_auto_candidates(candidates), prefix="target_candidate")
    result["auto_candidate_reject_reasons"] = generic_rejected
    result["candidate_merge_info"] = candidate_merge_info
    result["candidate_ids"] = [str(candidate.get("candidate_id")) for candidate in candidates if candidate.get("candidate_id")]
    result["candidate_bboxes"] = [candidate.get("bbox_xyxy") for candidate in candidates]
    result["candidate_centers"] = [candidate.get("center_xy") for candidate in candidates]
    result["candidate_features"] = [_candidate_feature_summary(candidate) for candidate in candidates]
    result["candidate_count_total"] = len(candidates)
    result["candidate_color_candidates"] = [
        {
            "candidate_id": candidate.get("candidate_id"),
            "candidate_color_candidates": list(candidate.get("candidate_color_candidates", []) or []),
            "dominant_color": candidate.get("dominant_color"),
            "color_confidence": candidate.get("color_confidence", 0.0),
        }
        for candidate in candidates
    ]
    if not candidates:
        result["target_grounding_failed"] = "candidate_anchor_no_candidates"
        return result
    debug_image_path = capture_dir / "vlm_candidate_anchor_debug.png"
    _render_candidate_anchor_debug_image(
        image_path=image_path,
        output_path=debug_image_path,
        candidates=candidates,
        target_search_roi=resolved_target_search_roi,
        excluded_regions=excluded_regions,
    )
    result["vlm_candidate_anchor_debug_image_path"] = str(debug_image_path)
    result["candidate_anchor_debug_image_path"] = str(debug_image_path)
    result["full_scene_candidate_image_path"] = str(debug_image_path)
    contact_sheet_path = capture_dir / "vlm_candidate_anchor_contact_sheet.png"
    _render_candidate_crop_contact_sheet(
        image_path=image_path,
        output_path=contact_sheet_path,
        candidates=candidates,
    )
    result["candidate_crop_contact_sheet_path"] = str(contact_sheet_path)
    vlm_candidates = _select_top_candidates_for_vlm(candidates, max_candidates=max_candidates)
    result["candidate_count_sent_to_vlm"] = len(vlm_candidates)
    result["candidate_ids_sent_to_vlm"] = [
        str(candidate.get("candidate_id"))
        for candidate in vlm_candidates
        if candidate.get("candidate_id")
    ]
    prompt = _build_vlm_candidate_anchor_prompt(
        task_instruction=instruction,
        target_name=target_name,
        target_label=target_name or "target object",
        candidates=vlm_candidates,
    )
    result["vlm_prompt_token_estimate"] = _estimate_prompt_tokens(prompt)
    prompt_text_path = capture_dir / "vlm_candidate_anchor_prompt.txt"
    prompt_text_path.write_text(prompt, encoding="utf-8")
    result["vlm_candidate_anchor_prompt_text_path"] = str(prompt_text_path)
    requested_image_paths, used_image_paths, image_file_sizes = _resolve_vlm_candidate_anchor_image_paths(
        image_mode=image_mode,
        full_scene_candidate_image_path=result["full_scene_candidate_image_path"],
        candidate_crop_contact_sheet_path=result["candidate_crop_contact_sheet_path"],
        candidate_anchor_debug_image_path=result["candidate_anchor_debug_image_path"],
    )
    result["vlm_candidate_anchor_image_paths_requested"] = requested_image_paths
    result["vlm_candidate_anchor_image_paths_used"] = used_image_paths
    result["vlm_candidate_anchor_image_file_sizes"] = image_file_sizes
    if not used_image_paths:
        result["target_grounding_failed"] = "vlm_api_error"
        result["vlm_candidate_anchor_error"] = "No usable candidate anchor images were found."
        return result
    vlm_call = _call_vlm_candidate_anchor_selector(
        prompt=prompt,
        image_paths=used_image_paths,
        target_name=target_name,
        candidates=vlm_candidates,
        vlm_backend=vlm_backend,
        vlm_config_path=vlm_config_path,
        ollama_endpoint=ollama_endpoint,
        vlm_model=vlm_model,
    )
    if vlm_call.get("status") != "success":
        result["target_grounding_failed"] = "vlm_api_error"
        result["vlm_candidate_anchor_error"] = str(vlm_call.get("error") or "candidate_anchor_vlm_failed")
        return result
    parsed = _parse_vlm_candidate_anchor_response(vlm_call.get("payload"))
    result["vlm_candidate_anchor_raw_response"] = parsed["raw_response"]
    result["vlm_candidate_anchor_parse_error"] = parsed["parse_error"]
    result["selected_candidate_id"] = parsed["selected_candidate_id"]
    result["selected_candidate_confidence"] = parsed["confidence"]
    result["selected_candidate_target_match"] = parsed["target_match"]
    result["vlm_candidate_anchor_confidence"] = parsed["confidence"]
    result["vlm_candidate_anchor_reason"] = parsed["reason"]
    result["vlm_candidate_anchor_target_match"] = parsed["target_match"]
    result["vlm_candidate_anchor_selected_object_description"] = parsed["selected_object_description"]
    selected_candidate = _find_candidate_by_id(candidates, parsed["selected_candidate_id"])
    if selected_candidate is not None:
        result["selected_candidate_center_xy"] = selected_candidate.get("center_xy")
        result["selected_candidate_bbox_xyxy"] = selected_candidate.get("bbox_xyxy")
    if parsed["parse_error"]:
        result["target_grounding_failed"] = "candidate_anchor_parse_failed"
        return result
    effective_target_match = bool(parsed["target_match"])
    if parsed["confidence"] < float(min_confidence):
        effective_target_match = False
        result["selected_candidate_target_match"] = False
        result["vlm_candidate_anchor_target_match"] = False
    if not effective_target_match:
        result["target_grounding_failed"] = "candidate_anchor_target_match_false"
        return result
    if parsed["confidence"] < float(min_confidence):
        result["target_grounding_failed"] = "candidate_anchor_confidence_too_low"
        return result
    if selected_candidate is None:
        result["target_grounding_failed"] = "candidate_anchor_invalid_candidate_id"
        return result
    result["locked_target_center_xy"] = selected_candidate.get("center_xy")
    result["locked_target_bbox_xyxy"] = selected_candidate.get("bbox_xyxy")
    return result


def _run_grounding_dino_anchor_grounding(
    *,
    instruction: str,
    target_name: str | None,
    capture_dir: Path,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    target_search_roi: list[int] | None,
    model_id: str,
    box_threshold: float,
    text_threshold: float,
    device: str,
    max_area_ratio: float,
    min_area_ratio: float,
    edge_margin_px: int,
    max_detections: int,
    labels: str | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "target_grounding_mode": "grounding_dino_anchor",
        "target_search_roi": list(target_search_roi) if target_search_roi else None,
        "grounding_dino_model_id": str(model_id),
        "grounding_dino_device": "",
        "grounding_dino_labels": str(labels or f"{target_name or 'target object'}."),
        "grounding_dino_box_threshold": float(box_threshold),
        "grounding_dino_text_threshold": float(text_threshold),
        "grounding_dino_error": "",
        "grounding_dino_raw_detections": [],
        "grounding_dino_filtered_detections": [],
        "grounding_dino_selected_detection": None,
        "grounding_dino_selected_box_xyxy": None,
        "grounding_dino_selected_center_xy": None,
        "grounding_dino_selected_score": 0.0,
        "grounding_dino_debug_image_path": None,
        "locked_target_center_xy": None,
        "locked_target_bbox_xyxy": None,
        "locked_target_source": "grounding_dino_anchor",
        "target_grounding_failed": None,
    }
    capture_results, camera_warnings = _capture_multiview_frames(
        instruction=instruction,
        capture_dir=capture_dir,
        base_scene_name="grounding_dino_anchor",
        camera_role=camera_role,
        camera_config=camera_config,
        camera_index=camera_index,
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        geometry_camera=geometry_camera,
        append_role_original_suffix=False,
    )
    capture_summary = _build_multiview_summary_fields(capture_results)
    result["capture_summary"] = capture_summary
    result["camera_warnings"] = camera_warnings
    image_path_raw = str(capture_summary.get("top_frame_path") or capture_summary.get("original_image_path") or "").strip()
    if not image_path_raw:
        result["target_grounding_failed"] = "grounding_dino_capture_failed"
        return result
    image_path = Path(image_path_raw)
    image = Image.open(image_path).convert("RGB")
    image_width, image_height = image.size
    detection_labels = str(labels or f"{target_name or 'target object'}.")
    try:
        detection_result = detect_grounding_dino_objects(
            image_path=image_path,
            labels=detection_labels,
            model_id=model_id,
            device=device,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            max_detections=max_detections,
        )
    except Exception as exc:  # noqa: BLE001
        result["target_grounding_failed"] = "grounding_dino_error"
        result["grounding_dino_error"] = str(exc)
        return result
    result["grounding_dino_device"] = str(detection_result.get("device", resolve_grounding_dino_device(device)) or "")
    raw_detections = list(detection_result.get("raw_detections", []) or [])
    result["grounding_dino_raw_detections"] = raw_detections
    image_area = float(max(1, image_width * image_height))
    filtered_detections: list[dict[str, Any]] = []
    for detection in raw_detections:
        bbox_xyxy = list(detection.get("box_xyxy") or [])
        center_xy = detection.get("center_xy")
        area_ratio = _bbox_area_xyxy(bbox_xyxy) / image_area if bbox_xyxy else 0.0
        reject_reason = ""
        if float(detection.get("score", 0.0) or 0.0) < float(box_threshold):
            reject_reason = "score_below_threshold"
        elif not _center_inside_roi(center_xy, target_search_roi):
            reject_reason = "outside_target_search_roi"
        elif area_ratio < float(min_area_ratio):
            reject_reason = "area_ratio_too_small"
        elif area_ratio > float(max_area_ratio):
            reject_reason = "area_ratio_too_large"
        elif _touches_image_edge_with_margin(
            bbox_xyxy,
            image_width=image_width,
            image_height=image_height,
            margin_px=edge_margin_px,
        ):
            reject_reason = "touches_image_edge"
        current = {
            "label": str(detection.get("label", "") or ""),
            "score": float(detection.get("score", 0.0) or 0.0),
            "box_xyxy": bbox_xyxy,
            "center_xy": center_xy,
            "area_ratio": area_ratio,
            "rejection_reason": reject_reason,
        }
        if not reject_reason:
            filtered_detections.append(current)
    result["grounding_dino_filtered_detections"] = filtered_detections
    selected_detection = (
        max(filtered_detections, key=lambda item: float(item.get("score", 0.0)), default=None)
        if filtered_detections
        else None
    )
    result["grounding_dino_selected_detection"] = selected_detection
    if selected_detection is not None:
        result["grounding_dino_selected_box_xyxy"] = selected_detection.get("box_xyxy")
        result["grounding_dino_selected_center_xy"] = selected_detection.get("center_xy")
        result["grounding_dino_selected_score"] = float(selected_detection.get("score", 0.0) or 0.0)
        result["locked_target_center_xy"] = selected_detection.get("center_xy")
        result["locked_target_bbox_xyxy"] = selected_detection.get("box_xyxy")
    debug_image_path = capture_dir / "grounding_dino_anchor_debug.png"
    _render_grounding_dino_anchor_debug_image(
        image_path=image_path,
        output_path=debug_image_path,
        target_search_roi=target_search_roi,
        raw_detections=raw_detections,
        filtered_detections=filtered_detections,
        selected_detection=selected_detection,
    )
    result["grounding_dino_debug_image_path"] = str(debug_image_path)
    if selected_detection is None:
        result["target_grounding_failed"] = "grounding_dino_no_detection_after_filter"
    return result


def _validate_auto_bootstrap_bbox(
    bbox_xyxy: list[int] | list[float] | None,
    *,
    image_width: int,
    image_height: int,
    min_width_px: float,
    min_height_px: float,
    min_area_px: float,
    max_area_ratio: float,
) -> dict[str, Any]:
    reject_reasons: list[str] = []
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        return {
            "valid": False,
            "reject_reasons": ["bootstrap_bbox_missing"],
            "bbox_size_score": 0.0,
            "bbox_xyxy": None,
        }
    x1, y1, x2, y2 = [int(round(float(value))) for value in bbox_xyxy]
    if x2 <= x1 or y2 <= y1:
        reject_reasons.append("bootstrap_bbox_invalid_geometry")
    if x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
        reject_reasons.append("bootstrap_bbox_out_of_bounds")
    width_px = max(0, x2 - x1)
    height_px = max(0, y2 - y1)
    area_px = width_px * height_px
    if width_px < float(min_width_px):
        reject_reasons.append("bootstrap_bbox_too_narrow")
    if height_px < float(min_height_px):
        reject_reasons.append("bootstrap_bbox_too_short")
    if area_px < float(min_area_px):
        reject_reasons.append("bootstrap_bbox_too_small")
    area_ratio = area_px / max(1.0, float(image_width * image_height))
    if area_ratio > float(max_area_ratio):
        reject_reasons.append("bootstrap_bbox_too_large")
    width_score = min(1.0, width_px / max(1.0, float(min_width_px) * 2.0))
    height_score = min(1.0, height_px / max(1.0, float(min_height_px) * 2.0))
    area_score = min(1.0, area_px / max(1.0, float(min_area_px) * 3.0))
    bbox_size_score = max(0.0, min(1.0, (width_score + height_score + area_score) / 3.0))
    return {
        "valid": not reject_reasons,
        "reject_reasons": reject_reasons,
        "bbox_xyxy": [x1, y1, x2, y2],
        "width_px": width_px,
        "height_px": height_px,
        "area_px": area_px,
        "area_ratio": area_ratio,
        "bbox_size_score": bbox_size_score,
    }


def _validate_auto_seed_bbox(
    bbox_xyxy: list[int] | list[float] | None,
    *,
    image_width: int,
    image_height: int,
    min_width_px: float = 8.0,
    min_height_px: float = 8.0,
    min_area_px: float = 64.0,
) -> dict[str, Any]:
    return _validate_auto_bootstrap_bbox(
        bbox_xyxy,
        image_width=image_width,
        image_height=image_height,
        min_width_px=min_width_px,
        min_height_px=min_height_px,
        min_area_px=min_area_px,
        max_area_ratio=1.0,
    )


def _compute_auto_color_quality(
    *,
    crop_hsv: np.ndarray,
    dominant_color: str,
    target_name: str | None,
) -> dict[str, Any]:
    reject_reasons: list[str] = []
    hue_values = crop_hsv[..., 0].reshape(-1).astype(np.float32)
    sat_values = crop_hsv[..., 1].reshape(-1).astype(np.float32)
    val_values = crop_hsv[..., 2].reshape(-1).astype(np.float32)
    hue_span = float(np.quantile(hue_values, 0.90) - np.quantile(hue_values, 0.10)) if hue_values.size else 255.0
    mean_sat = float(sat_values.mean()) if sat_values.size else 0.0
    sat_q90 = float(np.quantile(sat_values, 0.90)) if sat_values.size else 0.0
    color_separation_score = max(0.0, min(1.0, (sat_q90 / 255.0) * max(0.0, 1.0 - (hue_span / 120.0))))
    hsv_range_too_broad = bool(hue_span > 85.0)
    low_saturation = bool(mean_sat < 45.0)
    if hsv_range_too_broad:
        reject_reasons.append("hsv_range_too_broad")
    if low_saturation:
        reject_reasons.append("saturation_too_low")
    expected_color = _parse_target_name_color_hint(target_name)
    color_consistency = expected_color == "" or dominant_color == expected_color or (
        expected_color == "blue" and dominant_color == "mixed"
    )
    color_consistency_score = 1.0 if color_consistency else 0.15
    if expected_color and not color_consistency:
        reject_reasons.append("dominant_color_mismatch")
    return {
        "auto_color_consistency": color_consistency,
        "auto_color_expected": expected_color,
        "auto_color_detected": dominant_color,
        "auto_color_consistency_score": color_consistency_score,
        "auto_color_separation_score": color_separation_score,
        "auto_hsv_hue_span": hue_span,
        "auto_mean_saturation": mean_sat,
        "auto_profile_reject_reasons": reject_reasons,
    }


def _deduplicate_auto_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    for candidate in candidates:
        bbox = candidate.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        should_skip = False
        for existing in deduped:
            if _bbox_iou(existing.get("bbox_xyxy"), bbox) >= 0.7:
                should_skip = True
                break
        if not should_skip:
            deduped.append(candidate)
    return deduped


def _normalize_candidate_ids(
    candidates: list[dict[str, Any]],
    *,
    prefix: str = "target_candidate",
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for index, candidate in enumerate(candidates, start=1):
        item = dict(candidate)
        existing_id = str(item.get("candidate_id") or "").strip()
        if existing_id and existing_id not in used_ids:
            item["candidate_id"] = existing_id
        else:
            item["candidate_id"] = f"{prefix}_{index:02d}"
        used_ids.add(str(item["candidate_id"]))
        normalized.append(item)
    return sorted(normalized, key=lambda item: str(item.get("candidate_id") or ""))


def _candidate_feature_summary(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "bbox_xyxy": candidate.get("bbox_xyxy"),
        "center_xy": candidate.get("center_xy"),
        "area": candidate.get("area_px"),
        "aspect_ratio": candidate.get("aspect_ratio"),
        "dominant_color": candidate.get("dominant_color", "unknown"),
        "shape_type": candidate.get("shape_type", "unknown"),
        "elongated_score": candidate.get("elongated_score", 0.0),
        "rectangular_score": candidate.get("rectangular_score", 0.0),
        "proposal_generator": candidate.get("proposal_generator", candidate.get("candidate_source")),
        "color_confidence": candidate.get("color_confidence", 0.0),
        "candidate_color_candidates": list(candidate.get("candidate_color_candidates", []) or []),
    }


def _estimate_candidate_color_features(
    *,
    image: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    bbox_xyxy: list[int],
) -> dict[str, Any]:
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    roi_bgr = image[y1:y2, x1:x2]
    roi_hsv = hsv[y1:y2, x1:x2]
    roi_lab = lab[y1:y2, x1:x2]
    if roi_bgr.size == 0 or roi_hsv.size == 0 or roi_lab.size == 0:
        return {
            "dominant_color": "unknown",
            "candidate_color_candidates": [],
            "color_confidence": 0.0,
            "foreground_fraction": 0.0,
        }
    height, width = roi_bgr.shape[:2]
    border = max(1, int(round(min(width, height) * 0.12)))
    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:border, :] = True
    border_mask[-border:, :] = True
    border_mask[:, :border] = True
    border_mask[:, -border:] = True
    border_pixels_lab = roi_lab[border_mask]
    background_lab = np.median(border_pixels_lab, axis=0) if border_pixels_lab.size else np.median(roi_lab.reshape(-1, 3), axis=0)
    lab_distance = np.linalg.norm(roi_lab.astype(np.float32) - background_lab.astype(np.float32), axis=2)
    sat = roi_hsv[..., 1].astype(np.float32)
    val = roi_hsv[..., 2].astype(np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    center_mask = (
        (np.abs(xx - (width - 1) / 2.0) <= width * 0.28)
        & (np.abs(yy - (height - 1) / 2.0) <= height * 0.28)
    )
    foreground_mask = (lab_distance >= 18.0) | (sat >= 42.0) | center_mask
    foreground_fraction = float(foreground_mask.mean()) if foreground_mask.size else 0.0
    if foreground_fraction < 0.08:
        foreground_mask = center_mask
        foreground_fraction = float(foreground_mask.mean()) if foreground_mask.size else 0.0
    fg_bgr = roi_bgr[foreground_mask]
    fg_hsv = roi_hsv[foreground_mask]
    if fg_bgr.size == 0 or fg_hsv.size == 0:
        fg_bgr = roi_bgr.reshape(-1, 3)
        fg_hsv = roi_hsv.reshape(-1, 3)
    fg_rgb = fg_bgr[:, ::-1].astype(np.float32)
    fg_h = fg_hsv[:, 0].astype(np.float32)
    fg_s = fg_hsv[:, 1].astype(np.float32)
    fg_v = fg_hsv[:, 2].astype(np.float32)
    mean_rgb = fg_rgb.mean(axis=0)
    mean_sat = float(fg_s.mean()) if fg_s.size else 0.0

    def _ratio(mask: np.ndarray) -> float:
        return float(mask.mean()) if mask.size else 0.0

    color_scores = {
        "blue": _ratio(((fg_h >= 90) & (fg_h <= 130) & (fg_s >= 20)) | ((fg_rgb[:, 2] > fg_rgb[:, 0] + 12) & (fg_rgb[:, 2] > fg_rgb[:, 1] + 8))),
        "purple": _ratio(((fg_h >= 130) & (fg_h <= 160) & (fg_s >= 20)) | ((fg_rgb[:, 2] > 110) & (fg_rgb[:, 0] > 90))),
        "white": _ratio((fg_s <= 55) & (fg_v >= 135)),
        "pink": _ratio(((fg_h >= 160) | (fg_h <= 10)) & (fg_s >= 20) & (fg_rgb[:, 0] > fg_rgb[:, 1] + 10)),
        "red": _ratio((((fg_h >= 170) | (fg_h <= 10)) & (fg_s >= 45)) | ((fg_rgb[:, 0] > fg_rgb[:, 1] + 22) & (fg_rgb[:, 0] > fg_rgb[:, 2] + 22))),
        "yellow": _ratio(((fg_h >= 18) & (fg_h <= 45) & (fg_s >= 20)) | ((fg_rgb[:, 0] > 135) & (fg_rgb[:, 1] > 110) & (fg_rgb[:, 2] < 150))),
    }
    ranked = sorted(color_scores.items(), key=lambda item: item[1], reverse=True)
    top_label, top_score = ranked[0]
    color_confidence = float(max(0.0, min(1.0, top_score * (0.45 + min(1.0, mean_sat / 120.0) * 0.55))))
    dominant_color = top_label if top_score >= 0.12 else _label_dominant_color(mean_rgb.tolist())
    candidates = [{"label": label, "score": round(float(score), 4)} for label, score in ranked if score >= 0.08]
    if not candidates:
        candidates = [{"label": dominant_color, "score": round(float(max(top_score, 0.01)), 4)}]
    return {
        "dominant_color": dominant_color,
        "candidate_color_candidates": candidates,
        "color_confidence": round(color_confidence, 4),
        "foreground_fraction": round(foreground_fraction, 4),
    }


def _merge_overlapping_candidates(
    candidates: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.65,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    merge_info: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: float(item.get("candidate_score", 0.0)), reverse=True):
        bbox = candidate.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        merged = False
        for existing in kept:
            overlap = _bbox_iou(existing.get("bbox_xyxy"), bbox)
            if overlap >= iou_threshold:
                merge_info.append(
                    {
                        "kept_bbox_xyxy": existing.get("bbox_xyxy"),
                        "merged_bbox_xyxy": bbox,
                        "kept_candidate_score": existing.get("candidate_score"),
                        "merged_candidate_score": candidate.get("candidate_score"),
                        "iou": round(float(overlap), 4),
                        "kept_proposal_generator": existing.get("proposal_generator"),
                        "merged_proposal_generator": candidate.get("proposal_generator"),
                    }
                )
                merged = True
                break
        if not merged:
            kept.append(candidate)
    return kept, merge_info


def _render_candidate_crop_contact_sheet(
    *,
    image_path: Path,
    output_path: Path,
    candidates: list[dict[str, Any]],
    expand_scale: float = 1.5,
    max_candidates: int = 12,
) -> None:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    selected = list(candidates[:max_candidates])
    if not selected:
        canvas = Image.new("RGB", (640, 80), color=(24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), "No candidate crops available.", fill=(255, 220, 120))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path)
        return
    cell_w = 180
    cell_h = 180
    label_h = 30
    cols = 3
    rows = int(math.ceil(len(selected) / cols))
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), color=(24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for index, candidate in enumerate(selected):
        bbox = _expand_bbox_xyxy(candidate.get("bbox_xyxy"), image_width=width, image_height=height, scale=expand_scale) or candidate.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        crop = image.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
        crop.thumbnail((cell_w - 8, cell_h - 8))
        col = index % cols
        row = index // cols
        origin_x = col * cell_w
        origin_y = row * (cell_h + label_h)
        frame_x = origin_x + int((cell_w - crop.width) / 2)
        frame_y = origin_y + 4 + int((cell_h - crop.height) / 2)
        canvas.paste(crop, (frame_x, frame_y))
        draw.rectangle((origin_x + 1, origin_y + 1, origin_x + cell_w - 2, origin_y + cell_h + label_h - 2), outline=(120, 255, 120), width=1)
        candidate_id = str(candidate.get("candidate_id") or "")
        color_name = str(candidate.get("dominant_color") or "unknown")
        draw.text((origin_x + 6, origin_y + cell_h + 4), f"{candidate_id} {color_name}", fill=(255, 220, 120))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def _resolve_vlm_candidate_anchor_image_paths(
    *,
    image_mode: str,
    full_scene_candidate_image_path: str | None,
    candidate_crop_contact_sheet_path: str | None,
    candidate_anchor_debug_image_path: str | None,
) -> tuple[list[str], list[str], dict[str, int]]:
    requested: list[str] = []
    mode = str(image_mode or DEFAULT_VLM_CANDIDATE_ANCHOR_IMAGE_MODE).strip().lower()
    if mode == "both":
        requested = [full_scene_candidate_image_path or "", candidate_crop_contact_sheet_path or "", candidate_anchor_debug_image_path or ""]
    elif mode == "full_scene_candidates":
        requested = [full_scene_candidate_image_path or ""]
    elif mode == "debug":
        requested = [candidate_anchor_debug_image_path or ""]
    else:
        requested = [candidate_crop_contact_sheet_path or "", candidate_anchor_debug_image_path or ""]
    used: list[str] = []
    sizes: dict[str, int] = {}
    for raw_path in requested:
        path = str(raw_path or "").strip()
        if not path:
            continue
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            continue
        resolved = str(file_path)
        if resolved in used:
            continue
        used.append(resolved)
        try:
            sizes[resolved] = int(file_path.stat().st_size)
        except Exception:
            sizes[resolved] = 0
    return requested, used, sizes


def _render_candidate_anchor_debug_image(
    *,
    image_path: Path,
    output_path: Path,
    candidates: list[dict[str, Any]],
    target_search_roi: list[int] | None,
    excluded_regions: list[list[int]],
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    if target_search_roi and len(target_search_roi) == 4:
        draw.rectangle(target_search_roi, outline=(120, 255, 120), width=3)
        draw.text((target_search_roi[0] + 6, max(0, target_search_roi[1] - 18)), "TARGET_SEARCH_ROI", fill=(120, 255, 120))
    for index, region in enumerate(excluded_regions, start=1):
        if len(region) != 4:
            continue
        draw.rectangle(region, outline=(255, 120, 120), width=2)
        draw.text((region[0] + 4, region[1] + 4), f"EXCLUDED_{index}", fill=(255, 120, 120))
    for candidate in candidates:
        bbox = candidate.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        draw.rectangle(bbox, outline=(255, 200, 0), width=3)
        candidate_id = str(candidate.get("candidate_id") or "")
        draw.text((bbox[0] + 4, max(0, bbox[1] - 18)), candidate_id, fill=(255, 200, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _render_grounding_dino_anchor_debug_image(
    *,
    image_path: Path,
    output_path: Path,
    target_search_roi: list[int] | None,
    raw_detections: list[dict[str, Any]],
    filtered_detections: list[dict[str, Any]],
    selected_detection: dict[str, Any] | None,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    if target_search_roi and len(target_search_roi) == 4:
        draw.rectangle(target_search_roi, outline=(120, 255, 120), width=3)
        draw.text((target_search_roi[0] + 6, max(0, target_search_roi[1] - 18)), "TARGET_SEARCH_ROI", fill=(120, 255, 120))
    for detection in raw_detections:
        bbox = detection.get("box_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        draw.rectangle(bbox, outline=(255, 120, 120), width=2)
    for detection in filtered_detections:
        bbox = detection.get("box_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        score = float(detection.get("score", 0.0) or 0.0)
        draw.rectangle(bbox, outline=(255, 210, 0), width=3)
        draw.text((bbox[0] + 4, max(0, bbox[1] - 18)), f"{score:.2f}", fill=(255, 210, 0))
    if selected_detection:
        bbox = selected_detection.get("box_xyxy")
        center = selected_detection.get("center_xy")
        if bbox and len(bbox) == 4:
            draw.rectangle(bbox, outline=(0, 255, 180), width=4)
            draw.text((bbox[0] + 4, min(image.height - 18, bbox[3] + 4)), "SELECTED", fill=(0, 255, 180))
        if center and len(center) == 2:
            x = int(round(float(center[0])))
            y = int(round(float(center[1])))
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(0, 255, 180))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _center_inside_roi(center_xy: list[float] | None, roi_xyxy: list[int] | None) -> bool:
    if center_xy is None or roi_xyxy is None or len(center_xy) != 2 or len(roi_xyxy) != 4:
        return True
    return (
        float(roi_xyxy[0]) <= float(center_xy[0]) <= float(roi_xyxy[2])
        and float(roi_xyxy[1]) <= float(center_xy[1]) <= float(roi_xyxy[3])
    )


def _touches_image_edge_with_margin(
    bbox_xyxy: list[int] | list[float] | None,
    *,
    image_width: int,
    image_height: int,
    margin_px: int,
) -> bool:
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        return True
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    return (
        x1 <= float(margin_px)
        or y1 <= float(margin_px)
        or x2 >= float(image_width - margin_px)
        or y2 >= float(image_height - margin_px)
    )


def _grounding_dino_summary_fields(result: dict[str, Any] | None) -> dict[str, Any]:
    payload = dict(result or {})
    return {
        "grounding_dino_model_id": str(payload.get("grounding_dino_model_id", "") or ""),
        "grounding_dino_device": str(payload.get("grounding_dino_device", "") or ""),
        "grounding_dino_labels": str(payload.get("grounding_dino_labels", "") or ""),
        "grounding_dino_box_threshold": float(payload.get("grounding_dino_box_threshold", 0.0) or 0.0),
        "grounding_dino_text_threshold": float(payload.get("grounding_dino_text_threshold", 0.0) or 0.0),
        "grounding_dino_error": str(payload.get("grounding_dino_error", "") or ""),
        "grounding_dino_raw_detections": list(payload.get("grounding_dino_raw_detections", []) or []),
        "grounding_dino_filtered_detections": list(payload.get("grounding_dino_filtered_detections", []) or []),
        "grounding_dino_selected_detection": payload.get("grounding_dino_selected_detection"),
        "grounding_dino_selected_box_xyxy": payload.get("grounding_dino_selected_box_xyxy"),
        "grounding_dino_selected_center_xy": payload.get("grounding_dino_selected_center_xy"),
        "grounding_dino_selected_score": float(payload.get("grounding_dino_selected_score", 0.0) or 0.0),
        "grounding_dino_debug_image_path": payload.get("grounding_dino_debug_image_path"),
    }


def _summarize_candidate_for_vlm_prompt(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": str(candidate.get("candidate_id") or ""),
        "bbox_xyxy": list(candidate.get("bbox_xyxy") or []),
        "center_xy": list(candidate.get("center_xy") or []),
    }


def _estimate_prompt_tokens(text: str) -> int:
    normalized = str(text or "")
    if not normalized:
        return 0
    return max(1, int(math.ceil(len(normalized) / 4.0)))


def _select_top_candidates_for_vlm(
    candidates: list[dict[str, Any]],
    *,
    max_candidates: int,
) -> list[dict[str, Any]]:
    if max_candidates <= 0:
        return []
    ranked = sorted(
        candidates,
        key=lambda item: (
            float(item.get("candidate_score", 0.0)),
            -float(item.get("area_px", 0.0)),
        ),
        reverse=True,
    )
    return list(ranked[:max_candidates])


def _build_vlm_candidate_anchor_prompt(
    *,
    task_instruction: str,
    target_name: str | None,
    target_label: str | None,
    candidates: list[dict[str, Any]],
) -> str:
    prompt_rows = [_summarize_candidate_for_vlm_prompt(candidate) for candidate in candidates]
    neutral_target_reference = _strip_color_words(target_label) or _strip_color_words(target_name) or "target object"
    return (
        "You are selecting the best candidate anchor for a tabletop target object in a top-camera image.\n"
        "You will receive one full tabletop image with candidate boxes and candidate IDs overlaid.\n"
        "Return JSON only.\n"
        'Schema: {"selected_candidate_id":"candidate_02","confidence":0.0,"target_match":true,"selected_object_description":"...","reason":"...","rejected_candidates":["candidate_01"]}\n'
        f"Task instruction: {task_instruction}\n"
        f"Requested target object kind: {neutral_target_reference}\n"
        "Choose exactly one candidate_id from the provided candidate list when the requested object is present.\n"
        "Look at the full tabletop image and choose the candidate_id that best matches the requested target.\n"
        "Choose a candidate only if it semantically matches the requested target object.\n"
        "Do not choose robot parts, cables, hands, chair legs, background clutter, or excluded regions.\n"
        "If no candidate matches reliably, set selected_candidate_id to null, target_match to false, and confidence low.\n"
        "Do not output target_match=true with confidence=0.0.\n"
        "Do not return coordinates. selected_candidate_id must exactly match one of the listed candidate IDs.\n"
        f"Candidates: {json.dumps(prompt_rows, ensure_ascii=False)}\n"
    )


def _parse_vlm_candidate_anchor_response(payload: Any) -> dict[str, Any]:
    parsed = _parse_vlm_grid_anchor_response(payload)
    response = parsed.get("parsed", {}) if isinstance(parsed.get("parsed"), dict) else {}
    return {
        "raw_response": parsed.get("raw_response", ""),
        "parse_error": parsed.get("parse_error", ""),
        "selected_candidate_id": response.get("selected_candidate_id"),
        "confidence": float(response.get("confidence", 0.0) or 0.0),
        "target_match": bool(response.get("target_match", bool(response.get("selected_candidate_id")))),
        "selected_object_description": str(response.get("selected_object_description", "") or ""),
        "reason": str(response.get("reason", "") or ""),
        "rejected_candidates": list(response.get("rejected_candidates", []) or []),
        "parsed": response,
    }


def _call_vlm_candidate_anchor_selector(
    *,
    prompt: str,
    image_paths: list[str],
    target_name: str | None,
    candidates: list[dict[str, Any]],
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
) -> dict[str, Any]:
    if vlm_backend in {"ollama", "pasaana"}:
        config_payload = _read_json_file(vlm_config_path)
        resolved_endpoint, _ = resolve_vlm_endpoint(ollama_endpoint, config_payload)
        resolved_model, _ = resolve_vlm_model(vlm_model, config_payload)
        client = OllamaVLMClient(model=resolved_model, endpoint=resolved_endpoint, json_mode=True)
        ok, message = client.preflight_check()
        if not ok:
            return {"status": "error", "error": f"vlm_preflight_failed: {message}"}
        try:
            return {"status": "success", "payload": client.chat(prompt, image_paths)}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc)}
    selected_candidate_id = candidates[0].get("candidate_id") if candidates else None
    return {
        "status": "success",
        "payload": {
            "message": {
                "content": json.dumps(
                    {
                        "selected_candidate_id": selected_candidate_id,
                        "confidence": 0.99 if selected_candidate_id else 0.0,
                        "target_match": bool(selected_candidate_id),
                        "selected_object_description": target_name or "target object",
                        "reason": "Mock candidate anchor selected the first candidate.",
                        "rejected_candidates": [],
                    },
                    ensure_ascii=False,
                )
            }
        },
    }


def _mask_to_candidate_records(
    *,
    contours: list[Any],
    image: Any,
    hsv: Any,
    lab: Any,
    image_width: int,
    image_height: int,
    image_area: float,
    roi_bbox: list[int],
    excluded: list[list[int]],
    candidate_source_label: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    try:
        import cv2
    except Exception:
        return [], [{"reason": "opencv_unavailable"}]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(w * h)
        aspect_ratio = max(w, h) / max(1.0, min(w, h))
        reject_reason = ""
        bbox = [int(x), int(y), int(x + w), int(y + h)]
        bbox_area = _bbox_area_xyxy(bbox)
        roi_overlap = _bbox_intersection_xyxy(bbox, roi_bbox)
        if roi_overlap is None or _bbox_area_xyxy(roi_overlap) < bbox_area * 0.75:
            reject_reason = "outside_target_search_roi"
        elif any(_bbox_intersection_xyxy(bbox, region) is not None for region in excluded):
            reject_reason = "inside_excluded_region"
        elif x <= 2 or y <= 2 or x + w >= image_width - 2 or y + h >= image_height - 2:
            reject_reason = "touches_image_edge"
        elif area < 140.0:
            reject_reason = "area_too_small"
        elif area > image_area * 0.18:
            reject_reason = "area_too_large"
        elif aspect_ratio > 12.0:
            reject_reason = "aspect_too_extreme"
        elif aspect_ratio > 6.0 and h > image_height * 0.35:
            reject_reason = "extreme_vertical_region"
        elif y < int(image_height * 0.05) or y + h > int(image_height * 0.97):
            reject_reason = "outside_table_roi"
        center_xy = [float(x + w / 2.0), float(y + h / 2.0)]
        if reject_reason:
            rejected.append({"bbox_xyxy": bbox, "rejection_reason": reject_reason, "candidate_source": candidate_source_label})
            continue
        roi = hsv[y : y + h, x : x + w]
        lab_roi = lab[y : y + h, x : x + w]
        mean_sat = float(roi[..., 1].mean()) if roi.size else 0.0
        l_std = float(lab_roi[..., 0].std()) if lab_roi.size else 0.0
        contour_area = float(cv2.contourArea(contour))
        rectangular_score = max(0.0, min(1.0, contour_area / max(1.0, area)))
        if candidate_source_label in {"edge_rect", "adaptive_rect"} and 400.0 <= area <= 14000.0:
            rectangular_score = max(rectangular_score, 0.55)
        elongated_score = max(0.0, min(1.0, (aspect_ratio - 1.0) / 5.0))
        if aspect_ratio >= 3.0:
            shape_type = "elongated"
        elif rectangular_score >= 0.75:
            shape_type = "rectangular"
        else:
            shape_type = "blob"
        color_features = _estimate_candidate_color_features(
            image=image,
            hsv=hsv,
            lab=lab,
            bbox_xyxy=bbox,
        )
        dominant_color = str(color_features.get("dominant_color", "unknown") or "unknown")
        score = max(
            0.0,
            min(
                1.0,
                (mean_sat / 255.0) * 0.25
                + min(1.0, area / (image_area * 0.02)) * 0.25
                + min(1.0, l_std / 40.0) * 0.15
                + float(rectangular_score) * 0.20
                + min(1.0, contour_area / max(1.0, area)) * 0.10,
            ),
        )
        if candidate_source_label in {"edge_rect", "adaptive_rect"} and 500.0 <= area <= 16000.0:
            score = min(1.0, score + 0.08)
        accepted.append(
            {
                "candidate_id": "",
                "bbox_xyxy": bbox,
                "center_xy": center_xy,
                "area_px": area,
                "aspect_ratio": aspect_ratio,
                "dominant_color": dominant_color,
                "shape_type": shape_type,
                "elongated_score": round(float(elongated_score), 4),
                "rectangular_score": round(float(rectangular_score), 4),
                "color_confidence": color_features.get("color_confidence", 0.0),
                "candidate_color_candidates": color_features.get("candidate_color_candidates", []),
                "foreground_fraction": color_features.get("foreground_fraction", 0.0),
                "candidate_score": round(score, 4),
                "candidate_source": "generic_object_proposals",
                "proposal_generator": candidate_source_label,
                "reason": f"Accepted {candidate_source_label} candidate.",
            }
        )
    return accepted, rejected


def _generate_generic_object_proposals(
    image_path: Path,
    *,
    candidate_prefix: str = "generic_object",
    roi_xyxy: list[int] | None = None,
    excluded_regions: list[list[int]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        import cv2
    except Exception:
        return [], [{"reason": "opencv_unavailable"}]
    image = cv2.imread(str(image_path))
    if image is None:
        return [], [{"reason": "image_read_failed"}]
    image_height, image_width = image.shape[:2]
    roi_bbox = _clip_bbox_xyxy(roi_xyxy, image_width=image_width, image_height=image_height) or [0, 0, image_width, image_height]
    excluded = [
        clipped
        for clipped in (
            _clip_bbox_xyxy(region, image_width=image_width, image_height=image_height)
            for region in (excluded_regions or [])
        )
        if clipped is not None
    ]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    roi_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    roi_mask[roi_bbox[1] : roi_bbox[3], roi_bbox[0] : roi_bbox[2]] = 255
    for region in excluded:
        roi_mask[region[1] : region[3], region[0] : region[2]] = 0
    sat_mask = cv2.inRange(hsv, np.array([0, 55, 40], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    val_mask = cv2.inRange(hsv, np.array([0, 0, 45], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    color_mask = cv2.bitwise_and(sat_mask, val_mask)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    edge_mask = cv2.dilate(edges, np.ones((5, 5), dtype=np.uint8), iterations=1)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    adaptive_mask = cv2.adaptiveThreshold(
        gray_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5,
    )
    color_mask = cv2.bitwise_and(color_mask, roi_mask)
    edge_mask = cv2.bitwise_and(edge_mask, roi_mask)
    adaptive_mask = cv2.bitwise_and(adaptive_mask, roi_mask)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    adaptive_mask = cv2.morphologyEx(adaptive_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    adaptive_mask = cv2.morphologyEx(adaptive_mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    combined = cv2.bitwise_or(cv2.bitwise_or(color_mask, edge_mask), adaptive_mask)
    combined = cv2.bitwise_and(combined, roi_mask)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    image_area = float(image_width * image_height)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate_source_label, mask in (
        ("color_blob", color_mask),
        ("edge_rect", edge_mask),
        ("adaptive_rect", adaptive_mask),
        ("combined", combined),
    ):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        current_accepted, current_rejected = _mask_to_candidate_records(
            contours=contours,
            image=image,
            hsv=hsv,
            lab=lab,
            image_width=image_width,
            image_height=image_height,
            image_area=image_area,
            roi_bbox=roi_bbox,
            excluded=excluded,
            candidate_source_label=candidate_source_label,
        )
        accepted.extend(current_accepted)
        rejected.extend(current_rejected)
    accepted = _deduplicate_auto_candidates(sorted(accepted, key=lambda item: float(item.get("candidate_score", 0.0)), reverse=True))
    for index, candidate in enumerate(accepted, start=1):
        candidate["candidate_id"] = f"{candidate_prefix}_{index:02d}"
    return accepted, rejected


def _merge_auto_target_candidates(
    *,
    existing_candidates: list[dict[str, Any]],
    generic_candidates: list[dict[str, Any]],
    candidate_source: str,
) -> list[dict[str, Any]]:
    source = str(candidate_source or "existing").strip().lower()
    if source == "generic_object_proposals":
        return list(generic_candidates)
    if source == "both":
        return _deduplicate_auto_candidates(list(existing_candidates) + list(generic_candidates))
    return list(existing_candidates)


def _refine_object_bbox_from_seed(
    image_path: Path,
    *,
    seed_bbox_xyxy: list[int] | None,
    expand_scale: float,
    expand_min_px: int,
    refine_mode: str,
) -> dict[str, Any]:
    try:
        import cv2
    except Exception:
        return {"object_bbox_xyxy": None, "object_mask": None, "reject_reasons": ["opencv_unavailable"]}
    if not seed_bbox_xyxy or len(seed_bbox_xyxy) != 4:
        return {"object_bbox_xyxy": None, "object_mask": None, "reject_reasons": ["seed_bbox_missing"]}
    image = cv2.imread(str(image_path))
    if image is None:
        return {"object_bbox_xyxy": None, "object_mask": None, "reject_reasons": ["image_read_failed"]}
    image_height, image_width = image.shape[:2]
    x1, y1, x2, y2 = [int(value) for value in seed_bbox_xyxy]
    seed_width = max(1, x2 - x1)
    seed_height = max(1, y2 - y1)
    roi_bbox = _expand_bbox_xyxy(
        [x1, y1, x2, y2],
        image_width=image_width,
        image_height=image_height,
        scale=max(1.0, float(expand_scale)),
    ) or [x1, y1, x2, y2]
    roi_bbox = [
        max(0, min(roi_bbox[0], x1 - int(expand_min_px // 2))),
        max(0, min(roi_bbox[1], y1 - int(expand_min_px // 2))),
        min(image_width, max(roi_bbox[2], x2 + int(expand_min_px // 2))),
        min(image_height, max(roi_bbox[3], y2 + int(expand_min_px // 2))),
    ]
    roi = image[roi_bbox[1] : roi_bbox[3], roi_bbox[0] : roi_bbox[2]]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    seed_roi = image[y1:y2, x1:x2]
    seed_hsv = cv2.cvtColor(seed_roi, cv2.COLOR_BGR2HSV) if seed_roi.size else None
    reject_reasons: list[str] = []
    selected_mask = None
    if refine_mode in {"auto", "color_neighborhood"} and seed_hsv is not None and seed_hsv.size:
        hue_mean = int(round(float(seed_hsv[..., 0].mean())))
        sat_mean = int(round(float(seed_hsv[..., 1].mean())))
        val_mean = int(round(float(seed_hsv[..., 2].mean())))
        lower = np.array([max(0, hue_mean - 18), max(0, sat_mean - 70), max(0, val_mean - 70)], dtype=np.uint8)
        upper = np.array([min(179, hue_mean + 18), min(255, sat_mean + 70), min(255, val_mean + 70)], dtype=np.uint8)
        selected_mask = cv2.inRange(hsv, lower, upper)
    if selected_mask is None and refine_mode in {"auto", "rect_expand"}:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 140)
        selected_mask = cv2.dilate(edges, np.ones((5, 5), dtype=np.uint8), iterations=1)
    if selected_mask is None and refine_mode == "grabcut":
        rect = (max(1, x1 - roi_bbox[0]), max(1, y1 - roi_bbox[1]), max(2, seed_width), max(2, seed_height))
        mask = np.zeros(roi.shape[:2], np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            selected_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype("uint8")
        except Exception:
            reject_reasons.append("grabcut_failed")
    if selected_mask is None:
        return {"object_bbox_xyxy": None, "object_mask": None, "reject_reasons": reject_reasons or ["refine_mask_missing"], "expanded_roi_bbox_xyxy": roi_bbox}
    selected_mask = cv2.morphologyEx(selected_mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    selected_mask = cv2.morphologyEx(selected_mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    contours, _ = cv2.findContours(selected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    chosen_bbox = None
    seed_center = _center_from_bbox_xyxy(seed_bbox_xyxy)
    best_score = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < max(150, seed_width * seed_height):
            continue
        global_bbox = [roi_bbox[0] + x, roi_bbox[1] + y, roi_bbox[0] + x + w, roi_bbox[1] + y + h]
        center = _center_from_bbox_xyxy(global_bbox)
        distance = math.hypot(center[0] - seed_center[0], center[1] - seed_center[1]) if center and seed_center else 9999.0
        score = (-distance, float(w * h))
        if chosen_bbox is None or score > best_score:
            chosen_bbox = global_bbox
            best_score = score
    if chosen_bbox is None:
        reject_reasons.append("object_refine_no_contour")
    return {
        "object_bbox_xyxy": chosen_bbox,
        "object_mask": selected_mask,
        "expanded_roi_bbox_xyxy": roi_bbox,
        "reject_reasons": reject_reasons,
    }


def _coerce_auto_target_detector_mode(
    detector_mode: str | None,
    *,
    aspect_ratio: float,
) -> str:
    requested = str(detector_mode or "auto").strip().lower()
    if requested in {"color_blob", "rect_blob", "thin_rect", "template_match"}:
        return requested
    if aspect_ratio >= 2.2:
        return "thin_rect"
    if aspect_ratio >= 1.2:
        return "rect_blob"
    return "color_blob"


def _label_dominant_color(mean_rgb: list[float]) -> str:
    red, green, blue = [float(channel) for channel in mean_rgb]
    if max(red, green, blue) < 55:
        return "black"
    if min(red, green, blue) > 190 and max(red, green, blue) - min(red, green, blue) < 35:
        return "white"
    if blue >= red + 25 and blue >= green + 15:
        return "blue"
    if red >= blue + 25 and red >= green + 15:
        return "red"
    if green >= red + 20 and green >= blue + 20:
        return "green"
    if red >= 150 and green >= 120:
        return "yellow"
    return "mixed"


def _compute_auto_target_profile_from_candidate(
    *,
    image_path: Path,
    selected_candidate: dict[str, Any],
    target_name: str | None,
    detector_mode: str,
    bootstrap_confidence: float,
    crop_expand_scale: float = 1.8,
) -> dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    image_width, image_height = image.size
    bbox = [int(round(float(value))) for value in list(selected_candidate.get("bbox_xyxy") or [])[:4]]
    if len(bbox) != 4:
        raise ValueError("Selected auto target candidate is missing bbox.")
    x1 = max(0, min(image_width - 1, bbox[0]))
    y1 = max(0, min(image_height - 1, bbox[1]))
    x2 = max(x1 + 1, min(image_width, bbox[2]))
    y2 = max(y1 + 1, min(image_height, bbox[3]))
    bbox = [x1, y1, x2, y2]
    expanded_bbox = _expand_bbox_xyxy(
        bbox,
        image_width=image_width,
        image_height=image_height,
        scale=float(crop_expand_scale),
    ) or bbox
    crop = np.asarray(
        image.crop((expanded_bbox[0], expanded_bbox[1], expanded_bbox[2], expanded_bbox[3])).convert("RGB"),
        dtype=np.uint8,
    )
    if crop.size == 0:
        raise ValueError("Auto target crop is empty.")
    crop_hsv = np.asarray(Image.fromarray(crop, mode="RGB").convert("HSV"), dtype=np.uint8)
    mean_rgb = crop.reshape(-1, 3).mean(axis=0).tolist()
    dominant_color = _label_dominant_color(mean_rgb)
    quality = _compute_auto_color_quality(crop_hsv=crop_hsv, dominant_color=dominant_color, target_name=target_name)
    hue_q10, hue_q90 = [int(round(value)) for value in np.quantile(crop_hsv[..., 0], [0.10, 0.90])]
    sat_q10, sat_q90 = [int(round(value)) for value in np.quantile(crop_hsv[..., 1], [0.10, 0.90])]
    val_q10, val_q90 = [int(round(value)) for value in np.quantile(crop_hsv[..., 2], [0.10, 0.90])]
    width_px = max(1, x2 - x1)
    height_px = max(1, y2 - y1)
    area_px = int(width_px * height_px)
    aspect_ratio = float(max(width_px, height_px) / max(1.0, min(width_px, height_px)))
    selected_detector_mode = _coerce_auto_target_detector_mode(detector_mode, aspect_ratio=aspect_ratio)
    shape_mode = "elongated" if selected_detector_mode == "thin_rect" else "blob_or_rect"
    min_aspect_ratio = 1.6 if selected_detector_mode == "thin_rect" else max(0.25, round(aspect_ratio * 0.45, 3))
    max_aspect_ratio = max(3.0 if selected_detector_mode != "thin_rect" else 12.0, round(aspect_ratio * 2.0, 3))
    generated_profile = _normalize_target_profile(
        {
            "profile_name": "auto",
            "target_label": str(target_name or "target object"),
            "color_hint": dominant_color,
            "shape_mode": shape_mode,
            "use_blue_support": dominant_color in {"blue", "white", "mixed"},
            "min_area_px": max(40, int(round(area_px * 0.45))),
            "max_area_px": max(area_px + 40, int(round(area_px * 2.4))),
            "min_aspect_ratio": min_aspect_ratio,
            "max_aspect_ratio": max_aspect_ratio,
            "image_center_px": {"x": int(round(image_width / 2)), "y": int(round(image_height / 2))},
            "target_bbox_shrink_for_grasp": {
                "enabled": bool(selected_detector_mode != "thin_rect"),
                "scale_x": 0.7 if selected_detector_mode != "thin_rect" else 0.9,
                "scale_y": 0.7 if selected_detector_mode != "thin_rect" else 0.9,
                "anchor": "center",
            },
            "detector_mode": selected_detector_mode,
            "auto_generated": True,
            "auto_profile_confidence": float(bootstrap_confidence),
            "auto_hsv_ranges": {
                "h": [max(0, hue_q10 - 4), min(255, hue_q90 + 4)],
                "s": [max(0, sat_q10 - 10), min(255, sat_q90 + 10)],
                "v": [max(0, val_q10 - 10), min(255, val_q90 + 10)],
            },
            "auto_area_range_px": [max(40, int(round(area_px * 0.45))), max(area_px + 40, int(round(area_px * 2.4)))],
            "auto_aspect_ratio_range": [float(min_aspect_ratio), float(max_aspect_ratio)],
        },
        resolved_name="auto",
    )
    attributes = {
        "target_name": str(target_name or generated_profile.get("target_label", "target object")),
        "target_bbox_xyxy": bbox,
        "dominant_colors": [dominant_color],
        "shape": selected_detector_mode,
        "material": "unknown",
        "expected_detector_mode": selected_detector_mode,
        "grasp_point": {"x": float((x1 + x2) / 2.0), "y": float((y1 + y2) / 2.0)},
        "confidence": float(bootstrap_confidence),
        "hsv_range": generated_profile.get("auto_hsv_ranges"),
        "mean_rgb": [round(float(channel), 3) for channel in mean_rgb],
    }
    return {
        "target_profile": generated_profile,
        "selected_detector_mode": selected_detector_mode,
        "vlm_bootstrap_bbox_xyxy": bbox,
        "auto_target_expanded_bbox_xyxy": expanded_bbox,
        "vlm_bootstrap_attributes": attributes,
        "auto_hsv_ranges": generated_profile.get("auto_hsv_ranges"),
        "auto_area_range_px": generated_profile.get("auto_area_range_px"),
        "auto_aspect_ratio_range": generated_profile.get("auto_aspect_ratio_range"),
        "auto_profile_confidence": float(
            max(
                0.0,
                min(
                    1.0,
                    (float(bootstrap_confidence) * 0.45)
                    + (float(quality["auto_color_separation_score"]) * 0.30)
                    + (float(quality["auto_color_consistency_score"]) * 0.25),
                ),
            )
        ),
        "auto_profile_quality_checks": quality,
        "auto_profile_reject_reasons": list(quality.get("auto_profile_reject_reasons", [])),
        "auto_color_consistency": bool(quality.get("auto_color_consistency", False)),
        "auto_bbox_size_score": None,
        "auto_color_separation_score": float(quality.get("auto_color_separation_score", 0.0)),
        "crop_bbox_xyxy": expanded_bbox,
    }


def _annotate_auto_target_profile_debug_image(
    *,
    image_path: Path,
    selected_candidate: dict[str, Any],
    output_path: Path,
    selected_detector_mode: str,
    auto_profile_confidence: float,
    expanded_bbox_xyxy: list[int] | None = None,
    bootstrap_mode: str = "candidate_grid",
    seed_bbox_xyxy: list[int] | None = None,
    seed_center_xy: list[float] | None = None,
    object_bbox_xyxy: list[int] | None = None,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    bbox = [int(round(float(value))) for value in list(selected_candidate.get("bbox_xyxy") or [])[:4]]
    if len(bbox) == 4:
        draw.rectangle(bbox, outline=(255, 120, 0), width=4)
        draw.text((bbox[0] + 6, max(0, bbox[1] - 20)), "AUTO_TARGET_BOOTSTRAP", fill=(255, 120, 0))
    if seed_bbox_xyxy and len(seed_bbox_xyxy) == 4:
        draw.rectangle(seed_bbox_xyxy, outline=(255, 220, 0), width=3)
        draw.text((seed_bbox_xyxy[0] + 6, seed_bbox_xyxy[3] + 4), "SEED_BBOX", fill=(255, 220, 0))
    if seed_center_xy and len(seed_center_xy) == 2:
        sx, sy = seed_center_xy
        draw.ellipse((sx - 5, sy - 5, sx + 5, sy + 5), fill=(255, 220, 0))
        draw.text((sx + 6, sy + 6), "SEED_CENTER", fill=(255, 220, 0))
    if expanded_bbox_xyxy and len(expanded_bbox_xyxy) == 4:
        draw.rectangle(expanded_bbox_xyxy, outline=(120, 255, 120), width=3)
        draw.text((expanded_bbox_xyxy[0] + 6, expanded_bbox_xyxy[3] + 4), "AUTO_TARGET_EXPANDED_CROP", fill=(120, 255, 120))
    if object_bbox_xyxy and len(object_bbox_xyxy) == 4:
        draw.rectangle(object_bbox_xyxy, outline=(0, 255, 255), width=3)
        draw.text((object_bbox_xyxy[0] + 6, max(0, object_bbox_xyxy[1] - 18)), "OBJECT_BBOX", fill=(0, 255, 255))
    draw.text(
        (12, 12),
        f"bootstrap_mode={bootstrap_mode} detector_mode={selected_detector_mode} confidence={auto_profile_confidence:.3f}",
        fill=(120, 255, 120),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _existing_optional_path(path_like: str | Path | None) -> str | None:
    if path_like is None:
        return None
    raw = str(path_like).strip()
    if not raw:
        return None
    path = Path(raw)
    return str(path) if path.exists() and path.is_file() else None


def _finalize_auto_target_profile_result(result: dict[str, Any] | None) -> dict[str, Any]:
    payload = dict(result or {})
    payload["auto_target_profile_enabled"] = True
    profile_path = _existing_optional_path(payload.get("auto_target_profile_path"))
    debug_path = _existing_optional_path(payload.get("auto_profile_debug_image_path"))
    candidate_debug_path = _existing_optional_path(
        payload.get("auto_candidate_debug_image_path") or (payload.get("visual_inputs", {}) or {}).get("vlm_candidate_image_path")
    )
    crop_path = _existing_optional_path(payload.get("auto_target_crop_image_path"))
    mask_path = _existing_optional_path(payload.get("auto_target_mask_image_path"))
    payload["auto_target_profile_path"] = profile_path
    payload["auto_profile_debug_image_path"] = debug_path
    payload["auto_candidate_debug_image_path"] = candidate_debug_path
    payload["auto_target_crop_image_path"] = crop_path
    payload["auto_target_mask_image_path"] = mask_path
    payload.setdefault("vlm_bootstrap_selected_candidate_id", None)
    payload.setdefault("vlm_bootstrap_bbox_xyxy", None)
    payload.setdefault("vlm_bootstrap_raw_response", "")
    payload.setdefault("vlm_bootstrap_parse_error", "")
    payload.setdefault("selected_detector_mode", None)
    payload.setdefault("auto_hsv_ranges", None)
    payload.setdefault("auto_target_anchor_valid", False)
    payload.setdefault("auto_target_anchor_center_xy", None)
    payload.setdefault("auto_target_seed_bbox_xyxy", None)
    payload.setdefault("auto_target_object_bbox_xyxy", payload.get("vlm_bootstrap_bbox_xyxy"))
    inferred_seed_anchor = str(payload.get("selected_detector_mode") or "").strip().lower() == "seed_anchor"
    has_detector_mode = bool(str(payload.get("selected_detector_mode") or "").strip())
    payload.setdefault(
        "auto_target_profile_usable_for_motion",
        bool(payload.get("auto_target_anchor_valid", False)) if inferred_seed_anchor else has_detector_mode,
    )
    payload.setdefault("auto_target_profile_usable_for_saving", bool(has_detector_mode and not inferred_seed_anchor))
    if payload.get("auto_profile_confidence") is None:
        payload["auto_profile_confidence"] = 0.0
    payload["auto_profile_reject_reasons"] = list(payload.get("auto_profile_reject_reasons") or [])
    payload["vlm_bootstrap_candidate_ids_available"] = list(payload.get("vlm_bootstrap_candidate_ids_available") or [])
    payload["auto_candidate_ids"] = list(payload.get("auto_candidate_ids") or [])
    payload["auto_candidate_bboxes"] = list(payload.get("auto_candidate_bboxes") or [])
    failure = str(payload.get("error") or payload.get("auto_target_profile_generation_failed") or "").strip()
    has_candidate = bool(payload.get("vlm_bootstrap_selected_candidate_id"))
    has_bbox = bool(payload.get("vlm_bootstrap_bbox_xyxy"))
    if not failure and not has_candidate and not has_bbox:
        failure = "bootstrap_no_candidate_selected"
    if not failure and payload.get("auto_target_profile_usable_for_saving", False) and profile_path is None:
        failure = "auto_profile_file_missing"
    if not failure and payload.get("auto_target_profile_usable_for_saving", False) and (
        payload.get("selected_detector_mode") is None
        or payload.get("auto_profile_confidence") is None
        or profile_path is None
        or payload.get("auto_hsv_ranges") is None
    ):
        failure = "auto_profile_not_generated"
    if not failure and not inferred_seed_anchor and (
        payload.get("selected_detector_mode") is None
        or payload.get("auto_hsv_ranges") is None
        or payload.get("auto_profile_confidence") is None
    ):
        failure = "auto_profile_not_generated"
    motion_usable = bool(payload.get("auto_target_profile_usable_for_motion", False))
    payload["success"] = bool((not failure) or (failure == "object_profile_not_generated" and motion_usable))
    payload["auto_target_profile_generation_failed"] = failure or None
    if failure:
        payload["error"] = failure
        if not payload["auto_profile_reject_reasons"]:
            payload["auto_profile_reject_reasons"] = [failure]
        payload["selected_detector_mode"] = payload.get("selected_detector_mode")
        payload["auto_profile_confidence"] = float(payload.get("auto_profile_confidence", 0.0) or 0.0)
    return payload


def _generate_auto_target_profile(
    *,
    instruction: str,
    target_name: str | None,
    capture_dir: Path,
    grounding_log_dir: Path,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    auto_target_bootstrap_mode: str,
    auto_target_bootstrap_output: str,
    auto_target_candidate_source: str,
    auto_target_detector_mode: str,
    auto_target_vlm_bootstrap: bool,
    auto_target_refine_seed_bbox: bool,
    auto_target_seed_expand_scale: float,
    auto_target_seed_expand_min_px: int,
    auto_target_object_refine_mode: str,
    auto_target_crop_expand_scale: float,
    auto_target_min_width_px: float,
    auto_target_min_height_px: float,
    auto_target_min_area_px: float,
    auto_target_max_area_ratio: float,
    auto_target_min_profile_confidence: float,
    auto_target_profile_path: Path,
    auto_target_profile_debug_image_path: Path,
) -> dict[str, Any]:
    capture_results, camera_warnings = _capture_multiview_frames(
        instruction=instruction,
        capture_dir=capture_dir,
        base_scene_name="auto_target_profile",
        camera_role=camera_role,
        camera_config=camera_config,
        camera_index=camera_index,
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        geometry_camera=geometry_camera,
        append_role_original_suffix=False,
    )
    summary_fields = _build_multiview_summary_fields(capture_results)
    image_path_raw = str(summary_fields.get("top_frame_path") or summary_fields.get("original_image_path") or "").strip()
    if not image_path_raw:
        return {
            "success": False,
            "error": "auto_target_profile_capture_failed",
            "camera_warnings": camera_warnings,
            "capture_summary": summary_fields,
        }
    image_path = Path(image_path_raw)
    image = Image.open(image_path).convert("RGB")
    image_width, image_height = image.size
    bootstrap_profile = _build_auto_target_bootstrap_profile(
        target_name=target_name,
        image_width=int(summary_fields.get("top_frame_width", 0) or 0),
        image_height=int(summary_fields.get("top_frame_height", 0) or 0),
    )
    visual_inputs = _create_scene_observer_visual_inputs(
        image_path,
        scene_name="auto_target_profile_bootstrap",
        output_dir=capture_dir,
        target_profile=bootstrap_profile,
    )
    existing_candidates = list(visual_inputs.get("cv_target_candidates", []))
    generic_candidates, generic_rejected = _generate_generic_object_proposals(image_path)
    cv_target_candidates = _merge_auto_target_candidates(
        existing_candidates=existing_candidates,
        generic_candidates=generic_candidates,
        candidate_source=auto_target_candidate_source,
    )
    auto_candidate_ids = [str(candidate.get("candidate_id")) for candidate in cv_target_candidates if candidate.get("candidate_id")]
    auto_candidate_bboxes = [candidate.get("bbox_xyxy") for candidate in cv_target_candidates if candidate.get("bbox_xyxy")]
    auto_candidate_scores = [candidate.get("candidate_score") for candidate in cv_target_candidates]
    if not cv_target_candidates:
        return {
            "success": False,
            "error": "auto_target_profile_no_cv_candidates",
            "camera_warnings": camera_warnings,
            "capture_summary": summary_fields,
            "visual_inputs": visual_inputs,
            "auto_candidate_source": auto_target_candidate_source,
            "auto_candidate_ids": auto_candidate_ids,
            "auto_candidate_bboxes": auto_candidate_bboxes,
            "auto_candidate_scores": auto_candidate_scores,
            "auto_candidate_reject_reasons": generic_rejected,
            "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
        }
    if not auto_target_vlm_bootstrap:
        return {
            "success": False,
            "error": "auto_target_profile_vlm_bootstrap_disabled",
            "camera_warnings": camera_warnings,
            "capture_summary": summary_fields,
            "visual_inputs": visual_inputs,
            "auto_candidate_source": auto_target_candidate_source,
            "auto_candidate_ids": auto_candidate_ids,
            "auto_candidate_bboxes": auto_candidate_bboxes,
            "auto_candidate_scores": auto_candidate_scores,
            "auto_candidate_reject_reasons": generic_rejected,
            "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
        }
    config_payload = _read_json_file(vlm_config_path)
    resolved_endpoint, _ = resolve_vlm_endpoint(ollama_endpoint, config_payload)
    resolved_model, _ = resolve_vlm_model(vlm_model, config_payload)
    target_label = str(target_name or "target object")
    candidate_selection_result: dict[str, Any] = {}
    selection_payload: dict[str, Any] = {}
    selected_candidate_id = None
    selected_candidate = None
    selection_confidence = 0.0
    bootstrap_bbox_xyxy = None
    bootstrap_reason = ""
    bootstrap_mode = str(auto_target_bootstrap_mode or "candidate_grid").strip().lower()
    if bootstrap_mode == "vlm_direct_bbox":
        if vlm_backend not in {"ollama", "pasaana"}:
            return {
                "success": False,
                "error": "auto_target_profile_direct_bbox_requires_ollama",
                "camera_warnings": camera_warnings,
                "capture_summary": summary_fields,
                "visual_inputs": visual_inputs,
                "auto_candidate_source": auto_target_candidate_source,
                "auto_candidate_ids": auto_candidate_ids,
                "auto_candidate_bboxes": auto_candidate_bboxes,
                "auto_candidate_scores": auto_candidate_scores,
                "auto_candidate_reject_reasons": generic_rejected,
                "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
            }
        client = OllamaVLMClient(model=resolved_model, endpoint=resolved_endpoint, json_mode=True)
        payload = client.chat(_build_auto_target_direct_bbox_prompt(task_instruction=instruction, target_name=target_name), [str(image_path)])
        raw_text = client.extract_text(payload)
        parse_error = ""
        try:
            parsed = json.loads(raw_text) if raw_text else {}
        except json.JSONDecodeError as exc:
            parsed = {}
            parse_error = str(exc)
        selection_confidence = float(parsed.get("confidence", 0.0) or 0.0)
        bootstrap_bbox_xyxy = parsed.get("target_bbox_xyxy")
        selected_candidate_id = parsed.get("selected_candidate_id")
        bootstrap_reason = str(parsed.get("reason", "") or "")
        candidate_selection_result = {
            "status": "success",
            "selection": parsed,
            "raw_response": raw_text,
            "parse_error": parse_error,
            "validation": {"valid": bool(bootstrap_bbox_xyxy or selected_candidate_id)},
        }
        if selected_candidate_id:
            selected_candidate = _find_candidate_by_id(cv_target_candidates, selected_candidate_id)
        if selected_candidate is None and bootstrap_bbox_xyxy and len(list(bootstrap_bbox_xyxy)) == 4:
            selected_candidate = {
                "candidate_id": "vlm_direct_bbox",
                "bbox_xyxy": [int(round(float(value))) for value in list(bootstrap_bbox_xyxy)],
                "center_xy": _center_from_bbox_xyxy(list(bootstrap_bbox_xyxy)),
            }
    else:
        if vlm_backend in {"ollama", "pasaana"}:
            candidate_selection_result = run_vlm_candidate_selector_with_ollama(
                task_instruction=instruction,
                target_name=target_name,
                target_label=target_label,
                image_path=visual_inputs["vlm_candidate_image_path"],
                cv_pen_candidates=cv_target_candidates,
                cv_gripper_marker_candidates=[],
                ollama_endpoint=resolved_endpoint,
                model=resolved_model,
            )
        else:
            candidate_selection_result = run_vlm_candidate_selector_with_mock(
                task_instruction=instruction,
                target_name=target_name,
                target_label=target_label,
                image_path=visual_inputs["vlm_candidate_image_path"],
                cv_pen_candidates=cv_target_candidates,
                cv_gripper_marker_candidates=[],
                requested_vlm_model=vlm_model,
                resolved_vlm_model=resolved_model,
            )
        selection_payload = (
            candidate_selection_result.get("selection", {})
            if isinstance(candidate_selection_result.get("selection"), dict)
            else {}
        )
        selected_candidate_id = (
            selection_payload.get("selected_candidate_id")
            or selection_payload.get("target_candidate_id")
            or selection_payload.get("pen_candidate_id")
            or selection_payload.get("pen_seed_candidate_id")
        )
        selected_candidate = _find_candidate_by_id(cv_target_candidates, selected_candidate_id)
        selection_confidence = float(
            selection_payload.get(
                "target_confidence",
                selection_payload.get("pen_confidence", selection_payload.get("confidence", 0.0)),
            )
            or 0.0
        )
        bootstrap_reason = str(
            selection_payload.get("target_reason", selection_payload.get("reason", "")) or ""
        )
    if selected_candidate is None:
        return {
            "success": False,
            "error": "bootstrap_no_candidate_selected",
            "camera_warnings": camera_warnings,
            "capture_summary": summary_fields,
            "visual_inputs": visual_inputs,
            "candidate_selection_result": candidate_selection_result,
            "auto_candidate_source": auto_target_candidate_source,
            "vlm_bootstrap_raw_response": str(candidate_selection_result.get("raw_response", "") or ""),
            "vlm_bootstrap_parse_error": str(candidate_selection_result.get("parse_error", "") or ""),
            "vlm_bootstrap_candidate_ids_available": auto_candidate_ids,
            "auto_candidate_ids": auto_candidate_ids,
            "auto_candidate_bboxes": auto_candidate_bboxes,
            "auto_candidate_scores": auto_candidate_scores,
            "auto_candidate_reject_reasons": generic_rejected,
            "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
        }
    seed_bbox = [int(round(float(value))) for value in list(selected_candidate.get("bbox_xyxy") or [])[:4]]
    seed_center = _center_from_bbox_xyxy(seed_bbox)
    object_bbox_candidate = list(seed_bbox)
    refine_debug: dict[str, Any] = {
        "expanded_roi_bbox_xyxy": None,
        "object_mask_path": None,
        "reject_reasons": [],
    }
    if auto_target_refine_seed_bbox:
        refined = _refine_object_bbox_from_seed(
            image_path,
            seed_bbox_xyxy=seed_bbox,
            expand_scale=auto_target_seed_expand_scale,
            expand_min_px=auto_target_seed_expand_min_px,
            refine_mode=auto_target_object_refine_mode,
        )
        if refined.get("object_bbox_xyxy"):
            object_bbox_candidate = list(refined["object_bbox_xyxy"])
        refine_debug["expanded_roi_bbox_xyxy"] = refined.get("expanded_roi_bbox_xyxy")
        refine_debug["reject_reasons"] = list(refined.get("reject_reasons", []))
        object_mask = refined.get("object_mask")
        if object_mask is not None:
            object_mask_path = auto_target_profile_debug_image_path.with_name("auto_target_object_mask.png")
            Image.fromarray(object_mask).save(object_mask_path)
            refine_debug["object_mask_path"] = str(object_mask_path)
    seed_validation = _validate_auto_seed_bbox(
        seed_bbox,
        image_width=image_width,
        image_height=image_height,
    )
    anchor_valid = bool(seed_validation.get("valid", False) and seed_center and len(seed_center) == 2)
    if not anchor_valid:
        return {
            "success": False,
            "error": "bootstrap_no_candidate_selected",
            "camera_warnings": camera_warnings,
            "capture_summary": summary_fields,
            "visual_inputs": visual_inputs,
            "candidate_selection_result": candidate_selection_result,
            "vlm_bootstrap_selected_candidate_id": selected_candidate_id,
            "vlm_bootstrap_seed_bbox_xyxy": seed_bbox,
            "vlm_bootstrap_seed_center_xy": seed_center,
            "auto_target_anchor_valid": False,
            "auto_profile_reject_reasons": ["bootstrap_no_candidate_selected"],
            "auto_candidate_source": auto_target_candidate_source,
            "vlm_bootstrap_raw_response": str(candidate_selection_result.get("raw_response", "") or ""),
            "vlm_bootstrap_parse_error": str(candidate_selection_result.get("parse_error", "") or ""),
            "vlm_bootstrap_candidate_ids_available": auto_candidate_ids,
            "auto_candidate_ids": auto_candidate_ids,
            "auto_candidate_bboxes": auto_candidate_bboxes,
            "auto_candidate_scores": auto_candidate_scores,
            "auto_candidate_reject_reasons": generic_rejected,
            "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
        }
    bbox_validation = _validate_auto_bootstrap_bbox(
        object_bbox_candidate,
        image_width=image_width,
        image_height=image_height,
        min_width_px=auto_target_min_width_px,
        min_height_px=auto_target_min_height_px,
        min_area_px=auto_target_min_area_px,
        max_area_ratio=auto_target_max_area_ratio,
    )
    if not bbox_validation["valid"]:
        if auto_target_bootstrap_output == "object_profile":
            return {
                "success": False,
                "error": "bootstrap_bbox_too_small",
                "camera_warnings": camera_warnings,
                "capture_summary": summary_fields,
                "visual_inputs": visual_inputs,
                "candidate_selection_result": candidate_selection_result,
                "vlm_bootstrap_selected_candidate_id": selected_candidate_id,
                "vlm_bootstrap_bbox_xyxy": object_bbox_candidate,
                "vlm_bootstrap_seed_bbox_xyxy": seed_bbox,
                "vlm_bootstrap_seed_center_xy": seed_center,
                "auto_target_anchor_valid": True,
                "auto_target_anchor_center_xy": seed_center,
                "auto_target_object_bbox_xyxy": None,
                "auto_target_profile_usable_for_motion": False,
                "auto_target_profile_usable_for_saving": False,
                "auto_candidate_source": auto_target_candidate_source,
                "vlm_bootstrap_raw_response": str(candidate_selection_result.get("raw_response", "") or ""),
                "vlm_bootstrap_parse_error": str(candidate_selection_result.get("parse_error", "") or ""),
                "vlm_bootstrap_candidate_ids_available": auto_candidate_ids,
                "auto_candidate_ids": auto_candidate_ids,
                "auto_candidate_bboxes": auto_candidate_bboxes,
                "auto_candidate_scores": auto_candidate_scores,
                "auto_candidate_reject_reasons": generic_rejected,
                "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
                "auto_profile_reject_reasons": list(bbox_validation.get("reject_reasons", [])),
                "auto_profile_quality_checks": {"seed_validation": seed_validation, "object_validation": bbox_validation, "object_refine": refine_debug},
            }
        return {
            "success": True,
            "error": "object_profile_not_generated",
            "camera_warnings": camera_warnings,
            "capture_summary": summary_fields,
            "visual_inputs": visual_inputs,
            "candidate_selection_result": candidate_selection_result,
            "auto_candidate_source": auto_target_candidate_source,
            "vlm_bootstrap_selected_candidate_id": selected_candidate_id,
            "vlm_bootstrap_bbox_xyxy": object_bbox_candidate,
            "vlm_bootstrap_seed_bbox_xyxy": seed_bbox,
            "vlm_bootstrap_seed_center_xy": seed_center,
            "auto_target_anchor_valid": True,
            "auto_target_anchor_center_xy": seed_center,
            "auto_target_seed_bbox_xyxy": seed_bbox,
            "auto_target_object_bbox_xyxy": None,
            "selected_detector_mode": "seed_anchor",
            "auto_target_profile_usable_for_motion": True,
            "auto_target_profile_usable_for_saving": False,
            "vlm_bootstrap_raw_response": str(candidate_selection_result.get("raw_response", "") or ""),
            "vlm_bootstrap_parse_error": str(candidate_selection_result.get("parse_error", "") or ""),
            "vlm_bootstrap_candidate_ids_available": auto_candidate_ids,
            "auto_candidate_ids": auto_candidate_ids,
            "auto_candidate_bboxes": auto_candidate_bboxes,
            "auto_candidate_scores": auto_candidate_scores,
            "auto_candidate_reject_reasons": generic_rejected,
            "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
            "auto_profile_reject_reasons": list(bbox_validation.get("reject_reasons", [])),
            "auto_profile_quality_checks": {"seed_validation": seed_validation, "object_validation": bbox_validation, "object_refine": refine_debug},
            "auto_profile_confidence": float(selection_confidence),
        }
    generated = _compute_auto_target_profile_from_candidate(
        image_path=image_path,
        selected_candidate={
            **selected_candidate,
            "bbox_xyxy": object_bbox_candidate,
            "center_xy": _center_from_bbox_xyxy(object_bbox_candidate),
        },
        target_name=target_name,
        detector_mode=auto_target_detector_mode,
        bootstrap_confidence=selection_confidence,
        crop_expand_scale=auto_target_crop_expand_scale,
    )
    generated["auto_bbox_size_score"] = float(bbox_validation.get("bbox_size_score", 0.0))
    generated["auto_profile_confidence"] = float(
        max(
            0.0,
            min(
                1.0,
                (float(generated.get("auto_profile_confidence", 0.0)) * 0.75)
                + (float(bbox_validation.get("bbox_size_score", 0.0)) * 0.25),
            ),
        )
    )
    generated["auto_profile_quality_checks"] = {
        **dict(generated.get("auto_profile_quality_checks", {})),
        **bbox_validation,
    }
    generated["auto_profile_reject_reasons"] = list(
        dict.fromkeys(
            list(generated.get("auto_profile_reject_reasons", []))
            + list(bbox_validation.get("reject_reasons", []))
        )
    )
    if float(generated.get("auto_profile_confidence", 0.0)) < float(auto_target_min_profile_confidence):
        if auto_target_bootstrap_output in {"seed_anchor", "both"}:
            return {
                "success": True,
                "error": "object_profile_not_generated",
                "camera_warnings": camera_warnings,
                "capture_summary": summary_fields,
                "visual_inputs": visual_inputs,
                "candidate_selection_result": candidate_selection_result,
                "auto_target_bootstrap_mode": bootstrap_mode,
                "auto_target_bootstrap_output": auto_target_bootstrap_output,
                "auto_candidate_source": auto_target_candidate_source,
                "vlm_bootstrap_selected_candidate_id": selected_candidate_id,
                "vlm_bootstrap_bbox_xyxy": object_bbox_candidate,
                "vlm_bootstrap_seed_bbox_xyxy": seed_bbox,
                "vlm_bootstrap_seed_center_xy": seed_center,
                "vlm_bootstrap_raw_response": str(candidate_selection_result.get("raw_response", "") or ""),
                "vlm_bootstrap_parse_error": str(candidate_selection_result.get("parse_error", "") or ""),
                "vlm_bootstrap_candidate_ids_available": auto_candidate_ids,
                "auto_candidate_ids": auto_candidate_ids,
                "auto_candidate_bboxes": auto_candidate_bboxes,
                "auto_candidate_scores": auto_candidate_scores,
                "auto_candidate_reject_reasons": generic_rejected,
                "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
                "auto_target_anchor_valid": True,
                "auto_target_anchor_center_xy": seed_center,
                "auto_target_seed_bbox_xyxy": seed_bbox,
                "auto_target_object_bbox_xyxy": None,
                "selected_detector_mode": "seed_anchor",
                "auto_target_profile_usable_for_motion": True,
                "auto_target_profile_usable_for_saving": False,
                "auto_profile_reject_reasons": list(generated.get("auto_profile_reject_reasons", [])) or ["object_profile_not_generated"],
                "auto_profile_quality_checks": {**(generated.get("auto_profile_quality_checks", {}) or {}), "object_refine": refine_debug},
                "auto_profile_confidence": float(generated.get("auto_profile_confidence", 0.0) or 0.0),
            }
        return {
            "success": False,
            "error": "auto_target_profile_confidence_too_low",
            "camera_warnings": camera_warnings,
            "capture_summary": summary_fields,
            "visual_inputs": visual_inputs,
            "candidate_selection_result": candidate_selection_result,
            "auto_candidate_source": auto_target_candidate_source,
            "vlm_bootstrap_selected_candidate_id": selected_candidate_id,
            "vlm_bootstrap_bbox_xyxy": object_bbox_candidate,
            "vlm_bootstrap_raw_response": str(candidate_selection_result.get("raw_response", "") or ""),
            "vlm_bootstrap_parse_error": str(candidate_selection_result.get("parse_error", "") or ""),
            "vlm_bootstrap_candidate_ids_available": auto_candidate_ids,
            "auto_candidate_ids": auto_candidate_ids,
            "auto_candidate_bboxes": auto_candidate_bboxes,
            "auto_candidate_scores": auto_candidate_scores,
            "auto_candidate_reject_reasons": generic_rejected,
            "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
            "auto_target_expanded_bbox_xyxy": generated.get("auto_target_expanded_bbox_xyxy"),
            "auto_profile_reject_reasons": list(generated.get("auto_profile_reject_reasons", [])),
            "auto_profile_quality_checks": {**(generated.get("auto_profile_quality_checks", {}) or {}), "object_refine": refine_debug},
            "auto_profile_confidence": generated.get("auto_profile_confidence", 0.0),
        }
    auto_target_profile_path.parent.mkdir(parents=True, exist_ok=True)
    auto_target_profile_path.write_text(
        json.dumps(generated["target_profile"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _annotate_auto_target_profile_debug_image(
        image_path=image_path,
        selected_candidate=selected_candidate,
        output_path=auto_target_profile_debug_image_path,
        selected_detector_mode=str(generated["selected_detector_mode"]),
        auto_profile_confidence=float(generated["auto_profile_confidence"]),
        expanded_bbox_xyxy=generated.get("auto_target_expanded_bbox_xyxy"),
        bootstrap_mode=bootstrap_mode,
        seed_bbox_xyxy=seed_bbox,
        seed_center_xy=seed_center,
        object_bbox_xyxy=object_bbox_candidate,
    )
    expanded_bbox = generated.get("auto_target_expanded_bbox_xyxy")
    crop_debug_path = auto_target_profile_debug_image_path.with_name("auto_target_profile_crop.png")
    mask_debug_path = auto_target_profile_debug_image_path.with_name("auto_target_profile_mask.png")
    if expanded_bbox and len(expanded_bbox) == 4:
        crop_image = image.crop(tuple(expanded_bbox))
        crop_image.save(crop_debug_path)
        try:
            import cv2

            crop_bgr = cv2.cvtColor(np.asarray(crop_image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            hsv_ranges = generated.get("auto_hsv_ranges") if isinstance(generated.get("auto_hsv_ranges"), dict) else {}
            h_range = hsv_ranges.get("h", [0, 255])
            s_range = hsv_ranges.get("s", [0, 255])
            v_range = hsv_ranges.get("v", [0, 255])
            mask = cv2.inRange(
                crop_hsv,
                np.array([int(h_range[0]), int(s_range[0]), int(v_range[0])], dtype=np.uint8),
                np.array([int(h_range[1]), int(s_range[1]), int(v_range[1])], dtype=np.uint8),
            )
            Image.fromarray(mask).save(mask_debug_path)
        except Exception:
            pass
    return {
        "success": True,
        "camera_warnings": camera_warnings,
        "capture_summary": summary_fields,
        "visual_inputs": visual_inputs,
        "candidate_selection_result": candidate_selection_result,
        "auto_target_bootstrap_mode": bootstrap_mode,
        "auto_target_bootstrap_output": auto_target_bootstrap_output,
        "auto_candidate_source": auto_target_candidate_source,
        "vlm_bootstrap_selected_candidate_id": selected_candidate_id,
        "vlm_bootstrap_reason": bootstrap_reason,
        "vlm_bootstrap_seed_bbox_xyxy": seed_bbox,
        "vlm_bootstrap_seed_center_xy": seed_center,
        "vlm_bootstrap_raw_response": str(candidate_selection_result.get("raw_response", "") or ""),
        "vlm_bootstrap_parse_error": str(candidate_selection_result.get("parse_error", "") or ""),
        "vlm_bootstrap_candidate_ids_available": auto_candidate_ids,
        "auto_candidate_ids": auto_candidate_ids,
        "auto_candidate_bboxes": auto_candidate_bboxes,
        "auto_candidate_scores": auto_candidate_scores,
        "auto_candidate_reject_reasons": generic_rejected,
        "auto_candidate_debug_image_path": visual_inputs.get("vlm_candidate_image_path"),
        "auto_target_crop_image_path": str(crop_debug_path if crop_debug_path.exists() else ""),
        "auto_target_mask_image_path": str(mask_debug_path if mask_debug_path.exists() else ""),
        "auto_target_anchor_valid": True,
        "auto_target_anchor_center_xy": seed_center,
        "auto_target_seed_bbox_xyxy": seed_bbox,
        "auto_target_object_bbox_xyxy": object_bbox_candidate,
        "auto_target_profile_usable_for_motion": True,
        "auto_target_profile_usable_for_saving": True,
        **generated,
        "auto_target_profile_path": str(auto_target_profile_path),
        "auto_profile_debug_image_path": str(auto_target_profile_debug_image_path),
    }


def _resolve_camera_profile_payload(
    *,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    camera_role: str,
    camera_index: int | None,
    geometry_camera: str | None,
) -> dict[str, Any]:
    if not camera_profile:
        return {
            "camera_profile": "",
            "geometry_camera": geometry_camera or camera_role,
            "enabled_camera_roles": [camera_role],
            "image_center_px": None,
            "cameras": {
                camera_role: {
                    "source_type": "opencv",
                    "camera_index": camera_index,
                    "enabled": True,
                    "save_frames": True,
                    "use_for_geometry": True,
                    "use_for_vlm_candidate_selection": True,
                }
            },
        }

    catalog = load_camera_profiles(str(camera_profiles_path or DEFAULT_CAMERA_PROFILES_PATH))
    profile_payload = catalog.get(camera_profile)
    if not isinstance(profile_payload, dict):
        raise ValueError(f"Camera profile '{camera_profile}' was not found.")
    cameras = profile_payload.get("cameras", {})
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError(f"Camera profile '{camera_profile}' does not define any cameras.")
    normalized_cameras: dict[str, Any] = {}
    for internal_role, raw_cfg in cameras.items():
        if not isinstance(raw_cfg, dict):
            continue
        cfg = dict(raw_cfg)
        cfg["internal_role"] = internal_role
        cfg["remote_role"] = str(cfg.get("remote_role") or cfg.get("role") or "").strip()
        normalized_cameras[str(internal_role)] = cfg
    resolved_geometry_camera = str(geometry_camera or profile_payload.get("geometry_camera") or "").strip()
    if not resolved_geometry_camera:
        raise ValueError(f"Camera profile '{camera_profile}' does not define geometry_camera.")
    if resolved_geometry_camera not in normalized_cameras:
        raise ValueError(
            f"geometry_camera '{resolved_geometry_camera}' was not found in camera profile '{camera_profile}'."
        )
    enabled_roles = [role for role, cfg in normalized_cameras.items() if bool(cfg.get("enabled", True))]
    if resolved_geometry_camera not in enabled_roles:
        raise ValueError(
            f"geometry_camera '{resolved_geometry_camera}' must be enabled in camera profile '{camera_profile}'."
        )
    return {
        "camera_profile": camera_profile,
        "geometry_camera": resolved_geometry_camera,
        "enabled_camera_roles": enabled_roles,
        "image_center_px": (
            {
                "x": profile_payload.get("image_center_px", {}).get("x"),
                "y": profile_payload.get("image_center_px", {}).get("y"),
            }
            if isinstance(profile_payload.get("image_center_px"), dict)
            else None
        ),
        "cameras": normalized_cameras,
    }


def _capture_role_frame(
    *,
    capture_dir: Path,
    scene_name: str,
    instruction: str,
    role: str,
    role_config: dict[str, Any],
    camera_config: str | Path | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
) -> dict[str, Any]:
    capture_task_scene(
        argparse.Namespace(
            out_dir=str(capture_dir),
            scene_name=scene_name,
            camera_index=role_config.get("camera_index"),
            camera_role=role,
            camera_config=str(camera_config) if camera_config else None,
            camera_profile=camera_profile,
            camera_profiles_path=str(camera_profiles_path or DEFAULT_CAMERA_PROFILES_PATH),
            geometry_camera=role,
            stream_url=role_config.get("stream_url"),
            image_path=role_config.get("image_path") or role_config.get("image_directory"),
            task_instruction=instruction,
            save_immediately="true",
            headless="true",
        )
    )
    image_path = capture_dir / f"{scene_name}.png"
    metadata_path = capture_dir / f"{scene_name}.json"
    metrics = _read_image_metrics(image_path)
    capture_metadata = _read_json_file(metadata_path)
    return {
        "role": role,
        "scene_name": scene_name,
        "image_path": str(image_path),
        "metadata_path": str(metadata_path),
        "camera_index": capture_metadata.get("camera_index"),
        "source_type": capture_metadata.get("source_type", role_config.get("source_type", "opencv")),
        "stream_url": capture_metadata.get("stream_url", role_config.get("stream_url")),
        "server_address": capture_metadata.get("server_address", role_config.get("server_address")),
        "port": capture_metadata.get("port", role_config.get("port")),
        "camera_name": capture_metadata.get("camera_name", role_config.get("camera_name")),
        "available": True,
        **metrics,
    }


def _capture_multiview_frames(
    *,
    instruction: str,
    capture_dir: Path,
    base_scene_name: str,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    append_role_original_suffix: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    profile_payload = _resolve_camera_profile_payload(
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        camera_role=camera_role,
        camera_index=camera_index,
        geometry_camera=geometry_camera,
    )
    geometry_role = str(profile_payload["geometry_camera"])
    capture_results: dict[str, Any] = {
        "camera_profile": profile_payload["camera_profile"],
        "geometry_camera": geometry_role,
        "enabled_camera_roles": list(profile_payload["enabled_camera_roles"]),
        "camera_results": {},
    }
    warnings: list[str] = []
    for role in profile_payload["enabled_camera_roles"]:
        role_config = dict(profile_payload["cameras"].get(role, {}))
        scene_name = base_scene_name
        if camera_profile:
            scene_name = f"{base_scene_name}_{role}_original" if append_role_original_suffix else f"{base_scene_name}_{role}"
        try:
            role_result = _capture_role_frame(
                capture_dir=capture_dir,
                scene_name=scene_name,
                instruction=instruction,
                role=role,
                role_config=role_config,
                camera_config=camera_config,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
            )
        except Exception as exc:  # noqa: BLE001
            role_result = {
                "role": role,
                "scene_name": scene_name,
                "image_path": "",
                "metadata_path": "",
                "camera_index": role_config.get("camera_index"),
                "source_type": role_config.get("source_type", "opencv"),
                "stream_url": role_config.get("stream_url"),
                "available": False,
                "frame_width": 0,
                "frame_height": 0,
                "mean_brightness": None,
                "error": str(exc),
            }
            if role == geometry_role:
                raise RuntimeError(f"{role} camera unavailable: {exc}") from exc
            warnings.append(f"{role} camera unavailable: {exc}")
        capture_results["camera_results"][role] = role_result

    geometry_result = capture_results["camera_results"].get(geometry_role)
    if not geometry_result or not geometry_result.get("available"):
        raise RuntimeError(f"geometry_camera '{geometry_role}' is not available")
    if geometry_result["frame_width"] == 640 and geometry_result["frame_height"] == 480:
        warnings.append(f"{geometry_role} camera is 640x480; verify framing before live runs")
    if geometry_result["mean_brightness"] is not None and float(geometry_result["mean_brightness"]) >= 245.0:
        warnings.append(f"{geometry_role} camera appears overexposed (mean_brightness >= 245)")
    return capture_results, warnings


def _build_multiview_summary_fields(capture_results: dict[str, Any]) -> dict[str, Any]:
    geometry_role = str(capture_results.get("geometry_camera", ""))
    camera_results = capture_results.get("camera_results", {})
    geometry_result = dict(camera_results.get(geometry_role) or {})
    fields: dict[str, Any] = {
        "camera_profile": capture_results.get("camera_profile", ""),
        "geometry_camera": geometry_role,
        "enabled_camera_roles": capture_results.get("enabled_camera_roles", []),
        "camera_results": camera_results,
        "top_frame_path": "",
        "hand_frame_path": "",
        "side_frame_path": "",
        "top_source_type": "",
        "hand_source_type": "",
        "side_source_type": "",
        "top_frame_available": False,
        "hand_frame_available": False,
        "side_frame_available": False,
        "top_frame_width": 0,
        "top_frame_height": 0,
        "hand_frame_width": 0,
        "hand_frame_height": 0,
        "side_frame_width": 0,
        "side_frame_height": 0,
        "top_mean_brightness": None,
        "hand_mean_brightness": None,
        "side_mean_brightness": None,
        "hand_camera_available": False,
        "side_camera_available": False,
        "top_camera_available": False,
        "camera_preflight": [],
        "camera_warnings": [],
    }
    for role in ("top", "hand", "side"):
        result = dict(camera_results.get(role) or {})
        fields[f"{role}_frame_path"] = result.get("image_path", "")
        fields[f"{role}_source_type"] = result.get("source_type", "")
        fields[f"{role}_frame_available"] = bool(result.get("available", False))
        fields[f"{role}_frame_width"] = int(result.get("frame_width", 0) or 0)
        fields[f"{role}_frame_height"] = int(result.get("frame_height", 0) or 0)
        fields[f"{role}_mean_brightness"] = result.get("mean_brightness")
        fields[f"{role}_camera_available"] = bool(result.get("available", False))
    if geometry_result:
        fields["original_image_path"] = geometry_result.get("image_path", "")
        fields["image_path"] = geometry_result.get("image_path", "")
        fields["capture_path"] = geometry_result.get("image_path", "")
        fields["capture_metadata_path"] = geometry_result.get("metadata_path", "")
        fields["camera_index"] = geometry_result.get("camera_index")
        fields["top_camera_available"] = fields["top_camera_available"] or geometry_role == "top"
    return fields


def _primitive_execution_mode(primitive: str | None) -> str:
    if primitive is None:
        return "relative_delta"
    if primitive.startswith("move_"):
        return "relative_delta"
    if primitive.endswith("_pose") or primitive == "reach_object_pose":
        return "absolute_pose"
    if primitive in STOP_LIKE_PRIMITIVES or primitive == "centered_candidate":
        return "stop_like"
    return "relative_delta"


def _normalize_execution_mode(execution_mode: str | None, primitive: str | None) -> str:
    mode = str(execution_mode or "").strip()
    if mode in {"relative_delta", "absolute_pose"}:
        return mode
    return _primitive_execution_mode(primitive)


def _normalize_safety_gate_target_name(target_name: str | None) -> str:
    raw = str(target_name or "").strip().lower()
    if not raw:
        return "unknown"
    normalized = raw.replace("-", "_").replace(" ", "_")
    if normalized in {"blue_marked_sponge", "blue_marked_sponge."}:
        return "blue_marked_sponge"
    if normalized in {"pen", "white_box"}:
        return normalized
    return raw if raw in SAFETY_GATE_ALLOWED_TARGET_NAMES else normalized if normalized in SAFETY_GATE_ALLOWED_TARGET_NAMES else "unknown"


def _should_bypass_unknown_target_by_profile(grounding_summary: dict[str, Any]) -> bool:
    target_profile_name = str(grounding_summary.get("target_profile_name") or "").strip()
    locked_bbox = grounding_summary.get("locked_target_bbox_xyxy")
    marker_center = grounding_summary.get("selected_gripper_marker_center_xy")
    return bool(
        target_profile_name
        and bool(grounding_summary.get("locked_target_active", False))
        and (bool(grounding_summary.get("target_candidate_valid", False)) or bool(locked_bbox))
        and (grounding_summary.get("selected_target_bbox_xyxy") or locked_bbox)
        and marker_center
    )


def _is_reach_primitive(primitive: str | None) -> bool:
    return bool(primitive) and primitive.startswith("move_")


def _is_grasp_like_primitive(primitive: str | None) -> bool:
    if not primitive:
        return False
    if primitive.startswith(("close_gripper", "open_gripper", "grasp_close", "lift_after_grasp")):
        return True
    return any(token in primitive for token in ("grasp", "gripper", "wrist"))


def _instruction_requires_grasp_phase(instruction: str | None) -> bool:
    return "grasp" in str(instruction or "").lower()


def _next_grasp_followup_primitive(executed_primitives: list[str]) -> str | None:
    executed = set(executed_primitives)
    if "open_gripper" not in executed:
        return "open_gripper"
    if "wrist_down_small" not in executed:
        return "wrist_down_small"
    if "close_gripper" not in executed and "grasp_close" not in executed:
        return "close_gripper"
    if "lift_after_grasp_small" not in executed:
        return "lift_after_grasp_small"
    return None


def _primitive_is_available(preset_payload: dict[str, Any], primitive_name: str | None) -> bool:
    if not primitive_name:
        return False
    if primitive_name in STOP_LIKE_PRIMITIVES:
        return True
    preset = get_primitive_motor_preset(preset_payload, primitive_name)
    return bool(preset and preset.get("enabled", False))


def _first_available_primitive(preset_payload: dict[str, Any], candidates: list[str]) -> str | None:
    for candidate in candidates:
        if _primitive_is_available(preset_payload, candidate):
            return candidate
    return None


def _build_state_classification_from_grounding_summary(
    grounding_summary: dict[str, Any],
    executed_primitives: list[str],
) -> dict[str, Any]:
    target_visible = bool(grounding_summary.get("target_visible", False))
    target_grid = grounding_summary.get("target_grid") if isinstance(grounding_summary.get("target_grid"), dict) else {}
    x_label = str(target_grid.get("x_label", "unknown") or "unknown").strip().lower()
    y_label = str(target_grid.get("y_label", "unknown") or "unknown").strip().lower()
    confidence = float(grounding_summary.get("confidence", 0.0) or 0.0)
    target_position = x_label if x_label in {"left", "center", "right"} else "unknown"
    selected_primitive = str(grounding_summary.get("final_selected_primitive") or grounding_summary.get("selected_primitive") or "")

    if not target_visible:
        return {
            "target_visible": False,
            "target_position": "unknown",
            "target_distance": "unknown",
            "gripper_state": "unknown",
            "end_effector_relation": "unknown",
            "grasp_readiness": "unknown",
            "risk": "high",
            "reason": "target not visible",
        }

    if y_label == "back":
        target_distance = "too_close"
        end_effector_relation = "past_target"
    elif y_label == "front":
        target_distance = "far"
        end_effector_relation = "in_front_of_target"
    elif target_position == "center" and y_label in {"center", "unknown"}:
        target_distance = "near"
        end_effector_relation = "above_target"
    else:
        target_distance = "unknown"
        end_effector_relation = "unknown"

    gripper_state = "closed" if any(p in {"close_gripper", "grasp_close"} for p in executed_primitives) else "open"
    if target_position != "center" or target_distance != "near":
        grasp_readiness = "not_ready"
    elif "open_gripper" not in executed_primitives:
        grasp_readiness = "not_ready"
    elif "wrist_down_small" not in executed_primitives:
        grasp_readiness = "ready_to_descend"
    elif "close_gripper" not in executed_primitives and "grasp_close" not in executed_primitives:
        grasp_readiness = "ready_to_close"
    else:
        grasp_readiness = "unknown"

    if confidence < 0.6 or target_distance == "too_close" or end_effector_relation == "past_target":
        risk = "high"
    elif target_distance in {"far", "unknown"} or target_position == "unknown":
        risk = "medium"
    else:
        risk = "low"

    if target_distance == "far":
        reason = f"target appears far; selected={selected_primitive}"
    elif target_distance == "too_close":
        reason = f"target appears too close; selected={selected_primitive}"
    elif target_position == "center" and target_distance == "near":
        reason = f"centered near target; selected={selected_primitive}"
    else:
        reason = f"fallback classification from target_grid={target_grid!r}"

    return {
        "target_visible": True,
        "target_position": target_position,
        "target_distance": target_distance,
        "gripper_state": gripper_state,
        "end_effector_relation": end_effector_relation,
        "grasp_readiness": grasp_readiness,
        "risk": risk,
        "reason": reason,
    }


def _select_state_machine_step(
    grounding_summary: dict[str, Any],
    executed_primitives: list[str],
    preset_payload: dict[str, Any],
    *,
    invert_horizontal_primitives: bool = False,
) -> dict[str, Any]:
    geometry_action = str(grounding_summary.get("selected_geometry_action", "") or "").strip()
    requested_geometry_action = geometry_action
    effective_geometry_action = geometry_action
    if invert_horizontal_primitives:
        if geometry_action == "move_left_tiny":
            effective_geometry_action = "move_right_tiny"
        elif geometry_action == "move_right_tiny":
            effective_geometry_action = "move_left_tiny"
    if geometry_action:
        geometry_candidates = {
            "move_forward_tiny": ["move_forward_tiny", "move_forward_small", "stop"],
            "move_left_tiny": ["move_left_tiny", "move_left_small", "stop"],
            "move_right_tiny": ["move_right_tiny", "move_right_small", "stop"],
            "stop": ["stop"],
        }
        selected = _first_available_primitive(
            preset_payload,
            geometry_candidates.get(effective_geometry_action, [effective_geometry_action, "stop"]),
        ) or "stop"
        stop_reason = str(grounding_summary.get("state_machine_stop_reason", "") or "")
        state_machine_phase = "pregrasp_geometry_stop" if selected in STOP_LIKE_PRIMITIVES else f"pregrasp_geometry_{selected}"
        return {
            "selected_primitive": selected,
            "state_machine_phase": state_machine_phase,
            "state_machine_reason": str(grounding_summary.get("pregrasp_geometry_reason", "") or stop_reason or "geometry-guided selection"),
            "state_classification": _build_state_classification_from_grounding_summary(grounding_summary, executed_primitives),
            "completed": bool(selected in STOP_LIKE_PRIMITIVES and stop_reason == "pregrasp_geometry_reached"),
            "requested_geometry_action": requested_geometry_action,
            "effective_geometry_action": effective_geometry_action,
            "horizontal_primitives_inverted": bool(invert_horizontal_primitives),
        }

    state_classification = _build_state_classification_from_grounding_summary(grounding_summary, executed_primitives)
    if not state_classification["target_visible"]:
        return {
            "selected_primitive": "stop",
            "state_machine_phase": "stop",
            "state_machine_reason": state_classification["reason"],
            "state_classification": state_classification,
            "completed": True,
        }

    target_position = state_classification["target_position"]
    target_distance = state_classification["target_distance"]
    end_effector_relation = state_classification["end_effector_relation"]
    executed = set(executed_primitives)

    if target_position == "left":
        candidates = ["move_right_tiny", "move_right_small", "stop"] if invert_horizontal_primitives else ["move_left_tiny", "move_left_small", "stop"]
        selected = _first_available_primitive(preset_payload, candidates) or "stop"
        return {
            "selected_primitive": selected,
            "state_machine_phase": "align_left",
            "state_machine_reason": state_classification["reason"],
            "state_classification": state_classification,
            "completed": selected in STOP_LIKE_PRIMITIVES,
            "requested_geometry_action": "",
            "effective_geometry_action": "",
            "horizontal_primitives_inverted": bool(invert_horizontal_primitives),
        }
    if target_position == "right":
        candidates = ["move_left_tiny", "move_left_small", "stop"] if invert_horizontal_primitives else ["move_right_tiny", "move_right_small", "stop"]
        selected = _first_available_primitive(preset_payload, candidates) or "stop"
        return {
            "selected_primitive": selected,
            "state_machine_phase": "align_right",
            "state_machine_reason": state_classification["reason"],
            "state_classification": state_classification,
            "completed": selected in STOP_LIKE_PRIMITIVES,
            "requested_geometry_action": "",
            "effective_geometry_action": "",
            "horizontal_primitives_inverted": bool(invert_horizontal_primitives),
        }
    if target_distance == "far":
        selected = _first_available_primitive(preset_payload, ["move_forward_tiny", "move_forward_small", "stop"]) or "stop"
        return {
            "selected_primitive": selected,
            "state_machine_phase": "approach_forward",
            "state_machine_reason": state_classification["reason"],
            "state_classification": state_classification,
            "completed": selected in STOP_LIKE_PRIMITIVES,
            "requested_geometry_action": "",
            "effective_geometry_action": "",
            "horizontal_primitives_inverted": bool(invert_horizontal_primitives),
        }
    if target_distance == "too_close" or end_effector_relation == "past_target":
        selected = _first_available_primitive(preset_payload, ["move_back_small", "stop"]) or "stop"
        return {
            "selected_primitive": selected,
            "state_machine_phase": "retreat",
            "state_machine_reason": state_classification["reason"],
            "state_classification": state_classification,
            "completed": selected in STOP_LIKE_PRIMITIVES,
            "requested_geometry_action": "",
            "effective_geometry_action": "",
            "horizontal_primitives_inverted": bool(invert_horizontal_primitives),
        }

    if target_position == "center" and target_distance == "near":
        if "open_gripper" not in executed:
            selected = _first_available_primitive(preset_payload, ["open_gripper", "wrist_down_small", "close_gripper", "lift_after_grasp_small", "stop"]) or "stop"
            phase = "open_gripper"
        elif "wrist_down_small" not in executed:
            selected = _first_available_primitive(preset_payload, ["wrist_down_small", "close_gripper", "lift_after_grasp_small", "stop"]) or "stop"
            phase = "descend"
        elif "close_gripper" not in executed and "grasp_close" not in executed:
            selected = _first_available_primitive(preset_payload, ["close_gripper", "grasp_close", "lift_after_grasp_small", "stop"]) or "stop"
            phase = "close_gripper"
        else:
            selected = _first_available_primitive(preset_payload, ["lift_after_grasp_small", "stop"]) or "stop"
            phase = "lift_after_grasp"
        return {
            "selected_primitive": selected,
            "state_machine_phase": phase,
            "state_machine_reason": state_classification["reason"],
            "state_classification": state_classification,
            "completed": selected in STOP_LIKE_PRIMITIVES,
            "requested_geometry_action": "",
            "effective_geometry_action": "",
            "horizontal_primitives_inverted": bool(invert_horizontal_primitives),
        }

    selected = _first_available_primitive(preset_payload, ["stop", "reobserve_or_stop"]) or "stop"
    return {
        "selected_primitive": selected,
        "state_machine_phase": "fallback_stop",
        "state_machine_reason": state_classification["reason"],
        "state_classification": state_classification,
        "completed": True,
        "requested_geometry_action": "",
        "effective_geometry_action": "",
        "horizontal_primitives_inverted": bool(invert_horizontal_primitives),
    }


def _expand_selected_pen_bbox(
    bbox: list[int] | None,
    *,
    image_width: int,
    image_height: int,
    margin_px: int,
) -> list[int] | None:
    if not bbox or len(bbox) != 4:
        return None
    return _bbox_expand(bbox, image_width=image_width, image_height=image_height, margin=margin_px)


def _expand_selected_pen_bbox_xy(
    bbox: list[int] | None,
    *,
    image_width: int,
    image_height: int,
    margin_x_px: int,
    margin_y_px: int,
) -> list[int] | None:
    if not bbox or len(bbox) != 4:
        return None
    return [
        max(0, int(bbox[0]) - int(margin_x_px)),
        max(0, int(bbox[1]) - int(margin_y_px)),
        min(int(image_width), int(bbox[2]) + int(margin_x_px)),
        min(int(image_height), int(bbox[3]) + int(margin_y_px)),
    ]


def _point_inside_bbox(center_xy: list[float] | None, bbox: list[int] | None) -> bool:
    if not center_xy or len(center_xy) != 2 or not bbox or len(bbox) != 4:
        return False
    x, y = float(center_xy[0]), float(center_xy[1])
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def _resolve_pixel_threshold(
    *,
    px_value: int | float | None,
    ratio_value: float | int | None,
    image_extent: int,
    default_px: int,
) -> int:
    if ratio_value is not None:
        try:
            ratio = float(ratio_value)
        except (TypeError, ValueError):
            ratio = 0.0
        if ratio > 0.0 and image_extent > 0:
            return max(1, int(round(ratio * float(image_extent))))
    if px_value is None:
        return int(default_px)
    return max(1, int(round(float(px_value))))


def _compute_pregrasp_geometry_guidance(
    *,
    grounding_summary: dict[str, Any],
    image_width: int,
    image_height: int,
    x_align_threshold_px: int = DEFAULT_PREGRASP_X_ALIGN_THRESHOLD_PX,
    y_align_threshold_px: int = DEFAULT_PREGRASP_Y_ALIGN_THRESHOLD_PX,
    pregrasp_overlap_margin_px: int = DEFAULT_PREGRASP_OVERLAP_MARGIN_PX,
    pregrasp_overlap_margin_x_px: int = DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX,
    pregrasp_overlap_margin_y_px: int = DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX,
    pregrasp_overlap_margin_x_ratio: float | None = None,
    pregrasp_overlap_margin_y_ratio: float | None = None,
    stop_dx_threshold_px: int = DEFAULT_STOP_DX_THRESHOLD_PX,
    stop_dy_threshold_px: int = DEFAULT_STOP_DY_THRESHOLD_PX,
    stop_dx_threshold_ratio: float | None = None,
    stop_dy_threshold_ratio: float | None = None,
) -> dict[str, Any]:
    pen_valid = bool(grounding_summary.get("pen_candidate_valid", False))
    gripper_valid = bool(grounding_summary.get("gripper_marker_candidate_valid", False))
    pen_center = grounding_summary.get("selected_pen_center_xy")
    marker_center = grounding_summary.get("selected_gripper_marker_center_xy")
    pen_bbox = grounding_summary.get("selected_pen_bbox_xyxy")
    effective_margin_x_px = _resolve_pixel_threshold(
        px_value=pregrasp_overlap_margin_x_px,
        ratio_value=pregrasp_overlap_margin_x_ratio,
        image_extent=image_width,
        default_px=DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX,
    )
    effective_margin_y_px = _resolve_pixel_threshold(
        px_value=pregrasp_overlap_margin_y_px,
        ratio_value=pregrasp_overlap_margin_y_ratio,
        image_extent=image_height,
        default_px=DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX,
    )
    effective_stop_dx_threshold_px = _resolve_pixel_threshold(
        px_value=stop_dx_threshold_px,
        ratio_value=stop_dx_threshold_ratio,
        image_extent=image_width,
        default_px=DEFAULT_STOP_DX_THRESHOLD_PX,
    )
    effective_stop_dy_threshold_px = _resolve_pixel_threshold(
        px_value=stop_dy_threshold_px,
        ratio_value=stop_dy_threshold_ratio,
        image_extent=image_height,
        default_px=DEFAULT_STOP_DY_THRESHOLD_PX,
    )
    expanded_bbox = _expand_selected_pen_bbox_xy(
        pen_bbox,
        image_width=image_width,
        image_height=image_height,
        margin_x_px=effective_margin_x_px,
        margin_y_px=effective_margin_y_px,
    )
    inside_expanded = _point_inside_bbox(marker_center, expanded_bbox)

    result = {
        "pregrasp_dx_px": None,
        "pregrasp_dy_px": None,
        "x_align_threshold_px": int(x_align_threshold_px),
        "y_align_threshold_px": int(y_align_threshold_px),
        "pregrasp_overlap_margin_px": int(pregrasp_overlap_margin_px),
        "pregrasp_overlap_margin_x_px": int(effective_margin_x_px),
        "pregrasp_overlap_margin_y_px": int(effective_margin_y_px),
        "pregrasp_overlap_margin_x_ratio": pregrasp_overlap_margin_x_ratio,
        "pregrasp_overlap_margin_y_ratio": pregrasp_overlap_margin_y_ratio,
        "stop_dx_threshold_px": int(effective_stop_dx_threshold_px),
        "stop_dy_threshold_px": int(effective_stop_dy_threshold_px),
        "stop_dx_threshold_ratio": stop_dx_threshold_ratio,
        "stop_dy_threshold_ratio": stop_dy_threshold_ratio,
        "selected_geometry_action": "",
        "geometry_action": "",
        "state_machine_stop_reason": "",
        "stop_reason": "",
        "expanded_selected_pen_bbox_xyxy": expanded_bbox,
        "expanded_locked_target_bbox_xyxy": expanded_bbox,
        "gripper_marker_center_inside_expanded_pen_bbox": bool(inside_expanded),
        "inside_expanded_bbox": bool(inside_expanded),
        "center_stop_condition_met": False,
        "marker_passed_target_y": False,
        "pregrasp_geometry_valid": False,
        "pregrasp_geometry_reason": "",
    }

    if not pen_valid or not gripper_valid:
        result["pregrasp_geometry_reason"] = "Geometry guidance unavailable: pen or gripper marker candidate is invalid."
        return result
    if not pen_center or not marker_center or not pen_bbox:
        result["pregrasp_geometry_reason"] = "Geometry guidance unavailable: selected centers or pen bbox are missing."
        return result

    dx = float(marker_center[0]) - float(pen_center[0])
    dy = float(marker_center[1]) - float(pen_center[1])
    result["pregrasp_dx_px"] = dx
    result["pregrasp_dy_px"] = dy
    result["pregrasp_geometry_valid"] = True
    center_stop_condition_met = bool(
        inside_expanded
        and abs(dx) <= float(effective_stop_dx_threshold_px)
        and abs(dy) <= float(effective_stop_dy_threshold_px)
    )
    result["center_stop_condition_met"] = center_stop_condition_met

    if abs(dx) > float(x_align_threshold_px):
        if dx > 0:
            result["selected_geometry_action"] = "move_left_tiny"
            result["pregrasp_geometry_reason"] = "Gripper marker is right of the target center; selecting left correction."
        else:
            result["selected_geometry_action"] = "move_right_tiny"
            result["pregrasp_geometry_reason"] = "Gripper marker is left of the target center; selecting right correction."
        result["geometry_action"] = result["selected_geometry_action"]
        return result

    if center_stop_condition_met:
        result["selected_geometry_action"] = "stop"
        result["geometry_action"] = "stop"
        result["state_machine_stop_reason"] = "pregrasp_geometry_reached"
        result["stop_reason"] = "pregrasp_geometry_reached"
        result["pregrasp_geometry_reason"] = "Gripper marker center is inside the expanded target bbox and within center stop thresholds."
        return result

    if dy > float(y_align_threshold_px):
        result["selected_geometry_action"] = "stop"
        result["geometry_action"] = "stop"
        result["state_machine_stop_reason"] = "pregrasp_geometry_marker_passed_target_y"
        result["stop_reason"] = "pregrasp_geometry_marker_passed_target_y"
        result["marker_passed_target_y"] = True
        result["pregrasp_geometry_reason"] = "Gripper marker appears below or past the target in Y; stopping instead of continuing forward."
        return result

    result["selected_geometry_action"] = "move_forward_tiny"
    result["geometry_action"] = "move_forward_tiny"
    result["pregrasp_geometry_reason"] = (
        "X alignment is acceptable and the marker has not yet met the strict stop condition; continuing forward."
    )
    return result


def _update_locked_target_state(
    *,
    grounding_summary: dict[str, Any],
    locked_target_state: dict[str, Any],
    step_index: int,
    static_target: bool = True,
) -> dict[str, Any]:
    state = dict(locked_target_state)
    current_valid = bool(grounding_summary.get("pen_candidate_valid", False))
    current_bbox = grounding_summary.get("selected_pen_bbox_xyxy")
    current_center = grounding_summary.get("selected_pen_center_xy")
    current_confidence = float(grounding_summary.get("vlm_pen_candidate_confidence", 0.0) or 0.0)
    image_width = int(grounding_summary.get("image_width", 0) or 0)
    image_height = int(grounding_summary.get("image_height", 0) or 0)
    state.setdefault("locked_target_bbox_xyxy", None)
    state.setdefault("locked_target_center_xy", None)
    state.setdefault("locked_target_source_step", None)
    state.setdefault("locked_target_source_phase", "")
    state.setdefault("locked_target_confidence", None)
    state.setdefault("locked_target_active", False)

    if current_valid and current_bbox and current_center:
        roi_valid = True
        if image_width > 0 and image_height > 0:
            roi_valid, _ = _validate_pen_candidate_lock_roi(
                {
                    "bbox_xyxy": current_bbox,
                    "center_xy": current_center,
                },
                image_width=image_width,
                image_height=image_height,
                target_profile=grounding_summary.get("target_profile"),
            )
        if roi_valid and (not state["locked_target_active"] or not static_target):
            state["locked_target_bbox_xyxy"] = current_bbox
            state["locked_target_center_xy"] = current_center
            state["locked_target_source_step"] = int(step_index)
            state["locked_target_source_phase"] = "step_loop"
            state["locked_target_confidence"] = current_confidence
            state["locked_target_active"] = True
    return state


def _apply_locked_target_geometry_guidance(
    *,
    grounding_summary: dict[str, Any],
    locked_target_state: dict[str, Any],
    image_width: int,
    image_height: int,
    static_target: bool = True,
) -> dict[str, Any]:
    current_pen_valid = bool(grounding_summary.get("pen_candidate_valid", False))
    current_pen_bbox = grounding_summary.get("selected_pen_bbox_xyxy")
    current_pen_center = grounding_summary.get("selected_pen_center_xy")
    locked_active = bool(locked_target_state.get("locked_target_active", False))
    locked_bbox = locked_target_state.get("locked_target_bbox_xyxy")
    locked_center = locked_target_state.get("locked_target_center_xy")
    geometry_uses_locked_target = bool(locked_active and locked_bbox and locked_center and (static_target or not current_pen_valid))
    chosen_pen_bbox = locked_bbox if geometry_uses_locked_target else current_pen_bbox
    chosen_pen_center = locked_center if geometry_uses_locked_target else current_pen_center
    target_temporarily_occluded = bool(locked_active and not current_pen_valid)

    guidance = _compute_pregrasp_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": bool((locked_active and locked_bbox and locked_center) or current_pen_valid),
            "gripper_marker_candidate_valid": grounding_summary.get("gripper_marker_candidate_valid", False),
            "selected_pen_center_xy": chosen_pen_center,
            "selected_gripper_marker_center_xy": grounding_summary.get("selected_gripper_marker_center_xy"),
            "selected_pen_bbox_xyxy": chosen_pen_bbox,
            "pregrasp_geometry_reason": grounding_summary.get("pregrasp_geometry_reason", ""),
        },
        image_width=image_width,
        image_height=image_height,
        pregrasp_overlap_margin_x_px=int(
            grounding_summary.get("pregrasp_overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX)
        ),
        pregrasp_overlap_margin_y_px=int(
            grounding_summary.get("pregrasp_overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX)
        ),
        pregrasp_overlap_margin_x_ratio=grounding_summary.get("pregrasp_overlap_margin_x_ratio"),
        pregrasp_overlap_margin_y_ratio=grounding_summary.get("pregrasp_overlap_margin_y_ratio"),
        stop_dx_threshold_px=int(grounding_summary.get("stop_dx_threshold_px", DEFAULT_STOP_DX_THRESHOLD_PX)),
        stop_dy_threshold_px=int(grounding_summary.get("stop_dy_threshold_px", DEFAULT_STOP_DY_THRESHOLD_PX)),
        stop_dx_threshold_ratio=grounding_summary.get("stop_dx_threshold_ratio"),
        stop_dy_threshold_ratio=grounding_summary.get("stop_dy_threshold_ratio"),
    )
    guidance["locked_target_bbox_xyxy"] = locked_bbox
    guidance["locked_target_center_xy"] = locked_center
    guidance["locked_target_source_step"] = locked_target_state.get("locked_target_source_step")
    guidance["locked_target_source_phase"] = locked_target_state.get("locked_target_source_phase", "")
    guidance["locked_target_confidence"] = locked_target_state.get("locked_target_confidence")
    guidance["locked_target_active"] = locked_active
    guidance["expanded_locked_target_bbox_xyxy"] = (
        _expand_selected_pen_bbox_xy(
            locked_bbox,
            image_width=image_width,
            image_height=image_height,
            margin_x_px=int(guidance.get("pregrasp_overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX)),
            margin_y_px=int(guidance.get("pregrasp_overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX)),
        )
        if locked_active and locked_bbox
        else None
    )
    guidance["geometry_uses_locked_target"] = geometry_uses_locked_target
    guidance["current_pen_visible_but_locked_target_used"] = bool(current_pen_valid and geometry_uses_locked_target)
    guidance["target_temporarily_occluded"] = target_temporarily_occluded
    guidance["geometry_uses_pre_primitive_locked_target"] = bool(
        geometry_uses_locked_target and str(locked_target_state.get("locked_target_source_phase", "") or "") == "before_pre_primitive"
    )
    guidance["post_pre_primitive_target_visible_cv"] = bool(current_pen_valid)
    if not guidance.get("pregrasp_geometry_valid", False):
        if not bool(locked_active or current_pen_valid):
            guidance["selected_geometry_action"] = "stop"
            guidance["geometry_action"] = "stop"
            guidance["state_machine_stop_reason"] = "target_lock_missing"
            guidance["stop_reason"] = "target_lock_missing"
            guidance["pregrasp_geometry_reason"] = "Target lock is unavailable; stopping instead of falling back to forward motion."
        elif not bool(grounding_summary.get("selected_gripper_marker_center_xy")):
            guidance["selected_geometry_action"] = "stop"
            guidance["geometry_action"] = "stop"
            guidance["state_machine_stop_reason"] = "marker_missing"
            guidance["stop_reason"] = "marker_missing"
            guidance["pregrasp_geometry_reason"] = "Gripper marker is unavailable; stopping instead of falling back to forward motion."
    return guidance


def _resolve_image_center_px(
    *,
    image_width: int,
    image_height: int,
    target_profile: dict[str, Any] | None,
    camera_profile_payload: dict[str, Any] | None,
) -> list[float]:
    target_center_cfg = (target_profile or {}).get("image_center_px")
    camera_center_cfg = (camera_profile_payload or {}).get("image_center_px")
    center_cfg = target_center_cfg if isinstance(target_center_cfg, dict) else camera_center_cfg if isinstance(camera_center_cfg, dict) else {}
    center_x = center_cfg.get("x")
    center_y = center_cfg.get("y")
    if center_x is None:
        center_x = float(image_width) / 2.0 if image_width > 0 else 0.0
    if center_y is None:
        center_y = float(image_height) / 2.0 if image_height > 0 else 0.0
    return [float(center_x), float(center_y)]


def _interpolate_radial_grasp_target_offset_px(
    radius_px: float,
    radial_correction_cfg: dict[str, Any] | None,
) -> float:
    if not isinstance(radial_correction_cfg, dict) or not bool(radial_correction_cfg.get("enabled", False)):
        return 0.0
    raw_points = radial_correction_cfg.get("radius_points", [])
    points: list[tuple[float, float]] = []
    for point in raw_points if isinstance(raw_points, list) else []:
        if not isinstance(point, dict):
            continue
        try:
            points.append((float(point.get("radius_px", 0.0) or 0.0), float(point.get("offset_px", 0.0) or 0.0)))
        except (TypeError, ValueError):
            continue
    if not points:
        return 0.0
    points.sort(key=lambda item: item[0])
    if radius_px <= points[0][0]:
        offset_px = points[0][1]
    elif radius_px >= points[-1][0]:
        offset_px = points[-1][1]
    else:
        offset_px = points[-1][1]
        for index in range(1, len(points)):
            prev_radius, prev_offset = points[index - 1]
            next_radius, next_offset = points[index]
            if prev_radius <= radius_px <= next_radius:
                if next_radius <= prev_radius:
                    offset_px = next_offset
                else:
                    ratio = (radius_px - prev_radius) / (next_radius - prev_radius)
                    offset_px = prev_offset + ratio * (next_offset - prev_offset)
                break
    max_offset_px = float(radial_correction_cfg.get("max_offset_px", 0.0) or 0.0)
    if max_offset_px > 0.0:
        offset_px = min(offset_px, max_offset_px)
    return max(0.0, float(offset_px))


def _center_from_bbox_xyxy(bbox_xyxy: list[int] | list[float] | None) -> list[float] | None:
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        return None
    return [
        (float(bbox_xyxy[0]) + float(bbox_xyxy[2])) / 2.0,
        (float(bbox_xyxy[1]) + float(bbox_xyxy[3])) / 2.0,
    ]


def _shrink_bbox_for_grasp(
    bbox_xyxy: list[int] | list[float] | None,
    shrink_cfg: dict[str, Any] | None,
) -> list[int] | None:
    if not bbox_xyxy or len(bbox_xyxy) != 4:
        return None
    if not isinstance(shrink_cfg, dict) or not bool(shrink_cfg.get("enabled", False)):
        return [int(round(float(value))) for value in bbox_xyxy]
    scale_x = max(0.0, float(shrink_cfg.get("scale_x", 1.0) or 1.0))
    scale_y = max(0.0, float(shrink_cfg.get("scale_y", 1.0) or 1.0))
    anchor = str(shrink_cfg.get("anchor", "center") or "center")
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    if anchor != "center":
        anchor = "center"
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    new_half_width = max(0.5, (width * scale_x) / 2.0)
    new_half_height = max(0.5, (height * scale_y) / 2.0)
    return [
        int(round(center_x - new_half_width)),
        int(round(center_y - new_half_height)),
        int(round(center_x + new_half_width)),
        int(round(center_y + new_half_height)),
    ]


def _compute_grasp_target_metrics(
    *,
    target_center_xy: list[float] | None,
    target_bbox_xyxy: list[int] | None,
    locked_target_bbox_xyxy: list[int] | None,
    marker_center_xy: list[float] | None,
    image_width: int,
    image_height: int,
    target_profile: dict[str, Any] | None,
    camera_profile_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    image_center_px = _resolve_image_center_px(
        image_width=image_width,
        image_height=image_height,
        target_profile=target_profile,
        camera_profile_payload=camera_profile_payload,
    )
    radial_correction_cfg = (
        (target_profile or {}).get("radial_grasp_target_correction")
        if isinstance((target_profile or {}).get("radial_grasp_target_correction"), dict)
        else {}
    )
    correction_enabled = bool(radial_correction_cfg.get("enabled", False))
    shrink_cfg = (
        (target_profile or {}).get("target_bbox_shrink_for_grasp")
        if isinstance((target_profile or {}).get("target_bbox_shrink_for_grasp"), dict)
        else {}
    )
    source_bbox = locked_target_bbox_xyxy if locked_target_bbox_xyxy and len(locked_target_bbox_xyxy) == 4 else target_bbox_xyxy
    grasp_target_box = _shrink_bbox_for_grasp(source_bbox, shrink_cfg)
    grasp_base_center = _center_from_bbox_xyxy(grasp_target_box) or (list(target_center_xy) if target_center_xy and len(target_center_xy) == 2 else None)
    result = {
        "image_center_px": image_center_px,
        "target_center": list(target_center_xy) if target_center_xy and len(target_center_xy) == 2 else None,
        "target_box": [int(round(float(value))) for value in target_bbox_xyxy] if target_bbox_xyxy and len(target_bbox_xyxy) == 4 else None,
        "locked_target_box": [int(round(float(value))) for value in locked_target_bbox_xyxy] if locked_target_bbox_xyxy and len(locked_target_bbox_xyxy) == 4 else None,
        "target_bbox_shrink_for_grasp": dict(shrink_cfg) if isinstance(shrink_cfg, dict) else {"enabled": False, "scale_x": 1.0, "scale_y": 1.0, "anchor": "center"},
        "grasp_target_box": grasp_target_box,
        "grasp_base_center": grasp_base_center,
        "target_image_radius_px": None,
        "radial_grasp_target_correction_enabled": correction_enabled,
        "radial_grasp_target_correction_direction": str(radial_correction_cfg.get("direction", "toward_image_center") or "toward_image_center"),
        "radial_grasp_target_offset_px": 0.0,
        "grasp_target_center": list(grasp_base_center) if grasp_base_center and len(grasp_base_center) == 2 else None,
        "distance_to_target_center_px": None,
        "distance_to_grasp_target_px": None,
    }
    if not grasp_base_center or len(grasp_base_center) != 2:
        return result

    base_x = float(grasp_base_center[0])
    base_y = float(grasp_base_center[1])
    target_x = float(target_center_xy[0]) if target_center_xy and len(target_center_xy) == 2 else base_x
    target_y = float(target_center_xy[1]) if target_center_xy and len(target_center_xy) == 2 else base_y
    image_dx = float(image_center_px[0]) - base_x
    image_dy = float(image_center_px[1]) - base_y
    radius_px = float(math.hypot(image_dx, image_dy))
    result["target_image_radius_px"] = radius_px

    grasp_target_center = [base_x, base_y]
    offset_px = 0.0
    direction = str(radial_correction_cfg.get("direction", "toward_image_center") or "toward_image_center")
    if correction_enabled and radius_px > 0.0 and direction in {"toward_image_center", "away_from_image_center"}:
        offset_px = _interpolate_radial_grasp_target_offset_px(radius_px, radial_correction_cfg)
        if offset_px > 0.0:
            unit_x = image_dx / radius_px
            unit_y = image_dy / radius_px
            if direction == "away_from_image_center":
                unit_x *= -1.0
                unit_y *= -1.0
            grasp_target_center = [
                base_x + unit_x * offset_px,
                base_y + unit_y * offset_px,
            ]
    result["radial_grasp_target_offset_px"] = float(offset_px)
    result["grasp_target_center"] = grasp_target_center

    if marker_center_xy and len(marker_center_xy) == 2:
        marker_x = float(marker_center_xy[0])
        marker_y = float(marker_center_xy[1])
        result["distance_to_target_center_px"] = float(math.hypot(target_x - marker_x, target_y - marker_y))
        result["distance_to_grasp_target_px"] = float(
            math.hypot(float(grasp_target_center[0]) - marker_x, float(grasp_target_center[1]) - marker_y)
        )
    return result


def _augment_grounding_summary_with_grasp_target_metrics(grounding_summary: dict[str, Any]) -> dict[str, Any]:
    target_center_xy = grounding_summary.get("locked_target_center_xy") or grounding_summary.get("selected_target_center_xy")
    metrics = _compute_grasp_target_metrics(
        target_center_xy=target_center_xy,
        target_bbox_xyxy=grounding_summary.get("selected_target_bbox_xyxy") or grounding_summary.get("selected_pen_bbox_xyxy"),
        locked_target_bbox_xyxy=grounding_summary.get("locked_target_bbox_xyxy"),
        marker_center_xy=grounding_summary.get("selected_gripper_marker_center_xy"),
        image_width=int(grounding_summary.get("image_width", 0) or 0),
        image_height=int(grounding_summary.get("image_height", 0) or 0),
        target_profile=grounding_summary.get("target_profile"),
        camera_profile_payload={"image_center_px": grounding_summary.get("image_center_px")},
    )
    grounding_summary.update(metrics)
    return metrics


def _sync_locked_target_fields_to_scene_observer(
    scene_observer_path: str | Path | None,
    grounding_summary: dict[str, Any],
) -> None:
    if not scene_observer_path:
        return
    path = Path(scene_observer_path)
    if not path.exists() or path.is_dir():
        return

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return

    synced_fields = {
        "locked_target_bbox_xyxy": grounding_summary.get("locked_target_bbox_xyxy"),
        "locked_target_center_xy": grounding_summary.get("locked_target_center_xy"),
        "locked_target_source_step": grounding_summary.get("locked_target_source_step"),
        "locked_target_source_phase": grounding_summary.get("locked_target_source_phase", ""),
        "locked_target_confidence": grounding_summary.get("locked_target_confidence"),
        "locked_target_active": bool(grounding_summary.get("locked_target_active", False)),
        "geometry_uses_locked_target": bool(grounding_summary.get("geometry_uses_locked_target", False)),
        "current_pen_visible_but_locked_target_used": bool(
            grounding_summary.get("current_pen_visible_but_locked_target_used", False)
        ),
        "target_temporarily_occluded": bool(grounding_summary.get("target_temporarily_occluded", False)),
        "geometry_uses_pre_primitive_locked_target": bool(
            grounding_summary.get("geometry_uses_pre_primitive_locked_target", False)
        ),
        "pregrasp_dx_px": grounding_summary.get("pregrasp_dx_px"),
        "pregrasp_dy_px": grounding_summary.get("pregrasp_dy_px"),
        "x_align_threshold_px": grounding_summary.get("x_align_threshold_px"),
        "y_align_threshold_px": grounding_summary.get("y_align_threshold_px"),
        "pregrasp_overlap_margin_x_px": grounding_summary.get("pregrasp_overlap_margin_x_px"),
        "pregrasp_overlap_margin_y_px": grounding_summary.get("pregrasp_overlap_margin_y_px"),
        "stop_dx_threshold_px": grounding_summary.get("stop_dx_threshold_px"),
        "stop_dy_threshold_px": grounding_summary.get("stop_dy_threshold_px"),
        "selected_geometry_action": grounding_summary.get("selected_geometry_action", ""),
        "geometry_action": grounding_summary.get("geometry_action", grounding_summary.get("selected_geometry_action", "")),
        "state_machine_stop_reason": grounding_summary.get("state_machine_stop_reason", ""),
        "stop_reason": grounding_summary.get("stop_reason", grounding_summary.get("state_machine_stop_reason", "")),
        "pregrasp_geometry_reason": grounding_summary.get("pregrasp_geometry_reason", ""),
        "expanded_selected_pen_bbox_xyxy": grounding_summary.get("expanded_selected_pen_bbox_xyxy"),
        "expanded_locked_target_bbox_xyxy": grounding_summary.get("expanded_locked_target_bbox_xyxy"),
        "gripper_marker_center_inside_expanded_pen_bbox": bool(
            grounding_summary.get("gripper_marker_center_inside_expanded_pen_bbox", False)
        ),
        "inside_expanded_bbox": bool(grounding_summary.get("inside_expanded_bbox", False)),
        "center_stop_condition_met": bool(grounding_summary.get("center_stop_condition_met", False)),
        "marker_passed_target_y": bool(grounding_summary.get("marker_passed_target_y", False)),
        "pregrasp_geometry_valid": bool(grounding_summary.get("pregrasp_geometry_valid", False)),
    }
    payload.update(synced_fields)
    observation = payload.get("vlm_scene_observation")
    if isinstance(observation, dict):
        observation.update(synced_fields)
        payload["vlm_scene_observation"] = observation
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_lock_pre_primitive_motors(lock_pre_primitive_motors: str | None) -> list[str] | None:
    if lock_pre_primitive_motors is None:
        return None
    raw = str(lock_pre_primitive_motors).strip()
    if raw == "":
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _default_pre_primitive_lock_motors(main_primitive: str | None) -> list[str] | None:
    if _is_reach_primitive(main_primitive):
        return ["wrist_flex", "wrist_roll", "gripper"]
    return None


def _resolve_pre_primitive_lock_motors(
    *,
    pre_primitive: str | None,
    main_primitive: str | None,
    lock_pre_primitive_motors: str | None,
) -> tuple[list[str], str]:
    if not pre_primitive:
        return [], "no_pre_primitive"
    if _is_grasp_like_primitive(main_primitive):
        return [], "primitive_is_grasp_like"
    if not _is_reach_primitive(main_primitive):
        return [], "primitive_not_lockable"
    if lock_pre_primitive_motors is not None:
        raw = str(lock_pre_primitive_motors).strip()
        if raw == "":
            return [], "disabled_by_cli"
        return [part.strip() for part in raw.split(",") if part.strip()], ""
    default_locked = _default_pre_primitive_lock_motors(main_primitive)
    if default_locked is None:
        return [], "primitive_not_lockable"
    return default_locked, ""


def _apply_locked_motors(
    action: dict[str, float],
    *,
    lock_source_target_state: dict[str, Any] | None,
    locked_motors: list[str] | None,
) -> tuple[dict[str, float], dict[str, float], bool]:
    if not locked_motors or not isinstance(lock_source_target_state, dict):
        return dict(action), {}, False
    locked_action = dict(action)
    before_lock = dict(action)
    lock_applied = False
    for motor in locked_motors:
        target_value = None
        for candidate_key in (motor, f"{motor}.pos"):
            if candidate_key not in lock_source_target_state:
                continue
            target_value = lock_source_target_state[candidate_key]
            break
        if target_value is None:
            continue
        try:
            locked_action[f"{motor}.pos"] = float(target_value)
            lock_applied = True
        except Exception:  # noqa: BLE001
            continue
    return locked_action, before_lock, lock_applied


def _filter_reach_primitive_deltas(
    primitive: str | None,
    deltas: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    deltas_before_filter = [
        {"motor": str(item.get("motor", "")).strip(), "delta": float(item.get("delta", 0.0))}
        for item in (deltas or [])
        if isinstance(item, dict)
    ]
    if not _is_reach_primitive(primitive):
        return {
            "enabled": False,
            "filter_name": "",
            "allowed_motors": [],
            "excluded_motors": [],
            "deltas_before_filter": deltas_before_filter,
            "deltas_after_filter": deltas_before_filter,
        }
    deltas_after_filter = [
        delta_item
        for delta_item in deltas_before_filter
        if delta_item["motor"] in REACH_ALLOWED_MOTORS
    ]
    return {
        "enabled": True,
        "filter_name": "reach_allowed_motors_v1",
        "allowed_motors": list(REACH_ALLOWED_MOTORS),
        "excluded_motors": list(REACH_EXCLUDED_MOTORS),
        "deltas_before_filter": deltas_before_filter,
        "deltas_after_filter": deltas_after_filter,
    }


def _state_dict_to_action(state: dict[str, Any] | None, robot: Any | None = None) -> dict[str, float]:
    if not isinstance(state, dict):
        return {}
    action: dict[str, float] = {}
    current_action = build_stop_action_template(robot) if robot is not None else {}
    for key, value in state.items():
        if not isinstance(key, str):
            continue
        action_key = key if key.endswith(".pos") else f"{key}.pos"
        try:
            action[action_key] = float(value)
        except Exception:  # noqa: BLE001
            continue
    if current_action:
        for key, value in current_action.items():
            action.setdefault(key, float(value))
    return action


def load_primitive_motor_presets(
    path: str | Path,
    *,
    validate_only_primitives: set[str] | None = None,
) -> dict[str, Any]:
    preset_path = Path(path)
    if not preset_path.exists():
        raise FileNotFoundError(f"Primitive preset JSON not found: {preset_path}")
    payload = json.loads(preset_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Primitive preset JSON must be an object")
    presets = payload.get("presets")
    primitives = payload.get("primitives")
    source_key = "primitives" if isinstance(primitives, dict) else "presets" if isinstance(presets, dict) else None
    if source_key is None:
        raise ValueError("Primitive preset JSON must contain a non-empty `presets` or `primitives` object")
    preset_entries = payload.get(source_key)
    normalized_presets: dict[str, Any] = {}
    selected_primitives = {str(name).strip() for name in validate_only_primitives or set() if str(name).strip()}
    if selected_primitives:
        for primitive_name in selected_primitives:
            if primitive_name not in preset_entries:
                raise ValueError(f"Preset {primitive_name} not found in primitive preset JSON")
            preset = preset_entries[primitive_name]
            if not isinstance(preset, dict):
                raise ValueError(f"Preset for {primitive_name} must be an object")
            normalized_presets[primitive_name] = _validate_primitive_motor_preset(primitive_name, preset)
    else:
        _reject_unsupported_primitive_catalog_fields(presets)
        _reject_unsupported_primitive_catalog_fields(primitives)
        for primitive_name, preset in preset_entries.items():
            if not isinstance(primitive_name, str) or not primitive_name.strip():
                raise ValueError("Primitive preset names must be non-empty strings")
            if not isinstance(preset, dict):
                raise ValueError(f"Preset for {primitive_name} must be an object")
            normalized_presets[primitive_name] = _validate_primitive_motor_preset(primitive_name, preset)
    return {
        "version": str(payload.get("version", "")),
        "units": str(payload.get("units", "")),
        "description": str(payload.get("description", "")),
        "source": str(payload.get("source", "")),
        "presets": normalized_presets,
        "primitives": normalized_presets,
        "entries_key": source_key,
        "path": str(preset_path),
    }


def _reject_unsupported_primitive_catalog_fields(entries: Any) -> None:
    if not isinstance(entries, dict):
        return
    for primitive_name, preset in entries.items():
        if not isinstance(preset, dict):
            continue
        if "trajectory" in preset or preset.get("trajectory") is not None:
            raise ValueError(f"Preset {primitive_name} trajectory mode is unsupported")


def _validate_primitive_motor_preset(primitive_name: str, preset: dict[str, Any]) -> dict[str, Any]:
    if "trajectory" in preset:
        raise ValueError(f"Preset {primitive_name} trajectory mode is unsupported")
    enabled = bool(preset.get("enabled", False))
    repeat_raw = preset.get("repeat", 1)
    settle_raw = preset.get("settle_s", 0.25)
    execution_mode = _normalize_execution_mode(preset.get("execution_mode"), primitive_name)
    record_mode = str(preset.get("record_mode", "") or ("start_end_pose" if execution_mode == "absolute_pose" else "start_end_delta"))
    deltas = preset.get("deltas")
    target_state = preset.get("target_state")
    if execution_mode == "relative_delta":
        if not isinstance(deltas, list) or not deltas:
            raise ValueError(f"Preset {primitive_name} must contain a non-empty `deltas` list")
    elif execution_mode == "absolute_pose":
        if not isinstance(target_state, dict) or not target_state:
            raise ValueError(f"Preset {primitive_name} must contain a non-empty `target_state` object")
        if deltas is not None and not isinstance(deltas, list):
            raise ValueError(f"Preset {primitive_name} deltas must be a list when provided")
        if deltas is not None and any(not isinstance(item, dict) for item in deltas):
            raise ValueError(f"Preset {primitive_name} deltas entries must be objects")
    else:
        if not isinstance(deltas, list) or not deltas:
            raise ValueError(f"Preset {primitive_name} must contain a non-empty `deltas` list")
    repeat = int(repeat_raw)
    if repeat < 1 or repeat > 20:
        raise ValueError(f"Preset {primitive_name} repeat must be within 1..20")
    settle_s = float(settle_raw)
    if settle_s < 0.0 or settle_s > 2.0:
        raise ValueError(f"Preset {primitive_name} settle_s must be within 0.0..2.0")
    normalized_deltas: list[dict[str, Any]] = []
    for item in deltas or []:
        if not isinstance(item, dict):
            raise ValueError(f"Preset {primitive_name} deltas entries must be objects")
        motor = str(item.get("motor", "")).strip()
        if not motor:
            raise ValueError(f"Preset {primitive_name} delta entries must include motor")
        if motor not in ALLOWED_PRIMITIVE_MOTORS:
            raise ValueError(f"Preset {primitive_name} uses unsupported motor: {motor}")
        try:
            delta = float(item.get("delta"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Preset {primitive_name} delta for motor {motor} must be numeric") from exc
        normalized_deltas.append({"motor": motor, "delta": delta})
    return {
        "enabled": enabled,
        "repeat": repeat,
        "settle_s": settle_s,
        "deltas": normalized_deltas,
        "human_note": str(preset.get("human_note", "")),
        "execution_mode": execution_mode,
        "record_mode": record_mode,
        "start_state": dict(preset["start_state"]) if isinstance(preset.get("start_state"), dict) else None,
        "end_state": dict(preset["end_state"]) if isinstance(preset.get("end_state"), dict) else None,
        "target_state": dict(target_state) if isinstance(target_state, dict) else None,
        "leader_start_state": dict(preset["leader_start_state"]) if isinstance(preset.get("leader_start_state"), dict) else None,
        "leader_end_state": dict(preset["leader_end_state"]) if isinstance(preset.get("leader_end_state"), dict) else None,
        "follower_start_state": dict(preset["follower_start_state"]) if isinstance(preset.get("follower_start_state"), dict) else None,
        "follower_end_state": dict(preset["follower_end_state"]) if isinstance(preset.get("follower_end_state"), dict) else None,
        "sample_count": preset.get("sample_count"),
        "recorded_at": str(preset.get("recorded_at", "")),
    }


def get_primitive_motor_preset(preset_payload: dict[str, Any], primitive_name: str) -> dict[str, Any] | None:
    presets = preset_payload.get("primitives")
    if not isinstance(presets, dict):
        presets = preset_payload.get("presets")
    if not isinstance(presets, dict):
        presets = {}
    preset = presets.get(primitive_name)
    if not isinstance(preset, dict):
        return None
    return preset


def _load_primitive_catalog_raw(path: str | Path) -> dict[str, Any]:
    preset_path = Path(path)
    if not preset_path.exists():
        raise FileNotFoundError(f"Primitive preset JSON not found: {preset_path}")
    payload = json.loads(preset_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Primitive preset JSON must be an object")
    presets = payload.get("presets")
    primitives = payload.get("primitives")
    if not isinstance(presets, dict) and not isinstance(primitives, dict):
        raise ValueError("Primitive preset JSON must contain a non-empty `presets` or `primitives` object")
    return payload


def _motor_state_from_observation(observation: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(observation, dict):
        return {}
    return {
        key.removesuffix(".pos"): float(value)
        for key, value in observation.items()
        if key.endswith(".pos")
    }


def _compute_state_deltas(
    start_state: dict[str, float],
    end_state: dict[str, float],
) -> list[dict[str, float]]:
    deltas: list[dict[str, float]] = []
    for motor, start_value in sorted(start_state.items()):
        end_value = float(end_state.get(motor, start_value))
        delta = float(end_value - start_value)
        if abs(delta) > 1e-9:
            deltas.append({"motor": motor, "delta": round(delta, 6)})
    return deltas


def is_stop_like_primitive(primitive: str | None) -> bool:
    if primitive is None:
        return False
    return primitive in STOP_LIKE_PRIMITIVES


def snapshot_robot_state(robot: Any) -> dict[str, Any] | None:
    if robot is None or not hasattr(robot, "get_observation"):
        return None
    try:
        observation = robot.get_observation()
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(observation, dict):
        return None
    state_keys = sorted(key for key in observation if key.endswith(".pos"))
    if not state_keys:
        return None
    return {
        "state_keys": state_keys,
        "state_values": [float(observation[key]) for key in state_keys],
    }


def _snapshot_to_action(snapshot: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(snapshot, dict):
        return {}
    state_keys = list(snapshot.get("state_keys", []))
    state_values = [float(value) for value in snapshot.get("state_values", [])]
    return {
        str(key): float(value)
        for key, value in zip(state_keys, state_values)
        if isinstance(key, str) and key.endswith(".pos")
    }


def hold_robot_current_pose(
    robot: Any,
    *,
    hold_s: float,
    control_hz: float,
) -> dict[str, Any]:
    if robot is None or not hasattr(robot, "get_observation") or not hasattr(robot, "send_action"):
        return {
            "hold_executed": False,
            "hold_state": None,
            "hold_action": {},
            "hold_send_action_count": 0,
            "hold_error": "robot_hold_api_unavailable",
        }
    if hold_s < 0:
        raise ValueError("stop_hold_s must be non-negative")
    if control_hz <= 0:
        raise ValueError("absolute_pose_control_hz must be positive for hold-after-stop")
    hold_state = snapshot_robot_state(robot)
    hold_action = _snapshot_to_action(hold_state)
    if not hold_action:
        return {
            "hold_executed": False,
            "hold_state": hold_state,
            "hold_action": {},
            "hold_send_action_count": 0,
            "hold_error": "hold_state_unavailable",
        }
    control_period = 1.0 / float(control_hz)
    hold_deadline = time.perf_counter() + float(hold_s)
    hold_send_action_count = 0
    while True:
        robot.send_action(dict(hold_action))
        hold_send_action_count += 1
        if hold_s <= 0:
            break
        now = time.perf_counter()
        if now >= hold_deadline:
            break
        time.sleep(min(control_period, max(hold_deadline - now, 0.0)))
    return {
        "hold_executed": True,
        "hold_state": hold_state,
        "hold_action": hold_action,
        "hold_send_action_count": hold_send_action_count,
        "hold_error": "",
    }


def _parse_primitive_name_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _is_forbidden_post_stop_grasp_primitive(primitive: str) -> bool:
    lowered = str(primitive or "").strip().lower()
    return lowered.startswith(("lift_after_grasp", "close_gripper_check"))


def _allowed_post_stop_grasp_motors_for_primitive(primitive: str) -> list[str]:
    lowered = str(primitive or "").strip().lower()
    if "open" in lowered or "close" in lowered:
        return ["gripper"]
    if "lower" in lowered or "wrist" in lowered:
        return ["wrist_flex", "shoulder_lift", "elbow_flex"]
    return ["gripper", "wrist_flex", "shoulder_lift", "elbow_flex"]


def _is_forbidden_fixed_approach_primitive(primitive: str) -> bool:
    lowered = str(primitive or "").strip().lower()
    return lowered.startswith("lift_after_grasp")


def _build_filtered_action_from_allowed_motors(
    follower_start_state: dict[str, float],
    leader_start_state: dict[str, float],
    leader_current_state: dict[str, float],
    *,
    allowed_motors: list[str],
    max_relative_delta: float,
) -> tuple[dict[str, float], list[dict[str, float]], bool]:
    action = {f"{motor}.pos": float(value) for motor, value in follower_start_state.items()}
    follower_deltas: list[dict[str, float]] = []
    limit_hit = False
    for motor in allowed_motors:
        if motor not in follower_start_state or motor not in leader_start_state or motor not in leader_current_state:
            continue
        delta = float(leader_current_state[motor] - leader_start_state[motor])
        if abs(delta) > float(max_relative_delta):
            delta = math.copysign(float(max_relative_delta), delta)
            limit_hit = True
        action[f"{motor}.pos"] = float(follower_start_state[motor] + delta)
        follower_deltas.append({"motor": motor, "delta": round(delta, 6)})
    return action, follower_deltas, limit_hit


def _run_post_stop_grasp_prefix_primitives(
    *,
    robot: Any,
    prefix_primitives: list[str],
    preset_payload: dict[str, Any],
    absolute_pose_duration_s: float,
    absolute_pose_hold_s: float,
    absolute_pose_control_hz: float,
    absolute_pose_tolerance: float | None,
    absolute_pose_send_mode: str,
    absolute_pose_wait_until_reached: bool,
    absolute_pose_reach_tolerance: float,
    absolute_pose_max_wait_s: float,
    relative_delta_duration_s: float,
    relative_delta_control_hz: float,
) -> tuple[bool, list[dict[str, Any]], dict[str, float] | None]:
    results: list[dict[str, Any]] = []
    final_state: dict[str, float] | None = None
    for primitive in prefix_primitives:
        preset = get_primitive_motor_preset(preset_payload, primitive)
        result: dict[str, Any] = {
            "primitive": primitive,
            "executed": False,
            "status": "",
            "state_before": None,
            "state_after": None,
            "motion_observation": {},
        }
        if _is_forbidden_post_stop_grasp_primitive(primitive):
            result["status"] = "forbidden_primitive"
            results.append(result)
            return False, results, final_state
        if preset is None:
            result["status"] = "preset_missing"
            results.append(result)
            return False, results, final_state
        if not bool(preset.get("enabled", False)):
            result["status"] = "preset_disabled"
            results.append(result)
            return False, results, final_state
        try:
            motion_result = execute_primitive_preset_motion(
                robot,
                primitive,
                preset,
                absolute_pose_duration_s=absolute_pose_duration_s,
                absolute_pose_hold_s=absolute_pose_hold_s,
                absolute_pose_control_hz=absolute_pose_control_hz,
                absolute_pose_tolerance=absolute_pose_tolerance,
                absolute_pose_send_mode=absolute_pose_send_mode,
                absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                relative_delta_duration_s=relative_delta_duration_s,
                relative_delta_control_hz=relative_delta_control_hz,
                lock_source_target_state=None,
                locked_motors=None,
                lock_skipped_reason="post_stop_grasp_record_prefix",
            )
            result["executed"] = True
            result["status"] = "ok"
            result["state_before"] = motion_result.get("current_state_before")
            result["state_after"] = motion_result.get("current_state_after")
            result["motion_observation"] = motion_result.get("motion_observation", {})
            final_state = _motor_state_from_observation(_snapshot_to_action(motion_result.get("current_state_after")))
            motion_obs = motion_result.get("motion_observation") or {}
            if bool(motion_obs.get("motion_too_small")) or motion_obs.get("motion_observable_candidate") is False:
                result["status"] = "no_motion"
                results.append(result)
                return False, results, final_state
        except Exception as exc:  # noqa: BLE001
            result["status"] = "error"
            result["error"] = str(exc)
            results.append(result)
            return False, results, final_state
        results.append(result)
    return True, results, final_state


def record_post_stop_grasp_primitive_from_stop_pose(
    *,
    primitive_name: str,
    robot: Any,
    leader_port: str,
    output_path: str | Path,
    leader_id: str = "so101_leader",
    record_seconds: float = 3.0,
    sample_hz: float = 10.0,
    settle_s: float = 0.25,
    enabled: bool = True,
    record_run_dir: str | Path | None = None,
    record_mode: str = "leader_delta_only",
    record_delay_s: float = 0.0,
    max_relative_delta: float = 4.0,
    prefix_primitives: str | list[str] | None = None,
    preset_payload: dict[str, Any] | None = None,
    absolute_pose_duration_s: float = 3.0,
    absolute_pose_hold_s: float = 1.0,
    absolute_pose_control_hz: float = 20.0,
    absolute_pose_tolerance: float | None = None,
    absolute_pose_send_mode: str = "interpolate",
    absolute_pose_wait_until_reached: bool = False,
    absolute_pose_reach_tolerance: float = 3.0,
    absolute_pose_max_wait_s: float = 2.0,
    relative_delta_duration_s: float = 0.0,
    relative_delta_control_hz: float = 20.0,
) -> tuple[dict[str, Any], Path, Path]:
    if not primitive_name:
        raise ValueError("primitive_name is required")
    if record_seconds <= 0:
        raise ValueError("record_seconds must be positive")
    if sample_hz <= 0:
        raise ValueError("sample_hz must be positive")
    if settle_s < 0 or settle_s > 2.0:
        raise ValueError("settle_s must be within 0.0..2.0")
    if record_delay_s < 0:
        raise ValueError("record_delay_s must be non-negative")
    if max_relative_delta <= 0:
        raise ValueError("max_relative_delta must be positive")
    if robot is None or not hasattr(robot, "get_observation"):
        raise RuntimeError("Robot is required for post-stop grasp primitive recording")
    record_mode = str(record_mode or "leader_delta_only").strip().lower()
    if record_mode not in {"leader_delta_only", "teleop_mirror"}:
        raise ValueError("record_mode must be leader_delta_only or teleop_mirror")
    resolved_prefix_primitives = _parse_primitive_name_list(prefix_primitives)

    output_path = Path(output_path)
    record_run_dir = Path(record_run_dir) if record_run_dir else DEFAULT_PRIMITIVE_RECORD_LOG_DIR / f"post_stop_grasp_record_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    record_run_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    leader_config = SOLeaderTeleopConfig(id=leader_id, port=leader_port, use_degrees=True)
    leader = None
    leader_samples: list[dict[str, float]] = []
    follower_samples: list[dict[str, Any]] = []
    try:
        leader = make_teleoperator_from_config(leader_config)
        leader.connect(calibrate=False)
        prefix_results: list[dict[str, Any]] = []
        prefix_success = True
        prefix_start_state = _motor_state_from_observation(robot.get_observation())
        if resolved_prefix_primitives:
            if not isinstance(preset_payload, dict):
                raise ValueError("preset_payload is required when prefix_primitives are specified")
            prefix_success, prefix_results, prefix_end_state = _run_post_stop_grasp_prefix_primitives(
                robot=robot,
                prefix_primitives=resolved_prefix_primitives,
                preset_payload=preset_payload,
                absolute_pose_duration_s=absolute_pose_duration_s,
                absolute_pose_hold_s=absolute_pose_hold_s,
                absolute_pose_control_hz=absolute_pose_control_hz,
                absolute_pose_tolerance=absolute_pose_tolerance,
                absolute_pose_send_mode=absolute_pose_send_mode,
                absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                relative_delta_duration_s=relative_delta_duration_s,
                relative_delta_control_hz=relative_delta_control_hz,
            )
            if not prefix_success:
                summary = {
                    "recording": False,
                    "primitive_name": primitive_name,
                    "source": "post_stop_leader_recorded",
                    "record_mode": record_mode,
                    "post_stop_grasp_record_prefix_primitives": resolved_prefix_primitives,
                    "post_stop_grasp_record_prefix_results": prefix_results,
                    "post_stop_grasp_record_prefix_success": False,
                    "post_stop_grasp_record_start_after_prefix_state": prefix_end_state,
                    "post_stop_grasp_recording_success": False,
                    "post_stop_grasp_recording_skipped_reason": "prefix_failed",
                    "run_dir": str(record_run_dir),
                }
                summary_path = record_run_dir / "summary.json"
                markdown_path = record_run_dir / "summary.md"
                summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
                markdown_path.write_text("# post-stop grasp primitive recording skipped\n", encoding="utf-8")
                return summary, summary_path, markdown_path
        if record_delay_s > 0:
            print(f"post-stop grasp teleop recording will start in {record_delay_s:.1f}s")
            time.sleep(float(record_delay_s))
        leader_start = _motor_state_from_observation(leader.get_action())
        follower_start_raw = robot.get_observation()
        follower_start = _motor_state_from_observation(follower_start_raw)
        allowed_motors = _allowed_post_stop_grasp_motors_for_primitive(primitive_name)
        teleop_mirror_enabled = record_mode == "teleop_mirror"
        leader_samples.append(dict(leader_start))
        follower_samples.append(dict(follower_start))
        mirrored_actions_sent = 0
        teleop_limit_hit = False
        deadline = time.perf_counter() + float(record_seconds)
        sample_period = 1.0 / float(sample_hz)
        while time.perf_counter() < deadline:
            leader_current = _motor_state_from_observation(leader.get_action())
            leader_samples.append(dict(leader_current))
            if teleop_mirror_enabled:
                action_to_send, _, limit_hit = _build_filtered_action_from_allowed_motors(
                    follower_start,
                    leader_start,
                    leader_current,
                    allowed_motors=allowed_motors,
                    max_relative_delta=float(max_relative_delta),
                )
                if action_to_send and hasattr(robot, "send_action"):
                    robot.send_action(action_to_send)
                    mirrored_actions_sent += 1
                teleop_limit_hit = teleop_limit_hit or limit_hit
            follower_samples.append(_motor_state_from_observation(robot.get_observation()))
            time.sleep(min(sample_period, max(deadline - time.perf_counter(), 0.0)))
        leader_end = _motor_state_from_observation(leader.get_action())
        follower_end_raw = robot.get_observation()
        follower_end = _motor_state_from_observation(follower_end_raw)
        leader_deltas = _compute_state_deltas(leader_start, leader_end)
        follower_deltas = _compute_state_deltas(follower_start, follower_end)
        follower_motion_max_abs = max((abs(float(item["delta"])) for item in follower_deltas), default=0.0)
        effective_deltas = follower_deltas if teleop_mirror_enabled else (follower_deltas or leader_deltas)
        recording_success = bool(
            effective_deltas and (
                follower_motion_max_abs >= DEFAULT_POST_STOP_GRASP_MIN_ABS_DELTA
                if teleop_mirror_enabled
                else True
            )
        )
        skipped_reason = ""
        if not effective_deltas:
            skipped_reason = "no_motion"
        elif teleop_mirror_enabled and follower_motion_max_abs < DEFAULT_POST_STOP_GRASP_MIN_ABS_DELTA:
            skipped_reason = "max_abs_delta_too_small"
        if not recording_success:
            summary = {
                "recording": False,
                "primitive_name": primitive_name,
                "source": "post_stop_leader_recorded",
                "record_mode": record_mode,
                "teleop_mirror_enabled": teleop_mirror_enabled,
                "teleop_mirror_allowed_motors": allowed_motors,
                "teleop_mirror_follower_start_state": follower_start,
                "teleop_mirror_follower_end_state": follower_end,
                "teleop_mirror_follower_deltas": follower_deltas,
                "post_stop_grasp_recording_success": False,
                "post_stop_grasp_recording_max_abs_delta": follower_motion_max_abs,
                "post_stop_grasp_recording_skipped_reason": skipped_reason,
                "post_stop_grasp_record_delay_s": float(record_delay_s),
                "post_stop_grasp_record_seconds": float(record_seconds),
                "post_stop_grasp_record_prefix_primitives": resolved_prefix_primitives,
                "post_stop_grasp_record_prefix_results": prefix_results,
                "post_stop_grasp_record_prefix_success": bool(prefix_success),
                "post_stop_grasp_record_start_after_prefix_state": follower_start,
                "run_dir": str(record_run_dir),
            }
            summary_path = record_run_dir / "summary.json"
            markdown_path = record_run_dir / "summary.md"
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            markdown_path.write_text("# post-stop grasp primitive recording skipped\n", encoding="utf-8")
            return summary, summary_path, markdown_path
        primitive_entry = {
            "enabled": bool(enabled),
            "source": "post_stop_leader_recorded",
            "execution_mode": "relative_delta",
            "record_mode": "post_stop_teleop_mirror" if teleop_mirror_enabled else "post_stop_start_end_delta",
            "record_seconds": float(record_seconds),
            "sample_hz": float(sample_hz),
            "repeat": 1,
            "settle_s": float(settle_s),
            "start_state": leader_start,
            "end_state": leader_end,
            "target_state": leader_end,
            "leader_start_state": leader_start,
            "leader_end_state": leader_end,
            "follower_start_state": follower_start,
            "follower_end_state": follower_end,
            "deltas": effective_deltas,
            "human_note": f"Recorded from held post-stop pose for {primitive_name}.",
            "recorded_at": datetime.now().isoformat(),
            "sample_count": len(leader_samples),
            "post_stop_pose_recording": True,
            "post_stop_grasp_record_mode": record_mode,
            "teleop_mirror_allowed_motors": allowed_motors,
            "teleop_mirror_enabled": teleop_mirror_enabled,
        }
        catalog = _default_leader_recorded_catalog()
        if output_path.exists():
            existing = _load_primitive_catalog_raw(output_path)
            catalog.update(
                {
                    "version": existing.get("version", catalog["version"]),
                    "units": existing.get("units", catalog["units"]),
                    "description": existing.get("description", catalog["description"]),
                    "source": existing.get("source", catalog["source"]),
                    "record_mode": existing.get("record_mode", catalog["record_mode"]),
                }
            )
            catalog["presets"] = dict(existing.get("presets", {}))
            catalog["primitives"] = catalog["presets"]
        catalog["presets"][primitive_name] = primitive_entry
        catalog["primitives"] = catalog["presets"]
        output_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

        summary = {
            "recording": True,
            "primitive_name": primitive_name,
            "source": "post_stop_leader_recorded",
            "execution_mode": "relative_delta",
            "record_mode": record_mode,
            "leader_port": leader_port,
            "record_seconds": float(record_seconds),
            "sample_hz": float(sample_hz),
            "settle_s": float(settle_s),
            "enabled": bool(enabled),
            "deltas": effective_deltas,
            "leader_deltas": leader_deltas,
            "leader_start_state": leader_start,
            "leader_end_state": leader_end,
            "follower_start_state": follower_start,
            "follower_end_state": follower_end,
            "follower_motion_deltas": follower_deltas,
            "follower_motion_max_abs_delta": follower_motion_max_abs,
            "post_stop_grasp_recording_success": True,
            "post_stop_grasp_recording_max_abs_delta": follower_motion_max_abs,
            "post_stop_grasp_recording_skipped_reason": "",
            "post_stop_grasp_record_delay_s": float(record_delay_s),
            "post_stop_grasp_record_seconds": float(record_seconds),
            "post_stop_grasp_record_prefix_primitives": resolved_prefix_primitives,
            "post_stop_grasp_record_prefix_results": prefix_results,
            "post_stop_grasp_record_prefix_success": bool(prefix_success),
            "post_stop_grasp_record_start_after_prefix_state": follower_start,
            "teleop_mirror_enabled": teleop_mirror_enabled,
            "teleop_mirror_allowed_motors": allowed_motors,
            "teleop_mirror_follower_start_state": follower_start,
            "teleop_mirror_follower_end_state": follower_end,
            "teleop_mirror_follower_deltas": follower_deltas,
            "teleop_mirror_actions_sent": mirrored_actions_sent,
            "teleop_mirror_limit_hit": teleop_limit_hit,
            "saved_to": str(output_path),
            "run_dir": str(record_run_dir),
            "primitive_entry": primitive_entry,
        }
        summary_path = record_run_dir / "summary.json"
        markdown_path = record_run_dir / "summary.md"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path.write_text("# post-stop grasp primitive recording\n", encoding="utf-8")
        return summary, summary_path, markdown_path
    except KeyboardInterrupt:
        try:
            stop_motion(robot)
        except Exception:  # noqa: BLE001
            pass
        summary = {
            "recording": False,
            "primitive_name": primitive_name,
            "source": "post_stop_leader_recorded",
            "record_mode": record_mode,
            "post_stop_grasp_recording_success": False,
            "post_stop_grasp_recording_skipped_reason": "interrupted",
            "post_stop_grasp_record_delay_s": float(record_delay_s),
            "post_stop_grasp_record_seconds": float(record_seconds),
            "post_stop_grasp_record_prefix_primitives": resolved_prefix_primitives,
            "run_dir": str(record_run_dir),
        }
        summary_path = record_run_dir / "summary.json"
        markdown_path = record_run_dir / "summary.md"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path.write_text("# post-stop grasp primitive recording interrupted\n", encoding="utf-8")
        return summary, summary_path, markdown_path
    finally:
        if leader is not None and getattr(leader, "is_connected", False):
            try:
                leader.disconnect()
            except Exception:  # noqa: BLE001
                pass


def _run_post_stop_grasp_sequence(
    *,
    robot: Any,
    primitives: list[str],
    preset_payload: dict[str, Any],
    primitive_source: str,
    absolute_pose_duration_s: float,
    absolute_pose_hold_s: float,
    absolute_pose_control_hz: float,
    absolute_pose_tolerance: float | None,
    absolute_pose_send_mode: str,
    absolute_pose_wait_until_reached: bool,
    absolute_pose_reach_tolerance: float,
    absolute_pose_max_wait_s: float,
    relative_delta_duration_s: float,
    relative_delta_control_hz: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for primitive in primitives:
        results.append(
            _execute_post_stop_grasp_primitive(
                robot=robot,
                primitive=primitive,
                preset_payload=preset_payload,
                primitive_source=primitive_source,
                absolute_pose_duration_s=absolute_pose_duration_s,
                absolute_pose_hold_s=absolute_pose_hold_s,
                absolute_pose_control_hz=absolute_pose_control_hz,
                absolute_pose_tolerance=absolute_pose_tolerance,
                absolute_pose_send_mode=absolute_pose_send_mode,
                absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                relative_delta_duration_s=relative_delta_duration_s,
                relative_delta_control_hz=relative_delta_control_hz,
                lock_skipped_reason="post_stop_grasp_sequence",
            )
        )
    return results


def _execute_post_stop_grasp_primitive(
    *,
    robot: Any,
    primitive: str,
    preset_payload: dict[str, Any],
    primitive_source: str,
    absolute_pose_duration_s: float,
    absolute_pose_hold_s: float,
    absolute_pose_control_hz: float,
    absolute_pose_tolerance: float | None,
    absolute_pose_send_mode: str,
    absolute_pose_wait_until_reached: bool,
    absolute_pose_reach_tolerance: float,
    absolute_pose_max_wait_s: float,
    relative_delta_duration_s: float,
    relative_delta_control_hz: float,
    lock_skipped_reason: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "primitive": primitive,
        "executed": False,
        "status": "",
        "state_before": None,
        "state_after": None,
        "execution_mode": "",
        "motion_observation": {},
        "error": "",
    }
    if _is_forbidden_post_stop_grasp_primitive(primitive):
        result["status"] = "forbidden_primitive"
        return result
    preset = get_primitive_motor_preset(preset_payload, primitive)
    if preset is None:
        result["status"] = "preset_missing"
        return result
    if not bool(preset.get("enabled", False)):
        result["status"] = "preset_disabled"
        return result
    try:
        motion_result = execute_primitive_preset_motion(
            robot,
            primitive,
            preset,
            absolute_pose_duration_s=absolute_pose_duration_s,
            absolute_pose_hold_s=absolute_pose_hold_s,
            absolute_pose_control_hz=absolute_pose_control_hz,
            absolute_pose_tolerance=absolute_pose_tolerance,
            absolute_pose_send_mode=absolute_pose_send_mode,
            absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
            absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
            absolute_pose_max_wait_s=absolute_pose_max_wait_s,
            relative_delta_duration_s=relative_delta_duration_s,
            relative_delta_control_hz=relative_delta_control_hz,
            lock_source_target_state=None,
            locked_motors=None,
            lock_skipped_reason=lock_skipped_reason,
        )
        result.update(
            {
                "executed": True,
                "status": "ok",
                "state_before": motion_result.get("current_state_before"),
                "state_after": motion_result.get("current_state_after"),
                "execution_mode": motion_result.get("execution_mode", ""),
                "motion_observation": motion_result.get("motion_observation", {}),
                "primitive_source": primitive_source,
                "send_action_count": motion_result.get("send_action_count"),
            }
        )
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["error"] = str(exc)
    return result


def _parse_side_gap_roi(roi_value: str | list[int] | tuple[int, ...] | None) -> list[int] | None:
    if roi_value is None:
        return None
    if isinstance(roi_value, str):
        raw = roi_value.strip()
        if not raw:
            return None
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 4:
            raise ValueError("side-gap ROI must have format x_min,y_min,x_max,y_max")
        return [int(float(part)) for part in parts]
    if isinstance(roi_value, (list, tuple)) and len(roi_value) == 4:
        return [int(float(part)) for part in roi_value]
    raise ValueError("side-gap ROI must be a 4-value string/list/tuple")


def _detect_side_gap_target_blue_sponge_marker(
    image_path: Path,
    *,
    roi_xyxy: list[int] | None,
    blue_min_area: float,
    blue_max_area: float,
) -> dict[str, Any]:
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return {
            "side_target_detection": "blue_sponge_marker",
            "side_target_box": None,
            "side_target_center": None,
            "side_target_top": None,
            "side_target_bottom": None,
            "side_target_candidates": [],
            "side_target_reject_reasons": ["opencv_unavailable_for_side_target"],
        }
    image = cv2.imread(str(image_path))
    if image is None:
        return {
            "side_target_detection": "blue_sponge_marker",
            "side_target_box": None,
            "side_target_center": None,
            "side_target_top": None,
            "side_target_bottom": None,
            "side_target_candidates": [],
            "side_target_reject_reasons": ["failed_to_read_side_image"],
        }
    image_height, image_width = image.shape[:2]
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv_image, np.array((85, 40, 40), dtype=np.uint8), np.array((140, 255, 255), dtype=np.uint8))
    kernel = np.ones((7, 7), dtype=np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    reject_reasons: list[str] = []
    candidates: list[dict[str, Any]] = []
    scored: list[tuple[tuple[float, float], dict[str, Any]]] = []
    roi = roi_xyxy
    roi_center_x = None if not roi else (float(roi[0]) + float(roi[2])) / 2.0
    roi_center_y = None if not roi else (float(roi[1]) + float(roi[3])) / 2.0
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, w, h = cv2.boundingRect(contour)
        bbox = [int(x), int(y), int(x + w), int(y + h)]
        center = [float(x + (w / 2.0)), float(y + (h / 2.0))]
        candidate = {
            "bbox_xyxy": bbox,
            "center_xy": center,
            "area_px": area,
            "reject_reason": "",
        }
        if area < float(blue_min_area):
            candidate["reject_reason"] = "blue_area_too_small"
        elif area > float(blue_max_area):
            candidate["reject_reason"] = "blue_area_too_large"
        elif roi and not (roi[0] <= center[0] <= roi[2] and roi[1] <= center[1] <= roi[3]):
            candidate["reject_reason"] = "outside_target_roi"
        if candidate["reject_reason"]:
            reject_reasons.append(candidate["reject_reason"])
            candidates.append(candidate)
            continue
        bbox_width = max(1, bbox[2] - bbox[0])
        bbox_height = max(1, bbox[3] - bbox[1])
        expand_x = max(8, int(round(bbox_width * 0.45)))
        expand_y = max(8, int(round(bbox_height * 0.35)))
        expanded_bbox = [
            max(0, bbox[0] - expand_x),
            max(0, bbox[1] - expand_y),
            min(image_width - 1, bbox[2] + expand_x),
            min(image_height - 1, bbox[3] + expand_y),
        ]
        candidate["expanded_bbox_xyxy"] = expanded_bbox
        candidates.append(candidate)
        center_distance = (
            math.hypot(center[0] - roi_center_x, center[1] - roi_center_y)
            if roi_center_x is not None and roi_center_y is not None
            else 0.0
        )
        scored.append(((-area, center_distance), candidate))
    if not scored:
        return {
            "side_target_detection": "blue_sponge_marker",
            "side_target_box": None,
            "side_target_center": None,
            "side_target_top": None,
            "side_target_bottom": None,
            "side_target_candidates": candidates,
            "side_target_reject_reasons": reject_reasons or ["no_valid_blue_target_candidates"],
        }
    scored.sort(key=lambda item: item[0])
    chosen = scored[0][1]
    chosen_bbox = list(chosen.get("expanded_bbox_xyxy") or chosen["bbox_xyxy"])
    chosen_center = [
        (float(chosen_bbox[0]) + float(chosen_bbox[2])) / 2.0,
        (float(chosen_bbox[1]) + float(chosen_bbox[3])) / 2.0,
    ]
    return {
        "side_target_detection": "blue_sponge_marker",
        "side_target_box": chosen_bbox,
        "side_target_center": chosen_center,
        "side_target_top": float(chosen_bbox[1]),
        "side_target_bottom": float(chosen_bbox[3]),
        "side_target_candidates": candidates,
        "side_target_reject_reasons": reject_reasons,
    }


def _estimate_side_gap_from_image(
    image_path: Path,
    *,
    target_profile: dict[str, Any],
    side_gap_target_detection: str = "",
    side_gap_target_roi: str | list[int] | tuple[int, ...] | None = None,
    side_gap_horizontal_margin_px: float = 40.0,
    side_gap_blue_min_area: float = 50.0,
    side_gap_blue_max_area: float = 20000.0,
    gripper_tip_detection: str = "",
    debug_white_tip_shape: bool = False,
    red_marker_min_area: float = 20.0,
    red_marker_max_area: float = 3000.0,
    red_marker_max_above_target_px: float = 220.0,
    red_marker_max_below_target_px: float = 80.0,
    previous_gripper_tip_center_xy: list[float] | None = None,
) -> dict[str, Any]:
    # Frozen experimental path: keep this side-camera analysis only for explicit CLI opt-in.
    # Main experiments should prefer top-camera approach plus mechanically tolerant grasp primitives.
    geometry = _detect_pen_and_gripper_marker_geometry_from_image(image_path, target_profile=target_profile)
    target_candidates = list(geometry.get("cv_target_candidates", []))
    marker_candidates = list(geometry.get("cv_gripper_marker_candidates", []))
    target_detection_mode = str(side_gap_target_detection or "").strip().lower()
    target_candidate = target_candidates[0] if target_candidates else None
    marker_candidate = marker_candidates[0] if marker_candidates else None
    roi_xyxy = _parse_side_gap_roi(side_gap_target_roi)
    side_target_detection_result = {
        "side_target_detection": target_detection_mode or "cv_target_candidate",
        "side_target_box": target_candidate.get("bbox_xyxy") if isinstance(target_candidate, dict) else None,
        "side_target_center": target_candidate.get("center_xy") if isinstance(target_candidate, dict) else None,
        "side_target_top": float(target_candidate.get("bbox_xyxy")[1]) if isinstance(target_candidate, dict) and target_candidate.get("bbox_xyxy") else None,
        "side_target_bottom": float(target_candidate.get("bbox_xyxy")[3]) if isinstance(target_candidate, dict) and target_candidate.get("bbox_xyxy") else None,
        "side_target_candidates": target_candidates,
        "side_target_reject_reasons": [],
    }
    if target_detection_mode == "blue_sponge_marker":
        side_target_detection_result = _detect_side_gap_target_blue_sponge_marker(
            image_path,
            roi_xyxy=roi_xyxy,
            blue_min_area=side_gap_blue_min_area,
            blue_max_area=side_gap_blue_max_area,
        )
    target_bbox = side_target_detection_result.get("side_target_box")
    marker_bbox = marker_candidate.get("bbox_xyxy") if isinstance(marker_candidate, dict) else None
    target_center = side_target_detection_result.get("side_target_center")
    marker_center = marker_candidate.get("center_xy") if isinstance(marker_candidate, dict) else None
    target_top_y = side_target_detection_result.get("side_target_top")
    target_bottom_y = side_target_detection_result.get("side_target_bottom")
    gripper_tip_detection = str(gripper_tip_detection or "").strip().lower()
    side_gap_reject_reasons: list[str] = list(side_target_detection_result.get("side_target_reject_reasons", []))
    red_marker_candidates: list[dict[str, Any]] = []
    side_gripper_tip_box = None
    side_gripper_tip_center = None
    gripper_tip_x = None
    gripper_tip_y = None
    detection_mode = gripper_tip_detection or "marker_bbox_bottom"
    side_horizontal_gap_px = None
    side_vertical_gap_px = None
    side_grasp_x_range = None
    side_horizontal_aligned = None
    side_white_tip_box = None
    side_white_tip_center = None
    side_white_tip_candidates: list[dict[str, Any]] = []
    side_white_tip_reject_reasons: list[str] = []
    image = None
    if target_bbox and len(target_bbox) == 4:
        horizontal_margin_px = max(0.0, float(side_gap_horizontal_margin_px))
        side_grasp_x_range = [
            float(target_bbox[0]) - horizontal_margin_px,
            float(target_bbox[2]) + horizontal_margin_px,
        ]
    if detection_mode == "red_marker":
        if not target_bbox or not target_center or target_top_y is None or target_bottom_y is None:
            side_gap_reject_reasons.append("side_target_detection_failed")
        else:
            try:
                import cv2
            except Exception:  # noqa: BLE001
                side_gap_reject_reasons.append("opencv_unavailable_for_red_marker")
            else:
                image = cv2.imread(str(image_path))
                if image is None:
                    side_gap_reject_reasons.append("failed_to_read_side_image")
                else:
                    image_height, image_width = image.shape[:2]
                    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                    lower_red_mask = cv2.inRange(hsv_image, np.array((0, 90, 70), dtype=np.uint8), np.array((10, 255, 255), dtype=np.uint8))
                    upper_red_mask = cv2.inRange(hsv_image, np.array((170, 90, 70), dtype=np.uint8), np.array((180, 255, 255), dtype=np.uint8))
                    red_mask = cv2.bitwise_or(lower_red_mask, upper_red_mask)
                    kernel = np.ones((5, 5), dtype=np.uint8)
                    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
                    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
                    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    scored_candidates: list[tuple[tuple[float, float, float], dict[str, Any]]] = []
                    target_center_x = float(target_center[0]) if target_center and len(target_center) == 2 else None
                    for contour in contours:
                        area = float(cv2.contourArea(contour))
                        x, y, w, h = cv2.boundingRect(contour)
                        candidate = {
                            "bbox_xyxy": [int(x), int(y), int(x + w), int(y + h)],
                            "center_xy": [float(x + (w / 2.0)), float(y + (h / 2.0))],
                            "area_px": area,
                            "reject_reason": "",
                        }
                        red_marker_candidates.append(candidate)
                        cx, cy = candidate["center_xy"]
                        if area < float(red_marker_min_area):
                            candidate["reject_reason"] = "area_too_small"
                        elif area > float(red_marker_max_area):
                            candidate["reject_reason"] = "area_too_large"
                        elif target_top_y is not None and cy < float(target_top_y) - float(red_marker_max_above_target_px):
                            candidate["reject_reason"] = "too_far_above_target"
                        elif target_bottom_y is not None and cy > float(target_bottom_y) + float(red_marker_max_below_target_px):
                            candidate["reject_reason"] = "too_far_below_target"
                        elif side_grasp_x_range and len(side_grasp_x_range) == 2 and (
                            float(cx) < float(side_grasp_x_range[0]) - max(20.0, float(image_width) * 0.03)
                            or float(cx) > float(side_grasp_x_range[1]) + max(20.0, float(image_width) * 0.03)
                        ):
                            candidate["reject_reason"] = "outside_target_x_range"
                        elif target_center_x is not None and abs(float(cx) - float(target_center_x)) > max(50.0, float(image_width) * 0.18):
                            candidate["reject_reason"] = "too_far_from_target_x"
                        if candidate["reject_reason"]:
                            side_gap_reject_reasons.append(candidate["reject_reason"])
                            continue
                        previous_distance = (
                            _center_distance_px(previous_gripper_tip_center_xy, candidate["center_xy"])
                            if previous_gripper_tip_center_xy
                            else None
                        )
                        target_center_distance = (
                            _center_distance_px(target_center, candidate["center_xy"])
                            if target_center
                            else None
                        )
                        prev_priority = float(previous_distance) if previous_distance is not None else float("inf")
                        vertical_priority = abs(float(cy) - float(target_top_y)) if target_top_y is not None else 0.0
                        target_priority = float(target_center_distance) if target_center_distance is not None else float("inf")
                        scored_candidates.append(((prev_priority, vertical_priority, target_priority), candidate))
                    if scored_candidates:
                        scored_candidates.sort(key=lambda item: item[0])
                        chosen = scored_candidates[0][1]
                        side_gripper_tip_box = list(chosen["bbox_xyxy"])
                        side_gripper_tip_center = list(chosen["center_xy"])
                        gripper_tip_x = float(side_gripper_tip_center[0])
                        gripper_tip_y = float(side_gripper_tip_center[1])
                    else:
                        side_gap_reject_reasons.append("no_valid_red_marker_candidates")
    if debug_white_tip_shape:
        if not target_bbox or len(target_bbox) != 4:
            side_white_tip_reject_reasons.append("side_target_detection_failed")
        else:
            try:
                import cv2
            except Exception:  # noqa: BLE001
                side_white_tip_reject_reasons.append("opencv_unavailable_for_white_tip")
            else:
                if image is None:
                    image = cv2.imread(str(image_path))
                if image is None:
                    side_white_tip_reject_reasons.append("failed_to_read_side_image")
                else:
                    image_height, image_width = image.shape[:2]
                    roi_margin_x = 120
                    roi_margin_y = 110
                    roi_x_min = max(0, int(float(target_bbox[0]) - roi_margin_x))
                    roi_y_min = max(0, int(float(target_bbox[1]) - roi_margin_y))
                    roi_x_max = min(image_width, int(float(target_bbox[2]) + roi_margin_x))
                    roi_y_max = min(image_height, int(float(target_bbox[3]) + roi_margin_y))
                    reference_tip_center = side_gripper_tip_center or previous_gripper_tip_center_xy
                    if reference_tip_center and len(reference_tip_center) == 2:
                        roi_x_min = max(0, min(roi_x_min, int(float(reference_tip_center[0]) - 80)))
                        roi_y_min = max(0, min(roi_y_min, int(float(reference_tip_center[1]) - 80)))
                        roi_x_max = min(image_width, max(roi_x_max, int(float(reference_tip_center[0]) + 80)))
                        roi_y_max = min(image_height, max(roi_y_max, int(float(reference_tip_center[1]) + 80)))
                    if roi_x_max > roi_x_min and roi_y_max > roi_y_min:
                        roi_image = image[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
                        hsv_roi = cv2.cvtColor(roi_image, cv2.COLOR_BGR2HSV)
                        white_mask_hsv = cv2.inRange(
                            hsv_roi,
                            np.array((0, 0, 180), dtype=np.uint8),
                            np.array((180, 70, 255), dtype=np.uint8),
                        )
                        white_mask_bgr = cv2.inRange(
                            roi_image,
                            np.array((235, 235, 235), dtype=np.uint8),
                            np.array((255, 255, 255), dtype=np.uint8),
                        )
                        white_mask = cv2.bitwise_and(white_mask_hsv, white_mask_bgr)
                        kernel = np.ones((3, 3), dtype=np.uint8)
                        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
                        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
                        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        scored_white_candidates: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []
                        for contour in contours:
                            area = float(cv2.contourArea(contour))
                            x, y, w, h = cv2.boundingRect(contour)
                            bbox = [int(roi_x_min + x), int(roi_y_min + y), int(roi_x_min + x + w), int(roi_y_min + y + h)]
                            center_xy = [float(bbox[0] + bbox[2]) / 2.0, float(bbox[1] + bbox[3]) / 2.0]
                            aspect_ratio = float(max(w, h) / max(1.0, float(min(w, h))))
                            candidate = {
                                "bbox_xyxy": bbox,
                                "center_xy": center_xy,
                                "area_px": area,
                                "aspect_ratio": aspect_ratio,
                                "reject_reason": "",
                            }
                            side_white_tip_candidates.append(candidate)
                            target_distance = _center_distance_px(target_center, center_xy) if target_center else None
                            if area < 20.0:
                                candidate["reject_reason"] = "white_tip_area_too_small"
                            elif area > 6000.0:
                                candidate["reject_reason"] = "white_tip_area_too_large"
                            elif max(w, h) < 10:
                                candidate["reject_reason"] = "white_tip_bbox_too_small"
                            elif aspect_ratio < 1.4:
                                candidate["reject_reason"] = "white_tip_not_slender"
                            elif target_distance is not None and float(target_distance) > 260.0:
                                candidate["reject_reason"] = "white_tip_too_far_from_target"
                            elif target_bottom_y is not None and float(center_xy[1]) > float(target_bottom_y) + 40.0:
                                candidate["reject_reason"] = "white_tip_below_target"
                            if candidate["reject_reason"]:
                                side_white_tip_reject_reasons.append(candidate["reject_reason"])
                                continue
                            reference_distance = (
                                _center_distance_px(reference_tip_center, center_xy)
                                if reference_tip_center and len(reference_tip_center) == 2
                                else None
                            )
                            target_distance_value = float(target_distance) if target_distance is not None else float("inf")
                            ref_distance_value = float(reference_distance) if reference_distance is not None else float("inf")
                            vertical_priority = abs(float(center_xy[1]) - float(target_top_y)) if target_top_y is not None else 0.0
                            size_priority = abs(float(area) - 600.0)
                            scored_white_candidates.append(
                                ((target_distance_value, ref_distance_value, vertical_priority, size_priority), candidate)
                            )
                        if scored_white_candidates:
                            scored_white_candidates.sort(key=lambda item: item[0])
                            chosen_white_candidate = scored_white_candidates[0][1]
                            side_white_tip_box = list(chosen_white_candidate["bbox_xyxy"])
                            side_white_tip_center = list(chosen_white_candidate["center_xy"])
                        elif not side_white_tip_reject_reasons:
                            side_white_tip_reject_reasons.append("no_white_tip_candidates")
                    else:
                        side_white_tip_reject_reasons.append("white_tip_roi_invalid")
    if gripper_tip_y is None and marker_bbox and len(marker_bbox) == 4:
        if detection_mode != "red_marker":
            gripper_tip_y = float(marker_bbox[3])
            gripper_tip_x = float((marker_bbox[0] + marker_bbox[2]) / 2.0)
            side_gripper_tip_box = list(marker_bbox)
            side_gripper_tip_center = [gripper_tip_x, gripper_tip_y]
        else:
            side_gap_reject_reasons.append("red_marker_not_detected")
    vertical_gap_px = None
    detection_confidence = 0.0
    if target_top_y is not None and gripper_tip_y is not None and target_center and side_gripper_tip_center:
        vertical_gap_px = float(target_top_y - gripper_tip_y)
        side_vertical_gap_px = vertical_gap_px
        if side_grasp_x_range and len(side_grasp_x_range) == 2:
            grasp_x_min = float(side_grasp_x_range[0])
            grasp_x_max = float(side_grasp_x_range[1])
            tip_x = float(side_gripper_tip_center[0])
            if tip_x < grasp_x_min:
                side_horizontal_gap_px = float(grasp_x_min - tip_x)
                side_horizontal_aligned = False
            elif tip_x > grasp_x_max:
                side_horizontal_gap_px = float(tip_x - grasp_x_max)
                side_horizontal_aligned = False
            else:
                side_horizontal_gap_px = 0.0
                side_horizontal_aligned = True
        detection_confidence = 1.0
    return {
        "target_candidate": target_candidate,
        "marker_candidate": marker_candidate,
        "target_bbox_xyxy": target_bbox,
        "marker_bbox_xyxy": marker_bbox,
        "target_center_xy": target_center,
        "marker_center_xy": marker_center,
        "target_top_y": target_top_y,
        "target_bottom_y": target_bottom_y,
        "side_target_detection": side_target_detection_result.get("side_target_detection"),
        "side_target_box": target_bbox,
        "side_target_center": target_center,
        "side_target_top": target_top_y,
        "side_target_bottom": target_bottom_y,
        "side_target_candidates": side_target_detection_result.get("side_target_candidates", []),
        "side_gripper_tip_box": side_gripper_tip_box,
        "side_gripper_tip_center": side_gripper_tip_center,
        "gripper_tip_x": gripper_tip_x,
        "gripper_tip_y": gripper_tip_y,
        "side_gap_gripper_tip_detection": detection_mode,
        "side_gap_reject_reasons": side_gap_reject_reasons,
        "red_marker_candidates": red_marker_candidates,
        "side_gap_debug_white_tip_shape": bool(debug_white_tip_shape),
        "side_white_tip_box": side_white_tip_box,
        "side_white_tip_center": side_white_tip_center,
        "side_white_tip_candidates": side_white_tip_candidates,
        "side_white_tip_reject_reasons": side_white_tip_reject_reasons,
        "side_gap_horizontal_margin_px": float(max(0.0, float(side_gap_horizontal_margin_px))),
        "side_gap_red_marker_max_above_target_px": float(red_marker_max_above_target_px),
        "side_gap_red_marker_max_below_target_px": float(red_marker_max_below_target_px),
        "side_grasp_x_range": side_grasp_x_range,
        "side_horizontal_aligned": side_horizontal_aligned,
        "side_horizontal_gap_px": side_horizontal_gap_px,
        "side_vertical_gap_px": side_vertical_gap_px,
        "vertical_gap_px": vertical_gap_px,
        "detection_confidence": detection_confidence,
        "geometry": geometry,
    }


def _annotate_side_gap_debug_image(
    *,
    image_path: str | Path,
    debug_image_path: str | Path,
    observation: dict[str, Any],
    selected_lower_primitive: str,
    stop_reason: str,
) -> None:
    raw_image_path = str(image_path or "").strip()
    raw_debug_path = str(debug_image_path or "").strip()
    if not raw_image_path or not raw_debug_path:
        return
    source_path = Path(raw_image_path)
    output_path = Path(raw_debug_path)
    if not source_path.exists() or source_path.is_dir():
        return
    image = Image.open(source_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    target_bbox = observation.get("target_bbox_xyxy")
    side_target_box = observation.get("side_target_box") or target_bbox
    side_target_candidates = list(observation.get("side_target_candidates", []))
    marker_bbox = observation.get("marker_bbox_xyxy")
    side_gripper_tip_box = (
        observation.get("side_gripper_tip_box")
        or observation.get("gripper_tip_box")
        or marker_bbox
    )
    side_gripper_tip_center = (
        observation.get("side_gripper_tip_center")
        or observation.get("gripper_tip_center")
    )
    target_center = observation.get("target_center_xy")
    side_target_center = observation.get("side_target_center") or target_center
    marker_center = observation.get("marker_center_xy")
    target_top_y = observation.get("target_top_y")
    target_bottom_y = observation.get("side_target_bottom")
    gripper_tip_y = observation.get("gripper_tip_y")
    gripper_tip_x = observation.get("gripper_tip_x")
    side_grasp_x_range = observation.get("side_grasp_x_range")
    side_horizontal_aligned = observation.get("side_horizontal_aligned")
    side_gap_horizontal_margin_px = observation.get("side_gap_horizontal_margin_px")
    side_horizontal_gap_px = observation.get("side_horizontal_gap_px")
    side_vertical_gap_px = observation.get("side_vertical_gap_px", observation.get("vertical_gap_px"))
    red_marker_candidates = list(observation.get("red_marker_candidates", []))
    side_white_tip_box = observation.get("side_white_tip_box")
    side_white_tip_center = observation.get("side_white_tip_center")
    side_white_tip_candidates = list(observation.get("side_white_tip_candidates", []))
    side_white_tip_reject_reasons = list(observation.get("side_white_tip_reject_reasons", []))
    reject_reasons = list(observation.get("side_gap_reject_reasons", []))
    for candidate in side_target_candidates:
        bbox = candidate.get("expanded_bbox_xyxy") or candidate.get("bbox_xyxy")
        if bbox and len(bbox) == 4:
            draw.rectangle(bbox, outline=(160, 220, 255), width=1)
    if side_target_box and len(side_target_box) == 4:
        draw.rectangle(side_target_box, outline=(0, 160, 255), width=3)
        draw.text((side_target_box[0] + 4, max(0, side_target_box[1] - 16)), "SIDE_TARGET_BOX", fill=(0, 160, 255))
    elif target_bbox and len(target_bbox) == 4:
        draw.rectangle(target_bbox, outline=(0, 160, 255), width=3)
        draw.text((target_bbox[0] + 4, max(0, target_bbox[1] - 16)), "SIDE_TARGET", fill=(0, 160, 255))
    if marker_bbox and len(marker_bbox) == 4:
        draw.rectangle(marker_bbox, outline=(255, 0, 255), width=3)
        draw.text((marker_bbox[0] + 4, max(0, marker_bbox[1] - 16)), "SIDE_GRIPPER", fill=(255, 0, 255))
    for candidate in red_marker_candidates:
        bbox = candidate.get("bbox_xyxy")
        if bbox and len(bbox) == 4:
            draw.rectangle(bbox, outline=(255, 150, 150), width=1)
            reject_reason = str(candidate.get("reject_reason", "") or "")
            if reject_reason:
                draw.text((bbox[0] + 2, max(0, bbox[1] - 10)), reject_reason, fill=(255, 150, 150))
    for candidate in side_white_tip_candidates:
        bbox = candidate.get("bbox_xyxy")
        if bbox and len(bbox) == 4:
            draw.rectangle(bbox, outline=(220, 220, 220), width=1)
            reject_reason = str(candidate.get("reject_reason", "") or "")
            if reject_reason:
                draw.text((bbox[0] + 2, bbox[3] + 2), reject_reason, fill=(210, 210, 210))
    if side_target_center and len(side_target_center) == 2:
        tx, ty = side_target_center
        draw.ellipse((tx - 4, ty - 4, tx + 4, ty + 4), fill=(0, 160, 255))
        draw.text((tx + 6, ty - 10), "SIDE_TARGET_CENTER", fill=(0, 160, 255))
    elif target_center and len(target_center) == 2:
        tx, ty = target_center
        draw.ellipse((tx - 4, ty - 4, tx + 4, ty + 4), fill=(0, 160, 255))
        draw.text((tx + 6, ty - 10), "TARGET_CENTER", fill=(0, 160, 255))
    if side_gripper_tip_box and len(side_gripper_tip_box) == 4:
        draw.rectangle(side_gripper_tip_box, outline=(255, 0, 0), width=3)
    elif marker_bbox and len(marker_bbox) == 4:
        draw.rectangle(marker_bbox, outline=(255, 0, 0), width=3)
    if (
        (gripper_tip_x is None or gripper_tip_y is None)
        and side_gripper_tip_center
        and len(side_gripper_tip_center) == 2
    ):
        gripper_tip_x = side_gripper_tip_center[0]
        gripper_tip_y = side_gripper_tip_center[1]
    if gripper_tip_y is not None and gripper_tip_x is not None:
        draw.ellipse((gripper_tip_x - 4, gripper_tip_y - 4, gripper_tip_x + 4, gripper_tip_y + 4), fill=(255, 0, 0))
        draw.text((gripper_tip_x + 6, gripper_tip_y - 10), "SIDE_GRIPPER_TIP", fill=(255, 0, 0))
        if side_target_center and target_top_y is not None:
            draw.line([(gripper_tip_x, gripper_tip_y), (gripper_tip_x, target_top_y)], fill=(255, 140, 0), width=3)
    if side_target_box and target_top_y is not None:
        draw.line([(side_target_box[0], target_top_y), (side_target_box[2], target_top_y)], fill=(0, 255, 255), width=2)
        draw.text((side_target_box[2] + 6, target_top_y - 10), "SIDE_TARGET_TOP", fill=(0, 255, 255))
    if side_target_box and target_bottom_y is not None:
        draw.line([(side_target_box[0], target_bottom_y), (side_target_box[2], target_bottom_y)], fill=(0, 220, 180), width=2)
        draw.text((side_target_box[2] + 6, target_bottom_y - 10), "SIDE_TARGET_BOTTOM", fill=(0, 220, 180))
    if side_grasp_x_range and len(side_grasp_x_range) == 2:
        grasp_x_min = float(side_grasp_x_range[0])
        grasp_x_max = float(side_grasp_x_range[1])
        line_y_min = float(side_target_box[1]) if side_target_box and len(side_target_box) == 4 else 0.0
        line_y_max = float(side_target_box[3]) if side_target_box and len(side_target_box) == 4 else float(image.height - 1)
        draw.line([(grasp_x_min, line_y_min), (grasp_x_min, line_y_max)], fill=(255, 235, 0), width=2)
        draw.line([(grasp_x_max, line_y_min), (grasp_x_max, line_y_max)], fill=(255, 235, 0), width=2)
        draw.text((grasp_x_min + 4, max(0.0, line_y_min - 18.0)), "SIDE_GRASP_X_RANGE", fill=(255, 235, 0))
    if (
        side_target_center
        and len(side_target_center) == 2
        and side_gripper_tip_center
        and len(side_gripper_tip_center) == 2
    ):
        draw.line([tuple(side_target_center), tuple(side_gripper_tip_center)], fill=(255, 255, 0), width=2)
    if side_white_tip_box and len(side_white_tip_box) == 4:
        draw.rectangle(side_white_tip_box, outline=(80, 255, 80), width=2)
        draw.text((side_white_tip_box[0] + 4, max(0, side_white_tip_box[1] - 16)), "SIDE_WHITE_TIP", fill=(80, 255, 80))
    if side_white_tip_center and len(side_white_tip_center) == 2:
        wx, wy = side_white_tip_center
        draw.ellipse((wx - 4, wy - 4, wx + 4, wy + 4), fill=(80, 255, 80))
        if side_gripper_tip_center and len(side_gripper_tip_center) == 2:
            draw.line([tuple(side_gripper_tip_center), tuple(side_white_tip_center)], fill=(120, 255, 120), width=2)
    draw.text((12, 12), f"lower_primitive={selected_lower_primitive}", fill=(255, 220, 120))
    draw.text((12, 34), f"vertical_gap_px={side_vertical_gap_px}", fill=(255, 220, 120))
    draw.text((12, 56), f"horizontal_gap_px={side_horizontal_gap_px}", fill=(255, 220, 120))
    draw.text((12, 78), f"horizontal_aligned={side_horizontal_aligned} margin_px={side_gap_horizontal_margin_px}", fill=(255, 220, 120))
    draw.text((12, 100), f"target_detection={observation.get('side_target_detection', '')} tip_detection={observation.get('side_gap_gripper_tip_detection', '')}", fill=(255, 220, 120))
    draw.text((12, 122), f"white_tip_debug={bool(observation.get('side_gap_debug_white_tip_shape', False))} white_tip_found={bool(side_white_tip_center)}", fill=(220, 255, 220))
    if stop_reason:
        draw.text((12, 144), f"stop_reason={stop_reason}", fill=(255, 120, 120))
    if reject_reasons:
        draw.text((12, 166), f"rejects={','.join(reject_reasons[:3])}", fill=(255, 150, 150))
    if side_white_tip_reject_reasons:
        draw.text((12, 188), f"white_tip_rejects={','.join(side_white_tip_reject_reasons[:3])}", fill=(220, 220, 220))
    image.save(output_path)


def _capture_side_gap_observation(
    *,
    instruction: str,
    capture_dir: Path,
    scene_name: str,
    side_gap_camera_role: str,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    target_profile: dict[str, Any],
    debug: bool,
    side_gap_target_detection: str = "",
    side_gap_target_roi: str | list[int] | tuple[int, ...] | None = None,
    side_gap_horizontal_margin_px: float = 40.0,
    side_gap_blue_min_area: float = 50.0,
    side_gap_blue_max_area: float = 20000.0,
    gripper_tip_detection: str = "",
    debug_white_tip_shape: bool = False,
    red_marker_min_area: float = 20.0,
    red_marker_max_area: float = 3000.0,
    red_marker_max_above_target_px: float = 220.0,
    red_marker_max_below_target_px: float = 80.0,
    previous_gripper_tip_center_xy: list[float] | None = None,
) -> dict[str, Any]:
    # Frozen experimental path: do not use in the default grasp pipeline.
    capture_results, warnings = _capture_multiview_frames(
        instruction=instruction,
        capture_dir=capture_dir,
        base_scene_name=scene_name,
        camera_role=camera_role,
        camera_config=camera_config,
        camera_index=camera_index,
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        geometry_camera=geometry_camera,
        append_role_original_suffix=True,
    )
    side_result = dict(capture_results.get("camera_results", {}).get(side_gap_camera_role) or {})
    if not bool(side_result.get("available", False)):
        return {
            "available": False,
            "warnings": warnings,
            "image_path": "",
            "debug_image_path": "",
            "stop_reason": "side_camera_unavailable",
        }
    image_path = Path(str(side_result.get("image_path") or ""))
    observation = _estimate_side_gap_from_image(
        image_path,
        target_profile=target_profile,
        side_gap_target_detection=side_gap_target_detection,
        side_gap_target_roi=side_gap_target_roi,
        side_gap_horizontal_margin_px=side_gap_horizontal_margin_px,
        side_gap_blue_min_area=side_gap_blue_min_area,
        side_gap_blue_max_area=side_gap_blue_max_area,
        gripper_tip_detection=gripper_tip_detection,
        debug_white_tip_shape=debug_white_tip_shape,
        red_marker_min_area=red_marker_min_area,
        red_marker_max_area=red_marker_max_area,
        red_marker_max_above_target_px=red_marker_max_above_target_px,
        red_marker_max_below_target_px=red_marker_max_below_target_px,
        previous_gripper_tip_center_xy=previous_gripper_tip_center_xy,
    )
    debug_image_path = capture_dir / f"{scene_name}_{side_gap_camera_role}_gap_debug.png"
    if debug:
        _annotate_side_gap_debug_image(
            image_path=image_path,
            debug_image_path=debug_image_path,
            observation=observation,
            selected_lower_primitive="",
            stop_reason="",
        )
    return {
        "available": True,
        "warnings": warnings,
        "image_path": str(image_path),
        "debug_image_path": str(debug_image_path) if debug else "",
        **observation,
    }


def _run_side_gap_post_stop_grasp_sequence(
    *,
    robot: Any,
    instruction: str,
    capture_dir: Path,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    side_gap_camera_role: str,
    lower_primitives: list[str],
    target_gap_px: float,
    max_lower_steps: int,
    min_detection_confidence: float,
    debug: bool,
    close_on_success: bool,
    side_gap_target_detection: str = "",
    side_gap_target_roi: str | list[int] | tuple[int, ...] | None = None,
    side_gap_horizontal_margin_px: float = 40.0,
    side_gap_blue_min_area: float = 50.0,
    side_gap_blue_max_area: float = 20000.0,
    gripper_tip_detection: str = "",
    debug_white_tip_shape: bool = False,
    red_marker_min_area: float = 20.0,
    red_marker_max_area: float = 3000.0,
    red_marker_max_above_target_px: float = 220.0,
    red_marker_max_below_target_px: float = 80.0,
    target_profile: dict[str, Any] | None = None,
    preset_payload: dict[str, Any] | None = None,
    primitive_source: str = "",
    absolute_pose_duration_s: float = 3.0,
    absolute_pose_hold_s: float = 1.0,
    absolute_pose_control_hz: float = 20.0,
    absolute_pose_tolerance: float | None = None,
    absolute_pose_send_mode: str = "interpolate",
    absolute_pose_wait_until_reached: bool = False,
    absolute_pose_reach_tolerance: float = 3.0,
    absolute_pose_max_wait_s: float = 2.0,
    relative_delta_duration_s: float = 0.0,
    relative_delta_control_hz: float = 20.0,
) -> dict[str, Any]:
    """Run the frozen experimental side-gap lowering loop.

    This path stays in the repository for explicit CLI reuse and debugging only.
    It was removed from the mainline real-robot workflow because side-camera lowering
    proved unstable with background clutter, occlusion, arm pose changes, and small
    scene shifts.
    """
    summary: dict[str, Any] = {
        "side_gap_policy_enabled": True,
        "side_gap_frozen_experimental": True,
        "side_gap_frozen_note": SIDE_GAP_FROZEN_NOTE,
        "side_gap_camera_role": side_gap_camera_role,
        "side_gap_target_gap_px": float(target_gap_px),
        "side_gap_max_lower_steps": int(max_lower_steps),
        "side_gap_steps": [],
        "side_gap_before_px": None,
        "side_gap_after_px": None,
        "side_gap_selected_lower_primitive": "",
        "side_gap_stop_reason": "",
        "side_gap_close_executed": False,
        "side_gap_close_on_success": bool(close_on_success),
        "side_target_detection": str(side_gap_target_detection or ""),
        "side_gap_target_roi": _parse_side_gap_roi(side_gap_target_roi),
        "side_gap_horizontal_margin_px": float(max(0.0, float(side_gap_horizontal_margin_px))),
        "side_gap_blue_min_area": float(side_gap_blue_min_area),
        "side_gap_blue_max_area": float(side_gap_blue_max_area),
        "side_target_box": None,
        "side_target_center": None,
        "side_target_top": None,
        "side_target_bottom": None,
        "side_grasp_x_range": None,
        "side_horizontal_aligned": None,
        "side_gap_gripper_tip_detection": str(gripper_tip_detection or ""),
        "side_gap_debug_white_tip_shape": bool(debug_white_tip_shape),
        "side_gap_red_marker_max_above_target_px": float(red_marker_max_above_target_px),
        "side_gap_red_marker_max_below_target_px": float(red_marker_max_below_target_px),
        "side_white_tip_box": None,
        "side_white_tip_center": None,
        "side_white_tip_candidates": [],
        "side_white_tip_reject_reasons": [],
        "side_gripper_tip_box": None,
        "side_gripper_tip_center": None,
        "side_horizontal_gap_px": None,
        "side_vertical_gap_px": None,
        "side_gap_reject_reasons": [],
        "side_gap_debug_image_paths": [],
        "post_stop_grasp_results": [],
    }
    open_result = _execute_post_stop_grasp_primitive(
        robot=robot,
        primitive="grasp_open_v1",
        preset_payload=preset_payload,
        primitive_source=primitive_source,
        absolute_pose_duration_s=absolute_pose_duration_s,
        absolute_pose_hold_s=absolute_pose_hold_s,
        absolute_pose_control_hz=absolute_pose_control_hz,
        absolute_pose_tolerance=absolute_pose_tolerance,
        absolute_pose_send_mode=absolute_pose_send_mode,
        absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
        absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
        absolute_pose_max_wait_s=absolute_pose_max_wait_s,
        relative_delta_duration_s=relative_delta_duration_s,
        relative_delta_control_hz=relative_delta_control_hz,
        lock_skipped_reason="post_stop_grasp_side_gap_open",
    )
    summary["post_stop_grasp_results"].append(open_result)
    if not open_result.get("executed"):
        summary["side_gap_stop_reason"] = f"open_failed:{open_result.get('status', '')}"
        return summary

    previous_gap = None
    previous_gripper_tip_center_xy = None
    for lower_step in range(max_lower_steps + 1):
        observation = _capture_side_gap_observation(
            instruction=instruction,
            capture_dir=capture_dir,
            scene_name=f"side_gap_step_{lower_step:02d}",
            side_gap_camera_role=side_gap_camera_role,
            camera_role=camera_role,
            camera_config=camera_config,
            camera_index=camera_index,
            camera_profile=camera_profile,
            camera_profiles_path=camera_profiles_path,
            geometry_camera=geometry_camera,
            target_profile=target_profile,
            debug=debug,
            side_gap_target_detection=side_gap_target_detection,
            side_gap_target_roi=side_gap_target_roi,
            side_gap_horizontal_margin_px=side_gap_horizontal_margin_px,
            side_gap_blue_min_area=side_gap_blue_min_area,
            side_gap_blue_max_area=side_gap_blue_max_area,
            gripper_tip_detection=gripper_tip_detection,
            debug_white_tip_shape=debug_white_tip_shape,
            red_marker_min_area=red_marker_min_area,
            red_marker_max_area=red_marker_max_area,
            red_marker_max_above_target_px=red_marker_max_above_target_px,
            red_marker_max_below_target_px=red_marker_max_below_target_px,
            previous_gripper_tip_center_xy=previous_gripper_tip_center_xy,
        )
        if observation.get("debug_image_path"):
            summary["side_gap_debug_image_paths"].append(observation["debug_image_path"])
        gap_px = observation.get("vertical_gap_px")
        if summary["side_gap_before_px"] is None:
            summary["side_gap_before_px"] = gap_px
        step_result = {
            "step_index": lower_step,
            "image_path": observation.get("image_path", ""),
            "debug_image_path": observation.get("debug_image_path", ""),
            "vertical_gap_px": gap_px,
            "side_vertical_gap_px": observation.get("side_vertical_gap_px", gap_px),
            "side_horizontal_gap_px": observation.get("side_horizontal_gap_px"),
            "side_target_detection": observation.get("side_target_detection", side_gap_target_detection),
            "side_target_box": observation.get("side_target_box"),
            "side_target_center": observation.get("side_target_center"),
            "side_target_top": observation.get("side_target_top"),
            "side_target_bottom": observation.get("side_target_bottom"),
            "side_grasp_x_range": observation.get("side_grasp_x_range"),
            "side_horizontal_aligned": observation.get("side_horizontal_aligned"),
            "side_gap_horizontal_margin_px": observation.get("side_gap_horizontal_margin_px", side_gap_horizontal_margin_px),
            "target_top_y": observation.get("target_top_y"),
            "gripper_tip_x": observation.get("gripper_tip_x"),
            "gripper_tip_y": observation.get("gripper_tip_y"),
            "side_gripper_tip_box": observation.get("side_gripper_tip_box"),
            "side_gripper_tip_center": observation.get("side_gripper_tip_center"),
            "side_gap_gripper_tip_detection": observation.get("side_gap_gripper_tip_detection", gripper_tip_detection),
            "side_gap_debug_white_tip_shape": bool(observation.get("side_gap_debug_white_tip_shape", debug_white_tip_shape)),
            "side_gap_red_marker_max_above_target_px": observation.get("side_gap_red_marker_max_above_target_px", red_marker_max_above_target_px),
            "side_gap_red_marker_max_below_target_px": observation.get("side_gap_red_marker_max_below_target_px", red_marker_max_below_target_px),
            "side_white_tip_box": observation.get("side_white_tip_box"),
            "side_white_tip_center": observation.get("side_white_tip_center"),
            "side_white_tip_candidates": list(observation.get("side_white_tip_candidates", [])),
            "side_white_tip_reject_reasons": list(observation.get("side_white_tip_reject_reasons", [])),
            "side_gap_reject_reasons": list(observation.get("side_gap_reject_reasons", [])),
            "detection_confidence": observation.get("detection_confidence", 0.0),
            "selected_lower_primitive": "",
            "executed": False,
            "stop_reason": "",
        }
        summary["side_target_detection"] = step_result["side_target_detection"]
        summary["side_target_box"] = step_result["side_target_box"]
        summary["side_target_center"] = step_result["side_target_center"]
        summary["side_target_top"] = step_result["side_target_top"]
        summary["side_target_bottom"] = step_result["side_target_bottom"]
        summary["side_grasp_x_range"] = step_result["side_grasp_x_range"]
        summary["side_horizontal_aligned"] = step_result["side_horizontal_aligned"]
        summary["side_gap_debug_white_tip_shape"] = step_result["side_gap_debug_white_tip_shape"]
        summary["side_gap_red_marker_max_above_target_px"] = step_result["side_gap_red_marker_max_above_target_px"]
        summary["side_gap_red_marker_max_below_target_px"] = step_result["side_gap_red_marker_max_below_target_px"]
        summary["side_white_tip_box"] = step_result["side_white_tip_box"]
        summary["side_white_tip_center"] = step_result["side_white_tip_center"]
        summary["side_white_tip_candidates"] = list(step_result["side_white_tip_candidates"])
        summary["side_white_tip_reject_reasons"] = list(step_result["side_white_tip_reject_reasons"])
        summary["side_gripper_tip_box"] = step_result["side_gripper_tip_box"]
        summary["side_gripper_tip_center"] = step_result["side_gripper_tip_center"]
        summary["side_horizontal_gap_px"] = step_result["side_horizontal_gap_px"]
        summary["side_vertical_gap_px"] = step_result["side_vertical_gap_px"]
        summary["side_gap_reject_reasons"] = list(step_result["side_gap_reject_reasons"])
        if not observation.get("available", False):
            step_result["stop_reason"] = str(observation.get("stop_reason", "side_camera_unavailable"))
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_steps"].append(step_result)
            return summary
        if not observation.get("side_target_box"):
            step_result["stop_reason"] = "side_target_detection_failed"
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_steps"].append(step_result)
            return summary
        if not observation.get("side_gripper_tip_center"):
            step_result["stop_reason"] = "gripper_tip_detection_failed"
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_steps"].append(step_result)
            return summary
        if observation.get("side_horizontal_aligned") is False:
            step_result["stop_reason"] = "horizontal_misalignment"
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_steps"].append(step_result)
            summary["side_gap_after_px"] = gap_px
            return summary
        if float(observation.get("detection_confidence", 0.0) or 0.0) < float(min_detection_confidence):
            step_result["stop_reason"] = "detection_confidence_too_low"
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_steps"].append(step_result)
            return summary
        if gap_px is None:
            step_result["stop_reason"] = "gap_unavailable"
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_steps"].append(step_result)
            return summary
        if previous_gap is not None and float(gap_px) > float(previous_gap) + max(5.0, float(target_gap_px) * 0.5):
            step_result["stop_reason"] = "gap_increased_unexpectedly"
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_steps"].append(step_result)
            summary["side_gap_after_px"] = gap_px
            return summary
        if float(gap_px) <= float(target_gap_px):
            step_result["stop_reason"] = "gap_within_target"
            summary["side_gap_after_px"] = gap_px
            summary["side_gap_steps"].append(step_result)
            summary["side_gap_stop_reason"] = "ready_but_close_disabled"
            return summary
        if lower_step >= max_lower_steps:
            step_result["stop_reason"] = "max_lower_steps_reached"
            summary["side_gap_stop_reason"] = step_result["stop_reason"]
            summary["side_gap_after_px"] = gap_px
            summary["side_gap_steps"].append(step_result)
            return summary
        lower_primitive = lower_primitives[min(lower_step, len(lower_primitives) - 1)] if lower_primitives else ""
        step_result["selected_lower_primitive"] = lower_primitive
        summary["side_gap_selected_lower_primitive"] = lower_primitive
        lower_result = _execute_post_stop_grasp_primitive(
            robot=robot,
            primitive=lower_primitive,
            preset_payload=preset_payload,
            primitive_source=primitive_source,
            absolute_pose_duration_s=absolute_pose_duration_s,
            absolute_pose_hold_s=absolute_pose_hold_s,
            absolute_pose_control_hz=absolute_pose_control_hz,
            absolute_pose_tolerance=absolute_pose_tolerance,
            absolute_pose_send_mode=absolute_pose_send_mode,
            absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
            absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
            absolute_pose_max_wait_s=absolute_pose_max_wait_s,
            relative_delta_duration_s=relative_delta_duration_s,
            relative_delta_control_hz=relative_delta_control_hz,
            lock_skipped_reason="post_stop_grasp_side_gap_lower",
        )
        step_result["executed"] = bool(lower_result.get("executed", False))
        summary["post_stop_grasp_results"].append(lower_result)
        summary["side_gap_steps"].append(step_result)
        if not lower_result.get("executed", False):
            summary["side_gap_stop_reason"] = f"lower_failed:{lower_result.get('status', '')}"
            summary["side_gap_after_px"] = gap_px
            return summary
        previous_gap = float(gap_px)
        previous_gripper_tip_center_xy = observation.get("side_gripper_tip_center")
    summary["side_gap_stop_reason"] = "max_lower_steps_reached"
    return summary


def compute_motion_observation(
    state_before: dict[str, Any] | None,
    state_after: dict[str, Any] | None,
) -> dict[str, Any]:
    if state_before is None or state_after is None:
        return {
            "state_before": None,
            "state_after": None,
            "state_keys": [],
            "state_delta_l2": None,
            "state_delta_abs_max": None,
            "motion_too_small": None,
            "motion_observable_candidate": None,
            "motion_observable_note": "robot state read API not available",
        }
    before_keys = list(state_before.get("state_keys", []))
    after_keys = list(state_after.get("state_keys", []))
    if before_keys != after_keys:
        return {
            "state_before": state_before.get("state_values"),
            "state_after": state_after.get("state_values"),
            "state_keys": after_keys or before_keys,
            "state_delta_l2": None,
            "state_delta_abs_max": None,
            "motion_too_small": None,
            "motion_observable_candidate": None,
            "motion_observable_note": "state keys changed between observations",
        }
    before_values = [float(value) for value in state_before.get("state_values", [])]
    after_values = [float(value) for value in state_after.get("state_values", [])]
    deltas = [after - before for before, after in zip(before_values, after_values)]
    state_delta_l2 = math.sqrt(sum(delta * delta for delta in deltas))
    state_delta_abs_max = max((abs(delta) for delta in deltas), default=0.0)
    motion_too_small = bool(state_delta_l2 < 0.05 or state_delta_abs_max < 0.05)
    return {
        "state_before": before_values,
        "state_after": after_values,
        "state_keys": before_keys,
        "state_delta_l2": round(state_delta_l2, 6),
        "state_delta_abs_max": round(state_delta_abs_max, 6),
        "motion_too_small": motion_too_small,
        "motion_observable_candidate": True,
        "motion_observable_note": "",
    }


def _compute_abs_error_snapshot(snapshot: dict[str, Any] | None, action: dict[str, float] | None) -> dict[str, float]:
    if not isinstance(snapshot, dict) or not isinstance(action, dict):
        return {}
    state_keys = list(snapshot.get("state_keys", []))
    state_values = [float(value) for value in snapshot.get("state_values", [])]
    current = {key: value for key, value in zip(state_keys, state_values)}
    errors: dict[str, float] = {}
    for key, target_value in action.items():
        if key not in current:
            continue
        errors[key] = round(abs(float(target_value) - float(current[key])), 6)
    return errors


def _summarize_abs_error(errors: dict[str, float] | None) -> dict[str, Any]:
    if not isinstance(errors, dict) or not errors:
        return {"joint": "", "value": None}
    joint, value = max(errors.items(), key=lambda item: float(item[1]))
    return {"joint": joint, "value": float(value)}


def _max_abs_error_value(errors: dict[str, float] | None) -> float | None:
    if not isinstance(errors, dict) or not errors:
        return None
    return max((abs(float(value)) for value in errors.values()), default=None)


def _execute_absolute_pose_control_loop(
    robot: Any,
    target_action: dict[str, float],
    *,
    duration_s: float,
    hold_s: float,
    control_hz: float,
    tolerance: float | None = None,
    send_mode: str = "interpolate",
    wait_until_reached: bool = False,
    reach_tolerance: float = 3.0,
    max_wait_s: float = 2.0,
) -> dict[str, Any]:
    if duration_s <= 0:
        raise ValueError("absolute_pose_duration_s must be positive")
    if hold_s < 0:
        raise ValueError("absolute_pose_hold_s must be non-negative")
    if control_hz <= 0:
        raise ValueError("absolute_pose_control_hz must be positive")
    send_mode = str(send_mode or "interpolate").strip().lower()
    if send_mode not in {"interpolate", "direct"}:
        raise ValueError("absolute_pose_send_mode must be interpolate or direct")
    if max_wait_s < 0:
        raise ValueError("absolute_pose_max_wait_s must be non-negative")
    if reach_tolerance < 0:
        raise ValueError("absolute_pose_reach_tolerance must be non-negative")
    target_action = dict(target_action)
    observed_state_samples = 0

    def _take_snapshot() -> dict[str, Any] | None:
        nonlocal observed_state_samples
        snapshot = snapshot_robot_state(robot)
        if snapshot is not None:
            observed_state_samples += 1
        return snapshot

    current_state_before = _take_snapshot()
    abs_error_before = _compute_abs_error_snapshot(current_state_before, target_action)
    max_abs_error_joint_before = _summarize_abs_error(abs_error_before)
    send_action_count = 0
    move_send_action_count = 0
    hold_send_action_count = 0
    command_sequence: list[dict[str, float]] = []
    first_action_sent_at: float | None = None
    last_action_sent_at: float | None = None
    control_period = 1.0 / float(control_hz)
    current_state_after_move = current_state_before
    absolute_pose_duration_ignored = send_mode == "direct"
    absolute_pose_direct_sent = False
    if send_mode == "direct":
        sent_at = time.perf_counter()
        first_action_sent_at = sent_at
        robot.send_action(dict(target_action))
        send_action_count += 1
        move_send_action_count += 1
        command_sequence.append(dict(target_action))
        last_action_sent_at = sent_at
        current_state_after_move = _take_snapshot()
        absolute_pose_direct_sent = True
    else:
        move_deadline = time.perf_counter() + float(duration_s)
        while True:
            sent_at = time.perf_counter()
            if first_action_sent_at is None:
                first_action_sent_at = sent_at
            robot.send_action(dict(target_action))
            send_action_count += 1
            move_send_action_count += 1
            command_sequence.append(dict(target_action))
            last_action_sent_at = sent_at
            current_state_after_move = _take_snapshot()
            if tolerance is not None and current_state_after_move is not None:
                abs_error_after_loop = _compute_abs_error_snapshot(current_state_after_move, target_action)
                if abs_error_after_loop and max(abs_error_after_loop.values()) <= float(tolerance):
                    break
            now = time.perf_counter()
            if now >= move_deadline:
                break
            time.sleep(min(control_period, max(move_deadline - now, 0.0)))
    abs_error_after_move = _compute_abs_error_snapshot(current_state_after_move, target_action)
    hold_deadline = time.perf_counter() + float(hold_s)
    current_state_after_hold = current_state_after_move
    while True:
        sent_at = time.perf_counter()
        if first_action_sent_at is None:
            first_action_sent_at = sent_at
        robot.send_action(dict(target_action))
        send_action_count += 1
        hold_send_action_count += 1
        command_sequence.append(dict(target_action))
        last_action_sent_at = sent_at
        current_state_after_hold = _take_snapshot()
        if hold_s <= 0:
            break
        now = time.perf_counter()
        if now >= hold_deadline:
            break
        time.sleep(min(control_period, max(hold_deadline - now, 0.0)))
    abs_error_after_hold = _compute_abs_error_snapshot(current_state_after_hold, target_action)
    max_abs_error_joint_after = _summarize_abs_error(abs_error_after_hold)
    absolute_pose_reached = False
    absolute_pose_reach_wait_s = 0.0
    absolute_pose_abs_error_after_wait = dict(abs_error_after_hold)
    current_state_after_wait = current_state_after_hold
    if wait_until_reached:
        wait_started_at = time.perf_counter()
        wait_deadline = wait_started_at + float(max_wait_s)
        while True:
            current_state_after_wait = _take_snapshot() or current_state_after_wait
            absolute_pose_abs_error_after_wait = _compute_abs_error_snapshot(current_state_after_wait, target_action)
            max_abs_error_after_wait = _max_abs_error_value(absolute_pose_abs_error_after_wait)
            if max_abs_error_after_wait is not None and max_abs_error_after_wait <= float(reach_tolerance):
                absolute_pose_reached = True
                break
            if time.perf_counter() >= wait_deadline:
                break
            time.sleep(min(control_period, max(wait_deadline - time.perf_counter(), 0.0)))
        absolute_pose_reach_wait_s = max(0.0, time.perf_counter() - wait_started_at)
    return {
        "current_state_before": current_state_before,
        "current_state_after": current_state_after_wait,
        "abs_error_before": abs_error_before,
        "abs_error_after_move": abs_error_after_move,
        "abs_error_after_hold": abs_error_after_hold,
        "abs_error_after_wait": absolute_pose_abs_error_after_wait,
        "abs_error_after": absolute_pose_abs_error_after_wait,
        "command_sequence": command_sequence,
        "send_action_count": send_action_count,
        "move_send_action_count": move_send_action_count,
        "hold_send_action_count": hold_send_action_count,
        "first_action_sent_at": first_action_sent_at,
        "last_action_sent_at": last_action_sent_at,
        "observed_state_samples": observed_state_samples,
        "max_abs_error_joint_before": max_abs_error_joint_before,
        "max_abs_error_joint_after": max_abs_error_joint_after,
        "per_joint_error_before": abs_error_before,
        "per_joint_error_after": absolute_pose_abs_error_after_wait,
        "absolute_pose_wait_until_reached": bool(wait_until_reached),
        "absolute_pose_reached": bool(absolute_pose_reached),
        "absolute_pose_reach_wait_s": float(absolute_pose_reach_wait_s),
        "absolute_pose_reach_tolerance": float(reach_tolerance),
        "absolute_pose_abs_error_after_wait": absolute_pose_abs_error_after_wait,
        "absolute_pose_send_mode": send_mode,
        "absolute_pose_direct_sent": bool(absolute_pose_direct_sent),
        "absolute_pose_duration_ignored": bool(absolute_pose_duration_ignored),
    }


def _execute_relative_delta_control_loop(
    robot: Any,
    target_action: dict[str, float],
    *,
    duration_s: float = 0.0,
    control_hz: float = 20.0,
    settle_s: float = 0.0,
) -> dict[str, Any]:
    if control_hz <= 0:
        raise ValueError("relative_delta_control_hz must be positive")
    if duration_s < 0:
        raise ValueError("relative_delta_duration_s must be non-negative")
    target_action = dict(target_action)
    current_state_before = snapshot_robot_state(robot)
    abs_error_before = _compute_abs_error_snapshot(current_state_before, target_action)
    max_abs_error_joint_before = _summarize_abs_error(abs_error_before)
    command_sequence: list[dict[str, float]] = []
    send_action_count = 0
    first_action_sent_at: float | None = None
    last_action_sent_at: float | None = None
    observed_state_samples = 1 if current_state_before is not None else 0
    current_state_after = current_state_before
    if duration_s == 0:
        sent_at = time.perf_counter()
        first_action_sent_at = sent_at
        robot.send_action(dict(target_action))
        send_action_count = 1
        last_action_sent_at = sent_at
        command_sequence.append(dict(target_action))
        if settle_s > 0:
            time.sleep(settle_s)
        current_state_after = snapshot_robot_state(robot)
    else:
        deadline = time.perf_counter() + float(duration_s)
        control_period = 1.0 / float(control_hz)
        while True:
            sent_at = time.perf_counter()
            if first_action_sent_at is None:
                first_action_sent_at = sent_at
            robot.send_action(dict(target_action))
            send_action_count += 1
            command_sequence.append(dict(target_action))
            last_action_sent_at = sent_at
            current_state_after = snapshot_robot_state(robot)
            if current_state_after is not None:
                observed_state_samples += 1
            now = time.perf_counter()
            if now >= deadline:
                break
            time.sleep(min(control_period, max(deadline - now, 0.0)))
        if settle_s > 0:
            time.sleep(settle_s)
            current_state_after = snapshot_robot_state(robot) or current_state_after
    abs_error_after = _compute_abs_error_snapshot(current_state_after, target_action)
    max_abs_error_joint_after = _summarize_abs_error(abs_error_after)
    motion_observation = compute_motion_observation(current_state_before, current_state_after)
    return {
        "current_state_before": current_state_before,
        "current_state_after": current_state_after,
        "current_state_before_relative": current_state_before,
        "current_state_after_relative": current_state_after,
        "abs_error_before": abs_error_before,
        "abs_error_after_relative": abs_error_after,
        "abs_error_after": abs_error_after,
        "command_sequence": command_sequence,
        "send_action_count": send_action_count,
        "relative_delta_send_action_count": send_action_count,
        "relative_delta_first_action_sent_at": first_action_sent_at,
        "relative_delta_last_action_sent_at": last_action_sent_at,
        "observed_state_samples": observed_state_samples,
        "max_abs_error_joint_before": max_abs_error_joint_before,
        "max_abs_error_joint_after": max_abs_error_joint_after,
        "per_joint_error_before": abs_error_before,
        "per_joint_error_after": abs_error_after,
        "motion_observation": motion_observation,
        "target_state": dict(target_action),
    }


def _build_command_from_preset(robot: Any, preset: dict[str, Any]) -> dict[str, float]:
    if not hasattr(robot, "get_observation") or not hasattr(robot, "send_action"):
        raise RuntimeError("Robot must expose get_observation and send_action for preset execution")
    current_action = build_stop_action_template(robot)
    if not current_action:
        raise RuntimeError("Robot observation was unavailable; cannot build a motion command")
    command = dict(current_action)
    for delta_item in preset["deltas"]:
        motor = delta_item["motor"]
        delta = float(delta_item["delta"])
        key = f"{motor}.pos"
        command[key] = float(current_action.get(key, 0.0) + delta)
    return command


def execute_primitive_preset_motion(
    robot: Any,
    primitive: str,
    preset: dict[str, Any],
    *,
    absolute_pose_duration_s: float = 3.0,
    absolute_pose_hold_s: float = 1.0,
    absolute_pose_control_hz: float = 20.0,
    absolute_pose_tolerance: float | None = None,
    absolute_pose_send_mode: str = "interpolate",
    absolute_pose_wait_until_reached: bool = False,
    absolute_pose_reach_tolerance: float = 3.0,
    absolute_pose_max_wait_s: float = 2.0,
    relative_delta_duration_s: float = 0.0,
    relative_delta_control_hz: float = 20.0,
    lock_source_target_state: dict[str, Any] | None = None,
    locked_motors: list[str] | None = None,
    lock_skipped_reason: str = "",
) -> dict[str, Any]:
    repeat = int(preset["repeat"])
    settle_s = float(preset["settle_s"])
    execution_mode = _normalize_execution_mode(preset.get("execution_mode"), primitive)
    state_before = snapshot_robot_state(robot)
    absolute_pose_result: dict[str, Any] = {}
    command_deltas: list[dict[str, float]] = []
    command_sequence: list[dict[str, float]] = []
    command_before_lock: dict[str, float] = {}
    command_after_lock: dict[str, float] = {}
    lock_applied = False
    send_action_count = 0
    move_send_action_count = 0
    hold_send_action_count = 0
    first_action_sent_at: float | None = None
    last_action_sent_at: float | None = None
    observed_state_samples: int | None = None
    max_abs_error_joint_before: dict[str, Any] | None = None
    max_abs_error_joint_after: dict[str, Any] | None = None
    abs_error_after_move: dict[str, float] | None = None
    if execution_mode == "absolute_pose":
        target_action = _state_dict_to_action(preset.get("target_state") or preset.get("end_state") or {}, robot)
        if not target_action:
            raise ValueError("absolute_pose preset must contain a non-empty target_state")
        absolute_pose_result = _execute_absolute_pose_control_loop(
            robot,
            target_action,
            duration_s=absolute_pose_duration_s,
            hold_s=absolute_pose_hold_s,
            control_hz=absolute_pose_control_hz,
            tolerance=absolute_pose_tolerance,
            send_mode=absolute_pose_send_mode,
            wait_until_reached=absolute_pose_wait_until_reached,
            reach_tolerance=absolute_pose_reach_tolerance,
            max_wait_s=absolute_pose_max_wait_s,
        )
        command_sequence = list(absolute_pose_result["command_sequence"])
        send_action_count = int(absolute_pose_result["send_action_count"])
        state_after = absolute_pose_result["current_state_after"]
        action_to_send = target_action
        abs_error_before = absolute_pose_result["abs_error_before"]
        abs_error_after = absolute_pose_result["abs_error_after"]
        abs_error_after_move = absolute_pose_result["abs_error_after_move"]
        current_state_before = absolute_pose_result["current_state_before"]
        current_state_after = absolute_pose_result["current_state_after"]
        motor_filter_applied = False
        motion_observation = compute_motion_observation(current_state_before, current_state_after)
        command_deltas = []
        command_before_lock = dict(target_action)
        command_after_lock = dict(target_action)
        move_send_action_count = int(absolute_pose_result["move_send_action_count"])
        hold_send_action_count = int(absolute_pose_result["hold_send_action_count"])
        first_action_sent_at = absolute_pose_result["first_action_sent_at"]
        last_action_sent_at = absolute_pose_result["last_action_sent_at"]
        observed_state_samples = int(absolute_pose_result["observed_state_samples"])
        max_abs_error_joint_before = absolute_pose_result["max_abs_error_joint_before"]
        max_abs_error_joint_after = absolute_pose_result["max_abs_error_joint_after"]
    else:
        if relative_delta_duration_s and relative_delta_duration_s > 0:
            command = _build_command_from_preset(robot, preset)
            command_before_lock = dict(command)
            command_after_lock, _, lock_applied = _apply_locked_motors(
                command,
                lock_source_target_state=lock_source_target_state,
                locked_motors=locked_motors,
            )
            command_sequence.append(dict(command_after_lock))
            command_deltas.append({item["motor"]: float(item["delta"]) for item in preset["deltas"]})
            relative_delta_result = _execute_relative_delta_control_loop(
                robot,
                command_after_lock,
                duration_s=relative_delta_duration_s,
                control_hz=relative_delta_control_hz,
                settle_s=settle_s,
            )
            action_to_send = relative_delta_result["target_state"]
            abs_error_before = relative_delta_result["abs_error_before"]
            abs_error_after = relative_delta_result["abs_error_after"]
            current_state_before = relative_delta_result["current_state_before"]
            current_state_after = relative_delta_result["current_state_after"]
            motion_observation = relative_delta_result["motion_observation"]
            send_action_count = relative_delta_result["send_action_count"]
            command_sequence = list(relative_delta_result["command_sequence"])
            first_action_sent_at = relative_delta_result["relative_delta_first_action_sent_at"]
            last_action_sent_at = relative_delta_result["relative_delta_last_action_sent_at"]
            observed_state_samples = relative_delta_result["observed_state_samples"]
            max_abs_error_joint_before = relative_delta_result["max_abs_error_joint_before"]
            max_abs_error_joint_after = relative_delta_result["max_abs_error_joint_after"]
        else:
            for _ in range(repeat):
                command = _build_command_from_preset(robot, preset)
                command_before_lock = dict(command)
                command_after_lock, _, lock_applied = _apply_locked_motors(
                    command,
                    lock_source_target_state=lock_source_target_state,
                    locked_motors=locked_motors,
                )
                command_sequence.append(dict(command_after_lock))
                command_deltas.append({item["motor"]: float(item["delta"]) for item in preset["deltas"]})
                sent_at = time.perf_counter()
                if first_action_sent_at is None:
                    first_action_sent_at = sent_at
                robot.send_action(command_after_lock)
                send_action_count += 1
                last_action_sent_at = sent_at
                if settle_s > 0:
                    time.sleep(settle_s)
            state_after = snapshot_robot_state(robot)
            motion_observation = compute_motion_observation(state_before, state_after)
            action_to_send = command_sequence[-1] if command_sequence else {}
            abs_error_before = _compute_abs_error_snapshot(state_before, action_to_send)
            abs_error_after = _compute_abs_error_snapshot(state_after, action_to_send)
            current_state_before = state_before
            current_state_after = state_after
            observed_state_samples = 1 if state_before is not None else 0
            max_abs_error_joint_before = _summarize_abs_error(abs_error_before)
            max_abs_error_joint_after = _summarize_abs_error(abs_error_after)
        motor_filter_applied = bool(preset.get("motor_filter", {}).get("enabled", False))
    return {
        "primitive": primitive,
        "command_delta": command_deltas[0] if command_deltas else {},
        "command_sequence": command_sequence,
        "action_to_send": action_to_send,
        "action_before_lock": command_before_lock,
        "action_after_lock": command_after_lock,
        "repeat": repeat,
        "settle_s": settle_s,
        "state_before": motion_observation.get("state_before"),
        "state_after": motion_observation.get("state_after"),
        "current_state_before": current_state_before,
        "current_state_after": current_state_after,
        "abs_error_before": abs_error_before,
        "abs_error_after": abs_error_after,
        "abs_error_after_move": abs_error_after_move,
        "motor_filter_applied": motor_filter_applied,
        "motion_observation": motion_observation,
        "current_state": dict(current_state_before or {}),
        "target_state": command_sequence[-1] if command_sequence else {},
        "execution_mode": execution_mode,
        "absolute_pose_duration_s": float(absolute_pose_duration_s) if execution_mode == "absolute_pose" else None,
        "absolute_pose_hold_s": float(absolute_pose_hold_s) if execution_mode == "absolute_pose" else None,
        "absolute_pose_control_hz": float(absolute_pose_control_hz) if execution_mode == "absolute_pose" else None,
        "absolute_pose_tolerance": float(absolute_pose_tolerance) if absolute_pose_tolerance is not None and execution_mode == "absolute_pose" else None,
        "absolute_pose_send_mode": str(absolute_pose_send_mode) if execution_mode == "absolute_pose" else None,
        "absolute_pose_wait_until_reached": bool(absolute_pose_wait_until_reached) if execution_mode == "absolute_pose" else None,
        "absolute_pose_reached": bool(absolute_pose_result.get("absolute_pose_reached")) if execution_mode == "absolute_pose" else None,
        "absolute_pose_reach_wait_s": float(absolute_pose_result.get("absolute_pose_reach_wait_s", 0.0)) if execution_mode == "absolute_pose" else None,
        "absolute_pose_reach_tolerance": float(absolute_pose_reach_tolerance) if execution_mode == "absolute_pose" else None,
        "absolute_pose_max_wait_s": float(absolute_pose_max_wait_s) if execution_mode == "absolute_pose" else None,
        "absolute_pose_abs_error_after_wait": absolute_pose_result.get("absolute_pose_abs_error_after_wait") if execution_mode == "absolute_pose" else None,
        "absolute_pose_direct_sent": bool(absolute_pose_result.get("absolute_pose_direct_sent")) if execution_mode == "absolute_pose" else None,
        "absolute_pose_duration_ignored": bool(absolute_pose_result.get("absolute_pose_duration_ignored")) if execution_mode == "absolute_pose" else None,
        "relative_delta_duration_s": float(relative_delta_duration_s) if execution_mode == "relative_delta" else None,
        "relative_delta_control_hz": float(relative_delta_control_hz) if execution_mode == "relative_delta" else None,
        "send_action_count": send_action_count,
        "move_send_action_count": move_send_action_count if execution_mode == "absolute_pose" else None,
        "hold_send_action_count": hold_send_action_count if execution_mode == "absolute_pose" else None,
        "first_action_sent_at": first_action_sent_at if execution_mode == "absolute_pose" else None,
        "last_action_sent_at": last_action_sent_at if execution_mode == "absolute_pose" else None,
        "observed_state_samples": observed_state_samples if execution_mode == "absolute_pose" else None,
        "max_abs_error_joint_before": max_abs_error_joint_before if execution_mode == "absolute_pose" else None,
        "max_abs_error_joint_after": max_abs_error_joint_after if execution_mode == "absolute_pose" else None,
        "per_joint_error_before": abs_error_before if execution_mode == "absolute_pose" else None,
        "per_joint_error_after": abs_error_after if execution_mode == "absolute_pose" else None,
        "relative_delta_send_action_count": send_action_count if execution_mode == "relative_delta" else None,
        "relative_delta_first_action_sent_at": first_action_sent_at if execution_mode == "relative_delta" else None,
        "relative_delta_last_action_sent_at": last_action_sent_at if execution_mode == "relative_delta" else None,
        "current_state_before_relative": current_state_before if execution_mode == "relative_delta" else None,
        "current_state_after_relative": current_state_after if execution_mode == "relative_delta" else None,
        "abs_error_after_relative": abs_error_after if execution_mode == "relative_delta" else None,
        "lock_applied": bool(lock_applied),
        "lock_skipped_reason": (
            ""
            if lock_applied
            else (lock_skipped_reason or ("non_relative_delta" if execution_mode != "relative_delta" else "lock_not_configured"))
        ),
        "primitive_preset_version": "",
    }


def _build_filtered_primitive_preset(
    *,
    primitive: str | None,
    preset: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    motor_filter = _filter_reach_primitive_deltas(primitive, preset.get("deltas"))
    filtered_preset = dict(preset)
    filtered_preset["deltas"] = motor_filter["deltas_after_filter"]
    filtered_preset["motor_filter"] = motor_filter
    return filtered_preset, motor_filter


def _build_primitive_catalog_payload(
    *,
    version: str,
    units: str,
    description: str,
    source: str,
    record_mode: str,
    primitives: dict[str, Any],
    path: str | Path,
) -> dict[str, Any]:
    return {
        "version": version,
        "units": units,
        "description": description,
        "source": source,
        "record_mode": record_mode,
        "presets": primitives,
        "primitives": primitives,
        "entries_key": "primitives",
        "path": str(path),
    }


def _default_leader_recorded_catalog() -> dict[str, Any]:
    return _build_primitive_catalog_payload(
        version="v1_leader_recorded_delta",
        units="motor_position_delta",
        description="Leader-recorded SO101 primitive delta presets. Codex must not infer motion semantics.",
        source="leader_recorded",
        record_mode="start_end_delta",
        primitives={},
        path=DEFAULT_LEADER_PRIMITIVE_PATH,
    )


def _load_primitive_catalog(path: str | Path) -> dict[str, Any]:
    return load_primitive_motor_presets(path)


def record_leader_recorded_primitive(
    *,
    primitive_name: str,
    execution_mode: str | None = None,
    absolute_pose_source: str = "leader",
    leader_port: str,
    follower_port: str,
    record_seconds: float,
    output_path: str | Path = DEFAULT_LEADER_PRIMITIVE_PATH,
    leader_id: str = "so101_leader",
    follower_id: str = "so101_follower",
    sample_hz: float = 10.0,
    settle_s: float = 0.25,
    human_note: str | None = None,
    enabled: bool = True,
    record_run_dir: str | Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    if not primitive_name:
        raise ValueError("primitive_name is required")
    if record_seconds <= 0:
        raise ValueError("record_seconds must be positive")
    if sample_hz <= 0:
        raise ValueError("sample_hz must be positive")
    if settle_s < 0 or settle_s > 2.0:
        raise ValueError("settle_s must be within 0.0..2.0")
    execution_mode = _normalize_execution_mode(execution_mode, primitive_name)
    absolute_pose_source = str(absolute_pose_source or "leader").strip().lower()
    if absolute_pose_source not in {"follower", "leader"}:
        raise ValueError("absolute_pose_source must be follower or leader")
    if execution_mode == "absolute_pose" and absolute_pose_source != "leader":
        raise ValueError("absolute_pose_source must be leader for absolute_pose")

    output_path = Path(output_path)
    record_run_dir = Path(record_run_dir) if record_run_dir else DEFAULT_PRIMITIVE_RECORD_LOG_DIR / f"leader_record_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    record_run_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    leader_config = SOLeaderTeleopConfig(id=leader_id, port=leader_port, use_degrees=True)
    leader = None
    follower_executor = None
    follower_executor = LeRobotSOARMExecutor(
        enable_robot=True,
        robot_port=follower_port,
        robot_id=follower_id,
        robot_type="so101_follower",
        connect_robot=True,
        skip_motor_check=True,
    )
    leader = make_teleoperator_from_config(leader_config)
    follower = None
    leader_samples: list[dict[str, float]] = []
    follower_samples: list[dict[str, Any]] = []
    try:
        leader.connect(calibrate=False)
        follower = follower_executor.ensure_connected()
        leader_start = _motor_state_from_observation(leader.get_action())
        follower_start_raw = follower.get_observation() if hasattr(follower, "get_observation") else {}
        follower_start = _motor_state_from_observation(follower_start_raw)
        leader_samples.append(dict(leader_start))
        follower_samples.append(dict(follower_start))
        deadline = time.perf_counter() + float(record_seconds)
        sample_period = 1.0 / float(sample_hz)
        while time.perf_counter() < deadline:
            time.sleep(min(sample_period, max(deadline - time.perf_counter(), 0.0)))
            leader_samples.append(_motor_state_from_observation(leader.get_action()))
            if hasattr(follower, "get_observation"):
                follower_samples.append(_motor_state_from_observation(follower.get_observation()))
        leader_end = _motor_state_from_observation(leader.get_action())
        follower_end_raw = follower.get_observation() if hasattr(follower, "get_observation") else {}
        follower_end = _motor_state_from_observation(follower_end_raw)
        deltas = _compute_state_deltas(leader_start, leader_end)
        pose_target_state = leader_end
        primitive_entry = {
            "enabled": bool(enabled),
            "source": "leader_recorded",
            "execution_mode": execution_mode,
            "record_mode": "start_end_pose" if execution_mode == "absolute_pose" else "start_end_delta",
            "absolute_pose_source": "leader" if execution_mode == "absolute_pose" else "",
            "record_seconds": float(record_seconds),
            "sample_hz": float(sample_hz),
            "repeat": 1,
            "settle_s": float(settle_s),
            "start_state": leader_start,
            "end_state": leader_end,
        "target_state": pose_target_state if execution_mode == "absolute_pose" else leader_end,
        "leader_start_state": leader_start,
        "leader_end_state": leader_end,
        "follower_start_state": follower_start,
        "follower_end_state": follower_end,
            "deltas": deltas,
            "human_note": human_note or f"Recorded from leader arm for {primitive_name}.",
            "recorded_at": datetime.now().isoformat(),
            "sample_count": len(leader_samples),
        }
        catalog = _default_leader_recorded_catalog()
        if output_path.exists():
            existing = _load_primitive_catalog_raw(output_path)
            catalog.update(
                {
                    "version": existing.get("version", catalog["version"]),
                    "units": existing.get("units", catalog["units"]),
                    "description": existing.get("description", catalog["description"]),
                    "source": existing.get("source", catalog["source"]),
                    "record_mode": existing.get("record_mode", catalog["record_mode"]),
                }
            )
            catalog["presets"] = dict(existing.get("presets", {}))
            catalog["primitives"] = catalog["presets"]
        catalog["presets"][primitive_name] = primitive_entry
        catalog["primitives"] = catalog["presets"]
        output_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

        summary = {
            "recording": True,
            "primitive_name": primitive_name,
            "source": "leader_recorded",
            "execution_mode": execution_mode,
            "absolute_pose_source": "leader" if execution_mode == "absolute_pose" else "",
            "leader_port": leader_port,
            "follower_port": follower_port,
            "record_seconds": float(record_seconds),
            "sample_hz": float(sample_hz),
            "settle_s": float(settle_s),
            "enabled": bool(enabled),
            "deltas": deltas,
            "start_state": leader_start,
            "end_state": leader_end,
            "follower_start_state": follower_start,
            "follower_end_state": follower_end,
            "saved_to": str(output_path),
            "run_dir": str(record_run_dir),
            "primitive_entry": primitive_entry,
        }
        summary_path = record_run_dir / "summary.json"
        markdown_path = record_run_dir / "summary.md"
        metadata_path = record_run_dir / "metadata.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path.write_text(
            "\n".join(
                [
                    "# SO101 leader-recorded primitive",
                    "",
                    f"- primitive_name: `{primitive_name}`",
                    f"- source: `leader_recorded`",
                    f"- execution_mode: `{execution_mode}`",
                    f"- absolute_pose_source: `{'leader' if execution_mode == 'absolute_pose' else ''}`",
                    f"- leader_port: `{leader_port}`",
                    f"- follower_port: `{follower_port}`",
                    f"- record_seconds: `{record_seconds}`",
                    f"- sample_hz: `{sample_hz}`",
                    f"- settle_s: `{settle_s}`",
                    f"- enabled: `{enabled}`",
                    f"- saved_to: `{output_path}`",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        metadata_path.write_text(
            json.dumps(
                {
                    **summary,
                    "metadata_path": str(metadata_path),
                    "note": "Leader arm motion is recorded by the human and saved as primitive presets for follower replay; relative_delta and absolute_pose execution modes are preserved.",
                    "absolute_pose_source": "leader" if execution_mode == "absolute_pose" else "",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return summary, summary_path, markdown_path
    finally:
        if follower_executor is not None:
            try:
                follower_executor.disconnect()
            except Exception:  # noqa: BLE001
                pass
        if leader is not None and getattr(leader, "is_connected", False):
            try:
                leader.disconnect()
            except Exception:  # noqa: BLE001
                pass


def record_follower_current_pose(
    *,
    primitive_name: str,
    follower_port: str,
    output_path: str | Path = DEFAULT_LEADER_PRIMITIVE_PATH,
    follower_id: str = "so101_follower",
    sample_hz: float = 1.0,
    enabled: bool = True,
    print_only: bool = False,
    record_run_dir: str | Path | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    if not primitive_name:
        raise ValueError("primitive_name is required")
    if sample_hz <= 0:
        raise ValueError("sample_hz must be positive")

    output_path = Path(output_path)
    record_run_dir = Path(record_run_dir) if record_run_dir else DEFAULT_PRIMITIVE_RECORD_LOG_DIR / f"follower_pose_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    record_run_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    follower_executor = LeRobotSOARMExecutor(
        enable_robot=True,
        robot_port=follower_port,
        robot_id=follower_id,
        robot_type="so101_follower",
        connect_robot=True,
        skip_motor_check=True,
    )
    follower = None
    try:
        follower = follower_executor.ensure_connected()
        follower_state_raw = follower.get_observation() if hasattr(follower, "get_observation") else {}
        follower_state = _motor_state_from_observation(follower_state_raw)
        if not follower_state:
            raise RuntimeError("Follower observation was unavailable; cannot record absolute pose")
        primitive_entry = {
            "enabled": bool(enabled),
            "source": "follower_current_pose",
            "execution_mode": "absolute_pose",
            "record_mode": "follower_current_pose",
            "absolute_pose_source": "follower",
            "record_seconds": 0.0,
            "sample_hz": float(sample_hz),
            "repeat": 1,
            "settle_s": 0.0,
            "start_state": dict(follower_state),
            "end_state": dict(follower_state),
            "target_state": dict(follower_state),
            "leader_start_state": None,
            "leader_end_state": None,
            "follower_start_state": dict(follower_state),
            "follower_end_state": dict(follower_state),
            "deltas": [],
            "human_note": f"Follower current pose recorded for {primitive_name}.",
            "recorded_at": datetime.now().isoformat(),
            "sample_count": 1,
        }
        catalog = _default_leader_recorded_catalog()
        if output_path.exists():
            existing = _load_primitive_catalog(output_path)
            catalog.update(
                {
                    "version": existing.get("version", catalog["version"]),
                    "units": existing.get("units", catalog["units"]),
                    "description": existing.get("description", catalog["description"]),
                    "source": existing.get("source", catalog["source"]),
                    "record_mode": existing.get("record_mode", catalog["record_mode"]),
                }
            )
            catalog["presets"] = dict(existing.get("presets", {}))
            catalog["primitives"] = catalog["presets"]
        catalog["presets"][primitive_name] = primitive_entry
        catalog["primitives"] = catalog["presets"]

        summary = {
            "recording": True,
            "primitive_name": primitive_name,
            "source": "follower_current_pose",
            "execution_mode": "absolute_pose",
            "record_mode": "follower_current_pose",
            "absolute_pose_source": "follower",
            "follower_port": follower_port,
            "sample_hz": float(sample_hz),
            "enabled": bool(enabled),
            "target_state": dict(follower_state),
            "saved_to": str(output_path),
            "run_dir": str(record_run_dir),
            "primitive_entry": primitive_entry,
            "print_only": bool(print_only),
        }
        summary_path = record_run_dir / "summary.json"
        markdown_path = record_run_dir / "summary.md"
        metadata_path = record_run_dir / "metadata.json"
        print(json.dumps({"primitive_name": primitive_name, "target_state": follower_state}, ensure_ascii=False, indent=2))
        if print_only:
            return summary, None, None
        output_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path.write_text(
            "\n".join(
                [
                    "# SO101 follower pose",
                    "",
                    f"- primitive_name: `{primitive_name}`",
                    f"- source: `follower_current_pose`",
                    f"- execution_mode: `absolute_pose`",
                    f"- record_mode: `follower_current_pose`",
                    f"- absolute_pose_source: `follower`",
                    f"- follower_port: `{follower_port}`",
                    f"- sample_hz: `{sample_hz}`",
                    f"- enabled: `{enabled}`",
                    f"- saved_to: `{output_path}`",
                    f"- target_state: `{json.dumps(follower_state, ensure_ascii=False)}`",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        metadata_path.write_text(
            json.dumps(
                {
                    **summary,
                    "metadata_path": str(metadata_path),
                    "note": "Follower current pose is recorded directly as an absolute_pose primitive preset for replay.",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return summary, summary_path, markdown_path
    finally:
        if follower_executor is not None and hasattr(follower_executor, "disconnect"):
            try:
                follower_executor.disconnect()
            except Exception:  # noqa: BLE001
                pass


def record_leader_teleop_follower_pose(
    *,
    primitive_name: str,
    leader_port: str,
    follower_port: str,
    output_path: str | Path = DEFAULT_LEADER_PRIMITIVE_PATH,
    leader_id: str = "so101_leader",
    follower_id: str = "so101_follower",
    record_seconds: float = 3.0,
    sample_hz: float = 5.0,
    dry_run: bool = False,
    i_understand_this_will_move_robot: bool = False,
    enabled: bool = True,
    record_run_dir: str | Path | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    if not primitive_name:
        raise ValueError("primitive_name is required")
    if record_seconds <= 0:
        raise ValueError("record_seconds must be positive")
    if sample_hz <= 0:
        raise ValueError("sample_hz must be positive")
    if not dry_run and not i_understand_this_will_move_robot:
        raise ValueError("--i-understand-this-will-move-robot is required when --dry-run=false")

    output_path = Path(output_path)
    record_run_dir = Path(record_run_dir) if record_run_dir else DEFAULT_PRIMITIVE_RECORD_LOG_DIR / f"leader_teleop_pose_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    record_run_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    leader_config = SOLeaderTeleopConfig(id=leader_id, port=leader_port, use_degrees=True)
    leader = None
    follower_executor = None
    leader = make_teleoperator_from_config(leader_config)
    follower_executor = LeRobotSOARMExecutor(
        enable_robot=True,
        robot_port=follower_port,
        robot_id=follower_id,
        robot_type="so101_follower",
        connect_robot=True,
        skip_motor_check=True,
    )
    follower = None
    leader_samples: list[dict[str, float]] = []
    follower_actions: list[dict[str, float]] = []
    try:
        leader.connect(calibrate=False)
        follower = follower_executor.ensure_connected()
        leader_start = _motor_state_from_observation(leader.get_action())
        follower_start_raw = follower.get_observation() if hasattr(follower, "get_observation") else {}
        follower_start = _motor_state_from_observation(follower_start_raw)
        leader_samples.append(dict(leader_start))
        deadline = time.perf_counter() + float(record_seconds)
        sample_period = 1.0 / float(sample_hz)
        while time.perf_counter() < deadline:
            leader_action_raw = leader.get_action()
            leader_action = _motor_state_from_observation(leader_action_raw)
            if not leader_action:
                raise RuntimeError("Leader action was empty; cannot teleop follower pose")
            leader_samples.append(dict(leader_action))
            if not dry_run:
                follower.send_action(leader_action_raw)
                follower_actions.append(dict(leader_action_raw))
            time.sleep(min(sample_period, max(deadline - time.perf_counter(), 0.0)))
        leader_end = _motor_state_from_observation(leader.get_action())
        follower_end_raw = follower.get_observation() if hasattr(follower, "get_observation") else {}
        follower_end = _motor_state_from_observation(follower_end_raw)
        target_state = dict(follower_end)
        if not target_state:
            raise RuntimeError("Follower observation was unavailable; cannot record absolute pose")
        follower_motion_changed = any(
            abs(float(follower_end.get(motor, 0.0)) - float(follower_start.get(motor, 0.0))) > 1e-6
            for motor in sorted(set(follower_start) | set(follower_end))
        )
        if not follower_motion_changed:
            print("WARNING: follower did not move during teleop; saved pose may be unchanged.")
        primitive_entry = {
            "enabled": bool(enabled),
            "source": "leader_teleop_follower_pose",
            "execution_mode": "absolute_pose",
            "record_mode": "leader_teleop_follower_pose",
            "absolute_pose_source": "follower",
            "record_seconds": float(record_seconds),
            "sample_hz": float(sample_hz),
            "repeat": 1,
            "settle_s": 0.0,
            "start_state": dict(target_state),
            "end_state": dict(target_state),
            "target_state": dict(target_state),
            "leader_start_state": leader_start,
            "leader_end_state": leader_end,
            "follower_start_state": follower_start,
            "follower_end_state": follower_end,
            "deltas": [],
            "human_note": f"Leader teleop recorded follower pose for {primitive_name}.",
            "recorded_at": datetime.now().isoformat(),
            "sample_count": len(leader_samples),
            "action_sent_samples": len(follower_actions),
        }
        catalog = _default_leader_recorded_catalog()
        if output_path.exists():
            existing = _load_primitive_catalog(output_path)
            catalog.update(
                {
                    "version": existing.get("version", catalog["version"]),
                    "units": existing.get("units", catalog["units"]),
                    "description": existing.get("description", catalog["description"]),
                    "source": existing.get("source", catalog["source"]),
                    "record_mode": existing.get("record_mode", catalog["record_mode"]),
                }
            )
            catalog["presets"] = dict(existing.get("presets", {}))
            catalog["primitives"] = catalog["presets"]
        catalog["presets"][primitive_name] = primitive_entry
        catalog["primitives"] = catalog["presets"]

        summary = {
            "recording": True,
            "primitive_name": primitive_name,
            "execution_mode": "absolute_pose",
            "record_mode": "leader_teleop_follower_pose",
            "leader_start_state": leader_start,
            "leader_end_state": leader_end,
            "follower_start_state": follower_start,
            "follower_end_state": follower_end,
            "target_state": target_state,
            "action_sent_samples": len(follower_actions),
            "saved_to": str(output_path),
            "sample_count": len(leader_samples),
            "record_seconds": float(record_seconds),
            "sample_hz": float(sample_hz),
            "enabled": bool(enabled),
            "dry_run": bool(dry_run),
            "i_understand_this_will_move_robot": bool(i_understand_this_will_move_robot),
            "source": "leader_teleop_follower_pose",
            "absolute_pose_source": "follower",
            "primitive_entry": primitive_entry,
            "warning": "" if follower_motion_changed else "WARNING: follower did not move during teleop; saved pose may be unchanged.",
        }
        summary_path = record_run_dir / "summary.json"
        markdown_path = record_run_dir / "summary.md"
        metadata_path = record_run_dir / "metadata.json"
        print(json.dumps({"primitive_name": primitive_name, "leader_start_state": leader_start, "leader_end_state": leader_end, "follower_start_state": follower_start, "follower_end_state": follower_end, "target_state": target_state, "action_sent_samples": len(follower_actions)}, ensure_ascii=False, indent=2))
        if dry_run:
            return summary, None, None
        output_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path.write_text(
            "\n".join(
                [
                    "# SO101 leader teleop follower pose",
                    "",
                    f"- primitive_name: `{primitive_name}`",
                    f"- source: `leader_teleop_follower_pose`",
                    f"- execution_mode: `absolute_pose`",
                    f"- record_mode: `leader_teleop_follower_pose`",
                    f"- leader_start_state: `{json.dumps(leader_start, ensure_ascii=False)}`",
                    f"- leader_end_state: `{json.dumps(leader_end, ensure_ascii=False)}`",
                    f"- follower_start_state: `{json.dumps(follower_start, ensure_ascii=False)}`",
                    f"- follower_end_state: `{json.dumps(follower_end, ensure_ascii=False)}`",
                    f"- target_state: `{json.dumps(target_state, ensure_ascii=False)}`",
                    f"- action_sent_samples: `{len(follower_actions)}`",
                    f"- saved_to: `{output_path}`",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        metadata_path.write_text(
            json.dumps(
                {
                    **summary,
                    "metadata_path": str(metadata_path),
                    "note": "Leader teleop is used to move the follower; the follower end pose is saved as an absolute_pose primitive preset.",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return summary, summary_path, markdown_path
    finally:
        if follower_executor is not None and hasattr(follower_executor, "disconnect"):
            try:
                follower_executor.disconnect()
            except Exception:  # noqa: BLE001
                pass
        if leader is not None and getattr(leader, "is_connected", False):
            try:
                leader.disconnect()
            except Exception:  # noqa: BLE001
                pass


def _build_primitive_reach_markdown(summary: dict[str, Any]) -> str:
    preset_catalog = summary.get("preset_catalog_json", {})
    lines = [
        "# SO101 VLM primitive reach",
        "",
        f"- instruction: `{summary['instruction']}`",
        f"- target_name_requested: `{summary['target_name_requested']}`",
        f"- calibration_mode: `{summary['calibration_mode']}`",
        f"- forced_primitive: `{summary['forced_primitive']}`",
        f"- force_primitive_repeat: `{summary.get('force_primitive_repeat', '')}`",
        f"- primitive_source: `{summary.get('primitive_source', '')}`",
        f"- dry_run: `{summary['dry_run']}`",
        f"- live_confirmed: `{summary['live_confirmed']}`",
        f"- primitive_preset_path: `{summary['primitive_preset_path']}`",
        f"- leader_primitive_path: `{summary.get('leader_primitive_path', '')}`",
        f"- primitive_preset_version: `{summary['primitive_preset_version']}`",
        f"- preset_enabled: `{summary['preset_enabled']}`",
        f"- max_steps: `{summary['max_steps']}`",
        f"- steps_evaluated: `{summary['steps_evaluated']}`",
        f"- steps_executed: `{summary['steps_executed']}`",
        f"- target_reached_candidate: `{summary['target_reached_candidate']}`",
        f"- grasp_attempted: `{summary['grasp_attempted']}`",
        f"- motion_too_small_count: `{summary['motion_too_small_count']}`",
        f"- motion_warning: `{summary['motion_warning']}`",
        f"- abs_error_after_move: `{summary.get('abs_error_after_move', {})}`",
        f"- abs_error_after_hold: `{summary.get('abs_error_after_hold', {})}`",
        f"- absolute_pose_duration_s: `{summary.get('absolute_pose_duration_s', '')}`",
        f"- absolute_pose_hold_s: `{summary.get('absolute_pose_hold_s', '')}`",
        f"- absolute_pose_control_hz: `{summary.get('absolute_pose_control_hz', '')}`",
        f"- absolute_pose_tolerance: `{summary.get('absolute_pose_tolerance', '')}`",
        f"- absolute_pose_send_mode: `{summary.get('absolute_pose_send_mode', '')}`",
        f"- absolute_pose_wait_until_reached: `{summary.get('absolute_pose_wait_until_reached', '')}`",
        f"- absolute_pose_reached: `{summary.get('absolute_pose_reached', '')}`",
        f"- absolute_pose_reach_wait_s: `{summary.get('absolute_pose_reach_wait_s', '')}`",
        f"- absolute_pose_reach_tolerance: `{summary.get('absolute_pose_reach_tolerance', '')}`",
        f"- absolute_pose_max_wait_s: `{summary.get('absolute_pose_max_wait_s', '')}`",
        f"- absolute_pose_direct_sent: `{summary.get('absolute_pose_direct_sent', '')}`",
        f"- absolute_pose_duration_ignored: `{summary.get('absolute_pose_duration_ignored', '')}`",
        f"- send_action_count: `{summary.get('send_action_count', '')}`",
        f"- move_send_action_count: `{summary.get('move_send_action_count', '')}`",
        f"- hold_send_action_count: `{summary.get('hold_send_action_count', '')}`",
        "",
        "## Primitive / preset mapping",
        "",
    ]
    for primitive_name in (
        "move_left_small",
        "move_right_small",
        "move_forward_small",
        "move_back_small",
        "stop",
        "reobserve_or_stop",
        "stop_low_confidence",
        "stop_instruction_target_mismatch",
        "centered_candidate",
    ):
        lines.append(f"- `{primitive_name}`")
    lines.extend(["", "## Primitive preset catalog", ""])
    if isinstance(preset_catalog, dict):
        lines.append(f"- `{preset_catalog.get('version', '')}`")
        for preset_name, preset_payload in (preset_catalog.get("presets") or {}).items():
            lines.append(f"- `{preset_name}`: `{preset_payload}`")
    return "\n".join(lines) + "\n"


def _evaluate_safety_gate(grounding_summary: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not bool(grounding_summary.get("target_visible", False)):
        reasons.append("target_not_visible")
    confidence = grounding_summary.get("confidence")
    if not isinstance(confidence, (int, float)) or float(confidence) < float(grounding_summary.get("confidence_threshold", 0.6)):
        reasons.append("low_confidence")
    selected_primitive = grounding_summary.get("final_selected_primitive") or grounding_summary.get("selected_primitive")
    if is_stop_like_primitive(selected_primitive):
        reasons.append("stop_primitive")
    normalized_target_name = _normalize_safety_gate_target_name(grounding_summary.get("normalized_target_name"))
    target_profile_name = str(grounding_summary.get("target_profile_name") or "")
    normalized_target_profile_name = _normalize_safety_gate_target_name(target_profile_name)
    target_candidate_valid = bool(grounding_summary.get("target_candidate_valid", False))
    locked_target_active = bool(grounding_summary.get("locked_target_active", False))
    bypass_unknown_target = _should_bypass_unknown_target_by_profile(grounding_summary)
    marker_available = bool(grounding_summary.get("selected_gripper_marker_center_xy"))
    effective_target_name = (
        normalized_target_profile_name
        if bypass_unknown_target and normalized_target_profile_name != "unknown"
        else normalized_target_name
    )
    instruction_target_match = grounding_summary.get("instruction_target_match")
    instruction_target_mismatch_bypassed_by_profile = bool(
        instruction_target_match is False and bypass_unknown_target
    )
    if instruction_target_match is False and not instruction_target_mismatch_bypassed_by_profile:
        reasons.append("instruction_target_mismatch")
    if effective_target_name not in SAFETY_GATE_ALLOWED_TARGET_NAMES and not bypass_unknown_target:
        reasons.append("unknown_target")
    if locked_target_active and not marker_available:
        reasons.append("marker_missing")
    if bypass_unknown_target and normalized_target_profile_name != "unknown":
        target_identity_source = "target_profile"
    elif normalized_target_name in SAFETY_GATE_ALLOWED_TARGET_NAMES:
        target_identity_source = "vlm"
    elif target_candidate_valid or grounding_summary.get("selected_target_bbox_xyxy") or grounding_summary.get("locked_target_bbox_xyxy"):
        target_identity_source = "candidate"
    else:
        target_identity_source = "unknown"
    passed = not reasons
    return {
        "passed": passed,
        "reasons": reasons,
        "target_name": effective_target_name,
        "target_profile_name": target_profile_name,
        "target_candidate_valid": target_candidate_valid,
        "locked_target_active": locked_target_active,
        "marker_available": marker_available,
        "unknown_target_bypassed_by_profile": bypass_unknown_target,
        "instruction_target_mismatch_bypassed_by_profile": instruction_target_mismatch_bypassed_by_profile,
        "target_identity_source": target_identity_source,
    }


def _load_grounding_summary(
    *,
    instruction: str,
    target_name: str | None,
    max_steps: int,
    confidence_threshold: float,
    grounding_log_dir: Path,
) -> tuple[dict[str, Any], Path, Path]:
    summary, summary_path, markdown_path = run_so101_vlm_grounded_dry_run(
        instruction=instruction,
        target_name=target_name,
        max_steps=max_steps,
        confidence_threshold=confidence_threshold,
        log_dir=grounding_log_dir,
    )
    summary = dict(summary)
    summary["confidence_threshold"] = confidence_threshold
    summary = ensure_wrist_motor_block_observation_fields(summary)
    return summary, summary_path, markdown_path


def _read_json_file(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    path_obj = Path(path)
    if not path_obj.exists():
        return {}
    try:
        payload = json.loads(path_obj.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _target_grid_from_location(target_location: str | None) -> dict[str, Any]:
    normalized = str(target_location or "").strip().lower()
    x_label = "unknown"
    y_label = "unknown"
    x_value = 0.0
    y_value = 0.0

    if "left" in normalized:
        x_label = "left"
        x_value = -1.0
    elif "right" in normalized:
        x_label = "right"
        x_value = 1.0
    elif "center" in normalized or "centre" in normalized:
        x_label = "center"
        x_value = 0.0

    if "front" in normalized:
        y_label = "front"
        y_value = 1.0
    elif "back" in normalized or "rear" in normalized:
        y_label = "back"
        y_value = -1.0
    elif "center" in normalized or "centre" in normalized or "near" in normalized:
        y_label = "center"
        y_value = 0.0

    return {"x": x_value, "y": y_value, "x_label": x_label, "y_label": y_label}


def _write_live_grounding_markdown(summary: dict[str, Any], markdown_path: Path) -> None:
    lines = [
        "# live grounding",
        "",
        f"- phase: `{summary.get('phase', '')}`",
        f"- grounding_dry_run: `{summary.get('grounding_dry_run', '')}`",
        f"- scene_observer_image_mode: `{summary.get('scene_observer_image_mode', 'original')}`",
        f"- original_image_path: `{summary.get('original_image_path', '')}`",
        f"- detection_debug_image_path: `{summary.get('detection_debug_image_path', '')}`",
        f"- annotated_image_path: `{summary.get('annotated_image_path', '')}`",
        f"- relation_crop_path: `{summary.get('relation_crop_path', '')}`",
        f"- image_path: `{summary.get('image_path', '')}`",
        f"- capture_path: `{summary.get('capture_path', '')}`",
        f"- camera_index: `{summary.get('camera_index', '')}`",
        f"- raw_target_name: `{summary.get('raw_target_name', '')}`",
        f"- normalized_target_name: `{summary.get('normalized_target_name', '')}`",
        f"- target_visible: `{summary.get('target_visible', '')}`",
        f"- confidence: `{summary.get('confidence', '')}`",
        f"- target_location: `{summary.get('target_location', '')}`",
        f"- wrist_motor_block_visible: `{summary.get('wrist_motor_block_visible', False)}`",
        f"- wrist_motor_block_confidence: `{summary.get('wrist_motor_block_confidence', 0.0)}`",
        f"- wrist_motor_relative_position: `{summary.get('wrist_motor_relative_position', 'unknown')}`",
        f"- wrist_motor_distance_band: `{summary.get('wrist_motor_distance_band', 'unknown')}`",
        f"- pregrasp_ready: `{summary.get('pregrasp_ready', False)}`",
        f"- stop_recommended: `{summary.get('stop_recommended', False)}`",
        f"- reobserve_recommended: `{summary.get('reobserve_recommended', False)}`",
        f"- risk: `{summary.get('risk', 'unknown')}`",
        f"- wrist_motor_reason: `{summary.get('wrist_motor_reason', '')}`",
        f"- pen_visible_cv: `{summary.get('pen_visible_cv', False)}`",
        f"- pen_angle_deg: `{summary.get('pen_angle_deg', None)}`",
        f"- pen_detection_reason: `{summary.get('pen_detection_reason', '')}`",
        f"- gripper_marker_visible: `{summary.get('gripper_marker_visible', False)}`",
        f"- gripper_marker_detection_reason: `{summary.get('gripper_marker_detection_reason', '')}`",
        f"- pen_gripper_distance_px: `{summary.get('pen_gripper_distance_px', None)}`",
        f"- gripper_marker_relative_to_pen: `{summary.get('gripper_marker_relative_to_pen', 'unknown')}`",
        f"- pregrasp_geometry_candidate: `{summary.get('pregrasp_geometry_candidate', False)}`",
        f"- pregrasp_geometry_reason: `{summary.get('pregrasp_geometry_reason', '')}`",
        f"- grounding_error: `{summary.get('grounding_error', '')}`",
    ]
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _empty_marker_geometry() -> dict[str, Any]:
    return {
        "visible": False,
        "center_xy": None,
        "bbox_xyxy": None,
        "area_px": 0.0,
        "reason": "",
        "angle_deg": None,
    }


def _union_box_with_margin(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    *,
    width: int,
    height: int,
    margin: int,
) -> tuple[int, int, int, int]:
    left = max(0, min(first[0], second[0]) - margin)
    top = max(0, min(first[1], second[1]) - margin)
    right = min(width, max(first[2], second[2]) + margin)
    bottom = min(height, max(first[3], second[3]) + margin)
    return (left, top, right, bottom)


def _fallback_relation_crop_box(width: int, height: int) -> tuple[int, int, int, int]:
    return (
        int(width * 0.30),
        int(height * 0.20),
        int(width * 0.72),
        int(height * 0.68),
    )


def _mask_for_hsv_ranges(hsv_image: np.ndarray, ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]]) -> np.ndarray:
    import cv2

    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        current = cv2.inRange(
            hsv_image,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask, current)
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _bbox_iou(first: list[int] | tuple[int, int, int, int] | None, second: list[int] | tuple[int, int, int, int] | None) -> float:
    if not first or not second:
        return 0.0
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = float((right - left) * (bottom - top))
    first_area = float(max(0, first[2] - first[0]) * max(0, first[3] - first[1]))
    second_area = float(max(0, second[2] - second[0]) * max(0, second[3] - second[1]))
    union = first_area + second_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def _bbox_touches_image_edge(bbox: list[int], *, image_width: int, image_height: int) -> bool:
    return (
        bbox[0] <= 0
        or bbox[1] <= 0
        or bbox[2] >= image_width - 1
        or bbox[3] >= image_height - 1
    )


def _extract_mask_candidates(mask: np.ndarray) -> list[dict[str, Any]]:
    import cv2

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[dict[str, Any]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(contour))
        if area <= 0.0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        width = max(1, int(w))
        height = max(1, int(h))
        candidates.append(
            {
                "visible": True,
                "center_xy": [float(x + width / 2.0), float(y + height / 2.0)],
                "bbox_xyxy": [int(x), int(y), int(x + width), int(y + height)],
                "area_px": area,
                "width_px": width,
                "height_px": height,
                "aspect_ratio": max(width, height) / max(1.0, min(width, height)),
                "reason": "",
            }
        )
    return candidates


def _count_mask_pixels(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask))


def _bbox_expand(bbox: list[int], *, image_width: int, image_height: int, margin: int) -> list[int]:
    return [
        max(0, bbox[0] - margin),
        max(0, bbox[1] - margin),
        min(image_width, bbox[2] + margin),
        min(image_height, bbox[3] + margin),
    ]


def _build_cv_pen_candidates(
    raw_candidates: list[dict[str, Any]],
    *,
    image_width: int,
    image_height: int,
    image_area: float,
    blue_mask: np.ndarray,
    target_profile: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    shape_mode = str(target_profile.get("shape_mode", "elongated"))
    default_min_aspect_ratio = float(target_profile.get("min_aspect_ratio", 1.75))
    max_aspect_ratio = float(target_profile.get("max_aspect_ratio", 12.0))
    min_area_px = float(target_profile.get("min_area_px", 200))
    max_area_px = float(target_profile.get("max_area_px", 8000))
    use_blue_support = bool(target_profile.get("use_blue_support", True))
    blue_supported_min_aspect_ratio = default_min_aspect_ratio
    accepted: list[dict[str, Any]] = []
    annotated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate in raw_candidates:
        current = dict(candidate)
        bbox = current["bbox_xyxy"]
        area_ratio = current["area_px"] / max(1.0, image_area)
        expanded_bbox = _bbox_expand(bbox, image_width=image_width, image_height=image_height, margin=8)
        blue_roi = blue_mask[expanded_bbox[1] : expanded_bbox[3], expanded_bbox[0] : expanded_bbox[2]]
        blue_pixels = _count_mask_pixels(blue_roi)
        current["blue_pixels_nearby"] = blue_pixels
        current["blue_support"] = blue_pixels > 0
        if _bbox_touches_image_edge(bbox, image_width=image_width, image_height=image_height):
            current["reason"] = "Rejected: candidate touches the image edge."
            current["accepted"] = False
        elif current["area_px"] > max_area_px or area_ratio >= 0.06:
            current["reason"] = "Rejected: candidate area is too large for a target candidate."
            current["accepted"] = False
        elif current["area_px"] < min_area_px or area_ratio <= 0.00008:
            current["reason"] = "Rejected: candidate area is too small for a reliable target candidate."
            current["accepted"] = False
        elif shape_mode == "elongated" and current["aspect_ratio"] < (
            blue_supported_min_aspect_ratio if current["blue_support"] else default_min_aspect_ratio
        ):
            current["reason"] = "Rejected: candidate is not elongated enough for the target."
            current["accepted"] = False
        elif shape_mode != "elongated" and not (
            default_min_aspect_ratio <= float(current["aspect_ratio"]) <= max_aspect_ratio
        ):
            current["reason"] = "Rejected: candidate shape is outside the target profile range."
            current["accepted"] = False
        else:
            current["reason"] = (
                "Accepted as target candidate with nearby blue support."
                if blue_pixels > 0
                else "Accepted as low-priority target candidate without nearby blue support."
            )
            current["accepted"] = True
            current["candidate_id"] = f"target_candidate_{len(accepted) + 1:02d}"
            current["angle_deg"] = 0.0 if current["width_px"] >= current["height_px"] else 90.0
            accepted.append(
                {
                    "candidate_id": current["candidate_id"],
                    "bbox_xyxy": current["bbox_xyxy"],
                    "center_xy": current["center_xy"],
                    "area_px": current["area_px"],
                    "aspect_ratio": current["aspect_ratio"],
                    "angle_deg": current["angle_deg"],
                    "blue_pixels_nearby": blue_pixels,
                    "blue_support": blue_pixels > 0,
                }
            )
            if len(accepted) >= 5:
                annotated.append(current)
                break
        if not current.get("accepted", False):
            rejected.append(
                {
                    "bbox_xyxy": current["bbox_xyxy"],
                    "center_xy": current["center_xy"],
                    "rejection_reason": current["reason"],
                }
            )
        annotated.append(current)
    accepted.sort(key=lambda item: (bool(item.get("blue_support", False)), float(item.get("aspect_ratio", 0.0))), reverse=True)
    for index, item in enumerate(accepted, start=1):
        item["candidate_id"] = f"target_candidate_{index:02d}"
    return accepted[:5], annotated, {
        "num_pen_contours_raw": len(raw_candidates),
        "rejected_pen_candidates": rejected,
    }


def _build_cv_gripper_marker_candidates(
    raw_candidates: list[dict[str, Any]],
    *,
    image_width: int,
    image_height: int,
    image_area: float,
    cv_pen_candidates: list[dict[str, Any]],
    marker_mask: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    annotated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    before_size_filter = 0
    before_roi = 0
    after_roi = 0
    for candidate in raw_candidates:
        current = dict(candidate)
        bbox = current["bbox_xyxy"]
        width_px = int(current.get("width_px", 0) or 0)
        height_px = int(current.get("height_px", 0) or 0)
        area_ratio = current["area_px"] / max(1.0, image_area)
        before_size_filter += 1
        if _bbox_touches_image_edge(bbox, image_width=image_width, image_height=image_height):
            current["reason"] = "Rejected: candidate touches the image edge."
            current["accepted"] = False
        elif not (300 <= current["area_px"] <= 12000) or not (0.00008 <= area_ratio <= 0.08):
            current["reason"] = "Rejected: candidate area is outside the gripper marker range."
            current["accepted"] = False
        elif not (15 <= width_px <= 120):
            current["reason"] = "Rejected: candidate width is outside the gripper marker range."
            current["accepted"] = False
        elif not (30 <= height_px <= 180):
            current["reason"] = "Rejected: candidate height is outside the gripper marker range."
            current["accepted"] = False
        elif not (1.0 <= (height_px / max(1.0, width_px)) <= 5.0):
            current["reason"] = "Rejected: candidate shape is outside the gripper marker range."
            current["accepted"] = False
        else:
            before_roi += 1
            cx, cy = current["center_xy"]
            in_robot_roi = (
                image_width * 0.2 <= cx <= image_width * 0.95
                and image_height * 0.12 <= cy <= image_height * 0.9
            )
            if not in_robot_roi:
                current["reason"] = "Rejected: candidate is outside the robot-side ROI."
                current["accepted"] = False
            elif bbox[1] <= int(image_height * 0.08):
                current["reason"] = "Rejected: candidate is too close to the image top edge."
                current["accepted"] = False
            elif any(_bbox_iou(bbox, pen["bbox_xyxy"]) >= 0.2 for pen in cv_pen_candidates):
                current["reason"] = "Rejected: candidate overlaps too much with a target candidate."
                current["accepted"] = False
            else:
                current["reason"] = "Accepted as gripper marker candidate."
                current["accepted"] = True
                current["candidate_id"] = f"gripper_marker_candidate_{len(accepted) + 1:02d}"
                accepted.append(
                    {
                        "candidate_id": current["candidate_id"],
                        "bbox_xyxy": current["bbox_xyxy"],
                        "center_xy": current["center_xy"],
                        "area_px": current["area_px"],
                        "aspect_ratio": current["aspect_ratio"],
                    }
                )
                after_roi += 1
                if len(accepted) >= 5:
                    annotated.append(current)
                    break
        if not current.get("accepted", False):
            rejected.append(
                {
                    "bbox_xyxy": current["bbox_xyxy"],
                    "center_xy": current["center_xy"],
                    "rejection_reason": current["reason"],
                }
            )
        annotated.append(current)
    return accepted[:5], annotated, {
        "num_marker_mask_pixels": _count_mask_pixels(marker_mask),
        "num_marker_contours_raw": len(raw_candidates),
        "num_marker_candidates_before_size_filter": before_size_filter,
        "num_marker_candidates_before_roi": before_roi,
        "num_marker_candidates_after_roi": after_roi,
        "rejected_gripper_marker_candidates": rejected,
    }


def _find_candidate_by_id(candidates: list[dict[str, Any]], candidate_id: str | None) -> dict[str, Any] | None:
    if not candidate_id:
        return None
    normalized_candidate_ids = [candidate_id]
    if candidate_id.startswith("pen_candidate_"):
        normalized_candidate_ids.append(candidate_id.replace("pen_candidate_", "target_candidate_", 1))
    for candidate in candidates:
        if candidate.get("candidate_id") in normalized_candidate_ids:
            return candidate
    return None


def _center_distance_px(center_a: list[float] | None, center_b: list[float] | None) -> float | None:
    if not center_a or not center_b or len(center_a) != 2 or len(center_b) != 2:
        return None
    return float(math.hypot(float(center_a[0]) - float(center_b[0]), float(center_a[1]) - float(center_b[1])))


def _select_tracking_gripper_marker_candidate(
    candidates: list[dict[str, Any]],
    *,
    image_width: int,
    image_height: int,
    previous_marker_center_xy: list[float] | None,
    marker_jump_threshold_px: float,
    tracking_confidence_threshold: float,
) -> dict[str, Any]:
    validated_candidates: list[dict[str, Any]] = []
    rejected_reasons: list[str] = []
    for candidate in candidates:
        valid, reason = _validate_gripper_marker_candidate_roi(
            candidate,
            image_width=image_width,
            image_height=image_height,
            pen_candidate=None,
        )
        if valid:
            validated_candidates.append(candidate)
        else:
            rejected_reasons.append(reason)

    if not validated_candidates:
        return {
            "selected_candidate": None,
            "selection_source": "opencv_tracking",
            "tracking_distance_px": None,
            "tracking_confidence": 0.0,
            "marker_lost_increment": 1,
            "marker_reacquire_requested": False,
            "selection_reason": "; ".join(rejected_reasons) or "No valid gripper marker candidates after ROI validation.",
            "tracking_jump_detected": False,
            "tracking_ambiguous": False,
        }

    if len(validated_candidates) == 1:
        only_candidate = validated_candidates[0]
        distance_px = _center_distance_px(previous_marker_center_xy, only_candidate.get("center_xy"))
        jump_detected = distance_px is not None and distance_px > marker_jump_threshold_px
        confidence = 1.0 if distance_px is None else max(0.0, 1.0 - min(distance_px / max(marker_jump_threshold_px, 1.0), 1.0))
        return {
            "selected_candidate": only_candidate,
            "selection_source": "opencv_single_candidate",
            "tracking_distance_px": distance_px,
            "tracking_confidence": confidence,
            "marker_lost_increment": 0,
            "marker_reacquire_requested": bool(jump_detected and confidence < tracking_confidence_threshold),
            "selection_reason": "Single valid gripper marker candidate selected via OpenCV.",
            "tracking_jump_detected": bool(jump_detected),
            "tracking_ambiguous": False,
        }

    if previous_marker_center_xy and len(previous_marker_center_xy) == 2:
        ranked = sorted(
            validated_candidates,
            key=lambda candidate: _center_distance_px(previous_marker_center_xy, candidate.get("center_xy")) or float("inf"),
        )
        selected_candidate = ranked[0]
        distance_px = _center_distance_px(previous_marker_center_xy, selected_candidate.get("center_xy"))
        confidence = 0.0 if distance_px is None else max(
            0.0,
            1.0 - min(distance_px / max(marker_jump_threshold_px, 1.0), 1.0),
        )
        jump_detected = distance_px is not None and distance_px > marker_jump_threshold_px
        return {
            "selected_candidate": selected_candidate,
            "selection_source": "opencv_tracking",
            "tracking_distance_px": distance_px,
            "tracking_confidence": confidence,
            "marker_lost_increment": 0,
            "marker_reacquire_requested": bool(jump_detected or confidence < tracking_confidence_threshold),
            "selection_reason": "Selected nearest valid gripper marker candidate to previous marker center.",
            "tracking_jump_detected": bool(jump_detected),
            "tracking_ambiguous": True,
        }

    return {
        "selected_candidate": validated_candidates[0],
        "selection_source": "opencv_single_candidate",
        "tracking_distance_px": None,
        "tracking_confidence": 1.0,
        "marker_lost_increment": 0,
        "marker_reacquire_requested": False,
        "selection_reason": "No previous marker center; selected first valid OpenCV marker candidate.",
        "tracking_jump_detected": False,
        "tracking_ambiguous": len(validated_candidates) > 1,
    }


def _should_call_vlm_candidate_selection(
    *,
    vlm_selection_frequency: str,
    locked_target_state: dict[str, Any] | None,
    marker_tracking_state: dict[str, Any] | None,
    force_reobserve: bool,
    tracking_result: dict[str, Any],
    marker_lost_reacquire_steps: int,
) -> tuple[bool, str]:
    frequency = str(vlm_selection_frequency or DEFAULT_VLM_SELECTION_FREQUENCY).strip().lower()
    locked_active = bool((locked_target_state or {}).get("locked_target_active", False))
    marker_lost_count = int((marker_tracking_state or {}).get("marker_lost_count", 0) or 0)
    if frequency == "every_step":
        return True, "every_step"
    if force_reobserve:
        return True, "force_reobserve"
    if frequency == "init_only":
        if not locked_active:
            return True, "locked_target_missing"
        return False, "locked_target_active"
    if frequency == "on_lost":
        if not locked_active:
            return True, "locked_target_inactive"
        if bool(tracking_result.get("marker_reacquire_requested", False)):
            return True, "marker_reacquire_requested"
        if marker_lost_count + int(tracking_result.get("marker_lost_increment", 0) or 0) >= marker_lost_reacquire_steps:
            return True, "marker_lost_consecutive"
        return False, "tracking_ok"
    raise ValueError("vlm_selection_frequency must be every_step, init_only, or on_lost")


def _compute_pen_marker_geometry(
    pen_candidate: dict[str, Any] | None,
    marker_candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    if not pen_candidate or not marker_candidate:
        return {
            "pen_gripper_distance_px": None,
            "gripper_marker_relative_to_pen": "unknown",
            "pregrasp_geometry_candidate": False,
            "pregrasp_geometry_reason": "Both selected pen and selected gripper marker must be available for geometry logging.",
        }
    if _bbox_iou(pen_candidate.get("bbox_xyxy"), marker_candidate.get("bbox_xyxy")) >= 0.2:
        return {
            "pen_gripper_distance_px": None,
            "gripper_marker_relative_to_pen": "unknown",
            "pregrasp_geometry_candidate": False,
            "pregrasp_geometry_reason": "pen and gripper marker detections overlap; likely same object",
        }
    tx, ty = pen_candidate["center_xy"]
    wx, wy = marker_candidate["center_xy"]
    center_distance = float(math.hypot(wx - tx, wy - ty))
    x_diff = wx - tx
    y_diff = wy - ty
    target_box = pen_candidate["bbox_xyxy"]
    marker_box = marker_candidate["bbox_xyxy"]
    if marker_box[0] > target_box[2]:
        relative = "past_pen"
    elif abs(x_diff) <= max(20.0, (target_box[2] - target_box[0]) * 0.4):
        relative = "aligned_horizontally"
    elif x_diff < 0:
        relative = "left_of_pen"
    else:
        relative = "right_of_pen"
    candidate = center_distance <= 140.0 and relative != "past_pen"
    reason = (
        "Selected pen and gripper marker are both visible, center distance is within threshold, and the gripper marker has not passed the pen."
        if candidate
        else "Selected pen and gripper marker are visible but either too far apart or the gripper marker appears to have passed the pen."
    )
    if y_diff < -120:
        candidate = False
        reason = "Selected gripper marker is still far above the pen."
    return {
        "pen_gripper_distance_px": center_distance,
        "gripper_marker_relative_to_pen": relative,
        "pregrasp_geometry_candidate": bool(candidate),
        "pregrasp_geometry_reason": reason,
    }


def _validate_pen_candidate_roi(
    candidate: dict[str, Any] | None,
    *,
    image_width: int,
    image_height: int,
    target_profile: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    profile = dict(target_profile or {})
    shape_mode = str(profile.get("shape_mode", "elongated"))
    default_min_aspect_ratio = float(profile.get("min_aspect_ratio", 1.75))
    max_aspect_ratio = float(profile.get("max_aspect_ratio", 12.0))
    min_area_px = float(profile.get("min_area_px", 200))
    max_area_px = float(profile.get("max_area_px", 8000))
    use_blue_support = bool(profile.get("use_blue_support", True))
    blue_supported_min_aspect_ratio = default_min_aspect_ratio
    if candidate is None:
        return False, "No target candidate selected."
    bbox = candidate.get("bbox_xyxy")
    if not bbox or len(bbox) != 4:
        return False, "Target candidate is missing bbox."
    if _bbox_touches_image_edge(bbox, image_width=image_width, image_height=image_height):
        return False, "Target candidate validation failed: bbox touches image edge."
    area = max(1, bbox[2] - bbox[0]) * max(1, bbox[3] - bbox[1])
    area_ratio = area / max(1.0, float(image_width * image_height))
    if area_ratio >= 0.06 or area > max_area_px:
        return False, "Target candidate validation failed: bbox is too large."
    if area < min_area_px:
        return False, "Target candidate validation failed: bbox is too small."
    aspect_ratio = float(candidate.get("aspect_ratio", 0.0) or 0.0)
    min_aspect_ratio = blue_supported_min_aspect_ratio if bool(candidate.get("blue_support", False)) else default_min_aspect_ratio
    if shape_mode == "elongated":
        if aspect_ratio < min_aspect_ratio:
            return False, "Target candidate validation failed: candidate is not elongated enough."
    elif not (default_min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
        return False, "Target candidate validation failed: candidate shape is outside the target profile range."
    return True, "Target candidate passed ROI validation."


def _validate_pen_candidate_lock_roi(
    candidate: dict[str, Any] | None,
    *,
    image_width: int,
    image_height: int,
    target_profile: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    if candidate is None:
        return False, "Pen candidate lock ROI validation failed: no candidate selected."
    bbox = candidate.get("bbox_xyxy")
    center = candidate.get("center_xy")
    if not bbox or len(bbox) != 4 or not center or len(center) != 2:
        return False, "Pen candidate lock ROI validation failed: missing bbox or center."
    profile = dict(target_profile or {})
    lock_roi = profile.get("lock_roi") if isinstance(profile.get("lock_roi"), dict) else {}
    x_min_ratio = float(lock_roi.get("x_min_ratio", 0.20))
    x_max_ratio = float(lock_roi.get("x_max_ratio", 0.80))
    y_min_ratio = float(lock_roi.get("y_min_ratio", 0.15))
    y_max_ratio = float(lock_roi.get("y_max_ratio", 0.85))
    center_x = float(center[0])
    center_y = float(center[1])
    if center_y > float(image_height) * y_max_ratio:
        return False, "Pen candidate lock ROI validation failed: candidate center is too close to the image bottom."
    if center_x < float(image_width) * x_min_ratio or center_x > float(image_width) * x_max_ratio:
        return False, "Target candidate lock ROI validation failed: candidate center is outside the horizontal lock ROI."
    if center_y < float(image_height) * y_min_ratio:
        return False, "Target candidate lock ROI validation failed: candidate center is above the lock ROI."
    if int(bbox[3]) >= int(image_height * min(0.98, y_max_ratio + 0.08)):
        return False, "Target candidate lock ROI validation failed: candidate bbox is too close to the lower image edge."
    return True, "Target candidate passed lock ROI validation."


def _validate_gripper_marker_candidate_roi(
    candidate: dict[str, Any] | None,
    *,
    image_width: int,
    image_height: int,
    pen_candidate: dict[str, Any] | None,
) -> tuple[bool, str]:
    if candidate is None:
        return False, "No gripper marker candidate selected."
    bbox = candidate.get("bbox_xyxy")
    if not bbox or len(bbox) != 4:
        return False, "Gripper marker candidate is missing bbox."
    if _bbox_touches_image_edge(bbox, image_width=image_width, image_height=image_height):
        return False, "Gripper marker validation failed: bbox touches image edge."
    if bbox[1] <= int(image_height * 0.08):
        return False, "Gripper marker validation failed: candidate is too close to the image top edge."
    cx, cy = candidate.get("center_xy", [None, None])
    if cx is None or cy is None:
        return False, "Gripper marker validation failed: center is missing."
    if cx < image_width * 0.2 or cx > image_width * 0.95 or cy < image_height * 0.15 or cy > image_height * 0.95:
        return False, "Gripper marker validation failed: candidate is outside the robot wrist/gripper ROI."
    if pen_candidate and _bbox_iou(bbox, pen_candidate.get("bbox_xyxy")) >= 0.2:
        return False, "Gripper marker validation failed: candidate overlaps too much with the selected pen candidate."
    return True, "Gripper marker candidate passed ROI validation."


def _estimate_pen_extent_from_seed_candidate(
    image_path: Path,
    seed_candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    if seed_candidate is None:
        return {
            "estimated_pen_bbox_xyxy": None,
            "estimated_pen_center_xy": None,
            "estimated_pen_axis_angle_deg": None,
            "estimated_pen_length_px": None,
            "pen_extent_estimation_reason": "No pen seed candidate was selected.",
        }
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return {
            "estimated_pen_bbox_xyxy": None,
            "estimated_pen_center_xy": None,
            "estimated_pen_axis_angle_deg": None,
            "estimated_pen_length_px": None,
            "pen_extent_estimation_reason": "OpenCV is not available for pen extent estimation.",
        }
    image = cv2.imread(str(image_path))
    if image is None:
        return {
            "estimated_pen_bbox_xyxy": None,
            "estimated_pen_center_xy": None,
            "estimated_pen_axis_angle_deg": None,
            "estimated_pen_length_px": None,
            "pen_extent_estimation_reason": "Failed to read image for pen extent estimation.",
        }
    image_height, image_width = image.shape[:2]
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pen_mask = _mask_for_hsv_ranges(
        hsv_image,
        [
            ((0, 120, 50), (25, 255, 255)),
            ((170, 120, 50), (179, 255, 255)),
        ],
    )
    x1, y1, x2, y2 = seed_candidate["bbox_xyxy"]
    seed_width = max(1, x2 - x1)
    seed_height = max(1, y2 - y1)
    margin_x = max(40, seed_width * 6)
    margin_y = max(25, seed_height * 6)
    roi_left = max(0, x1 - margin_x)
    roi_top = max(0, y1 - margin_y)
    roi_right = min(image_width, x2 + margin_x)
    roi_bottom = min(image_height, y2 + margin_y)
    roi_mask = pen_mask[roi_top:roi_bottom, roi_left:roi_right]
    candidates = _extract_mask_candidates(roi_mask)
    if not candidates:
        return {
            "estimated_pen_bbox_xyxy": None,
            "estimated_pen_center_xy": None,
            "estimated_pen_axis_angle_deg": None,
            "estimated_pen_length_px": None,
            "pen_extent_estimation_reason": "No pen extent contour was found around the selected seed.",
        }
    seed_cx, seed_cy = seed_candidate["center_xy"]
    best_candidate = None
    best_score = None
    for candidate in candidates:
        bbox = candidate["bbox_xyxy"]
        global_bbox = [
            bbox[0] + roi_left,
            bbox[1] + roi_top,
            bbox[2] + roi_left,
            bbox[3] + roi_top,
        ]
        global_center = [candidate["center_xy"][0] + roi_left, candidate["center_xy"][1] + roi_top]
        distance = math.hypot(global_center[0] - seed_cx, global_center[1] - seed_cy)
        score = (
            -distance,
            candidate["aspect_ratio"],
            candidate["area_px"],
        )
        if best_candidate is None or score > best_score:
            best_score = score
            best_candidate = {
                "bbox_xyxy": global_bbox,
                "center_xy": global_center,
                "angle_deg": 0.0 if candidate["width_px"] >= candidate["height_px"] else 90.0,
                "length_px": float(max(candidate["width_px"], candidate["height_px"])),
            }
    return {
        "estimated_pen_bbox_xyxy": best_candidate["bbox_xyxy"],
        "estimated_pen_center_xy": best_candidate["center_xy"],
        "estimated_pen_axis_angle_deg": best_candidate["angle_deg"],
        "estimated_pen_length_px": best_candidate["length_px"],
        "pen_extent_estimation_reason": "Estimated pen extent from contours near the selected pen seed.",
    }


def _detect_pen_and_gripper_marker_geometry_from_image(
    image_path: Path,
    *,
    target_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target_profile = dict(target_profile or _resolve_target_profile(DEFAULT_TARGET_PROFILE_NAME))
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return {
            "pen": _empty_marker_geometry(),
            "gripper_marker": _empty_marker_geometry(),
            "pen_gripper_distance_px": None,
            "gripper_marker_relative_to_pen": "unknown",
            "pregrasp_geometry_candidate": False,
            "pregrasp_geometry_reason": "OpenCV is not available for geometry detection.",
        }

    image = cv2.imread(str(image_path))
    if image is None:
        return {
            "pen": _empty_marker_geometry(),
            "gripper_marker": _empty_marker_geometry(),
            "cv_pen_seed_candidates": [],
            "cv_pen_candidates": [],
            "cv_gripper_marker_candidates": [],
            "num_pen_blue_mask_pixels": 0,
            "num_pen_contours_raw": 0,
            "rejected_pen_candidates": [],
            "num_marker_mask_pixels": 0,
            "num_marker_contours_raw": 0,
            "num_marker_candidates_before_size_filter": 0,
            "num_marker_candidates_before_roi": 0,
            "num_marker_candidates_after_roi": 0,
            "rejected_gripper_marker_candidates": [],
            "pen_gripper_distance_px": None,
            "gripper_marker_relative_to_pen": "unknown",
            "pregrasp_geometry_candidate": False,
            "pregrasp_geometry_reason": "Failed to read image for geometry detection.",
            "pen_candidates": [],
            "gripper_marker_candidates": [],
        }

    image_height, image_width = image.shape[:2]
    image_area = float(image_width * image_height)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pen_blue_mask = _mask_for_hsv_ranges(
        hsv_image,
        [
            ((85, 40, 40), (140, 255, 255)),
        ],
    )
    pen_white_mask = _mask_for_hsv_ranges(
        hsv_image,
        [
            ((0, 0, 185), (179, 70, 255)),
        ],
    )
    blue_dilate_kernel = np.ones((9, 33), dtype=np.uint8)
    pen_blue_support_mask = cv2.dilate(pen_blue_mask, blue_dilate_kernel, iterations=1)
    pen_white_near_blue_mask = cv2.bitwise_and(pen_white_mask, pen_blue_support_mask)
    pen_mask = cv2.bitwise_or(pen_blue_mask, pen_white_near_blue_mask)
    gripper_marker_mask = _mask_for_hsv_ranges(
        hsv_image,
        [
            ((0, 90, 100), (12, 255, 255)),
            ((145, 55, 100), (179, 255, 255)),
        ],
    )
    pen_candidates = _extract_mask_candidates(pen_mask)
    gripper_marker_candidates = _extract_mask_candidates(gripper_marker_mask)
    cv_pen_candidates, annotated_pen_candidates, pen_stats = _build_cv_pen_candidates(
        pen_candidates,
        image_width=image_width,
        image_height=image_height,
        image_area=image_area,
        blue_mask=pen_blue_mask,
        target_profile=target_profile,
    )
    lock_filtered_cv_pen_candidates: list[dict[str, Any]] = []
    lock_rejected_pen_candidates: list[dict[str, Any]] = []
    for candidate in cv_pen_candidates:
        lock_valid, lock_reason = _validate_pen_candidate_lock_roi(
            candidate,
            image_width=image_width,
            image_height=image_height,
            target_profile=target_profile,
        )
        if lock_valid:
            lock_filtered_cv_pen_candidates.append(dict(candidate))
        else:
            lock_rejected_pen_candidates.append(
                {
                    "candidate_id": candidate.get("candidate_id"),
                    "bbox_xyxy": candidate.get("bbox_xyxy"),
                    "center_xy": candidate.get("center_xy"),
                    "rejection_reason": lock_reason,
                }
            )
    cv_gripper_marker_candidates, annotated_gripper_marker_candidates, marker_stats = _build_cv_gripper_marker_candidates(
        gripper_marker_candidates,
        image_width=image_width,
        image_height=image_height,
        image_area=image_area,
        cv_pen_candidates=lock_filtered_cv_pen_candidates,
        marker_mask=gripper_marker_mask,
    )

    pen = _empty_marker_geometry()
    if annotated_pen_candidates:
        pen["reason"] = str(annotated_pen_candidates[0].get("reason") or "No acceptable target candidate was detected from the original image.")
    else:
        pen["reason"] = "No acceptable target candidate was detected from the original image."
    gripper_marker = _empty_marker_geometry()
    if annotated_gripper_marker_candidates:
        gripper_marker["reason"] = str(
            annotated_gripper_marker_candidates[0].get("reason") or "No acceptable gripper marker candidate was detected from the original image."
        )
    else:
        gripper_marker["reason"] = "No acceptable gripper marker candidate was detected from the original image."

    return {
        "pen": pen,
        "gripper_marker": gripper_marker,
        "cv_pen_seed_candidates": lock_filtered_cv_pen_candidates,
        "cv_pen_candidates": lock_filtered_cv_pen_candidates,
        "cv_target_candidates": lock_filtered_cv_pen_candidates,
        "cv_gripper_marker_candidates": cv_gripper_marker_candidates,
        "num_pen_blue_mask_pixels": _count_mask_pixels(pen_blue_mask),
        "num_pen_contours_raw": pen_stats["num_pen_contours_raw"],
        "rejected_pen_candidates": pen_stats["rejected_pen_candidates"] + lock_rejected_pen_candidates,
        "num_marker_mask_pixels": marker_stats["num_marker_mask_pixels"],
        "num_marker_contours_raw": marker_stats["num_marker_contours_raw"],
        "num_marker_candidates_before_size_filter": marker_stats["num_marker_candidates_before_size_filter"],
        "num_marker_candidates_before_roi": marker_stats["num_marker_candidates_before_roi"],
        "num_marker_candidates_after_roi": marker_stats["num_marker_candidates_after_roi"],
        "rejected_gripper_marker_candidates": marker_stats["rejected_gripper_marker_candidates"],
        "pen_gripper_distance_px": None,
        "gripper_marker_relative_to_pen": "unknown",
        "pregrasp_geometry_candidate": False,
        "pregrasp_geometry_reason": "VLM candidate selection has not been applied yet.",
        "pen_candidates": annotated_pen_candidates,
        "gripper_marker_candidates": annotated_gripper_marker_candidates,
    }


def _create_scene_observer_visual_inputs(
    original_image_path: Path,
    *,
    scene_name: str,
    output_dir: Path,
    target_profile: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(original_image_path).convert("RGB")
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    candidate_image = image.copy()
    candidate_draw = ImageDraw.Draw(candidate_image)
    width, height = annotated.size
    geometry = _detect_pen_and_gripper_marker_geometry_from_image(original_image_path, target_profile=target_profile)
    pen = geometry["pen"]
    gripper_marker = geometry["gripper_marker"]
    pen_candidates = geometry.get("pen_candidates", [])
    gripper_marker_candidates = geometry.get("gripper_marker_candidates", [])
    cv_pen_candidates = geometry.get("cv_pen_candidates", [])
    cv_gripper_marker_candidates = geometry.get("cv_gripper_marker_candidates", [])

    relation_box: tuple[int, int, int, int]
    if pen["visible"] and gripper_marker["visible"]:
        relation_box = _union_box_with_margin(
            tuple(pen["bbox_xyxy"]),
            tuple(gripper_marker["bbox_xyxy"]),
            width=width,
            height=height,
            margin=max(24, int(round(min(width, height) * 0.03))),
        )
    elif pen["visible"]:
        relation_box = tuple(pen["bbox_xyxy"])
    elif gripper_marker["visible"]:
        relation_box = tuple(gripper_marker["bbox_xyxy"])
    else:
        relation_box = _fallback_relation_crop_box(width, height)

    if pen["visible"]:
        bbox = pen["bbox_xyxy"]
        center = pen["center_xy"]
        draw.rectangle(bbox, outline=(255, 120, 0), width=4)
        draw.text((bbox[0] + 6, max(0, bbox[1] - 24)), "TARGET_CV", fill=(255, 120, 0))
        draw.ellipse((center[0] - 5, center[1] - 5, center[0] + 5, center[1] + 5), fill=(255, 120, 0))
        if pen.get("angle_deg") is not None:
            draw.text((bbox[0] + 6, bbox[3] + 6), f"angle={pen['angle_deg']:.1f}", fill=(255, 120, 0))

    if gripper_marker["visible"]:
        bbox = gripper_marker["bbox_xyxy"]
        center = gripper_marker["center_xy"]
        draw.rectangle(bbox, outline=(0, 220, 255), width=4)
        draw.text((bbox[0] + 6, max(0, bbox[1] - 24)), "GRIPPER_MARKER", fill=(0, 220, 255))
        draw.ellipse((center[0] - 5, center[1] - 5, center[0] + 5, center[1] + 5), fill=(0, 220, 255))

    if pen["visible"] and gripper_marker["visible"]:
        draw.line([tuple(pen["center_xy"]), tuple(gripper_marker["center_xy"])], fill=(255, 0, 255), width=3)
        distance_text = f"distance_px={geometry['pen_gripper_distance_px']:.1f}"
        anchor_x = int((pen["center_xy"][0] + gripper_marker["center_xy"][0]) / 2)
        anchor_y = int((pen["center_xy"][1] + gripper_marker["center_xy"][1]) / 2)
        draw.text((anchor_x + 8, anchor_y + 8), distance_text, fill=(255, 0, 255))

    for candidate in pen_candidates:
        bbox = candidate["bbox_xyxy"]
        accepted = bool(candidate.get("reason", "").startswith("Accepted"))
        color = (255, 120, 0) if accepted else (160, 90, 40)
        draw.rectangle(bbox, outline=color, width=2)
        label = f"TARGET {'ACCEPT' if accepted else 'REJECT'}"
        reason_text = candidate.get("reason", "")
        draw.text((bbox[0] + 4, min(height - 14, bbox[3] + 4)), f"{label}: {reason_text}", fill=color)

    for candidate in gripper_marker_candidates:
        bbox = candidate["bbox_xyxy"]
        accepted = bool(candidate.get("reason", "").startswith("Accepted"))
        color = (0, 220, 255) if accepted else (0, 140, 170)
        draw.rectangle(bbox, outline=color, width=2)
        label = f"MARKER {'ACCEPT' if accepted else 'REJECT'}"
        reason_text = candidate.get("reason", "")
        draw.text((bbox[0] + 4, min(height - 14, bbox[3] + 4)), f"{label}: {reason_text}", fill=color)

    for candidate in cv_pen_candidates:
        bbox = candidate["bbox_xyxy"]
        candidate_draw.rectangle(bbox, outline=(255, 120, 0), width=3)
        candidate_draw.text((bbox[0] + 4, max(0, bbox[1] - 20)), str(candidate["candidate_id"]), fill=(255, 120, 0))

    for candidate in cv_gripper_marker_candidates:
        bbox = candidate["bbox_xyxy"]
        candidate_draw.rectangle(bbox, outline=(0, 220, 255), width=3)
        candidate_draw.text((bbox[0] + 4, max(0, bbox[1] - 20)), str(candidate["candidate_id"]), fill=(0, 220, 255))

    draw.rectangle(relation_box, outline=(120, 255, 120), width=3)
    draw.text((relation_box[0] + 8, relation_box[1] + 8), "TARGET_GRIPPER_CROP", fill=(120, 255, 120))

    detection_debug_image_path = output_dir / f"{scene_name}_detection_debug.png"
    annotated.save(detection_debug_image_path)
    vlm_candidate_image_path = output_dir / f"{scene_name}_candidate_image.png"
    candidate_image.save(vlm_candidate_image_path)

    relation_crop = image.crop(relation_box)
    relation_crop_path = output_dir / f"{scene_name}_pen_gripper_crop.png"
    relation_crop.save(relation_crop_path)

    return {
        "image_width": width,
        "image_height": height,
        "original_image_path": str(original_image_path),
        "detection_debug_image_path": str(detection_debug_image_path),
        "annotated_image_path": str(detection_debug_image_path),
        "vlm_candidate_image_path": str(vlm_candidate_image_path),
        "relation_crop_path": str(relation_crop_path),
        "relation_crop_box": list(relation_box),
        "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
        "target_profile": target_profile,
        "target_overlap_margin_x_px": int(target_profile.get("overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX)),
        "target_overlap_margin_y_px": int(target_profile.get("overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX)),
        "cv_pen_seed_candidates": cv_pen_candidates,
        "cv_pen_candidates": cv_pen_candidates,
        "cv_target_candidates": cv_pen_candidates,
        "cv_gripper_marker_candidates": cv_gripper_marker_candidates,
        "num_pen_blue_mask_pixels": geometry.get("num_pen_blue_mask_pixels", 0),
        "num_pen_contours_raw": geometry.get("num_pen_contours_raw", 0),
        "rejected_pen_candidates": geometry.get("rejected_pen_candidates", []),
        "num_marker_mask_pixels": geometry.get("num_marker_mask_pixels", 0),
        "num_marker_contours_raw": geometry.get("num_marker_contours_raw", 0),
        "num_marker_candidates_before_size_filter": geometry.get("num_marker_candidates_before_size_filter", 0),
        "num_marker_candidates_before_roi": geometry.get("num_marker_candidates_before_roi", 0),
        "num_marker_candidates_after_roi": geometry.get("num_marker_candidates_after_roi", 0),
        "rejected_gripper_marker_candidates": geometry.get("rejected_gripper_marker_candidates", []),
        "target_candidate_visible_cv": bool(cv_pen_candidates),
        "target_candidate_center_xy": cv_pen_candidates[0]["center_xy"] if cv_pen_candidates else None,
        "target_candidate_bbox_xyxy": cv_pen_candidates[0]["bbox_xyxy"] if cv_pen_candidates else None,
        "target_candidate_angle_deg": cv_pen_candidates[0].get("angle_deg") if cv_pen_candidates else None,
        "target_candidate_detection_reason": (
            "At least one target candidate is available for VLM selection."
            if cv_pen_candidates
            else pen["reason"]
        ),
        "pen_visible_cv": False,
        "pen_center_xy": None,
        "pen_bbox_xyxy": None,
        "pen_angle_deg": None,
        "pen_detection_reason": pen["reason"],
        "gripper_marker_visible_cv": bool(cv_gripper_marker_candidates),
        "gripper_marker_visible": False,
        "gripper_marker_center_xy": None,
        "gripper_marker_bbox_xyxy": None,
        "gripper_marker_detection_reason": (
            "At least one gripper marker candidate is available for VLM selection."
            if cv_gripper_marker_candidates
            else gripper_marker["reason"]
        ),
        "pen_gripper_distance_px": geometry["pen_gripper_distance_px"],
        "gripper_marker_relative_to_pen": geometry["gripper_marker_relative_to_pen"],
        "pregrasp_geometry_candidate": geometry["pregrasp_geometry_candidate"],
        "pregrasp_geometry_reason": geometry["pregrasp_geometry_reason"],
    }


def _annotate_selected_geometry_debug_image(
    *,
    debug_image_path: str | Path,
    selected_pen_center_xy: list[float] | None,
    selected_pen_bbox_xyxy: list[int] | None,
    selected_gripper_marker_center_xy: list[float] | None,
    expanded_selected_pen_bbox_xyxy: list[int] | None,
    expanded_locked_target_bbox_xyxy: list[int] | None,
    locked_target_center_xy: list[float] | None,
    locked_target_bbox_xyxy: list[int] | None,
    grasp_target_bbox_xyxy: list[int] | None = None,
    grasp_base_center_xy: list[float] | None = None,
    image_center_px: list[float] | None = None,
    grasp_target_center_xy: list[float] | None = None,
    radial_grasp_target_correction_direction: str = "",
    selected_geometry_action: str = "",
    pregrasp_dx_px: float | None = None,
    pregrasp_dy_px: float | None = None,
    stop_dx_threshold_px: float | None = None,
    stop_dy_threshold_px: float | None = None,
    stop_reason: str = "",
    inside_expanded_bbox: bool = False,
    center_stop_condition_met: bool = False,
    marker_passed_target_y: bool = False,
) -> None:
    raw_path = str(debug_image_path or "").strip()
    if not raw_path:
        return
    debug_path = Path(raw_path)
    if not debug_path.exists() or debug_path.is_dir():
        return
    image = Image.open(debug_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    if selected_pen_bbox_xyxy and len(selected_pen_bbox_xyxy) == 4:
        draw.rectangle(selected_pen_bbox_xyxy, outline=(255, 180, 0), width=2)
        draw.text(
            (selected_pen_bbox_xyxy[0] + 4, max(0, selected_pen_bbox_xyxy[1] - 16)),
            "CURRENT_TARGET_BBOX",
            fill=(255, 180, 0),
        )
    if expanded_selected_pen_bbox_xyxy and len(expanded_selected_pen_bbox_xyxy) == 4:
        draw.rectangle(expanded_selected_pen_bbox_xyxy, outline=(0, 255, 120), width=3)
        draw.text(
            (expanded_selected_pen_bbox_xyxy[0] + 4, max(0, expanded_selected_pen_bbox_xyxy[1] - 16)),
            "EXPANDED_TARGET_BBOX",
            fill=(0, 255, 120),
        )
    if expanded_locked_target_bbox_xyxy and len(expanded_locked_target_bbox_xyxy) == 4:
        draw.rectangle(expanded_locked_target_bbox_xyxy, outline=(0, 255, 255), width=3)
        draw.text(
            (expanded_locked_target_bbox_xyxy[0] + 4, min(image.size[1] - 18, expanded_locked_target_bbox_xyxy[3] + 4)),
            "EXPANDED_LOCKED_TARGET_BBOX",
            fill=(0, 255, 255),
        )
    if locked_target_bbox_xyxy and len(locked_target_bbox_xyxy) == 4:
        draw.rectangle(locked_target_bbox_xyxy, outline=(0, 160, 255), width=3)
        draw.text((locked_target_bbox_xyxy[0] + 4, locked_target_bbox_xyxy[3] + 4), "LOCKED_TARGET_BBOX", fill=(0, 160, 255))
    if grasp_target_bbox_xyxy and len(grasp_target_bbox_xyxy) == 4:
        draw.rectangle(grasp_target_bbox_xyxy, outline=(255, 80, 80), width=2)
        draw.text((grasp_target_bbox_xyxy[0] + 4, grasp_target_bbox_xyxy[3] + 4), "GRASP_TARGET_BOX", fill=(255, 80, 80))
    if selected_pen_center_xy and len(selected_pen_center_xy) == 2:
        px, py = selected_pen_center_xy
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(255, 220, 0))
        draw.text((px + 6, py - 10), "CURRENT_TARGET_CENTER", fill=(255, 220, 0))
    if locked_target_center_xy and len(locked_target_center_xy) == 2:
        lx, ly = locked_target_center_xy
        draw.ellipse((lx - 5, ly - 5, lx + 5, ly + 5), fill=(0, 160, 255))
        draw.text((lx + 6, ly + 8), "LOCKED_TARGET_CENTER", fill=(0, 160, 255))
    if image_center_px and len(image_center_px) == 2:
        ix, iy = image_center_px
        draw.line([(ix - 8, iy), (ix + 8, iy)], fill=(180, 180, 180), width=2)
        draw.line([(ix, iy - 8), (ix, iy + 8)], fill=(180, 180, 180), width=2)
        draw.text((ix + 8, iy + 8), "IMAGE_CENTER", fill=(180, 180, 180))
    if grasp_target_center_xy and len(grasp_target_center_xy) == 2:
        gx, gy = grasp_target_center_xy
        draw.ellipse((gx - 5, gy - 5, gx + 5, gy + 5), fill=(255, 80, 80))
        draw.text((gx + 6, gy + 8), "GRASP_TARGET_CENTER", fill=(255, 80, 80))
    if grasp_base_center_xy and len(grasp_base_center_xy) == 2:
        bx, by = grasp_base_center_xy
        draw.ellipse((bx - 4, by - 4, bx + 4, by + 4), fill=(255, 140, 0))
        draw.text((bx + 6, by - 16), "GRASP_BASE_CENTER", fill=(255, 140, 0))
    if selected_gripper_marker_center_xy and len(selected_gripper_marker_center_xy) == 2:
        mx, my = selected_gripper_marker_center_xy
        draw.ellipse((mx - 5, my - 5, mx + 5, my + 5), fill=(255, 0, 255))
        draw.text((mx + 6, my - 10), "MARKER_CENTER", fill=(255, 0, 255))
    if grasp_base_center_xy and grasp_target_center_xy:
        draw.line([tuple(grasp_base_center_xy), tuple(grasp_target_center_xy)], fill=(255, 120, 120), width=2)
    elif selected_pen_center_xy and grasp_target_center_xy:
        draw.line([tuple(selected_pen_center_xy), tuple(grasp_target_center_xy)], fill=(255, 120, 120), width=2)
    if grasp_target_center_xy and selected_gripper_marker_center_xy:
        draw.line([tuple(grasp_target_center_xy), tuple(selected_gripper_marker_center_xy)], fill=(255, 60, 160), width=3)
    elif locked_target_center_xy and selected_gripper_marker_center_xy:
        draw.line([tuple(locked_target_center_xy), tuple(selected_gripper_marker_center_xy)], fill=(0, 200, 255), width=3)
    elif selected_pen_center_xy and selected_gripper_marker_center_xy:
        draw.line([tuple(selected_pen_center_xy), tuple(selected_gripper_marker_center_xy)], fill=(255, 255, 0), width=3)
    threshold_center = None
    if grasp_target_center_xy and len(grasp_target_center_xy) == 2:
        threshold_center = grasp_target_center_xy
    elif locked_target_center_xy and len(locked_target_center_xy) == 2:
        threshold_center = locked_target_center_xy
    elif selected_pen_center_xy and len(selected_pen_center_xy) == 2:
        threshold_center = selected_pen_center_xy
    if threshold_center and stop_dx_threshold_px is not None and stop_dy_threshold_px is not None:
        cx, cy = threshold_center
        stop_box = [
            int(round(cx - float(stop_dx_threshold_px))),
            int(round(cy - float(stop_dy_threshold_px))),
            int(round(cx + float(stop_dx_threshold_px))),
            int(round(cy + float(stop_dy_threshold_px))),
        ]
        draw.rectangle(stop_box, outline=(255, 80, 80), width=2)
        draw.text((stop_box[0] + 4, max(0, stop_box[1] - 16)), "CENTER_STOP_BOX", fill=(255, 80, 80))
    if selected_geometry_action:
        draw.text(
            (12, 12),
            f"geometry_action={selected_geometry_action} dx={pregrasp_dx_px} dy={pregrasp_dy_px}",
            fill=(0, 255, 120),
        )
    draw.text(
        (12, 34),
        f"inside_expanded={inside_expanded_bbox} center_stop={center_stop_condition_met} stop_dx={stop_dx_threshold_px} stop_dy={stop_dy_threshold_px}",
        fill=(255, 220, 120),
    )
    if radial_grasp_target_correction_direction:
        draw.text((12, 56), f"grasp_correction_direction={radial_grasp_target_correction_direction}", fill=(255, 180, 180))
    if stop_reason:
        draw.text((12, 78 if radial_grasp_target_correction_direction else 56), f"stop_reason={stop_reason}", fill=(255, 80, 80))
    if marker_passed_target_y:
        draw.text((12, 100 if radial_grasp_target_correction_direction or stop_reason else 78), "marker_passed_target_y=true -> stop", fill=(255, 80, 80))
    image.save(debug_path)


def _load_live_grounding_summary(
    *,
    instruction: str,
    target_name: str | None,
    max_steps: int,
    confidence_threshold: float,
    grounding_log_dir: Path,
    capture_dir: Path,
    step_index: int,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    camera_profile: str | None = None,
    camera_profiles_path: str | Path | None = DEFAULT_CAMERA_PROFILES_PATH,
    geometry_camera: str | None = None,
    vlm_selection_frequency: str = DEFAULT_VLM_SELECTION_FREQUENCY,
    locked_target_state: dict[str, Any] | None = None,
    marker_tracking_state: dict[str, Any] | None = None,
    force_reobserve: bool = False,
    marker_lost_reacquire_steps: int = DEFAULT_MARKER_LOST_REACQUIRE_STEPS,
    marker_jump_threshold_px: float = DEFAULT_MARKER_JUMP_THRESHOLD_PX,
    tracking_confidence_threshold: float = DEFAULT_TRACKING_CONFIDENCE_THRESHOLD,
    scene_observer_image_mode: str = "original",
    pen_candidate_confidence_threshold: float = 0.65,
    gripper_marker_candidate_confidence_threshold: float = 0.65,
    target_profile_name: str = DEFAULT_TARGET_PROFILE_NAME,
    target_profiles_path: str | Path | None = DEFAULT_TARGET_PROFILES_PATH,
    target_profile_override: dict[str, Any] | None = None,
    scene_name_override: str | None = None,
    locked_target_source_phase: str | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    scene_observer_image_mode = "original"
    grounding_log_dir.mkdir(parents=True, exist_ok=True)
    capture_dir.mkdir(parents=True, exist_ok=True)
    scene_name = str(scene_name_override or f"step_{step_index:03d}")
    summary_path = grounding_log_dir / f"{scene_name}_summary.json"
    markdown_path = grounding_log_dir / f"{scene_name}_summary.md"
    target_profile = _resolve_target_profile(
        target_profile_name,
        config_path=target_profiles_path,
        profile_override=target_profile_override,
    )

    resolved_profile_payload = _resolve_camera_profile_payload(
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        camera_role=camera_role,
        camera_index=camera_index,
        geometry_camera=geometry_camera,
    )
    resolved_geometry_camera = str(resolved_profile_payload["geometry_camera"])
    resolved_camera_index = resolve_camera_index(
        camera_index,
        resolved_geometry_camera if camera_profile else camera_role,
        str(camera_config) if camera_config else None,
    )
    summary: dict[str, Any] = {
        "phase": "grounding_live_scene_observer",
        "instruction": instruction,
        "requested_target_name": target_name or "",
        "raw_target_name": target_name or "",
        "normalized_target_name": target_name or "",
        "target_name_match": False,
        "instruction_target_match": False,
        "instruction_target_expected": target_name or "",
        "target_visible": False,
        "confidence": 0.0,
        "target_location": "unknown",
        "target_grid": {"x": 0.0, "y": 0.0, "x_label": "unknown", "y_label": "unknown"},
        "max_steps": max_steps,
        "confidence_threshold": confidence_threshold,
        "pen_candidate_confidence_threshold": pen_candidate_confidence_threshold,
        "gripper_marker_candidate_confidence_threshold": gripper_marker_candidate_confidence_threshold,
        "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
        "target_profile": target_profile,
        "target_profiles_path": str(target_profiles_path or DEFAULT_TARGET_PROFILES_PATH),
        "target_label": str(target_profile.get("target_label", target_name or "target object")),
        "steps_evaluated": 1,
        "final_selected_primitive": "",
        "primitive_sequence": [],
        "target_reached_candidate": False,
        "completed": False,
        "dry_run": False,
        "executed": True,
        "grounding_phase": "live_camera_scene_observer",
        "grounding_dry_run": False,
        "scene_observer_image_mode": scene_observer_image_mode,
        "original_image_path": "",
        "detection_debug_image_path": "",
        "annotated_image_path": "",
        "vlm_candidate_image_path": "",
        "relation_crop_path": "",
        "image_path": "",
        "capture_path": "",
        "camera_index": resolved_camera_index,
        "camera_profile": str(camera_profile or ""),
        "geometry_camera": resolved_geometry_camera,
        "enabled_camera_roles": list(resolved_profile_payload.get("enabled_camera_roles", [])),
        "resolved_camera_profile": str(camera_profile or ""),
        "resolved_geometry_camera": resolved_geometry_camera,
        "resolved_enabled_camera_roles": list(resolved_profile_payload.get("enabled_camera_roles", [])),
        "resolved_top_internal_role": "",
        "resolved_top_remote_role": "",
        "resolved_top_server_address": "",
        "resolved_top_port": None,
        "resolved_target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
        "camera_results": {},
        "top_frame_path": "",
        "hand_frame_path": "",
        "side_frame_path": "",
        "top_frame_width": 0,
        "top_frame_height": 0,
        "hand_frame_width": 0,
        "hand_frame_height": 0,
        "side_frame_width": 0,
        "side_frame_height": 0,
        "top_mean_brightness": None,
        "hand_mean_brightness": None,
        "side_mean_brightness": None,
        "top_camera_available": False,
        "hand_camera_available": False,
        "side_camera_available": False,
        "camera_preflight": [],
        "camera_warnings": [],
        "vlm_selection_frequency": str(vlm_selection_frequency or DEFAULT_VLM_SELECTION_FREQUENCY),
        "vlm_called_this_step": False,
        "vlm_call_reason": "",
        "target_selection_source": "",
        "marker_selection_source": "",
        "previous_marker_center_xy": (marker_tracking_state or {}).get("previous_marker_center_xy"),
        "marker_tracking_distance_px": None,
        "marker_tracking_confidence": 0.0,
        "marker_lost_count": int((marker_tracking_state or {}).get("marker_lost_count", 0) or 0),
        "marker_reacquire_requested": False,
        "grounding_error": "",
        "capture_metadata_path": "",
        "scene_observer_path": "",
        "vlm_backend": vlm_backend,
        "wrist_motor_block_visible": False,
        "wrist_motor_block_confidence": 0.0,
        "wrist_motor_relative_position": "unknown",
        "wrist_motor_distance_band": "unknown",
        "pregrasp_ready": False,
        "stop_recommended": False,
        "reobserve_recommended": False,
        "risk": "unknown",
        "wrist_motor_reason": "",
        "wrist_motor_over_target_band": False,
        "wrist_motor_centered_on_target_band": False,
        "wrist_motor_before_target_band": False,
        "wrist_motor_past_target_band": False,
        "target_band_occluded_by_robot": "unknown",
        "gripper_tip_relation_to_target_band": "unknown",
        "pregrasp_ready_rule_candidate": False,
        "pregrasp_rule_reason": "",
        "target_candidate_visible_cv": False,
        "target_candidate_center_xy": None,
        "target_candidate_bbox_xyxy": None,
        "target_candidate_angle_deg": None,
        "target_candidate_detection_reason": "",
        "cv_target_candidates": [],
        "cv_pen_candidates": [],
        "cv_pen_seed_candidates": [],
        "cv_gripper_marker_candidates": [],
        "num_pen_blue_mask_pixels": 0,
        "num_pen_contours_raw": 0,
        "rejected_pen_candidates": [],
        "num_marker_mask_pixels": 0,
        "num_marker_contours_raw": 0,
        "num_marker_candidates_before_size_filter": 0,
        "num_marker_candidates_before_roi": 0,
        "num_marker_candidates_after_roi": 0,
        "rejected_gripper_marker_candidates": [],
        "vlm_selected_pen_seed_candidate_id": None,
        "vlm_selected_target_candidate_id": None,
        "vlm_selected_pen_candidate_id": None,
        "vlm_selected_gripper_marker_candidate_id": None,
        "vlm_candidate_selection_confidence": 0.0,
        "vlm_candidate_selection_reason": "",
        "vlm_target_candidate_confidence": 0.0,
        "vlm_target_candidate_reason": "",
        "vlm_pen_candidate_confidence": 0.0,
        "vlm_pen_candidate_reason": "",
        "vlm_gripper_marker_candidate_confidence": 0.0,
        "vlm_gripper_marker_candidate_reason": "",
        "target_candidate_valid": False,
        "pen_candidate_valid": False,
        "gripper_marker_candidate_valid": False,
        "selected_target_center_xy": None,
        "selected_target_bbox_xyxy": None,
        "selected_pen_seed_center_xy": None,
        "selected_pen_center_xy": None,
        "selected_pen_bbox_xyxy": None,
        "selected_gripper_marker_center_xy": None,
        "selected_gripper_marker_bbox_xyxy": None,
        "selected_marker_distance_px": None,
        "estimated_pen_bbox_xyxy": None,
        "estimated_pen_center_xy": None,
        "estimated_pen_axis_angle_deg": None,
        "estimated_pen_length_px": None,
        "pen_extent_estimation_reason": "",
        "pen_visible_cv": False,
        "pen_center_xy": None,
        "pen_bbox_xyxy": None,
        "pen_angle_deg": None,
        "pen_detection_reason": "",
        "gripper_marker_visible_cv": False,
        "gripper_marker_visible": False,
        "gripper_marker_center_xy": None,
        "gripper_marker_bbox_xyxy": None,
        "gripper_marker_detection_reason": "",
        "pen_gripper_distance_px": None,
        "gripper_marker_relative_to_pen": "unknown",
        "pregrasp_geometry_candidate": False,
        "pregrasp_geometry_reason": "",
        "pregrasp_dx_px": None,
        "pregrasp_dy_px": None,
        "x_align_threshold_px": DEFAULT_PREGRASP_X_ALIGN_THRESHOLD_PX,
        "y_align_threshold_px": DEFAULT_PREGRASP_Y_ALIGN_THRESHOLD_PX,
        "pregrasp_overlap_margin_x_px": int(target_profile.get("overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX)),
        "pregrasp_overlap_margin_y_px": int(target_profile.get("overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX)),
        "pregrasp_overlap_margin_x_ratio": target_profile.get("overlap_margin_x_ratio"),
        "pregrasp_overlap_margin_y_ratio": target_profile.get("overlap_margin_y_ratio"),
        "stop_dx_threshold_px": int(target_profile.get("stop_dx_threshold_px", DEFAULT_STOP_DX_THRESHOLD_PX)),
        "stop_dy_threshold_px": int(target_profile.get("stop_dy_threshold_px", DEFAULT_STOP_DY_THRESHOLD_PX)),
        "stop_dx_threshold_ratio": target_profile.get("stop_dx_threshold_ratio"),
        "stop_dy_threshold_ratio": target_profile.get("stop_dy_threshold_ratio"),
        "selected_geometry_action": "",
        "geometry_action": "",
        "state_machine_stop_reason": "",
        "stop_reason": "",
        "expanded_selected_pen_bbox_xyxy": None,
        "expanded_locked_target_bbox_xyxy": None,
        "gripper_marker_center_inside_expanded_pen_bbox": False,
        "inside_expanded_bbox": False,
        "center_stop_condition_met": False,
        "marker_passed_target_y": False,
        "pregrasp_geometry_valid": False,
        "locked_target_bbox_xyxy": None,
        "locked_target_center_xy": None,
        "locked_target_source_step": None,
        "locked_target_confidence": None,
        "locked_target_active": False,
        "geometry_uses_locked_target": False,
        "current_pen_visible_but_locked_target_used": False,
        "target_temporarily_occluded": False,
        "target_lock_timing": "",
        "locked_target_source_phase": str(locked_target_source_phase or ""),
        "post_pre_primitive_target_visible_cv": False,
        "geometry_uses_pre_primitive_locked_target": False,
    }
    top_cfg = dict(resolved_profile_payload.get("cameras", {}).get("top") or {})
    if top_cfg:
        summary["resolved_top_internal_role"] = str(top_cfg.get("internal_role", "top"))
        summary["resolved_top_remote_role"] = str(top_cfg.get("remote_role") or top_cfg.get("camera_name") or "")
        summary["resolved_top_server_address"] = str(top_cfg.get("server_address") or "")
        summary["resolved_top_port"] = top_cfg.get("port")

    try:
        capture_results, camera_warnings = _capture_multiview_frames(
            instruction=instruction,
            capture_dir=capture_dir,
            base_scene_name=scene_name,
            camera_role=camera_role,
            camera_config=camera_config,
            camera_index=camera_index,
            camera_profile=camera_profile,
            camera_profiles_path=camera_profiles_path,
            geometry_camera=resolved_geometry_camera,
        )
        summary.update(_build_multiview_summary_fields(capture_results))
        summary["camera_warnings"] = camera_warnings
        summary["camera_preflight"] = [
            {
                "camera_role": result.get("role"),
                "source_type": result.get("source_type"),
                "camera_index": result.get("camera_index"),
                "stream_url": result.get("stream_url"),
                "frame_width": result.get("frame_width", 0),
                "frame_height": result.get("frame_height", 0),
                "mean_brightness": result.get("mean_brightness"),
                "preflight_image_path": result.get("image_path", ""),
                "available": bool(result.get("available", False)),
            }
            for result in capture_results.get("camera_results", {}).values()
        ]
    except Exception as exc:  # noqa: BLE001
        summary["grounding_error"] = f"capture_failed: {exc}"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_live_grounding_markdown(summary, markdown_path)
        return summary, summary_path, markdown_path

    image_path = Path(summary["original_image_path"])
    try:
        visual_inputs = _create_scene_observer_visual_inputs(
            image_path,
            scene_name=scene_name,
            output_dir=capture_dir,
            target_profile=target_profile,
        )
    except Exception as exc:  # noqa: BLE001
        summary["grounding_error"] = f"annotation_failed: {exc}"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_live_grounding_markdown(summary, markdown_path)
        return summary, summary_path, markdown_path
    summary["annotated_image_path"] = visual_inputs["annotated_image_path"]
    summary["detection_debug_image_path"] = visual_inputs["detection_debug_image_path"]
    summary["vlm_candidate_image_path"] = visual_inputs["vlm_candidate_image_path"]
    summary["relation_crop_path"] = visual_inputs["relation_crop_path"]
    image_path_for_observer = Path(visual_inputs["original_image_path"])
    summary["image_path"] = str(image_path_for_observer)
    cv_pen_candidates = list(visual_inputs.get("cv_pen_seed_candidates", visual_inputs.get("cv_pen_candidates", [])))
    cv_gripper_marker_candidates = list(visual_inputs.get("cv_gripper_marker_candidates", []))
    target_label = str(visual_inputs.get("target_profile", {}).get("target_label", target_name or "target object"))

    image_width = int(visual_inputs.get("image_width", 0) or 0)
    image_height = int(visual_inputs.get("image_height", 0) or 0)
    previous_marker_center_xy = (marker_tracking_state or {}).get("previous_marker_center_xy")
    tracking_result = _select_tracking_gripper_marker_candidate(
        cv_gripper_marker_candidates,
        image_width=image_width,
        image_height=image_height,
        previous_marker_center_xy=previous_marker_center_xy,
        marker_jump_threshold_px=marker_jump_threshold_px,
        tracking_confidence_threshold=tracking_confidence_threshold,
    )
    should_call_vlm, vlm_call_reason = _should_call_vlm_candidate_selection(
        vlm_selection_frequency=vlm_selection_frequency,
        locked_target_state=locked_target_state,
        marker_tracking_state=marker_tracking_state,
        force_reobserve=force_reobserve,
        tracking_result=tracking_result,
        marker_lost_reacquire_steps=marker_lost_reacquire_steps,
    )
    summary["vlm_called_this_step"] = bool(should_call_vlm)
    summary["vlm_call_reason"] = vlm_call_reason

    resolved_endpoint = None
    resolved_model = None
    if should_call_vlm:
        config_payload = _read_json_file(vlm_config_path)
        resolved_endpoint, _ = resolve_vlm_endpoint(ollama_endpoint, config_payload)
        resolved_model, _ = resolve_vlm_model(vlm_model, config_payload)
        if vlm_backend in {"ollama", "pasaana"}:
            scene_result = run_vlm_scene_observer_with_ollama(
                task_instruction=instruction,
                target_name=target_name,
                image_path=str(image_path_for_observer),
                ollama_endpoint=resolved_endpoint,
                model=resolved_model,
            )
            scene_result["vlm_backend"] = vlm_backend
        else:
            scene_result = run_vlm_scene_observer_with_mock(
                task_instruction=instruction,
                target_name=target_name,
                image_path=str(image_path_for_observer),
                requested_vlm_model=vlm_model,
                resolved_vlm_model=resolved_model,
            )
            scene_result["vlm_backend"] = vlm_backend
    else:
        synthetic_target_visible = bool(
            (locked_target_state or {}).get("locked_target_active", False)
            or visual_inputs.get("target_candidate_visible_cv", False)
            or bool(cv_pen_candidates)
        )
        scene_result = {
            "status": "success",
            "vlm_backend": "opencv_only",
            "image": {"image_path": str(image_path_for_observer), "image_valid": True},
            "raw_response": "",
            "vlm_scene_observation": {
                "target_name": str(target_name or ""),
                "target_visible": synthetic_target_visible,
                "target_location": "unknown",
                "distractors": [],
                "confidence": 1.0 if synthetic_target_visible else 0.0,
                "recommended_action": "opencv_tracking",
                "risk_notes": [],
            },
            "validation": {"valid": True},
            "error_message": "",
            "target_name_predicted_raw": str(target_name or ""),
        }
    scene_result["scene_observer_image_mode"] = scene_observer_image_mode
    scene_result["target_profile_name"] = str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME))
    scene_result["target_profile"] = target_profile
    scene_result["target_label"] = target_label
    scene_result["original_image_path"] = visual_inputs["original_image_path"]
    scene_result["detection_debug_image_path"] = visual_inputs["detection_debug_image_path"]
    scene_result["annotated_image_path"] = visual_inputs["annotated_image_path"]
    scene_result["vlm_candidate_image_path"] = visual_inputs["vlm_candidate_image_path"]
    scene_result["relation_crop_path"] = visual_inputs["relation_crop_path"]
    scene_result["relation_crop_box"] = visual_inputs["relation_crop_box"]
    scene_result["image_width"] = visual_inputs["image_width"]
    scene_result["image_height"] = visual_inputs["image_height"]
    scene_result["cv_pen_seed_candidates"] = cv_pen_candidates
    scene_result["cv_pen_candidates"] = cv_pen_candidates
    scene_result["cv_target_candidates"] = visual_inputs.get("cv_target_candidates", cv_pen_candidates)
    scene_result["cv_gripper_marker_candidates"] = cv_gripper_marker_candidates
    scene_result["num_pen_blue_mask_pixels"] = visual_inputs["num_pen_blue_mask_pixels"]
    scene_result["num_pen_contours_raw"] = visual_inputs["num_pen_contours_raw"]
    scene_result["rejected_pen_candidates"] = visual_inputs["rejected_pen_candidates"]
    scene_result["num_marker_mask_pixels"] = visual_inputs["num_marker_mask_pixels"]
    scene_result["num_marker_contours_raw"] = visual_inputs["num_marker_contours_raw"]
    scene_result["num_marker_candidates_before_size_filter"] = visual_inputs["num_marker_candidates_before_size_filter"]
    scene_result["num_marker_candidates_before_roi"] = visual_inputs["num_marker_candidates_before_roi"]
    scene_result["num_marker_candidates_after_roi"] = visual_inputs["num_marker_candidates_after_roi"]
    scene_result["rejected_gripper_marker_candidates"] = visual_inputs["rejected_gripper_marker_candidates"]
    scene_result["target_candidate_visible_cv"] = visual_inputs["target_candidate_visible_cv"]
    scene_result["target_candidate_center_xy"] = visual_inputs["target_candidate_center_xy"]
    scene_result["target_candidate_bbox_xyxy"] = visual_inputs["target_candidate_bbox_xyxy"]
    scene_result["target_candidate_angle_deg"] = visual_inputs["target_candidate_angle_deg"]
    scene_result["target_candidate_detection_reason"] = visual_inputs["target_candidate_detection_reason"]
    scene_result["pen_visible_cv"] = visual_inputs["pen_visible_cv"]
    scene_result["pen_center_xy"] = visual_inputs["pen_center_xy"]
    scene_result["pen_bbox_xyxy"] = visual_inputs["pen_bbox_xyxy"]
    scene_result["pen_angle_deg"] = visual_inputs["pen_angle_deg"]
    scene_result["pen_detection_reason"] = visual_inputs["pen_detection_reason"]
    scene_result["gripper_marker_visible_cv"] = visual_inputs["gripper_marker_visible_cv"]
    scene_result["gripper_marker_visible"] = visual_inputs["gripper_marker_visible"]
    scene_result["gripper_marker_center_xy"] = visual_inputs["gripper_marker_center_xy"]
    scene_result["gripper_marker_bbox_xyxy"] = visual_inputs["gripper_marker_bbox_xyxy"]
    scene_result["gripper_marker_detection_reason"] = visual_inputs["gripper_marker_detection_reason"]
    scene_result["pen_gripper_distance_px"] = visual_inputs["pen_gripper_distance_px"]
    scene_result["gripper_marker_relative_to_pen"] = visual_inputs["gripper_marker_relative_to_pen"]
    scene_result["pregrasp_geometry_candidate"] = visual_inputs["pregrasp_geometry_candidate"]
    scene_result["pregrasp_geometry_reason"] = visual_inputs["pregrasp_geometry_reason"]
    scene_observer_path = grounding_log_dir / f"{scene_name}_scene_observation.json"
    observation = scene_result.get("vlm_scene_observation") if isinstance(scene_result.get("vlm_scene_observation"), dict) else {}
    observation = ensure_wrist_motor_block_observation_fields(observation)

    candidate_selection_result: dict[str, Any] = {
        "status": "skipped",
        "selection": {},
        "validation": {"valid": False},
        "error_message": "",
        "skip_reason": vlm_call_reason,
        "vlm_backend": vlm_backend,
    }
    selected_pen_id = None
    selected_gripper_marker_id = None
    pen_selection_confidence = 0.0
    pen_selection_reason = ""
    gripper_marker_selection_confidence = 0.0
    gripper_marker_selection_reason = ""
    selection_confidence = 0.0
    selection_reason = ""
    selection_valid = False
    selected_pen_candidate = None
    selected_gripper_marker_candidate = None
    target_selection_source = "locked_target" if bool((locked_target_state or {}).get("locked_target_active", False)) else ""
    marker_selection_source = ""

    if should_call_vlm:
        if vlm_backend in {"ollama", "pasaana"}:
            candidate_selection_result = run_vlm_candidate_selector_with_ollama(
                task_instruction=instruction,
                target_name=target_name,
                target_label=target_label,
                image_path=visual_inputs["vlm_candidate_image_path"],
                cv_pen_candidates=cv_pen_candidates,
                cv_gripper_marker_candidates=cv_gripper_marker_candidates,
                ollama_endpoint=resolved_endpoint,
                model=resolved_model,
            )
            candidate_selection_result["vlm_backend"] = vlm_backend
        else:
            candidate_selection_result = run_vlm_candidate_selector_with_mock(
                task_instruction=instruction,
                target_name=target_name,
                target_label=target_label,
                image_path=visual_inputs["vlm_candidate_image_path"],
                cv_pen_candidates=cv_pen_candidates,
                cv_gripper_marker_candidates=cv_gripper_marker_candidates,
                requested_vlm_model=vlm_model,
                resolved_vlm_model=resolved_model,
            )
            candidate_selection_result["vlm_backend"] = vlm_backend

        selection_payload = (
            candidate_selection_result.get("selection", {})
            if isinstance(candidate_selection_result.get("selection"), dict)
            else {}
        )
        selected_pen_id = (
            selection_payload.get("target_candidate_id")
            or selection_payload.get("pen_candidate_id")
            or selection_payload.get("pen_seed_candidate_id")
        )
        selected_gripper_marker_id = selection_payload.get("gripper_marker_candidate_id")
        pen_selection_confidence = float(
            selection_payload.get(
                "target_confidence",
                selection_payload.get("pen_confidence", selection_payload.get("confidence", 0.0)),
            )
            or 0.0
        )
        pen_selection_reason = str(
            selection_payload.get("target_reason", selection_payload.get("pen_reason", selection_payload.get("reason", "")))
            or ""
        )
        gripper_marker_selection_confidence = float(
            selection_payload.get("gripper_marker_confidence", selection_payload.get("confidence", 0.0)) or 0.0
        )
        gripper_marker_selection_reason = str(
            selection_payload.get("gripper_marker_reason", selection_payload.get("reason", "")) or ""
        )
        selection_confidence = max(pen_selection_confidence, gripper_marker_selection_confidence)
        selection_reason = "; ".join(item for item in [pen_selection_reason, gripper_marker_selection_reason] if item)
        selection_valid = bool(candidate_selection_result.get("validation", {}).get("valid", False))
        selected_pen_candidate = _find_candidate_by_id(
            cv_pen_candidates,
            selected_pen_id if selection_valid and pen_selection_confidence >= pen_candidate_confidence_threshold else None,
        )
        selected_gripper_marker_candidate = _find_candidate_by_id(
            cv_gripper_marker_candidates,
            selected_gripper_marker_id
            if selection_valid and gripper_marker_selection_confidence >= gripper_marker_candidate_confidence_threshold
            else None,
        )
        target_selection_source = "vlm_initial" if vlm_call_reason in {"every_step", "locked_target_missing"} else "vlm_reacquire"
        marker_selection_source = "vlm_initial" if vlm_call_reason in {"every_step", "locked_target_missing"} else "vlm_reacquire"
    else:
        selected_gripper_marker_candidate = tracking_result.get("selected_candidate")
        marker_selection_source = str(tracking_result.get("selection_source") or "opencv_tracking")

    image_width = int(visual_inputs.get("image_width", 0) or 0)
    image_height = int(visual_inputs.get("image_height", 0) or 0)
    pen_candidate_valid, pen_candidate_validation_reason = _validate_pen_candidate_roi(
        selected_pen_candidate,
        image_width=image_width,
        image_height=image_height,
        target_profile=target_profile,
    )
    gripper_marker_candidate_valid, gripper_marker_validation_reason = _validate_gripper_marker_candidate_roi(
        selected_gripper_marker_candidate,
        image_width=image_width,
        image_height=image_height,
        pen_candidate=selected_pen_candidate,
    )
    if not pen_candidate_valid:
        selected_pen_candidate = None
    if not gripper_marker_candidate_valid:
        selected_gripper_marker_candidate = None
    if not should_call_vlm and selected_gripper_marker_candidate is None:
        marker_selection_source = "opencv_tracking"
    selected_geometry = _compute_pen_marker_geometry(selected_pen_candidate, selected_gripper_marker_candidate)

    pen_visible_cv = selected_pen_candidate is not None
    gripper_marker_visible_cv = selected_gripper_marker_candidate is not None
    estimated_pen = {
        "estimated_pen_bbox_xyxy": None,
        "estimated_pen_center_xy": None,
        "estimated_pen_axis_angle_deg": None,
        "estimated_pen_length_px": None,
        "pen_extent_estimation_reason": "Pen extent estimation is disabled; using selected pen candidate directly.",
    }
    if should_call_vlm and not selection_valid:
        selected_geometry["pregrasp_geometry_candidate"] = False
        selected_geometry["pregrasp_geometry_reason"] = "Candidate selection validation failed."
        estimated_pen["pen_extent_estimation_reason"] = "Candidate selection validation failed."
    elif not pen_visible_cv or not gripper_marker_visible_cv:
        selected_geometry["pregrasp_geometry_candidate"] = False
        selected_geometry["pregrasp_geometry_reason"] = "; ".join(
            reason
            for reason in [
                pen_candidate_validation_reason if not pen_visible_cv else "",
                gripper_marker_validation_reason if not gripper_marker_visible_cv else "",
            ]
            if reason
        ) or "Both pen and gripper marker must be valid for geometry logging."
    geometry_guidance = _compute_pregrasp_geometry_guidance(
        grounding_summary={
            "pen_candidate_valid": pen_candidate_valid,
            "gripper_marker_candidate_valid": gripper_marker_candidate_valid,
            "selected_pen_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "selected_gripper_marker_center_xy": (
                selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
            ),
            "selected_pen_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "pregrasp_geometry_reason": selected_geometry["pregrasp_geometry_reason"],
        },
        image_width=image_width,
        image_height=image_height,
        pregrasp_overlap_margin_x_px=int(target_profile.get("overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX)),
        pregrasp_overlap_margin_y_px=int(target_profile.get("overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX)),
        pregrasp_overlap_margin_x_ratio=target_profile.get("overlap_margin_x_ratio"),
        pregrasp_overlap_margin_y_ratio=target_profile.get("overlap_margin_y_ratio"),
        stop_dx_threshold_px=int(target_profile.get("stop_dx_threshold_px", DEFAULT_STOP_DX_THRESHOLD_PX)),
        stop_dy_threshold_px=int(target_profile.get("stop_dy_threshold_px", DEFAULT_STOP_DY_THRESHOLD_PX)),
        stop_dx_threshold_ratio=target_profile.get("stop_dx_threshold_ratio"),
        stop_dy_threshold_ratio=target_profile.get("stop_dy_threshold_ratio"),
    )
    grasp_target_metrics = _compute_grasp_target_metrics(
        target_center_xy=(locked_target_state or {}).get("locked_target_center_xy")
        or (selected_pen_candidate["center_xy"] if selected_pen_candidate else None),
        target_bbox_xyxy=selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
        locked_target_bbox_xyxy=(locked_target_state or {}).get("locked_target_bbox_xyxy"),
        marker_center_xy=selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None,
        image_width=image_width,
        image_height=image_height,
        target_profile=target_profile,
        camera_profile_payload=resolved_profile_payload,
    )
    _annotate_selected_geometry_debug_image(
        debug_image_path=visual_inputs["detection_debug_image_path"],
        selected_pen_center_xy=selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
        selected_pen_bbox_xyxy=selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
        selected_gripper_marker_center_xy=(
            selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
        ),
        expanded_selected_pen_bbox_xyxy=geometry_guidance["expanded_selected_pen_bbox_xyxy"],
        expanded_locked_target_bbox_xyxy=geometry_guidance["expanded_locked_target_bbox_xyxy"],
        locked_target_center_xy=None,
        locked_target_bbox_xyxy=None,
        grasp_target_bbox_xyxy=grasp_target_metrics["grasp_target_box"],
        grasp_base_center_xy=grasp_target_metrics["grasp_base_center"],
        image_center_px=grasp_target_metrics["image_center_px"],
        grasp_target_center_xy=grasp_target_metrics["grasp_target_center"],
        radial_grasp_target_correction_direction=grasp_target_metrics["radial_grasp_target_correction_direction"],
        selected_geometry_action=geometry_guidance["selected_geometry_action"],
        pregrasp_dx_px=geometry_guidance["pregrasp_dx_px"],
        pregrasp_dy_px=geometry_guidance["pregrasp_dy_px"],
        stop_dx_threshold_px=geometry_guidance.get("stop_dx_threshold_px"),
        stop_dy_threshold_px=geometry_guidance.get("stop_dy_threshold_px"),
        stop_reason=geometry_guidance.get("stop_reason", ""),
        inside_expanded_bbox=bool(geometry_guidance.get("inside_expanded_bbox", False)),
        center_stop_condition_met=bool(geometry_guidance.get("center_stop_condition_met", False)),
        marker_passed_target_y=bool(geometry_guidance["marker_passed_target_y"]),
    )
    scene_result["vlm_selected_pen_candidate_id"] = selected_pen_id
    scene_result["vlm_selected_target_candidate_id"] = selected_pen_id
    scene_result["vlm_selected_pen_seed_candidate_id"] = selected_pen_id
    scene_result["vlm_selected_gripper_marker_candidate_id"] = selected_gripper_marker_id
    scene_result["vlm_candidate_selection_confidence"] = selection_confidence
    scene_result["vlm_candidate_selection_reason"] = selection_reason
    scene_result["vlm_pen_candidate_confidence"] = pen_selection_confidence
    scene_result["vlm_pen_candidate_reason"] = pen_selection_reason
    scene_result["vlm_target_candidate_confidence"] = pen_selection_confidence
    scene_result["vlm_target_candidate_reason"] = pen_selection_reason
    scene_result["vlm_gripper_marker_candidate_confidence"] = gripper_marker_selection_confidence
    scene_result["vlm_gripper_marker_candidate_reason"] = gripper_marker_selection_reason
    scene_result["pen_candidate_valid"] = pen_candidate_valid
    scene_result["target_candidate_valid"] = pen_candidate_valid
    scene_result["gripper_marker_candidate_valid"] = gripper_marker_candidate_valid
    scene_result["selected_pen_seed_center_xy"] = selected_pen_candidate["center_xy"] if selected_pen_candidate else None
    scene_result["selected_pen_center_xy"] = selected_pen_candidate["center_xy"] if selected_pen_candidate else None
    scene_result["selected_pen_bbox_xyxy"] = selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None
    scene_result["selected_target_center_xy"] = selected_pen_candidate["center_xy"] if selected_pen_candidate else None
    scene_result["selected_target_bbox_xyxy"] = selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None
    scene_result["selected_gripper_marker_center_xy"] = (
        selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
    )
    scene_result["selected_gripper_marker_bbox_xyxy"] = (
        selected_gripper_marker_candidate["bbox_xyxy"] if selected_gripper_marker_candidate else None
    )
    scene_result["selected_marker_distance_px"] = selected_geometry["pen_gripper_distance_px"]
    scene_result["pen_visible_cv"] = pen_visible_cv
    scene_result["pen_center_xy"] = selected_pen_candidate["center_xy"] if selected_pen_candidate else None
    scene_result["pen_bbox_xyxy"] = selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None
    scene_result["pen_angle_deg"] = selected_pen_candidate["angle_deg"] if selected_pen_candidate else None
    scene_result["estimated_pen_bbox_xyxy"] = estimated_pen["estimated_pen_bbox_xyxy"]
    scene_result["estimated_pen_center_xy"] = estimated_pen["estimated_pen_center_xy"]
    scene_result["estimated_pen_axis_angle_deg"] = estimated_pen["estimated_pen_axis_angle_deg"]
    scene_result["estimated_pen_length_px"] = estimated_pen["estimated_pen_length_px"]
    scene_result["pen_extent_estimation_reason"] = estimated_pen["pen_extent_estimation_reason"]
    scene_result["pen_detection_reason"] = (
        pen_candidate_validation_reason if not pen_visible_cv else estimated_pen["pen_extent_estimation_reason"]
    )
    scene_result["gripper_marker_visible_cv"] = gripper_marker_visible_cv
    scene_result["gripper_marker_visible"] = gripper_marker_visible_cv
    scene_result["gripper_marker_center_xy"] = (
        selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
    )
    scene_result["gripper_marker_bbox_xyxy"] = (
        selected_gripper_marker_candidate["bbox_xyxy"] if selected_gripper_marker_candidate else None
    )
    scene_result["gripper_marker_detection_reason"] = (
        "Selected via VLM candidate selection."
        if selected_gripper_marker_candidate
        else gripper_marker_validation_reason
    )
    scene_result["pen_gripper_distance_px"] = selected_geometry["pen_gripper_distance_px"]
    scene_result["gripper_marker_relative_to_pen"] = selected_geometry["gripper_marker_relative_to_pen"]
    scene_result["pregrasp_geometry_candidate"] = selected_geometry["pregrasp_geometry_candidate"]
    scene_result["pregrasp_geometry_reason"] = selected_geometry["pregrasp_geometry_reason"]
    scene_result["pregrasp_dx_px"] = geometry_guidance["pregrasp_dx_px"]
    scene_result["pregrasp_dy_px"] = geometry_guidance["pregrasp_dy_px"]
    scene_result["x_align_threshold_px"] = geometry_guidance["x_align_threshold_px"]
    scene_result["y_align_threshold_px"] = geometry_guidance["y_align_threshold_px"]
    scene_result["pregrasp_overlap_margin_x_px"] = geometry_guidance["pregrasp_overlap_margin_x_px"]
    scene_result["pregrasp_overlap_margin_y_px"] = geometry_guidance["pregrasp_overlap_margin_y_px"]
    scene_result["stop_dx_threshold_px"] = geometry_guidance["stop_dx_threshold_px"]
    scene_result["stop_dy_threshold_px"] = geometry_guidance["stop_dy_threshold_px"]
    scene_result["selected_geometry_action"] = geometry_guidance["selected_geometry_action"]
    scene_result["geometry_action"] = geometry_guidance["geometry_action"]
    scene_result["state_machine_stop_reason"] = geometry_guidance["state_machine_stop_reason"]
    scene_result["stop_reason"] = geometry_guidance["stop_reason"]
    scene_result["expanded_selected_pen_bbox_xyxy"] = geometry_guidance["expanded_selected_pen_bbox_xyxy"]
    scene_result["expanded_locked_target_bbox_xyxy"] = geometry_guidance["expanded_locked_target_bbox_xyxy"]
    scene_result["gripper_marker_center_inside_expanded_pen_bbox"] = geometry_guidance[
        "gripper_marker_center_inside_expanded_pen_bbox"
    ]
    scene_result["inside_expanded_bbox"] = geometry_guidance["inside_expanded_bbox"]
    scene_result["center_stop_condition_met"] = geometry_guidance["center_stop_condition_met"]
    scene_result["marker_passed_target_y"] = geometry_guidance["marker_passed_target_y"]
    scene_result["pregrasp_geometry_valid"] = geometry_guidance["pregrasp_geometry_valid"]
    scene_result["vlm_selection_frequency"] = str(vlm_selection_frequency or DEFAULT_VLM_SELECTION_FREQUENCY)
    scene_result["vlm_called_this_step"] = bool(should_call_vlm)
    scene_result["vlm_call_reason"] = vlm_call_reason
    scene_result["target_selection_source"] = target_selection_source
    scene_result["marker_selection_source"] = marker_selection_source
    scene_result["previous_marker_center_xy"] = previous_marker_center_xy
    scene_result["marker_tracking_distance_px"] = tracking_result.get("tracking_distance_px")
    scene_result["marker_tracking_confidence"] = tracking_result.get("tracking_confidence", 0.0)
    scene_result["marker_lost_count"] = int((marker_tracking_state or {}).get("marker_lost_count", 0) or 0) + int(
        tracking_result.get("marker_lost_increment", 0) or 0
    )
    scene_result["marker_reacquire_requested"] = bool(tracking_result.get("marker_reacquire_requested", False))
    scene_result["image_center_px"] = grasp_target_metrics["image_center_px"]
    scene_result["target_center"] = grasp_target_metrics["target_center"]
    scene_result["target_box"] = grasp_target_metrics["target_box"]
    scene_result["locked_target_box"] = grasp_target_metrics["locked_target_box"]
    scene_result["target_bbox_shrink_for_grasp"] = grasp_target_metrics["target_bbox_shrink_for_grasp"]
    scene_result["grasp_target_box"] = grasp_target_metrics["grasp_target_box"]
    scene_result["grasp_base_center"] = grasp_target_metrics["grasp_base_center"]
    scene_result["target_image_radius_px"] = grasp_target_metrics["target_image_radius_px"]
    scene_result["radial_grasp_target_correction_enabled"] = grasp_target_metrics["radial_grasp_target_correction_enabled"]
    scene_result["radial_grasp_target_correction_direction"] = grasp_target_metrics["radial_grasp_target_correction_direction"]
    scene_result["radial_grasp_target_offset_px"] = grasp_target_metrics["radial_grasp_target_offset_px"]
    scene_result["grasp_target_center"] = grasp_target_metrics["grasp_target_center"]
    scene_result["distance_to_target_center_px"] = grasp_target_metrics["distance_to_target_center_px"]
    scene_result["distance_to_grasp_target_px"] = grasp_target_metrics["distance_to_grasp_target_px"]

    observation.update(
        {
            "cv_pen_seed_candidates": cv_pen_candidates,
            "cv_pen_candidates": cv_pen_candidates,
            "cv_target_candidates": visual_inputs.get("cv_target_candidates", cv_pen_candidates),
            "cv_gripper_marker_candidates": cv_gripper_marker_candidates,
            "num_pen_blue_mask_pixels": visual_inputs["num_pen_blue_mask_pixels"],
            "num_pen_contours_raw": visual_inputs["num_pen_contours_raw"],
            "rejected_pen_candidates": visual_inputs["rejected_pen_candidates"],
            "num_marker_mask_pixels": visual_inputs["num_marker_mask_pixels"],
            "num_marker_contours_raw": visual_inputs["num_marker_contours_raw"],
            "num_marker_candidates_before_size_filter": visual_inputs["num_marker_candidates_before_size_filter"],
            "num_marker_candidates_before_roi": visual_inputs["num_marker_candidates_before_roi"],
            "num_marker_candidates_after_roi": visual_inputs["num_marker_candidates_after_roi"],
            "rejected_gripper_marker_candidates": visual_inputs["rejected_gripper_marker_candidates"],
            "vlm_selected_pen_seed_candidate_id": selected_pen_id,
            "vlm_selected_target_candidate_id": selected_pen_id,
            "vlm_selected_pen_candidate_id": selected_pen_id,
            "vlm_selected_gripper_marker_candidate_id": selected_gripper_marker_id,
            "vlm_candidate_selection_confidence": selection_confidence,
            "vlm_candidate_selection_reason": selection_reason,
            "vlm_target_candidate_confidence": pen_selection_confidence,
            "vlm_target_candidate_reason": pen_selection_reason,
            "vlm_pen_candidate_confidence": pen_selection_confidence,
            "vlm_pen_candidate_reason": pen_selection_reason,
            "vlm_gripper_marker_candidate_confidence": gripper_marker_selection_confidence,
            "vlm_gripper_marker_candidate_reason": gripper_marker_selection_reason,
            "target_candidate_valid": pen_candidate_valid,
            "pen_candidate_valid": pen_candidate_valid,
            "gripper_marker_candidate_valid": gripper_marker_candidate_valid,
            "selected_target_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "selected_target_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "selected_pen_seed_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "selected_pen_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "selected_pen_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "selected_gripper_marker_center_xy": (
                selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
            ),
            "selected_gripper_marker_bbox_xyxy": (
                selected_gripper_marker_candidate["bbox_xyxy"] if selected_gripper_marker_candidate else None
            ),
            "selected_marker_distance_px": selected_geometry["pen_gripper_distance_px"],
            "target_candidate_visible_cv": visual_inputs["target_candidate_visible_cv"],
            "target_candidate_center_xy": visual_inputs["target_candidate_center_xy"],
            "target_candidate_bbox_xyxy": visual_inputs["target_candidate_bbox_xyxy"],
            "target_candidate_angle_deg": visual_inputs["target_candidate_angle_deg"],
            "target_candidate_detection_reason": visual_inputs["target_candidate_detection_reason"],
            "pen_visible_cv": pen_visible_cv,
            "pen_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "pen_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "pen_angle_deg": selected_pen_candidate["angle_deg"] if selected_pen_candidate else None,
            "estimated_pen_bbox_xyxy": estimated_pen["estimated_pen_bbox_xyxy"],
            "estimated_pen_center_xy": estimated_pen["estimated_pen_center_xy"],
            "estimated_pen_axis_angle_deg": estimated_pen["estimated_pen_axis_angle_deg"],
            "estimated_pen_length_px": estimated_pen["estimated_pen_length_px"],
            "pen_extent_estimation_reason": estimated_pen["pen_extent_estimation_reason"],
            "pen_detection_reason": (
                pen_candidate_validation_reason if not pen_visible_cv else estimated_pen["pen_extent_estimation_reason"]
            ),
            "gripper_marker_visible_cv": gripper_marker_visible_cv,
            "gripper_marker_visible": gripper_marker_visible_cv,
            "gripper_marker_center_xy": (
                selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
            ),
            "gripper_marker_bbox_xyxy": (
                selected_gripper_marker_candidate["bbox_xyxy"] if selected_gripper_marker_candidate else None
            ),
            "gripper_marker_detection_reason": (
                "Selected via VLM candidate selection."
                if selected_gripper_marker_candidate
                else gripper_marker_validation_reason
            ),
            "pen_gripper_distance_px": selected_geometry["pen_gripper_distance_px"],
            "gripper_marker_relative_to_pen": selected_geometry["gripper_marker_relative_to_pen"],
            "pregrasp_geometry_candidate": selected_geometry["pregrasp_geometry_candidate"],
            "pregrasp_geometry_reason": selected_geometry["pregrasp_geometry_reason"],
            "pregrasp_dx_px": geometry_guidance["pregrasp_dx_px"],
            "pregrasp_dy_px": geometry_guidance["pregrasp_dy_px"],
            "x_align_threshold_px": geometry_guidance["x_align_threshold_px"],
            "y_align_threshold_px": geometry_guidance["y_align_threshold_px"],
            "pregrasp_overlap_margin_x_px": geometry_guidance["pregrasp_overlap_margin_x_px"],
            "pregrasp_overlap_margin_y_px": geometry_guidance["pregrasp_overlap_margin_y_px"],
            "selected_geometry_action": geometry_guidance["selected_geometry_action"],
            "state_machine_stop_reason": geometry_guidance["state_machine_stop_reason"],
            "expanded_selected_pen_bbox_xyxy": geometry_guidance["expanded_selected_pen_bbox_xyxy"],
            "expanded_locked_target_bbox_xyxy": geometry_guidance["expanded_locked_target_bbox_xyxy"],
            "gripper_marker_center_inside_expanded_pen_bbox": geometry_guidance[
                "gripper_marker_center_inside_expanded_pen_bbox"
            ],
            "marker_passed_target_y": geometry_guidance["marker_passed_target_y"],
            "pregrasp_geometry_valid": geometry_guidance["pregrasp_geometry_valid"],
            "vlm_selection_frequency": str(vlm_selection_frequency or DEFAULT_VLM_SELECTION_FREQUENCY),
            "vlm_called_this_step": bool(should_call_vlm),
            "vlm_call_reason": vlm_call_reason,
            "target_selection_source": target_selection_source,
            "marker_selection_source": marker_selection_source,
            "previous_marker_center_xy": previous_marker_center_xy,
            "marker_tracking_distance_px": tracking_result.get("tracking_distance_px"),
            "marker_tracking_confidence": tracking_result.get("tracking_confidence", 0.0),
            "marker_lost_count": int((marker_tracking_state or {}).get("marker_lost_count", 0) or 0)
            + int(tracking_result.get("marker_lost_increment", 0) or 0),
            "marker_reacquire_requested": bool(tracking_result.get("marker_reacquire_requested", False)),
            "image_center_px": grasp_target_metrics["image_center_px"],
            "target_center": grasp_target_metrics["target_center"],
            "target_box": grasp_target_metrics["target_box"],
            "locked_target_box": grasp_target_metrics["locked_target_box"],
            "target_bbox_shrink_for_grasp": grasp_target_metrics["target_bbox_shrink_for_grasp"],
            "grasp_target_box": grasp_target_metrics["grasp_target_box"],
            "grasp_base_center": grasp_target_metrics["grasp_base_center"],
            "target_image_radius_px": grasp_target_metrics["target_image_radius_px"],
            "radial_grasp_target_correction_enabled": grasp_target_metrics["radial_grasp_target_correction_enabled"],
            "radial_grasp_target_correction_direction": grasp_target_metrics["radial_grasp_target_correction_direction"],
            "radial_grasp_target_offset_px": grasp_target_metrics["radial_grasp_target_offset_px"],
            "grasp_target_center": grasp_target_metrics["grasp_target_center"],
            "distance_to_target_center_px": grasp_target_metrics["distance_to_target_center_px"],
            "distance_to_grasp_target_px": grasp_target_metrics["distance_to_grasp_target_px"],
            "image_width": visual_inputs["image_width"],
            "image_height": visual_inputs["image_height"],
            "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
            "target_profile": target_profile,
            "target_label": target_label,
        }
    )
    scene_result["vlm_scene_observation"] = observation
    scene_result["candidate_selection_result"] = candidate_selection_result
    scene_observer_path.write_text(json.dumps(scene_result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["scene_observer_path"] = str(scene_observer_path)

    validation = scene_result.get("validation") if isinstance(scene_result.get("validation"), dict) else {}
    requested_target_name = str(target_name or "")
    raw_target_name = (
        scene_result.get("target_name_predicted_raw")
        or scene_result.get("target_name_before_enforcement")
        or observation.get("target_name")
        or ""
    )
    normalized_target_name = normalize_grounded_target_name(str(raw_target_name), requested_target_name)
    profile_backed_target = str(target_profile.get("profile_name", "") or "").strip()
    if normalized_target_name == "unknown" and _should_bypass_unknown_target_by_profile(
        {
            "target_profile_name": profile_backed_target,
            "target_candidate_valid": pen_candidate_valid,
            "locked_target_active": bool((locked_target_state or {}).get("locked_target_active", False)),
            "selected_target_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "selected_gripper_marker_center_xy": (
                selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
            ),
        }
    ):
        normalized_target_name = profile_backed_target
    instruction_target_match = infer_instruction_target_match(instruction, normalized_target_name)
    target_location = str(observation.get("target_location") or "unknown")
    summary.update(
        {
            "raw_target_name": str(raw_target_name),
            "normalized_target_name": normalized_target_name,
            "target_name_match": normalized_target_name != "unknown",
            "instruction_target_match": instruction_target_match,
            "target_visible": bool(observation.get("target_visible", False)),
            "confidence": float(observation.get("confidence", 0.0) or 0.0),
            "target_location": target_location,
            "target_grid": _target_grid_from_location(target_location),
            "scene_observer_image_mode": scene_observer_image_mode,
            "original_image_path": visual_inputs["original_image_path"],
            "detection_debug_image_path": visual_inputs["detection_debug_image_path"],
            "annotated_image_path": visual_inputs["annotated_image_path"],
            "vlm_candidate_image_path": visual_inputs["vlm_candidate_image_path"],
            "relation_crop_path": visual_inputs["relation_crop_path"],
            "cv_pen_seed_candidates": cv_pen_candidates,
            "cv_pen_candidates": cv_pen_candidates,
            "cv_target_candidates": visual_inputs.get("cv_target_candidates", cv_pen_candidates),
            "cv_gripper_marker_candidates": cv_gripper_marker_candidates,
            "num_pen_blue_mask_pixels": visual_inputs["num_pen_blue_mask_pixels"],
            "num_pen_contours_raw": visual_inputs["num_pen_contours_raw"],
            "rejected_pen_candidates": visual_inputs["rejected_pen_candidates"],
            "num_marker_mask_pixels": visual_inputs["num_marker_mask_pixels"],
            "num_marker_contours_raw": visual_inputs["num_marker_contours_raw"],
            "num_marker_candidates_before_size_filter": visual_inputs["num_marker_candidates_before_size_filter"],
            "num_marker_candidates_before_roi": visual_inputs["num_marker_candidates_before_roi"],
            "num_marker_candidates_after_roi": visual_inputs["num_marker_candidates_after_roi"],
            "rejected_gripper_marker_candidates": visual_inputs["rejected_gripper_marker_candidates"],
            "vlm_selected_pen_seed_candidate_id": selected_pen_id,
            "vlm_selected_target_candidate_id": selected_pen_id,
            "vlm_selected_pen_candidate_id": selected_pen_id,
            "vlm_selected_gripper_marker_candidate_id": selected_gripper_marker_id,
            "vlm_candidate_selection_confidence": selection_confidence,
            "vlm_candidate_selection_reason": selection_reason,
            "vlm_target_candidate_confidence": pen_selection_confidence,
            "vlm_target_candidate_reason": pen_selection_reason,
            "vlm_pen_candidate_confidence": pen_selection_confidence,
            "vlm_pen_candidate_reason": pen_selection_reason,
            "vlm_gripper_marker_candidate_confidence": gripper_marker_selection_confidence,
            "vlm_gripper_marker_candidate_reason": gripper_marker_selection_reason,
            "target_candidate_valid": pen_candidate_valid,
            "pen_candidate_valid": pen_candidate_valid,
            "gripper_marker_candidate_valid": gripper_marker_candidate_valid,
            "selected_target_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "selected_target_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "selected_pen_seed_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "selected_pen_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "selected_pen_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "selected_gripper_marker_center_xy": (
                selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
            ),
            "selected_gripper_marker_bbox_xyxy": (
                selected_gripper_marker_candidate["bbox_xyxy"] if selected_gripper_marker_candidate else None
            ),
            "selected_marker_distance_px": selected_geometry["pen_gripper_distance_px"],
            "target_candidate_visible_cv": bool(visual_inputs["target_candidate_visible_cv"]),
            "target_candidate_center_xy": visual_inputs["target_candidate_center_xy"],
            "target_candidate_bbox_xyxy": visual_inputs["target_candidate_bbox_xyxy"],
            "target_candidate_angle_deg": visual_inputs["target_candidate_angle_deg"],
            "target_candidate_detection_reason": str(visual_inputs["target_candidate_detection_reason"] or ""),
            "pen_visible_cv": pen_visible_cv,
            "pen_center_xy": selected_pen_candidate["center_xy"] if selected_pen_candidate else None,
            "pen_bbox_xyxy": selected_pen_candidate["bbox_xyxy"] if selected_pen_candidate else None,
            "pen_angle_deg": selected_pen_candidate["angle_deg"] if selected_pen_candidate else None,
            "estimated_pen_bbox_xyxy": estimated_pen["estimated_pen_bbox_xyxy"],
            "estimated_pen_center_xy": estimated_pen["estimated_pen_center_xy"],
            "estimated_pen_axis_angle_deg": estimated_pen["estimated_pen_axis_angle_deg"],
            "estimated_pen_length_px": estimated_pen["estimated_pen_length_px"],
            "pen_extent_estimation_reason": estimated_pen["pen_extent_estimation_reason"],
            "pen_detection_reason": (
                pen_candidate_validation_reason if not pen_visible_cv else estimated_pen["pen_extent_estimation_reason"]
            ),
            "gripper_marker_visible_cv": gripper_marker_visible_cv,
            "gripper_marker_visible": gripper_marker_visible_cv,
            "gripper_marker_center_xy": (
                selected_gripper_marker_candidate["center_xy"] if selected_gripper_marker_candidate else None
            ),
            "gripper_marker_bbox_xyxy": (
                selected_gripper_marker_candidate["bbox_xyxy"] if selected_gripper_marker_candidate else None
            ),
            "gripper_marker_detection_reason": (
                "Selected via VLM candidate selection."
                if selected_gripper_marker_candidate
                else gripper_marker_validation_reason
            ),
            "pen_gripper_distance_px": selected_geometry["pen_gripper_distance_px"],
            "gripper_marker_relative_to_pen": str(selected_geometry["gripper_marker_relative_to_pen"]),
            "pregrasp_geometry_candidate": bool(selected_geometry["pregrasp_geometry_candidate"]),
            "pregrasp_geometry_reason": str(selected_geometry["pregrasp_geometry_reason"] or ""),
            "pregrasp_dx_px": geometry_guidance["pregrasp_dx_px"],
            "pregrasp_dy_px": geometry_guidance["pregrasp_dy_px"],
            "x_align_threshold_px": geometry_guidance["x_align_threshold_px"],
            "y_align_threshold_px": geometry_guidance["y_align_threshold_px"],
            "pregrasp_overlap_margin_x_px": geometry_guidance["pregrasp_overlap_margin_x_px"],
            "pregrasp_overlap_margin_y_px": geometry_guidance["pregrasp_overlap_margin_y_px"],
            "selected_geometry_action": geometry_guidance["selected_geometry_action"],
            "state_machine_stop_reason": geometry_guidance["state_machine_stop_reason"],
            "expanded_selected_pen_bbox_xyxy": geometry_guidance["expanded_selected_pen_bbox_xyxy"],
            "expanded_locked_target_bbox_xyxy": geometry_guidance["expanded_locked_target_bbox_xyxy"],
            "gripper_marker_center_inside_expanded_pen_bbox": geometry_guidance[
                "gripper_marker_center_inside_expanded_pen_bbox"
            ],
            "marker_passed_target_y": geometry_guidance["marker_passed_target_y"],
            "pregrasp_geometry_valid": geometry_guidance["pregrasp_geometry_valid"],
            "vlm_selection_frequency": str(vlm_selection_frequency or DEFAULT_VLM_SELECTION_FREQUENCY),
            "vlm_called_this_step": bool(should_call_vlm),
            "vlm_call_reason": vlm_call_reason,
            "target_selection_source": target_selection_source,
            "marker_selection_source": marker_selection_source,
            "previous_marker_center_xy": previous_marker_center_xy,
            "marker_tracking_distance_px": tracking_result.get("tracking_distance_px"),
            "marker_tracking_confidence": tracking_result.get("tracking_confidence", 0.0),
            "marker_lost_count": int((marker_tracking_state or {}).get("marker_lost_count", 0) or 0)
            + int(tracking_result.get("marker_lost_increment", 0) or 0),
            "marker_reacquire_requested": bool(tracking_result.get("marker_reacquire_requested", False)),
            "image_width": visual_inputs["image_width"],
            "image_height": visual_inputs["image_height"],
            "grounding_error": "" if validation.get("valid") and scene_result.get("status") == "success" else str(scene_result.get("error_message") or "scene_observer_failed"),
            "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
            "target_profile": target_profile,
            "target_label": target_label,
            "post_pre_primitive_target_visible_cv": bool(visual_inputs["target_candidate_visible_cv"]),
            "geometry_uses_pre_primitive_locked_target": bool(
                geometry_guidance.get("geometry_uses_locked_target", False)
                and str(locked_target_state.get("locked_target_source_phase", "") or "") == "before_pre_primitive"
            ),
            "wrist_motor_block_visible": bool(observation.get("wrist_motor_block_visible", False)),
            "wrist_motor_block_confidence": float(observation.get("wrist_motor_block_confidence", 0.0) or 0.0),
            "wrist_motor_relative_position": str(observation.get("wrist_motor_relative_position", "unknown")),
            "wrist_motor_distance_band": str(observation.get("wrist_motor_distance_band", "unknown")),
            "pregrasp_ready": bool(observation.get("pregrasp_ready", False)),
            "stop_recommended": bool(observation.get("stop_recommended", False)),
            "reobserve_recommended": bool(observation.get("reobserve_recommended", False)),
            "risk": str(observation.get("risk", "unknown")),
            "wrist_motor_reason": str(observation.get("wrist_motor_reason", "") or ""),
            "wrist_motor_over_target_band": bool(observation.get("wrist_motor_over_target_band", False)),
            "wrist_motor_centered_on_target_band": bool(
                observation.get("wrist_motor_centered_on_target_band", False)
            ),
            "wrist_motor_before_target_band": bool(observation.get("wrist_motor_before_target_band", False)),
            "wrist_motor_past_target_band": bool(observation.get("wrist_motor_past_target_band", False)),
            "target_band_occluded_by_robot": str(observation.get("target_band_occluded_by_robot", "unknown")),
            "gripper_tip_relation_to_target_band": str(
                observation.get("gripper_tip_relation_to_target_band", "unknown")
            ),
            "pregrasp_ready_rule_candidate": bool(observation.get("pregrasp_ready_rule_candidate", False)),
            "pregrasp_rule_reason": str(observation.get("pregrasp_rule_reason", "") or ""),
        }
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_live_grounding_markdown(summary, markdown_path)
    return summary, summary_path, markdown_path


def _build_live_grounding_kwargs(
    *,
    instruction: str,
    target_name: str | None,
    max_steps: int,
    confidence_threshold: float,
    grounding_log_dir: Path,
    capture_dir: Path,
    step_index: int,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    vlm_selection_frequency: str,
    locked_target_state: dict[str, Any],
    marker_tracking_state: dict[str, Any],
    force_reobserve: bool,
    marker_lost_reacquire_steps: int,
    marker_jump_threshold_px: float,
    tracking_confidence_threshold: float,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    scene_observer_image_mode: str,
    target_profile_name: str,
    target_profiles_path: str | Path | None,
    target_profile_override: dict[str, Any] | None,
    pen_candidate_confidence_threshold: float,
    gripper_marker_candidate_confidence_threshold: float,
    scene_name_override: str | None = None,
    locked_target_source_phase: str | None = None,
) -> dict[str, Any]:
    live_grounding_kwargs = {
        "instruction": instruction,
        "target_name": target_name,
        "max_steps": max_steps,
        "confidence_threshold": confidence_threshold,
        "grounding_log_dir": grounding_log_dir,
        "capture_dir": capture_dir,
        "step_index": step_index,
        "camera_role": camera_role,
        "camera_config": camera_config,
        "camera_index": camera_index,
        "camera_profile": camera_profile,
        "camera_profiles_path": camera_profiles_path,
        "geometry_camera": geometry_camera,
        "vlm_selection_frequency": vlm_selection_frequency,
        "locked_target_state": locked_target_state,
        "marker_tracking_state": marker_tracking_state,
        "force_reobserve": force_reobserve,
        "marker_lost_reacquire_steps": marker_lost_reacquire_steps,
        "marker_jump_threshold_px": marker_jump_threshold_px,
        "tracking_confidence_threshold": tracking_confidence_threshold,
        "vlm_backend": vlm_backend,
        "vlm_config_path": vlm_config_path,
        "ollama_endpoint": ollama_endpoint,
        "vlm_model": vlm_model,
        "scene_observer_image_mode": scene_observer_image_mode,
        "target_profile_name": target_profile_name,
        "target_profiles_path": target_profiles_path,
        "target_profile_override": target_profile_override,
        "scene_name_override": scene_name_override,
        "locked_target_source_phase": locked_target_source_phase,
    }
    live_grounding_signature = inspect.signature(_load_live_grounding_summary)
    if "pen_candidate_confidence_threshold" in live_grounding_signature.parameters:
        live_grounding_kwargs["pen_candidate_confidence_threshold"] = pen_candidate_confidence_threshold
    if "gripper_marker_candidate_confidence_threshold" in live_grounding_signature.parameters:
        live_grounding_kwargs["gripper_marker_candidate_confidence_threshold"] = (
            gripper_marker_candidate_confidence_threshold
        )
    for optional_key in (
        "target_profile_name",
        "target_profiles_path",
        "target_profile_override",
        "camera_profile",
        "camera_profiles_path",
        "geometry_camera",
        "scene_name_override",
        "locked_target_source_phase",
    ):
        if optional_key not in live_grounding_signature.parameters:
            live_grounding_kwargs.pop(optional_key, None)
    return live_grounding_kwargs


def _run_pre_primitive_target_lock(
    *,
    instruction: str,
    target_name: str | None,
    max_steps: int,
    confidence_threshold: float,
    run_dir: Path,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    vlm_selection_frequency: str,
    locked_target_state: dict[str, Any],
    marker_tracking_state: dict[str, Any],
    force_reobserve: bool,
    marker_lost_reacquire_steps: int,
    marker_jump_threshold_px: float,
    tracking_confidence_threshold: float,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    scene_observer_image_mode: str,
    target_profile_name: str,
    target_profiles_path: str | Path | None,
    target_profile_override: dict[str, Any] | None,
    pen_candidate_confidence_threshold: float,
    gripper_marker_candidate_confidence_threshold: float,
) -> tuple[dict[str, Any], Path, Path]:
    return _load_live_grounding_summary(
        **_build_live_grounding_kwargs(
            instruction=instruction,
            target_name=target_name,
            max_steps=max_steps,
            confidence_threshold=confidence_threshold,
            grounding_log_dir=run_dir / "grounding",
            capture_dir=run_dir / "captures",
            step_index=0,
            camera_role=camera_role,
            camera_config=camera_config,
            camera_index=camera_index,
            camera_profile=camera_profile,
            camera_profiles_path=camera_profiles_path,
            geometry_camera=geometry_camera,
            vlm_selection_frequency=vlm_selection_frequency,
            locked_target_state=locked_target_state,
            marker_tracking_state=marker_tracking_state,
            force_reobserve=force_reobserve,
            marker_lost_reacquire_steps=marker_lost_reacquire_steps,
            marker_jump_threshold_px=marker_jump_threshold_px,
            tracking_confidence_threshold=tracking_confidence_threshold,
            vlm_backend=vlm_backend,
            vlm_config_path=vlm_config_path,
            ollama_endpoint=ollama_endpoint,
            vlm_model=vlm_model,
            scene_observer_image_mode=scene_observer_image_mode,
            target_profile_name=target_profile_name,
            target_profiles_path=target_profiles_path,
            target_profile_override=target_profile_override,
            pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
            gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
            scene_name_override="pre_target_lock",
            locked_target_source_phase="before_pre_primitive",
        )
    )


def _build_calibration_result_record(
    *,
    calibration_primitive: str,
    executed_primitive_name: str | None,
    vector_map_key: str | None,
    returned_to_pre_primitive: bool | None = None,
    marker_before_xy: list[float] | None = None,
    marker_after_xy: list[float] | None = None,
    marker_dx_px: float | None = None,
    marker_dy_px: float | None = None,
    vector_recorded: bool,
    skip_reason: str,
) -> dict[str, Any]:
    primitive_name_mismatch = (
        calibration_primitive != str(executed_primitive_name or "")
        or str(executed_primitive_name or "") != str(vector_map_key or "")
    )
    record = {
        "calibration_primitive": calibration_primitive,
        "executed_primitive_name": executed_primitive_name,
        "vector_map_key": vector_map_key,
        "primitive_name_mismatch": primitive_name_mismatch,
        "marker_before_xy": marker_before_xy,
        "marker_after_xy": marker_after_xy,
        "marker_dx_px": marker_dx_px,
        "marker_dy_px": marker_dy_px,
        "vector_recorded": bool(vector_recorded),
        "skip_reason": skip_reason,
    }
    if returned_to_pre_primitive is not None:
        record["returned_to_pre_primitive"] = bool(returned_to_pre_primitive)
    return record


def _run_vector_policy_calibration(
    *,
    instruction: str,
    target_name: str | None,
    max_steps: int,
    confidence_threshold: float,
    run_dir: Path,
    preset_payload: dict[str, Any],
    resolved_pre_primitive: str,
    resolved_pre_primitive_source: str,
    pre_primitive_preset: dict[str, Any],
    calibration_primitives: list[str],
    calibration_config: dict[str, Any],
    calibration_return_to_pre_primitive: bool,
    primitive_vector_map_output: str | Path,
    robot,
    camera_role: str,
    camera_config: str | Path | None,
    camera_index: int | None,
    camera_profile: str | None,
    camera_profiles_path: str | Path | None,
    geometry_camera: str | None,
    vlm_selection_frequency: str,
    force_reobserve: bool,
    marker_lost_reacquire_steps: int,
    marker_jump_threshold_px: float,
    tracking_confidence_threshold: float,
    vlm_backend: str,
    vlm_config_path: str | Path | None,
    ollama_endpoint: str | None,
    vlm_model: str | None,
    scene_observer_image_mode: str,
    target_profile_name: str,
    target_profiles_path: str | Path | None,
    pen_candidate_confidence_threshold: float,
    gripper_marker_candidate_confidence_threshold: float,
    absolute_pose_duration_s: float,
    absolute_pose_hold_s: float,
    absolute_pose_control_hz: float,
    absolute_pose_tolerance: float | None,
    absolute_pose_send_mode: str,
    absolute_pose_wait_until_reached: bool,
    absolute_pose_reach_tolerance: float,
    absolute_pose_max_wait_s: float,
    relative_delta_duration_s: float,
    relative_delta_control_hz: float,
) -> tuple[dict[str, Any], Path, Path]:
    if robot is None:
        raise RuntimeError("Robot is required for primitive image vector calibration")
    if not calibration_config.get("calibration_config_valid", False):
        raise ValueError("primitive image vector calibration requires a valid calibration config")

    locked_target_state = {
        "locked_target_bbox_xyxy": None,
        "locked_target_center_xy": None,
        "locked_target_source_step": None,
        "locked_target_source_phase": "",
        "locked_target_confidence": None,
        "locked_target_active": False,
    }
    marker_tracking_state = {"previous_marker_center_xy": None, "marker_lost_count": 0}
    prelock_summary, _, _ = _run_pre_primitive_target_lock(
        instruction=instruction,
        target_name=target_name,
        max_steps=max_steps,
        confidence_threshold=confidence_threshold,
        run_dir=run_dir,
        camera_role=camera_role,
        camera_config=camera_config,
        camera_index=camera_index,
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        geometry_camera=geometry_camera,
        vlm_selection_frequency=vlm_selection_frequency,
        locked_target_state=locked_target_state,
        marker_tracking_state=marker_tracking_state,
        force_reobserve=force_reobserve,
        marker_lost_reacquire_steps=marker_lost_reacquire_steps,
        marker_jump_threshold_px=marker_jump_threshold_px,
        tracking_confidence_threshold=tracking_confidence_threshold,
        vlm_backend=vlm_backend,
        vlm_config_path=vlm_config_path,
        ollama_endpoint=ollama_endpoint,
        vlm_model=vlm_model,
        scene_observer_image_mode=scene_observer_image_mode,
        target_profile_name=target_profile_name,
        target_profiles_path=target_profiles_path,
        target_profile_override=target_profile_override,
        pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
        gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
    )
    locked_target_state = _update_locked_target_state(
        grounding_summary=prelock_summary,
        locked_target_state=locked_target_state,
        step_index=0,
        static_target=True,
    )
    if not locked_target_state.get("locked_target_active", False):
        raise RuntimeError("primitive image vector calibration requires a locked target")
    locked_target_state["locked_target_source_phase"] = "before_pre_primitive"
    locked_target_state["locked_target_source_step"] = "pre_primitive_lock"

    calibration_results: list[dict[str, Any]] = []
    vectors_payload: dict[str, Any] = {}
    for index, primitive in enumerate(calibration_primitives):
        executed_primitive_name = str(primitive)
        vector_map_key = executed_primitive_name
        preset = get_primitive_motor_preset(preset_payload, primitive)
        if preset is None or not bool(preset.get("enabled", False)):
            calibration_results.append(
                _build_calibration_result_record(
                    calibration_primitive=primitive,
                    executed_primitive_name=executed_primitive_name,
                    vector_map_key=vector_map_key,
                    vector_recorded=False,
                    skip_reason="primitive_missing_or_disabled",
                )
            )
            continue
        pre_motion_result = execute_primitive_preset_motion(
            robot,
            resolved_pre_primitive,
            pre_primitive_preset,
            absolute_pose_duration_s=absolute_pose_duration_s,
            absolute_pose_hold_s=absolute_pose_hold_s,
            absolute_pose_control_hz=absolute_pose_control_hz,
            absolute_pose_tolerance=absolute_pose_tolerance,
            absolute_pose_send_mode=absolute_pose_send_mode,
            absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
            absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
            absolute_pose_max_wait_s=absolute_pose_max_wait_s,
            relative_delta_duration_s=relative_delta_duration_s,
            relative_delta_control_hz=relative_delta_control_hz,
            lock_source_target_state=None,
            locked_motors=None,
            lock_skipped_reason="",
        )
        before_summary, _, _ = _load_live_grounding_summary(
            **_build_live_grounding_kwargs(
                instruction=instruction,
                target_name=target_name,
                max_steps=max_steps,
                confidence_threshold=confidence_threshold,
                grounding_log_dir=run_dir / "grounding",
                capture_dir=run_dir / "captures",
                step_index=index,
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                vlm_selection_frequency="init_only",
                locked_target_state=locked_target_state,
                marker_tracking_state=marker_tracking_state,
                force_reobserve=False,
                marker_lost_reacquire_steps=marker_lost_reacquire_steps,
                marker_jump_threshold_px=marker_jump_threshold_px,
                tracking_confidence_threshold=tracking_confidence_threshold,
                vlm_backend=vlm_backend,
                vlm_config_path=vlm_config_path,
                ollama_endpoint=ollama_endpoint,
                vlm_model=vlm_model,
                scene_observer_image_mode=scene_observer_image_mode,
                target_profile_name=target_profile_name,
                target_profiles_path=target_profiles_path,
                target_profile_override=target_profile_override,
                pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
                gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
                scene_name_override=f"vector_calibration_{index:02d}_{primitive}_before",
                locked_target_source_phase="before_pre_primitive",
            )
        )
        before_marker = before_summary.get("selected_gripper_marker_center_xy")
        if not before_marker:
            calibration_results.append(
                _build_calibration_result_record(
                    calibration_primitive=primitive,
                    executed_primitive_name=executed_primitive_name,
                    vector_map_key=vector_map_key,
                    returned_to_pre_primitive=True,
                    marker_before_xy=None,
                    marker_after_xy=None,
                    marker_dx_px=None,
                    marker_dy_px=None,
                    vector_recorded=False,
                    skip_reason="marker_before_missing",
                )
            )
            continue
        motion_result = execute_primitive_preset_motion(
            robot,
            executed_primitive_name,
            preset,
            absolute_pose_duration_s=absolute_pose_duration_s,
            absolute_pose_hold_s=absolute_pose_hold_s,
            absolute_pose_control_hz=absolute_pose_control_hz,
            absolute_pose_tolerance=absolute_pose_tolerance,
            absolute_pose_send_mode=absolute_pose_send_mode,
            absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
            absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
            absolute_pose_max_wait_s=absolute_pose_max_wait_s,
            relative_delta_duration_s=relative_delta_duration_s,
            relative_delta_control_hz=relative_delta_control_hz,
            lock_source_target_state=pre_motion_result.get("target_state"),
            locked_motors=[],
            lock_skipped_reason="vector_calibration",
        )
        del motion_result
        after_summary, _, _ = _load_live_grounding_summary(
            **_build_live_grounding_kwargs(
                instruction=instruction,
                target_name=target_name,
                max_steps=max_steps,
                confidence_threshold=confidence_threshold,
                grounding_log_dir=run_dir / "grounding",
                capture_dir=run_dir / "captures",
                step_index=index,
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                vlm_selection_frequency="init_only",
                locked_target_state=locked_target_state,
                marker_tracking_state={"previous_marker_center_xy": before_marker, "marker_lost_count": 0},
                force_reobserve=False,
                marker_lost_reacquire_steps=marker_lost_reacquire_steps,
                marker_jump_threshold_px=marker_jump_threshold_px,
                tracking_confidence_threshold=tracking_confidence_threshold,
                vlm_backend=vlm_backend,
                vlm_config_path=vlm_config_path,
                ollama_endpoint=ollama_endpoint,
                vlm_model=vlm_model,
                scene_observer_image_mode=scene_observer_image_mode,
                target_profile_name=target_profile_name,
                target_profiles_path=target_profiles_path,
                target_profile_override=target_profile_override,
                pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
                gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
                scene_name_override=f"vector_calibration_{index:02d}_{primitive}_after",
                locked_target_source_phase="before_pre_primitive",
            )
        )
        after_marker = after_summary.get("selected_gripper_marker_center_xy")
        if not after_marker:
            calibration_results.append(
                _build_calibration_result_record(
                    calibration_primitive=primitive,
                    executed_primitive_name=executed_primitive_name,
                    vector_map_key=vector_map_key,
                    returned_to_pre_primitive=True,
                    marker_before_xy=before_marker,
                    marker_after_xy=None,
                    marker_dx_px=None,
                    marker_dy_px=None,
                    vector_recorded=False,
                    skip_reason="marker_after_missing",
                )
            )
            continue
        marker_dx_px = float(after_marker[0]) - float(before_marker[0])
        marker_dy_px = float(after_marker[1]) - float(before_marker[1])
        vectors_payload[vector_map_key] = {"marker_dx_px": marker_dx_px, "marker_dy_px": marker_dy_px}
        calibration_results.append(
            _build_calibration_result_record(
                calibration_primitive=primitive,
                executed_primitive_name=executed_primitive_name,
                vector_map_key=vector_map_key,
                returned_to_pre_primitive=True,
                marker_before_xy=before_marker,
                marker_after_xy=after_marker,
                marker_dx_px=marker_dx_px,
                marker_dy_px=marker_dy_px,
                vector_recorded=True,
                skip_reason="",
            )
        )
        if calibration_return_to_pre_primitive:
            execute_primitive_preset_motion(
                robot,
                resolved_pre_primitive,
                pre_primitive_preset,
                absolute_pose_duration_s=absolute_pose_duration_s,
                absolute_pose_hold_s=absolute_pose_hold_s,
                absolute_pose_control_hz=absolute_pose_control_hz,
                absolute_pose_tolerance=absolute_pose_tolerance,
                absolute_pose_send_mode=absolute_pose_send_mode,
                absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                relative_delta_duration_s=relative_delta_duration_s,
                relative_delta_control_hz=relative_delta_control_hz,
                lock_source_target_state=None,
                locked_motors=None,
                lock_skipped_reason="",
            )

    output_path = Path(primitive_vector_map_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vector_map_payload = {
        "version": "v1",
        "target_profile": target_profile_name,
        "camera_profile": str(camera_profile or ""),
        "pre_primitive": resolved_pre_primitive,
        "vectors": vectors_payload,
    }
    output_path.write_text(json.dumps(vector_map_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "phase": "primitive_image_vector_calibration",
        "instruction": instruction,
        "selection_mode": "vector_policy",
        "calibrate_primitive_image_vectors": True,
        "auto_pre_primitive": True,
        "resolved_pre_primitive": resolved_pre_primitive,
        "resolved_pre_primitive_source": resolved_pre_primitive_source,
        "calibration_return_to_pre_primitive": bool(calibration_return_to_pre_primitive),
        "calibration_config_valid": bool(calibration_config.get("calibration_config_valid", False)),
        "calibration_config_errors": list(calibration_config.get("calibration_config_errors", [])),
        "calibration_config_warnings": list(calibration_config.get("calibration_config_warnings", [])),
        "pre_primitive_found": bool(calibration_config.get("pre_primitive_found", False)),
        "pre_primitive_enabled": bool(calibration_config.get("pre_primitive_enabled", False)),
        "pre_primitive_execution_mode": str(calibration_config.get("pre_primitive_execution_mode", "")),
        "calibration_primitives": list(calibration_config.get("calibration_primitives", calibration_primitives)),
        "calibration_primitive_checks": list(calibration_config.get("calibration_primitive_checks", [])),
        "camera_profile": str(calibration_config.get("camera_profile", camera_profile or "")),
        "geometry_camera": str(calibration_config.get("geometry_camera", geometry_camera or "")),
        "vector_map_output_path": str(calibration_config.get("vector_map_output_path", output_path)),
        "primitive_vector_map_output": str(output_path),
        "primitive_vector_map": vector_map_payload,
        "calibration_results": calibration_results,
        "target_lock_timing": "before_pre_primitive",
        "locked_target_active": True,
        "locked_target_bbox_xyxy": locked_target_state.get("locked_target_bbox_xyxy"),
        "locked_target_center_xy": locked_target_state.get("locked_target_center_xy"),
        "primitive_sequence": [item["calibration_primitive"] for item in calibration_results if item.get("vector_recorded")],
        "steps_executed": sum(1 for item in calibration_results if item.get("vector_recorded")),
        "completed": True,
        "dry_run": False,
        "executed": True,
        "run_dir": str(run_dir),
    }
    summary_path = run_dir / "summary.json"
    markdown_path = run_dir / "summary.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text("# primitive image vector calibration\n", encoding="utf-8")
    return summary, summary_path, markdown_path


def run_so101_vlm_primitive_reach(
    *,
    instruction: str,
    target_name: str | None = None,
    max_steps: int = 5,
    confidence_threshold: float = 0.6,
    pen_candidate_confidence_threshold: float = 0.65,
    gripper_marker_candidate_confidence_threshold: float = 0.65,
    dry_run: bool = True,
    i_understand_this_will_move_robot: bool = False,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    primitive_preset_path: str | Path = DEFAULT_PRIMITIVE_PRESET_PATH,
    leader_primitive_path: str | Path = DEFAULT_LEADER_PRIMITIVE_PATH,
    primitive_source: str = "human_delta_json",
    selection_mode: str = "primitive_direct",
    calibration_mode: bool = False,
    pre_primitive: str | None = None,
    force_primitive: str | None = None,
    force_primitive_repeat: int = 1,
    robot_port: str | None = None,
    robot_id: str = "so101_follower",
    robot_type: str = "so101_follower",
    skip_motor_check: bool = True,
    max_relative_target: float = 4.0,
    calibrate_on_connect: bool = False,
    calibration_dir: str | Path | None = None,
    absolute_pose_duration_s: float = 3.0,
    absolute_pose_hold_s: float = 1.0,
    absolute_pose_control_hz: float = 20.0,
    absolute_pose_tolerance: float | None = None,
    absolute_pose_send_mode: str = "interpolate",
    absolute_pose_wait_until_reached: bool = False,
    absolute_pose_reach_tolerance: float = 3.0,
    absolute_pose_max_wait_s: float = 2.0,
    relative_delta_duration_s: float = 0.0,
    relative_delta_control_hz: float = 20.0,
    lock_pre_primitive_motors: str | None = None,
    camera_role: str = "overhead",
    camera_config: str | Path | None = REPO_ROOT / "results" / "camera_config.json",
    camera_index: int | None = None,
    camera_profile: str | None = None,
    camera_profiles_path: str | Path | None = DEFAULT_CAMERA_PROFILES_PATH,
    geometry_camera: str | None = None,
    vlm_selection_frequency: str = DEFAULT_VLM_SELECTION_FREQUENCY,
    marker_lost_reacquire_steps: int = DEFAULT_MARKER_LOST_REACQUIRE_STEPS,
    marker_jump_threshold_px: float = DEFAULT_MARKER_JUMP_THRESHOLD_PX,
    tracking_confidence_threshold: float = DEFAULT_TRACKING_CONFIDENCE_THRESHOLD,
    force_reobserve: bool = False,
    vlm_backend: str = "mock",
    vlm_config_path: str | Path | None = REPO_ROOT / "configs" / "so101_lab" / "vlm" / "scene_observer_v1.json",
    ollama_endpoint: str | None = None,
    vlm_model: str | None = None,
    scene_observer_image_mode: str = "original",
    target_grounding_mode: str = DEFAULT_TARGET_GROUNDING_MODE,
    target_search_roi: str | list[int] | tuple[int, ...] | None = None,
    excluded_regions: str | list[Any] | tuple[Any, ...] | None = None,
    target_profile_name: str = DEFAULT_TARGET_PROFILE_NAME,
    vlm_candidate_anchor_min_confidence: float = DEFAULT_VLM_CANDIDATE_ANCHOR_MIN_CONFIDENCE,
    vlm_candidate_anchor_image_mode: str = DEFAULT_VLM_CANDIDATE_ANCHOR_IMAGE_MODE,
    vlm_candidate_anchor_max_candidates: int = DEFAULT_VLM_CANDIDATE_ANCHOR_MAX_CANDIDATES,
    grounding_dino_model_id: str = DEFAULT_GROUNDING_DINO_MODEL_ID,
    grounding_dino_box_threshold: float = DEFAULT_GROUNDING_DINO_BOX_THRESHOLD,
    grounding_dino_text_threshold: float = DEFAULT_GROUNDING_DINO_TEXT_THRESHOLD,
    grounding_dino_device: str = DEFAULT_GROUNDING_DINO_DEVICE,
    grounding_dino_max_area_ratio: float = DEFAULT_GROUNDING_DINO_MAX_AREA_RATIO,
    grounding_dino_min_area_ratio: float = DEFAULT_GROUNDING_DINO_MIN_AREA_RATIO,
    grounding_dino_edge_margin_px: int = DEFAULT_GROUNDING_DINO_EDGE_MARGIN_PX,
    grounding_dino_max_detections: int = DEFAULT_GROUNDING_DINO_MAX_DETECTIONS,
    grounding_dino_labels: str | None = None,
    vlm_grid_anchor_rows: int = DEFAULT_VLM_GRID_ANCHOR_ROWS,
    vlm_grid_anchor_cols: int = DEFAULT_VLM_GRID_ANCHOR_COLS,
    vlm_grid_anchor_min_confidence: float = DEFAULT_VLM_GRID_ANCHOR_MIN_CONFIDENCE,
    vlm_coarse_grid_rows: int = DEFAULT_VLM_GRID_ANCHOR_ROWS,
    vlm_coarse_grid_cols: int = DEFAULT_VLM_GRID_ANCHOR_COLS,
    vlm_fine_grid_rows: int = DEFAULT_VLM_FINE_GRID_ROWS,
    vlm_fine_grid_cols: int = DEFAULT_VLM_FINE_GRID_COLS,
    vlm_fine_grid_expand_scale: float = DEFAULT_VLM_FINE_GRID_EXPAND_SCALE,
    vlm_coarse_anchor_min_confidence: float = DEFAULT_VLM_GRID_ANCHOR_MIN_CONFIDENCE,
    vlm_fine_anchor_min_confidence: float = DEFAULT_VLM_FINE_ANCHOR_MIN_CONFIDENCE,
    vlm_grid_label_style: str = DEFAULT_VLM_GRID_LABEL_STYLE,
    target_profiles_path: str | Path | None = DEFAULT_TARGET_PROFILES_PATH,
    auto_target_profile_output: str | Path | None = None,
    auto_target_profile_save: bool = True,
    auto_target_bootstrap_mode: str = "candidate_grid",
    auto_target_bootstrap_output: str = "object_profile",
    auto_target_candidate_source: str = "both",
    auto_target_detector_mode: str = "auto",
    auto_target_vlm_bootstrap: bool = True,
    auto_target_refine_seed_bbox: bool = True,
    auto_target_seed_expand_scale: float = 4.0,
    auto_target_seed_expand_min_px: int = 100,
    auto_target_object_refine_mode: str = "auto",
    auto_target_crop_expand_scale: float = 1.8,
    auto_target_min_width_px: float = 40.0,
    auto_target_min_height_px: float = 30.0,
    auto_target_min_area_px: float = 1800.0,
    auto_target_max_area_ratio: float = 0.35,
    auto_target_min_profile_confidence: float = 0.55,
    target_lock_timing: str = "after_pre_primitive",
    invert_horizontal_primitives: bool = False,
    primitive_vector_map_path: str | Path | None = None,
    vector_policy_min_improvement_px: float = 5.0,
    vector_policy_stop_distance_px: float = 35.0,
    calibrate_primitive_image_vectors: bool = False,
    calibration_primitives: str | list[str] | None = None,
    primitive_vector_map_output: str | Path | None = None,
    auto_pre_primitive: bool = True,
    validate_calibration_config: bool = False,
    calibration_return_to_pre_primitive: bool = True,
    hold_after_stop: bool | None = None,
    stop_hold_s: float = 10.0,
    post_stop_grasp_sequence: bool = False,
    post_stop_grasp_primitives: str | list[str] | None = None,
    record_post_stop_grasp_primitive: str | None = None,
    approach_mode: str = "vector_policy",
    fixed_approach_primitives: str | list[str] | None = None,
    fixed_approach_assume_ready: bool = False,
    post_stop_grasp_output_path: str | Path = DEFAULT_LEADER_PRIMITIVE_PATH,
    leader_port: str | None = None,
    leader_id: str = "so101_leader",
    post_stop_grasp_record_mode: str = "leader_delta_only",
    post_stop_grasp_record_prefix_primitives: str | list[str] | None = None,
    post_stop_grasp_record_delay_s: float = 0.0,
    post_stop_grasp_record_seconds: float = 3.0,
    post_stop_grasp_sample_hz: float = 10.0,
    post_stop_grasp_settle_s: float = 0.25,
    post_stop_grasp_lowering_policy: str = "",
    side_gap_camera_role: str = "side",
    side_gap_lower_primitives: str | list[str] | None = None,
    side_gap_target_gap_px: float = 15.0,
    side_gap_max_lower_steps: int = 3,
    side_gap_min_detection_confidence: float = 0.5,
    side_gap_debug: bool = False,
    side_gap_close_on_success: bool = True,
    side_gap_target_detection: str = "",
    side_gap_target_roi: str | list[int] | tuple[int, ...] | None = None,
    side_gap_horizontal_margin_px: float = 40.0,
    side_gap_blue_min_area: float = 50.0,
    side_gap_blue_max_area: float = 20000.0,
    side_gap_gripper_tip_detection: str = "",
    side_gap_debug_white_tip_shape: bool = False,
    side_gap_red_marker_min_area: float = 20.0,
    side_gap_red_marker_max_area: float = 3000.0,
    side_gap_red_marker_max_above_target_px: float = 220.0,
    side_gap_red_marker_max_below_target_px: float = 80.0,
) -> tuple[dict[str, Any], Path, Path]:
    primitive_source = str(primitive_source or "human_delta_json")
    if primitive_source not in {"human_delta_json", "leader_recorded"}:
        raise ValueError("primitive_source must be human_delta_json or leader_recorded")
    if force_primitive_repeat <= 0:
        raise ValueError("force_primitive_repeat must be positive")
    selection_mode = str(selection_mode or "primitive_direct").strip()
    if selection_mode not in {"primitive_direct", "state_machine", "vector_policy"}:
        raise ValueError("selection_mode must be primitive_direct, state_machine, or vector_policy")
    auto_target_detector_mode = str(auto_target_detector_mode or "auto").strip().lower()
    target_grounding_mode = str(target_grounding_mode or DEFAULT_TARGET_GROUNDING_MODE).strip().lower()
    if target_grounding_mode not in {"profile_cv", "vlm_grid_anchor", "vlm_coarse_to_fine_anchor", "vlm_candidate_anchor", "grounding_dino_anchor"}:
        raise ValueError(
            "target_grounding_mode must be profile_cv, vlm_grid_anchor, vlm_coarse_to_fine_anchor, vlm_candidate_anchor, or grounding_dino_anchor"
        )
    parsed_target_search_roi = _parse_bbox_xyxy_arg(target_search_roi, field_name="target_search_roi")
    parsed_excluded_regions = _parse_excluded_regions(excluded_regions)
    if not (0.0 <= vlm_candidate_anchor_min_confidence <= 1.0):
        raise ValueError("vlm_candidate_anchor_min_confidence must be within 0.0..1.0")
    if vlm_candidate_anchor_max_candidates <= 0:
        raise ValueError("vlm_candidate_anchor_max_candidates must be positive")
    if not (0.0 <= grounding_dino_box_threshold <= 1.0):
        raise ValueError("grounding_dino_box_threshold must be within 0.0..1.0")
    if not (0.0 <= grounding_dino_text_threshold <= 1.0):
        raise ValueError("grounding_dino_text_threshold must be within 0.0..1.0")
    if not (0.0 < grounding_dino_min_area_ratio <= 1.0):
        raise ValueError("grounding_dino_min_area_ratio must be within 0.0..1.0")
    if not (0.0 < grounding_dino_max_area_ratio <= 1.0):
        raise ValueError("grounding_dino_max_area_ratio must be within 0.0..1.0")
    if grounding_dino_min_area_ratio > grounding_dino_max_area_ratio:
        raise ValueError("grounding_dino_min_area_ratio must be <= grounding_dino_max_area_ratio")
    if grounding_dino_edge_margin_px < 0:
        raise ValueError("grounding_dino_edge_margin_px must be non-negative")
    if grounding_dino_max_detections <= 0:
        raise ValueError("grounding_dino_max_detections must be positive")
    vlm_candidate_anchor_image_mode = str(vlm_candidate_anchor_image_mode or DEFAULT_VLM_CANDIDATE_ANCHOR_IMAGE_MODE).strip().lower()
    if vlm_candidate_anchor_image_mode not in {"full_scene_candidates", "contact_sheet", "debug", "both"}:
        raise ValueError("vlm_candidate_anchor_image_mode must be full_scene_candidates, contact_sheet, debug, or both")
    if vlm_grid_anchor_rows <= 0 or vlm_grid_anchor_cols <= 0:
        raise ValueError("vlm_grid_anchor_rows and vlm_grid_anchor_cols must be positive")
    if not (0.0 <= vlm_grid_anchor_min_confidence <= 1.0):
        raise ValueError("vlm_grid_anchor_min_confidence must be within 0.0..1.0")
    if vlm_coarse_grid_rows <= 0 or vlm_coarse_grid_cols <= 0:
        raise ValueError("vlm_coarse_grid_rows and vlm_coarse_grid_cols must be positive")
    if vlm_fine_grid_rows <= 0 or vlm_fine_grid_cols <= 0:
        raise ValueError("vlm_fine_grid_rows and vlm_fine_grid_cols must be positive")
    if vlm_fine_grid_expand_scale < 1.0:
        raise ValueError("vlm_fine_grid_expand_scale must be >= 1.0")
    if not (0.0 <= vlm_coarse_anchor_min_confidence <= 1.0):
        raise ValueError("vlm_coarse_anchor_min_confidence must be within 0.0..1.0")
    if not (0.0 <= vlm_fine_anchor_min_confidence <= 1.0):
        raise ValueError("vlm_fine_anchor_min_confidence must be within 0.0..1.0")
    vlm_grid_label_style = str(vlm_grid_label_style or DEFAULT_VLM_GRID_LABEL_STYLE).strip().lower()
    if vlm_grid_label_style not in {"margin", "in_cell", "none"}:
        raise ValueError("vlm_grid_label_style must be margin, in_cell, or none")
    auto_target_bootstrap_mode = str(auto_target_bootstrap_mode or "candidate_grid").strip().lower()
    if auto_target_bootstrap_mode not in {"candidate_grid", "vlm_direct_bbox"}:
        raise ValueError("auto_target_bootstrap_mode must be candidate_grid or vlm_direct_bbox")
    auto_target_bootstrap_output = str(auto_target_bootstrap_output or "object_profile").strip().lower()
    if auto_target_bootstrap_output not in {"seed_anchor", "object_profile", "both"}:
        raise ValueError("auto_target_bootstrap_output must be seed_anchor, object_profile, or both")
    auto_target_candidate_source = str(auto_target_candidate_source or "both").strip().lower()
    if auto_target_candidate_source not in {"existing", "generic_object_proposals", "both"}:
        raise ValueError("auto_target_candidate_source must be existing, generic_object_proposals, or both")
    if auto_target_detector_mode not in {"auto", "color_blob", "rect_blob", "thin_rect", "template_match"}:
        raise ValueError(
            "auto_target_detector_mode must be auto, color_blob, rect_blob, thin_rect, or template_match"
        )
    auto_target_object_refine_mode = str(auto_target_object_refine_mode or "auto").strip().lower()
    if auto_target_object_refine_mode not in {"auto", "grabcut", "rect_expand", "color_neighborhood"}:
        raise ValueError("auto_target_object_refine_mode must be auto, grabcut, rect_expand, or color_neighborhood")
    if auto_target_seed_expand_scale < 1.0:
        raise ValueError("auto_target_seed_expand_scale must be >= 1.0")
    if auto_target_seed_expand_min_px < 0:
        raise ValueError("auto_target_seed_expand_min_px must be non-negative")
    if auto_target_crop_expand_scale < 1.0:
        raise ValueError("auto_target_crop_expand_scale must be >= 1.0")
    if auto_target_min_width_px < 1 or auto_target_min_height_px < 1 or auto_target_min_area_px < 1:
        raise ValueError("auto target bbox minimums must be positive")
    if not (0.0 < auto_target_max_area_ratio <= 1.0):
        raise ValueError("auto_target_max_area_ratio must be within 0.0..1.0")
    if not (0.0 <= auto_target_min_profile_confidence <= 1.0):
        raise ValueError("auto_target_min_profile_confidence must be within 0.0..1.0")
    approach_mode = str(approach_mode or "vector_policy").strip().lower()
    if approach_mode not in {"vector_policy", "fixed_sequence"}:
        raise ValueError("approach_mode must be vector_policy or fixed_sequence")
    vlm_selection_frequency = str(vlm_selection_frequency or DEFAULT_VLM_SELECTION_FREQUENCY).strip().lower()
    if vlm_selection_frequency not in {"every_step", "init_only", "on_lost"}:
        raise ValueError("vlm_selection_frequency must be every_step, init_only, or on_lost")
    target_lock_timing = str(target_lock_timing or "after_pre_primitive").strip().lower()
    if target_lock_timing not in {"before_pre_primitive", "after_pre_primitive"}:
        raise ValueError("target_lock_timing must be before_pre_primitive or after_pre_primitive")
    if vector_policy_min_improvement_px < 0:
        raise ValueError("vector_policy_min_improvement_px must be non-negative")
    if vector_policy_stop_distance_px < 0:
        raise ValueError("vector_policy_stop_distance_px must be non-negative")
    if stop_hold_s < 0:
        raise ValueError("stop_hold_s must be non-negative")
    if post_stop_grasp_record_seconds <= 0:
        raise ValueError("post_stop_grasp_record_seconds must be positive")
    if post_stop_grasp_sample_hz <= 0:
        raise ValueError("post_stop_grasp_sample_hz must be positive")
    if post_stop_grasp_settle_s < 0 or post_stop_grasp_settle_s > 2.0:
        raise ValueError("post_stop_grasp_settle_s must be within 0.0..2.0")
    if post_stop_grasp_record_delay_s < 0:
        raise ValueError("post_stop_grasp_record_delay_s must be non-negative")
    post_stop_grasp_lowering_policy = str(post_stop_grasp_lowering_policy or "").strip().lower()
    if post_stop_grasp_lowering_policy not in {"", "none", "side_gap"}:
        raise ValueError("post_stop_grasp_lowering_policy must be empty, none, or side_gap")
    if side_gap_target_gap_px < 0:
        raise ValueError("side_gap_target_gap_px must be non-negative")
    if side_gap_max_lower_steps < 0:
        raise ValueError("side_gap_max_lower_steps must be non-negative")
    if not (0.0 <= side_gap_min_detection_confidence <= 1.0):
        raise ValueError("side_gap_min_detection_confidence must be within 0.0..1.0")
    side_gap_target_detection = str(side_gap_target_detection or "").strip().lower()
    if side_gap_target_detection not in {"", "cv_target_candidate", "blue_sponge_marker"}:
        raise ValueError("side_gap_target_detection must be empty, cv_target_candidate, or blue_sponge_marker")
    parsed_side_gap_target_roi = _parse_side_gap_roi(side_gap_target_roi)
    if side_gap_horizontal_margin_px < 0:
        raise ValueError("side_gap_horizontal_margin_px must be non-negative")
    if side_gap_blue_min_area < 0:
        raise ValueError("side_gap_blue_min_area must be non-negative")
    if side_gap_blue_max_area <= 0 or side_gap_blue_max_area < side_gap_blue_min_area:
        raise ValueError("side_gap_blue_max_area must be >= side_gap_blue_min_area and positive")
    side_gap_gripper_tip_detection = str(side_gap_gripper_tip_detection or "").strip().lower()
    if side_gap_gripper_tip_detection not in {"", "marker_bbox_bottom", "red_marker"}:
        raise ValueError("side_gap_gripper_tip_detection must be empty, marker_bbox_bottom, or red_marker")
    if side_gap_red_marker_min_area < 0:
        raise ValueError("side_gap_red_marker_min_area must be non-negative")
    if side_gap_red_marker_max_area <= 0 or side_gap_red_marker_max_area < side_gap_red_marker_min_area:
        raise ValueError("side_gap_red_marker_max_area must be >= side_gap_red_marker_min_area and positive")
    if side_gap_red_marker_max_above_target_px < 0:
        raise ValueError("side_gap_red_marker_max_above_target_px must be non-negative")
    if side_gap_red_marker_max_below_target_px < 0:
        raise ValueError("side_gap_red_marker_max_below_target_px must be non-negative")
    primitive_catalog_path = Path(leader_primitive_path if primitive_source == "leader_recorded" else primitive_preset_path)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"vlm_primitive_reach_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = log_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    primitive_preset_path = Path(primitive_catalog_path)
    leader_primitive_path = Path(leader_primitive_path)
    resolved_hold_after_stop = (not dry_run) if hold_after_stop is None else bool(hold_after_stop)
    auto_target_profile_enabled = _is_auto_target_profile_name(target_profile_name)
    auto_target_profile_output_path = Path(auto_target_profile_output) if auto_target_profile_output else None
    auto_target_profile_run_path = run_dir / "auto_target_profile.json"
    auto_target_profile_debug_image_path = run_dir / "auto_target_profile_debug.png"
    target_profile = _resolve_target_profile(
        None if auto_target_profile_enabled else target_profile_name,
        config_path=target_profiles_path,
    )
    motion_stack_target_profile = dict(target_profile)
    grounding_bootstrap_target_profile = _build_auto_target_bootstrap_profile(target_name=target_name)
    grounding_target_profile_used = bool(target_grounding_mode == "profile_cv")
    auto_target_profile_result: dict[str, Any] | None = None
    if auto_target_profile_enabled:
        auto_target_profile_result = _finalize_auto_target_profile_result(_generate_auto_target_profile(
            instruction=instruction,
            target_name=target_name,
            capture_dir=run_dir / "captures",
            grounding_log_dir=run_dir / "grounding",
            camera_role=camera_role,
            camera_config=camera_config,
            camera_index=camera_index,
            camera_profile=camera_profile,
            camera_profiles_path=camera_profiles_path,
            geometry_camera=geometry_camera,
            vlm_backend=vlm_backend,
            vlm_config_path=vlm_config_path,
            ollama_endpoint=ollama_endpoint,
            vlm_model=vlm_model,
            auto_target_bootstrap_mode=auto_target_bootstrap_mode,
            auto_target_bootstrap_output=auto_target_bootstrap_output,
            auto_target_candidate_source=auto_target_candidate_source,
            auto_target_detector_mode=auto_target_detector_mode,
            auto_target_vlm_bootstrap=bool(auto_target_vlm_bootstrap),
            auto_target_refine_seed_bbox=bool(auto_target_refine_seed_bbox),
            auto_target_seed_expand_scale=auto_target_seed_expand_scale,
            auto_target_seed_expand_min_px=auto_target_seed_expand_min_px,
            auto_target_object_refine_mode=auto_target_object_refine_mode,
            auto_target_crop_expand_scale=auto_target_crop_expand_scale,
            auto_target_min_width_px=auto_target_min_width_px,
            auto_target_min_height_px=auto_target_min_height_px,
            auto_target_min_area_px=auto_target_min_area_px,
            auto_target_max_area_ratio=auto_target_max_area_ratio,
            auto_target_min_profile_confidence=auto_target_min_profile_confidence,
            auto_target_profile_path=auto_target_profile_run_path,
            auto_target_profile_debug_image_path=auto_target_profile_debug_image_path,
        ))
        if bool(auto_target_profile_result.get("auto_target_profile_usable_for_saving", False)):
            target_profile = _resolve_target_profile(
                "auto",
                config_path=target_profiles_path,
                profile_override=auto_target_profile_result.get("target_profile"),
            )
            if bool(auto_target_profile_save) and auto_target_profile_output_path is not None:
                auto_target_profile_output_path.parent.mkdir(parents=True, exist_ok=True)
                auto_target_profile_output_path.write_text(
                    json.dumps(target_profile, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        elif bool(auto_target_profile_result.get("auto_target_profile_usable_for_motion", False)):
            target_profile = _build_auto_target_bootstrap_profile(target_name=target_name)
        else:
            target_profile = _normalize_target_profile(
                {
                    "profile_name": "auto",
                    "target_label": str(target_name or "target object"),
                },
                resolved_name="auto",
            )
    if not auto_target_profile_enabled:
        target_profile = dict(motion_stack_target_profile)
    motion_stack_target_profile = dict(target_profile)
    resolved_fixed_approach_primitives = _parse_primitive_name_list(fixed_approach_primitives)
    fixed_approach_mode = bool(approach_mode == "fixed_sequence")
    adaptive_approach_mode = bool(not fixed_approach_mode and selection_mode in {"state_machine", "vector_policy"})
    if fixed_approach_mode and not resolved_fixed_approach_primitives:
        raise ValueError("fixed_approach_primitives are required when approach_mode=fixed_sequence")
    if any(_is_forbidden_fixed_approach_primitive(item) for item in resolved_fixed_approach_primitives):
        raise ValueError("lift_after_grasp primitives are not allowed in fixed_approach_primitives")
    resolved_post_stop_grasp_primitives = _parse_primitive_name_list(
        post_stop_grasp_primitives or DEFAULT_POST_STOP_GRASP_PRIMITIVES
    )
    preferred_post_stop_grasp_strategy = "fixed_mechanical_grasp"
    resolved_side_gap_lower_primitives = _parse_primitive_name_list(
        side_gap_lower_primitives or "grasp_lower_stage1_v1,grasp_lower_stage2_v1,grasp_lower_stage3_v1"
    )
    parsed_calibration_primitives = (
        [part.strip() for part in calibration_primitives.split(",") if part.strip()]
        if isinstance(calibration_primitives, str)
        else [str(part).strip() for part in (calibration_primitives or []) if str(part).strip()]
    )
    primitive_vector_map = _load_primitive_vector_map(primitive_vector_map_path)
    pre_primitive_purpose = "calibration" if calibrate_primitive_image_vectors else "approach"
    resolved_pre_primitive, resolved_pre_primitive_source = _resolve_auto_pre_primitive(
        explicit_pre_primitive=pre_primitive,
        auto_pre_primitive=auto_pre_primitive,
        target_profile=motion_stack_target_profile,
        primitive_vector_map=primitive_vector_map,
        purpose=pre_primitive_purpose,
    )
    if not pre_primitive and resolved_pre_primitive:
        pre_primitive = resolved_pre_primitive
    if calibration_mode and not force_primitive:
        raise ValueError("--force-primitive is required when --calibration-mode=true")
    if calibrate_primitive_image_vectors and not parsed_calibration_primitives:
        raise ValueError("calibration_primitives are required when calibrate_primitive_image_vectors=true")
    if calibrate_primitive_image_vectors and not primitive_vector_map_output:
        raise ValueError("primitive_vector_map_output is required when calibrate_primitive_image_vectors=true")
    validation_scope = {name for name in {pre_primitive, force_primitive} if calibration_mode and name}
    if calibrate_primitive_image_vectors:
        validation_scope.update(parsed_calibration_primitives)
        if resolved_pre_primitive:
            validation_scope.add(resolved_pre_primitive)
    preset_payload = load_primitive_motor_presets(primitive_catalog_path, validate_only_primitives=validation_scope)
    calibration_sequence: list[str] = []
    if calibration_mode:
        if pre_primitive:
            calibration_sequence.append(pre_primitive)
        calibration_sequence.extend([force_primitive] * int(force_primitive_repeat) if force_primitive else [])
    if calibration_mode:
        max_steps = max(1, len(calibration_sequence))
    grounding_summary: dict[str, Any] = {
        "phase": "calibration_mode" if calibration_mode else "grounded_dry_run",
        "instruction": instruction,
        "requested_target_name": target_name or "",
        "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
        "target_label": str(target_profile.get("target_label", target_name or "target object")),
        "raw_target_name": target_name or "",
        "normalized_target_name": target_name or "",
        "target_name_match": True,
        "instruction_target_match": True,
        "instruction_target_expected": target_name or "",
        "target_visible": True,
        "confidence": 1.0,
        "target_location": "center",
        "target_grid": {"x": 0.0, "y": 0.0, "x_label": "center", "y_label": "center"},
        "max_steps": max_steps,
        "confidence_threshold": confidence_threshold,
        "steps_evaluated": 1,
        "final_selected_primitive": force_primitive or "",
        "primitive_sequence": calibration_sequence,
        "target_reached_candidate": False,
        "completed": True,
        "dry_run": dry_run,
        "executed": False,
        "preferred_post_stop_grasp_strategy": preferred_post_stop_grasp_strategy,
        "future_mainline_grasp_policies": list(FUTURE_MAINLINE_GRASP_POLICIES),
    }
    grounding_summary_path = run_dir / "grounding" / "summary.json"
    grounding_markdown_path = run_dir / "grounding" / "summary.md"
    if calibration_mode:
        grounding_summary_path.parent.mkdir(parents=True, exist_ok=True)
        grounding_summary_path.write_text(json.dumps(grounding_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        grounding_markdown_path.write_text("# calibration mode\n", encoding="utf-8")
    live_confirmed = bool((not dry_run) and i_understand_this_will_move_robot)
    safety_gate = {"passed": True, "reasons": []}
    execution_block_reason = ""
    if dry_run:
        execution_block_reason = "dry_run"
    elif not i_understand_this_will_move_robot:
        execution_block_reason = "live_confirmation_required"
    pre_primitive_preset = get_primitive_motor_preset(preset_payload, pre_primitive) if pre_primitive else None
    calibration_config = _validate_vector_policy_calibration_config(
        resolved_pre_primitive=resolved_pre_primitive,
        resolved_pre_primitive_source=resolved_pre_primitive_source,
        target_profile_name=str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
        calibration_primitives=parsed_calibration_primitives,
        preset_payload=preset_payload,
        camera_profile=camera_profile,
        geometry_camera=geometry_camera or camera_role,
        target_lock_timing=target_lock_timing,
        vector_map_output_path=primitive_vector_map_output,
    )
    pre_primitive_requested = bool(pre_primitive and not calibration_mode)

    steps: list[dict[str, Any]] = []
    steps_executed = 0
    motion_too_small_count = 0
    target_reached_candidate = False
    motion_warning: str | None = None
    robot = None
    executor = None
    execution_error_type = ""
    execution_error_message = ""
    last_motion_result: dict[str, Any] | None = None
    pre_motion_result: dict[str, Any] | None = None
    main_motion_result: dict[str, Any] | None = None
    absolute_pose_result: dict[str, Any] = {}
    last_state_machine_context: dict[str, Any] | None = None
    executed_primitives: list[str] = []
    repeated_primitive_sequence: list[str] = []
    repeated_primitive_states_before: list[dict[str, Any] | None] = []
    repeated_primitive_states_after: list[dict[str, Any] | None] = []
    force_repeat_counter = 0
    grasp_phase_required = _instruction_requires_grasp_phase(instruction)
    grasp_phase_completed = False
    state_machine_completed = False
    grasp_attempted = False
    static_target_mode = True
    locked_target_state: dict[str, Any] = {
        "locked_target_bbox_xyxy": None,
        "locked_target_center_xy": None,
        "locked_target_source_step": None,
        "locked_target_source_phase": "",
        "locked_target_confidence": None,
        "locked_target_active": False,
    }
    if auto_target_profile_enabled and bool((auto_target_profile_result or {}).get("auto_target_anchor_valid", False)):
        locked_target_state["locked_target_bbox_xyxy"] = (
            (auto_target_profile_result or {}).get("auto_target_seed_bbox_xyxy")
            or (auto_target_profile_result or {}).get("vlm_bootstrap_seed_bbox_xyxy")
        )
        locked_target_state["locked_target_center_xy"] = (auto_target_profile_result or {}).get("auto_target_anchor_center_xy")
        locked_target_state["locked_target_source_step"] = "auto_seed_anchor"
        locked_target_state["locked_target_source_phase"] = "auto_seed_anchor"
        locked_target_state["locked_target_confidence"] = float((auto_target_profile_result or {}).get("auto_profile_confidence", 0.0) or 0.0)
        locked_target_state["locked_target_active"] = bool(
            locked_target_state["locked_target_bbox_xyxy"] and locked_target_state["locked_target_center_xy"]
        )
    marker_tracking_state: dict[str, Any] = {
        "previous_marker_center_xy": None,
        "marker_lost_count": 0,
    }
    lock_source_primitive = pre_primitive or ""
    lock_source_target_state: dict[str, Any] | None = None
    resolved_locked_motors: list[str] = []
    lock_skipped_reason = ""
    primitive_action_table: dict[str, Any] = {}
    preflight_capture_results: dict[str, Any] = {}
    preflight_camera_warnings: list[str] = []
    pre_primitive_target_lock_summary: dict[str, Any] | None = None
    pre_primitive_target_lock_attempted = False
    pre_primitive_target_lock_success = False
    vlm_grid_anchor_result: dict[str, Any] | None = None
    vlm_candidate_anchor_result: dict[str, Any] | None = None
    grounding_dino_anchor_result: dict[str, Any] | None = None
    pending_terminal_stop_step = False
    fixed_approach_results: list[dict[str, Any]] = []
    fixed_approach_success = False
    final_hold_result: dict[str, Any] = {
        "hold_executed": False,
        "hold_state": None,
        "hold_action": {},
        "hold_send_action_count": 0,
        "hold_error": "",
    }
    post_stop_grasp_results: list[dict[str, Any]] = []
    post_stop_grasp_executed = False
    post_stop_grasp_recording_summary: dict[str, Any] | None = None
    side_gap_policy_summary: dict[str, Any] = {
        "side_gap_policy_enabled": False,
        "side_gap_frozen_experimental": True,
        "side_gap_frozen_note": SIDE_GAP_FROZEN_NOTE,
        "side_gap_camera_role": str(side_gap_camera_role or "side"),
        "side_gap_target_gap_px": float(side_gap_target_gap_px),
        "side_gap_max_lower_steps": int(side_gap_max_lower_steps),
        "side_gap_steps": [],
        "side_gap_before_px": None,
        "side_gap_after_px": None,
        "side_gap_selected_lower_primitive": "",
        "side_gap_stop_reason": "",
        "side_gap_close_executed": False,
        "side_gap_close_on_success": bool(side_gap_close_on_success),
        "side_gap_gripper_tip_detection": side_gap_gripper_tip_detection,
        "side_target_detection": side_gap_target_detection,
        "side_gap_target_roi": parsed_side_gap_target_roi,
        "side_gap_blue_min_area": float(side_gap_blue_min_area),
        "side_gap_blue_max_area": float(side_gap_blue_max_area),
        "side_gap_red_marker_min_area": float(side_gap_red_marker_min_area),
        "side_gap_red_marker_max_area": float(side_gap_red_marker_max_area),
        "side_gap_red_marker_max_above_target_px": float(side_gap_red_marker_max_above_target_px),
        "side_gap_red_marker_max_below_target_px": float(side_gap_red_marker_max_below_target_px),
        "side_gap_debug_image_paths": [],
    }
    resolved_camera_profile = str(camera_profile or "")
    resolved_geometry_camera = str(geometry_camera or camera_role)
    enabled_camera_roles: list[str] = [camera_role]
    resolved_profile_payload = _resolve_camera_profile_payload(
        camera_profile=camera_profile,
        camera_profiles_path=camera_profiles_path,
        camera_role=camera_role,
        camera_index=camera_index,
        geometry_camera=geometry_camera,
    )
    resolved_camera_profile = str(resolved_profile_payload.get("camera_profile", resolved_camera_profile))
    resolved_geometry_camera = str(resolved_profile_payload.get("geometry_camera", resolved_geometry_camera))
    enabled_camera_roles = list(resolved_profile_payload.get("enabled_camera_roles", enabled_camera_roles))
    resolved_top_cfg = dict(resolved_profile_payload.get("cameras", {}).get("top") or {})
    resolved_config_debug = {
        "resolved_camera_profile": resolved_camera_profile,
        "resolved_geometry_camera": resolved_geometry_camera,
        "resolved_enabled_camera_roles": enabled_camera_roles,
        "resolved_top_internal_role": str(resolved_top_cfg.get("internal_role", "top" if "top" in resolved_profile_payload.get("cameras", {}) else "")),
        "resolved_top_remote_role": str(resolved_top_cfg.get("remote_role") or resolved_top_cfg.get("camera_name") or ""),
        "resolved_top_server_address": str(resolved_top_cfg.get("server_address") or ""),
        "resolved_top_port": resolved_top_cfg.get("port"),
        "resolved_target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
        "resolved_target_grounding_mode": target_grounding_mode,
        "resolved_target_search_roi": (
            parsed_target_search_roi
            if parsed_target_search_roi is not None
            else (list(DEFAULT_VLM_CANDIDATE_ANCHOR_TARGET_SEARCH_ROI) if target_grounding_mode == "vlm_candidate_anchor" else None)
        ),
        "resolved_excluded_regions": parsed_excluded_regions,
        "resolved_vlm_candidate_anchor_image_mode": vlm_candidate_anchor_image_mode,
        "resolved_grounding_dino_model_id": str(grounding_dino_model_id or ""),
        "resolved_grounding_dino_device": resolve_grounding_dino_device(grounding_dino_device),
        "resolved_grounding_dino_labels": str(grounding_dino_labels or f"{target_name or 'target object'}."),
        "auto_target_profile_enabled": bool(auto_target_profile_enabled),
        "auto_target_profile_path": str((auto_target_profile_result or {}).get("auto_target_profile_path", "")),
        "resolved_pre_primitive": resolved_pre_primitive or "",
        "resolved_pre_primitive_source": resolved_pre_primitive_source,
    }
    print(json.dumps(resolved_config_debug, ensure_ascii=False, indent=2))
    target_profile_override = (
        target_profile
        if auto_target_profile_enabled and bool((auto_target_profile_result or {}).get("auto_target_profile_usable_for_motion", False))
        else None
    )
    if target_grounding_mode in {"vlm_grid_anchor", "vlm_coarse_to_fine_anchor", "vlm_candidate_anchor", "grounding_dino_anchor"}:
        target_profile_override = grounding_bootstrap_target_profile if auto_target_profile_enabled else None

    if auto_target_profile_enabled and not bool((auto_target_profile_result or {}).get("auto_target_profile_usable_for_motion", False)):
        summary_path = run_dir / "summary.json"
        markdown_path = run_dir / "summary.md"
        blocked_summary = {
            "phase": "vlm_primitive_reach",
            "instruction": instruction,
            "target_profile_name": "auto",
            "resolved_target_profile_name": str(target_profile.get("profile_name", "auto")),
            "auto_target_profile_enabled": True,
            "auto_target_profile_path": (auto_target_profile_result or {}).get("auto_target_profile_path"),
            "auto_profile_debug_image_path": (auto_target_profile_result or {}).get("auto_profile_debug_image_path"),
            "auto_candidate_debug_image_path": (auto_target_profile_result or {}).get("auto_candidate_debug_image_path"),
            "auto_target_profile_save": bool(auto_target_profile_save),
            "auto_target_profile_output": str(auto_target_profile_output_path or ""),
            "auto_target_bootstrap_mode": auto_target_bootstrap_mode,
            "auto_target_detector_mode": auto_target_detector_mode,
            "auto_target_vlm_bootstrap": bool(auto_target_vlm_bootstrap),
            "auto_target_profile_generation_success": False,
            "auto_target_profile_generation_failed": (auto_target_profile_result or {}).get("auto_target_profile_generation_failed"),
            "auto_target_profile_generation_error": str((auto_target_profile_result or {}).get("error", "")),
            "auto_profile_reject_reasons": list((auto_target_profile_result or {}).get("auto_profile_reject_reasons", [])),
            "selected_detector_mode": (auto_target_profile_result or {}).get("selected_detector_mode"),
            "auto_profile_confidence": float((auto_target_profile_result or {}).get("auto_profile_confidence", 0.0) or 0.0),
            "vlm_bootstrap_selected_candidate_id": (auto_target_profile_result or {}).get("vlm_bootstrap_selected_candidate_id"),
            "vlm_bootstrap_bbox_xyxy": (auto_target_profile_result or {}).get("vlm_bootstrap_bbox_xyxy"),
            "vlm_bootstrap_raw_response": (auto_target_profile_result or {}).get("vlm_bootstrap_raw_response", ""),
            "vlm_bootstrap_parse_error": (auto_target_profile_result or {}).get("vlm_bootstrap_parse_error", ""),
            "vlm_bootstrap_candidate_ids_available": list((auto_target_profile_result or {}).get("vlm_bootstrap_candidate_ids_available", [])),
            "auto_candidate_ids": list((auto_target_profile_result or {}).get("auto_candidate_ids", [])),
            "auto_candidate_bboxes": list((auto_target_profile_result or {}).get("auto_candidate_bboxes", [])),
            "camera_warnings": list((auto_target_profile_result or {}).get("camera_warnings", [])),
            "top_frame_path": ((auto_target_profile_result or {}).get("capture_summary", {}) or {}).get("top_frame_path", ""),
            "top_frame_available": ((auto_target_profile_result or {}).get("capture_summary", {}) or {}).get("top_frame_available", False),
            "vlm_candidate_image_path": ((auto_target_profile_result or {}).get("visual_inputs", {}) or {}).get("vlm_candidate_image_path", ""),
            "detection_debug_image_path": ((auto_target_profile_result or {}).get("visual_inputs", {}) or {}).get("detection_debug_image_path", ""),
            "completed": True,
            "dry_run": bool(dry_run),
            "executed": False,
            "execution_block_reason": "auto_target_profile_generation_failed",
            "loop_break_reason": "auto_target_profile_generation_failed",
            "run_dir": str(run_dir),
            "summary_path": str(summary_path),
            "markdown_path": str(markdown_path),
        }
        summary_path.write_text(json.dumps(blocked_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path.write_text("# auto target profile generation failed\n", encoding="utf-8")
        return blocked_summary, summary_path, markdown_path

    if target_grounding_mode in {"vlm_grid_anchor", "vlm_coarse_to_fine_anchor", "vlm_candidate_anchor", "grounding_dino_anchor"}:
        if target_grounding_mode == "vlm_grid_anchor":
            vlm_grid_anchor_result = _run_vlm_grid_anchor_grounding(
                instruction=instruction,
                target_name=target_name,
                capture_dir=run_dir / "captures",
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                vlm_backend=vlm_backend,
                vlm_config_path=vlm_config_path,
                ollama_endpoint=ollama_endpoint,
                vlm_model=vlm_model,
                rows=vlm_grid_anchor_rows,
                cols=vlm_grid_anchor_cols,
                min_confidence=vlm_grid_anchor_min_confidence,
                label_style=vlm_grid_label_style,
            )
        elif target_grounding_mode == "vlm_coarse_to_fine_anchor":
            vlm_grid_anchor_result = _run_vlm_coarse_to_fine_anchor_grounding(
                instruction=instruction,
                target_name=target_name,
                capture_dir=run_dir / "captures",
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                vlm_backend=vlm_backend,
                vlm_config_path=vlm_config_path,
                ollama_endpoint=ollama_endpoint,
                vlm_model=vlm_model,
                coarse_rows=vlm_coarse_grid_rows,
                coarse_cols=vlm_coarse_grid_cols,
                fine_rows=vlm_fine_grid_rows,
                fine_cols=vlm_fine_grid_cols,
                fine_expand_scale=vlm_fine_grid_expand_scale,
                coarse_min_confidence=vlm_coarse_anchor_min_confidence,
                fine_min_confidence=vlm_fine_anchor_min_confidence,
                label_style=vlm_grid_label_style,
            )
        elif target_grounding_mode == "grounding_dino_anchor":
            grounding_dino_anchor_result = _run_grounding_dino_anchor_grounding(
                instruction=instruction,
                target_name=target_name,
                capture_dir=run_dir / "captures",
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                target_search_roi=parsed_target_search_roi,
                model_id=grounding_dino_model_id,
                box_threshold=grounding_dino_box_threshold,
                text_threshold=grounding_dino_text_threshold,
                device=grounding_dino_device,
                max_area_ratio=grounding_dino_max_area_ratio,
                min_area_ratio=grounding_dino_min_area_ratio,
                edge_margin_px=grounding_dino_edge_margin_px,
                max_detections=grounding_dino_max_detections,
                labels=grounding_dino_labels,
            )
        else:
            vlm_candidate_anchor_result = _run_vlm_candidate_anchor_grounding(
                instruction=instruction,
                target_name=target_name,
                capture_dir=run_dir / "captures",
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                vlm_backend=vlm_backend,
                vlm_config_path=vlm_config_path,
                ollama_endpoint=ollama_endpoint,
                vlm_model=vlm_model,
                target_search_roi=parsed_target_search_roi,
                excluded_regions=parsed_excluded_regions,
                min_confidence=vlm_candidate_anchor_min_confidence,
                image_mode=vlm_candidate_anchor_image_mode,
                max_candidates=vlm_candidate_anchor_max_candidates,
            )
        grounding_result = (
            grounding_dino_anchor_result
            if target_grounding_mode == "grounding_dino_anchor"
            else (vlm_candidate_anchor_result if target_grounding_mode == "vlm_candidate_anchor" else vlm_grid_anchor_result)
        )
        anchor_center = (
            (grounding_result or {}).get("locked_target_center_xy")
            or (grounding_result or {}).get("vlm_grid_anchor_center_xy")
        )
        anchor_bbox = (
            (grounding_result or {}).get("locked_target_bbox_xyxy")
            or (grounding_result or {}).get("vlm_grid_anchor_bbox_xyxy")
        )
        anchor_confidence = (
            (grounding_result or {}).get("grounding_dino_selected_score")
            or 0.0
        ) or (
            (grounding_result or {}).get("vlm_candidate_anchor_confidence")
            or (grounding_result or {}).get("vlm_fine_anchor_confidence")
            or (grounding_result or {}).get("vlm_grid_anchor_confidence", 0.0)
            or 0.0
        )
        grounding_valid = bool(anchor_center) and not str((grounding_result or {}).get("target_grounding_failed") or "").strip()
        if grounding_valid:
            locked_target_state["locked_target_bbox_xyxy"] = anchor_bbox
            locked_target_state["locked_target_center_xy"] = anchor_center
            locked_target_state["locked_target_source_step"] = target_grounding_mode
            locked_target_state["locked_target_source_phase"] = target_grounding_mode
            locked_target_state["locked_target_confidence"] = float(anchor_confidence)
            locked_target_state["locked_target_active"] = bool(locked_target_state["locked_target_center_xy"])
            pre_primitive_target_lock_attempted = True
            pre_primitive_target_lock_success = bool(locked_target_state["locked_target_active"])
            pre_primitive_target_lock_summary = {
                "locked_target_bbox_xyxy": locked_target_state["locked_target_bbox_xyxy"],
                "locked_target_center_xy": locked_target_state["locked_target_center_xy"],
                "locked_target_source_phase": target_grounding_mode,
                "locked_target_source_step": target_grounding_mode,
            }
        else:
            summary_path = run_dir / "summary.json"
            markdown_path = run_dir / "summary.md"
            blocked_summary = {
                "phase": "vlm_primitive_reach",
                "instruction": instruction,
                "target_name": target_name or "",
                "target_grounding_mode": target_grounding_mode,
                "grounding_target_profile_used": bool(grounding_target_profile_used),
                "grounding_target_profile_name": (
                    str(target_profile.get("profile_name", "")) if grounding_target_profile_used else ""
                ),
                "motion_target_profile_name": str(motion_stack_target_profile.get("profile_name", "")),
                "motion_target_profile_used": bool(motion_stack_target_profile.get("profile_name")),
                "pre_primitive_name": pre_primitive or "",
                "pre_primitive_source": resolved_pre_primitive_source,
                "primitive_source": primitive_source,
                "primitive_vector_map_path": str(primitive_vector_map_path or ""),
                "target_profile_name": str(target_profile.get("profile_name", "")),
                "target_profile_used": bool(grounding_target_profile_used),
                "target_profile_mode": (
                    "candidate_anchor_only"
                    if target_grounding_mode == "vlm_candidate_anchor"
                    else ("grounding_dino_anchor_only" if target_grounding_mode == "grounding_dino_anchor" else "grid_anchor_only")
                ),
                "vlm_grid_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_cell"),
                "vlm_grid_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_confidence"),
                "vlm_grid_anchor_reason": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_reason", ""),
                "vlm_grid_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_center_xy"),
                "vlm_grid_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_debug_image_path"),
                "vlm_grid_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_raw_response", ""),
                "vlm_grid_anchor_parse_error": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_parse_error", ""),
                "vlm_coarse_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_cell"),
                "vlm_coarse_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_confidence"),
                "vlm_coarse_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_center_xy"),
                "vlm_coarse_anchor_cell_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_cell_bbox_xyxy"),
                "vlm_coarse_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_debug_image_path"),
                "vlm_coarse_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_raw_response", ""),
                "vlm_fine_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_cell"),
                "vlm_fine_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_confidence"),
                "vlm_fine_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_center_xy"),
                "vlm_fine_anchor_crop_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_crop_bbox_xyxy"),
                "vlm_fine_anchor_context_crop_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_context_crop_bbox_xyxy"),
                "vlm_fine_anchor_grid_roi_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_grid_roi_bbox_xyxy"),
                "vlm_fine_anchor_inside_coarse_cell": bool((vlm_grid_anchor_result or {}).get("vlm_fine_anchor_inside_coarse_cell", False)),
                "vlm_fine_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_debug_image_path"),
                "vlm_fine_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_raw_response", ""),
                **_grounding_dino_summary_fields(grounding_dino_anchor_result),
                "target_grounding_failed": (grounding_result or {}).get("target_grounding_failed"),
                "target_search_roi": (
                    (grounding_dino_anchor_result or {}).get("target_search_roi")
                    or
                    (vlm_candidate_anchor_result or {}).get("target_search_roi")
                    or parsed_target_search_roi
                    or (list(DEFAULT_VLM_CANDIDATE_ANCHOR_TARGET_SEARCH_ROI) if target_grounding_mode == "vlm_candidate_anchor" else None)
                ),
                "excluded_regions": (vlm_candidate_anchor_result or {}).get("excluded_regions", parsed_excluded_regions),
                "candidate_anchor_debug_image_path": (vlm_candidate_anchor_result or {}).get("candidate_anchor_debug_image_path"),
                "full_scene_candidate_image_path": (vlm_candidate_anchor_result or {}).get("full_scene_candidate_image_path"),
                "candidate_crop_contact_sheet_path": (vlm_candidate_anchor_result or {}).get("candidate_crop_contact_sheet_path"),
                "candidate_ids": list((vlm_candidate_anchor_result or {}).get("candidate_ids", [])),
                "candidate_bboxes": list((vlm_candidate_anchor_result or {}).get("candidate_bboxes", [])),
                "candidate_centers": list((vlm_candidate_anchor_result or {}).get("candidate_centers", [])),
                "candidate_features": list((vlm_candidate_anchor_result or {}).get("candidate_features", [])),
                "candidate_color_candidates": list((vlm_candidate_anchor_result or {}).get("candidate_color_candidates", [])),
                "candidate_merge_info": list((vlm_candidate_anchor_result or {}).get("candidate_merge_info", [])),
                "candidate_count_total": int((vlm_candidate_anchor_result or {}).get("candidate_count_total", 0) or 0),
                "candidate_count_sent_to_vlm": int((vlm_candidate_anchor_result or {}).get("candidate_count_sent_to_vlm", 0) or 0),
                "candidate_ids_sent_to_vlm": list((vlm_candidate_anchor_result or {}).get("candidate_ids_sent_to_vlm", [])),
                "vlm_prompt_token_estimate": int((vlm_candidate_anchor_result or {}).get("vlm_prompt_token_estimate", 0) or 0),
                "vlm_candidate_anchor_raw_response": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_raw_response", ""),
                "vlm_candidate_anchor_parse_error": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_parse_error", ""),
                "vlm_candidate_anchor_image_paths_requested": list((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_paths_requested", [])),
                "vlm_candidate_anchor_image_paths_used": list((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_paths_used", [])),
                "vlm_candidate_anchor_image_file_sizes": dict((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_file_sizes", {})),
                "vlm_candidate_anchor_prompt_text_path": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_prompt_text_path"),
                "vlm_candidate_anchor_error": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_error", ""),
                "selected_candidate_id": (vlm_candidate_anchor_result or {}).get("selected_candidate_id"),
                "selected_candidate_confidence": (vlm_candidate_anchor_result or {}).get("selected_candidate_confidence"),
                "selected_candidate_target_match": (vlm_candidate_anchor_result or {}).get("selected_candidate_target_match"),
                "selected_candidate_center_xy": (vlm_candidate_anchor_result or {}).get("selected_candidate_center_xy"),
                "selected_candidate_bbox_xyxy": (vlm_candidate_anchor_result or {}).get("selected_candidate_bbox_xyxy"),
                "locked_target_center_xy": None,
                "locked_target_source": target_grounding_mode,
                "top_frame_path": (((grounding_result or {}).get("capture_summary", {}) or {}).get("top_frame_path", "")),
                "top_frame_available": bool((((grounding_result or {}).get("capture_summary", {}) or {}).get("top_frame_available", False))),
                "completed": True,
                "dry_run": bool(dry_run),
                "executed": False,
                "execution_block_reason": "target_grounding_failed",
                "loop_break_reason": "target_grounding_failed",
                "run_dir": str(run_dir),
                "summary_path": str(summary_path),
                "markdown_path": str(markdown_path),
            }
            summary_path.write_text(json.dumps(blocked_summary, ensure_ascii=False, indent=2), encoding="utf-8")
            markdown_path.write_text(f"# {target_grounding_mode} grounding failed\n", encoding="utf-8")
            return blocked_summary, summary_path, markdown_path

    if validate_calibration_config:
        summary_path = run_dir / "summary.json"
        markdown_path = run_dir / "summary.md"
        validation_summary = {
            "phase": "vector_policy_calibration_validation",
            "selection_mode": selection_mode,
            "instruction": instruction,
            "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
            "auto_pre_primitive": bool(auto_pre_primitive),
            "resolved_pre_primitive": resolved_pre_primitive or "",
            "resolved_pre_primitive_source": resolved_pre_primitive_source,
            "calibration_return_to_pre_primitive": bool(calibration_return_to_pre_primitive),
            **calibration_config,
            "camera_profile": str(camera_profile or ""),
            "geometry_camera": str(geometry_camera or camera_role),
            "target_lock_timing": target_lock_timing,
            "vector_map_output_path": str(primitive_vector_map_output or ""),
            "run_dir": str(run_dir),
            "completed": True,
            "dry_run": True,
            "executed": False,
        }
        summary_path.write_text(json.dumps(validation_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown_path.write_text("# vector policy calibration validation\n", encoding="utf-8")
        return validation_summary, summary_path, markdown_path

    try:
        if not calibration_mode and adaptive_approach_mode:
            preflight_capture_results, preflight_camera_warnings = _capture_multiview_frames(
                instruction=instruction,
                capture_dir=run_dir / "captures",
                base_scene_name="preflight",
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                append_role_original_suffix=False,
            )
            resolved_camera_profile = str(preflight_capture_results.get("camera_profile", resolved_camera_profile))
            resolved_geometry_camera = str(preflight_capture_results.get("geometry_camera", resolved_geometry_camera))
            enabled_camera_roles = list(preflight_capture_results.get("enabled_camera_roles", enabled_camera_roles))

        if calibrate_primitive_image_vectors and not calibration_config.get("calibration_config_valid", False):
            summary_path = run_dir / "summary.json"
            markdown_path = run_dir / "summary.md"
            blocked_summary = {
                "phase": "primitive_image_vector_calibration",
                "selection_mode": "vector_policy",
                "instruction": instruction,
                "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
                "auto_pre_primitive": bool(auto_pre_primitive),
                "resolved_pre_primitive": resolved_pre_primitive or "",
                "resolved_pre_primitive_source": resolved_pre_primitive_source,
                "calibration_return_to_pre_primitive": bool(calibration_return_to_pre_primitive),
                **calibration_config,
                "camera_profile": str(camera_profile or ""),
                "geometry_camera": str(geometry_camera or camera_role),
                "target_lock_timing": target_lock_timing,
                "vector_map_output_path": str(primitive_vector_map_output or ""),
                "run_dir": str(run_dir),
                "completed": True,
                "dry_run": bool(dry_run),
                "executed": False,
            }
            summary_path.write_text(json.dumps(blocked_summary, ensure_ascii=False, indent=2), encoding="utf-8")
            markdown_path.write_text("# primitive image vector calibration blocked\n", encoding="utf-8")
            return blocked_summary, summary_path, markdown_path

        if live_confirmed and not dry_run:
            executor = LeRobotSOARMExecutor(
                enable_robot=True,
                speed="low",
                robot_port=robot_port,
                robot_id=robot_id,
                robot_type=robot_type,
                connect_robot=True,
                max_relative_target=max_relative_target,
                skip_motor_check=skip_motor_check,
                calibration_dir=calibration_dir,
                calibrate_on_connect=calibrate_on_connect,
            )
            robot = executor.ensure_connected()

        if calibrate_primitive_image_vectors:
            return _run_vector_policy_calibration(
                instruction=instruction,
                target_name=target_name,
                max_steps=max_steps,
                confidence_threshold=confidence_threshold,
                run_dir=run_dir,
                preset_payload=preset_payload,
                resolved_pre_primitive=str(resolved_pre_primitive or ""),
                resolved_pre_primitive_source=resolved_pre_primitive_source,
                pre_primitive_preset=dict(pre_primitive_preset or {}),
                calibration_primitives=list(calibration_config.get("calibration_primitives_filtered", [])),
                calibration_config=calibration_config,
                calibration_return_to_pre_primitive=calibration_return_to_pre_primitive,
                primitive_vector_map_output=primitive_vector_map_output,
                robot=robot,
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                vlm_selection_frequency=vlm_selection_frequency,
                force_reobserve=force_reobserve,
                marker_lost_reacquire_steps=marker_lost_reacquire_steps,
                marker_jump_threshold_px=marker_jump_threshold_px,
                tracking_confidence_threshold=tracking_confidence_threshold,
                vlm_backend=vlm_backend,
                vlm_config_path=vlm_config_path,
                ollama_endpoint=ollama_endpoint,
                vlm_model=vlm_model,
                scene_observer_image_mode=scene_observer_image_mode,
                target_profile_name=target_profile_name,
                target_profiles_path=target_profiles_path,
                target_profile_override=target_profile_override,
                pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
                gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
                absolute_pose_duration_s=absolute_pose_duration_s,
                absolute_pose_hold_s=absolute_pose_hold_s,
                absolute_pose_control_hz=absolute_pose_control_hz,
                absolute_pose_tolerance=absolute_pose_tolerance,
                absolute_pose_send_mode=absolute_pose_send_mode,
                absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                relative_delta_duration_s=relative_delta_duration_s,
                relative_delta_control_hz=relative_delta_control_hz,
            )

        if (
            not calibration_mode
            and adaptive_approach_mode
            and target_lock_timing == "before_pre_primitive"
            and target_grounding_mode not in {"vlm_grid_anchor", "vlm_coarse_to_fine_anchor"}
        ):
            pre_primitive_target_lock_attempted = True
            pre_primitive_target_lock_summary, _, _ = _run_pre_primitive_target_lock(
                instruction=instruction,
                target_name=target_name,
                max_steps=max_steps,
                confidence_threshold=confidence_threshold,
                run_dir=run_dir,
                camera_role=camera_role,
                camera_config=camera_config,
                camera_index=camera_index,
                camera_profile=camera_profile,
                camera_profiles_path=camera_profiles_path,
                geometry_camera=geometry_camera,
                vlm_selection_frequency=vlm_selection_frequency,
                locked_target_state=locked_target_state,
                marker_tracking_state=marker_tracking_state,
                force_reobserve=force_reobserve,
                marker_lost_reacquire_steps=marker_lost_reacquire_steps,
                marker_jump_threshold_px=marker_jump_threshold_px,
                tracking_confidence_threshold=tracking_confidence_threshold,
                vlm_backend=vlm_backend,
                vlm_config_path=vlm_config_path,
                ollama_endpoint=ollama_endpoint,
                vlm_model=vlm_model,
                scene_observer_image_mode=scene_observer_image_mode,
                target_profile_name=target_profile_name,
                target_profiles_path=target_profiles_path,
                target_profile_override=target_profile_override,
                pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
                gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
            )
            locked_target_state = _update_locked_target_state(
                grounding_summary=pre_primitive_target_lock_summary,
                locked_target_state=locked_target_state,
                step_index=0,
                static_target=static_target_mode,
            )
            if locked_target_state.get("locked_target_active", False):
                locked_target_state["locked_target_source_phase"] = "before_pre_primitive"
                locked_target_state["locked_target_source_step"] = "pre_primitive_lock"
                pre_primitive_target_lock_success = True

        if pre_primitive_requested and live_confirmed and robot is not None:
            pre_preset = pre_primitive_preset
            if pre_preset is None:
                raise ValueError(f"Pre-primitive {pre_primitive} not found in primitive preset JSON")
            if not bool(pre_preset.get("enabled", False)):
                raise ValueError(f"Pre-primitive {pre_primitive} is disabled")
            pre_motion_result = execute_primitive_preset_motion(
                robot,
                pre_primitive,
                pre_preset,
                absolute_pose_duration_s=absolute_pose_duration_s,
                absolute_pose_hold_s=absolute_pose_hold_s,
                absolute_pose_control_hz=absolute_pose_control_hz,
                absolute_pose_tolerance=absolute_pose_tolerance,
                absolute_pose_send_mode=absolute_pose_send_mode,
                absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                relative_delta_duration_s=relative_delta_duration_s,
                relative_delta_control_hz=relative_delta_control_hz,
                lock_source_target_state=None,
                locked_motors=None,
                lock_skipped_reason="",
            )
            pre_motion_result["step_role"] = "pre_primitive"
            lock_source_target_state = pre_motion_result.get("target_state")

        if not calibration_mode:
            if adaptive_approach_mode:
                grounding_summary, grounding_summary_path, grounding_markdown_path = _load_live_grounding_summary(
                    **_build_live_grounding_kwargs(
                        instruction=instruction,
                        target_name=target_name,
                        max_steps=max_steps,
                        confidence_threshold=confidence_threshold,
                        grounding_log_dir=run_dir / "grounding",
                        capture_dir=run_dir / "captures",
                        step_index=0,
                        camera_role=camera_role,
                        camera_config=camera_config,
                        camera_index=camera_index,
                        camera_profile=camera_profile,
                        camera_profiles_path=camera_profiles_path,
                        geometry_camera=geometry_camera,
                        vlm_selection_frequency=vlm_selection_frequency,
                        locked_target_state=locked_target_state,
                        marker_tracking_state=marker_tracking_state,
                        force_reobserve=force_reobserve,
                        marker_lost_reacquire_steps=marker_lost_reacquire_steps,
                        marker_jump_threshold_px=marker_jump_threshold_px,
                        tracking_confidence_threshold=tracking_confidence_threshold,
                        vlm_backend=vlm_backend,
                        vlm_config_path=vlm_config_path,
                        ollama_endpoint=ollama_endpoint,
                        vlm_model=vlm_model,
                        scene_observer_image_mode=scene_observer_image_mode,
                        target_profile_name=target_profile_name,
                        target_profiles_path=target_profiles_path,
                        target_profile_override=target_profile_override,
                        pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
                        gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
                        locked_target_source_phase=str(locked_target_state.get("locked_target_source_phase", "") or ""),
                    )
                )
                marker_tracking_state["previous_marker_center_xy"] = grounding_summary.get("selected_gripper_marker_center_xy")
                marker_tracking_state["marker_lost_count"] = int(grounding_summary.get("marker_lost_count", 0) or 0)
                resolved_camera_profile = str(grounding_summary.get("camera_profile", resolved_camera_profile))
                resolved_geometry_camera = str(grounding_summary.get("geometry_camera", resolved_geometry_camera))
                enabled_camera_roles = list(grounding_summary.get("enabled_camera_roles", enabled_camera_roles))
                locked_target_state = _update_locked_target_state(
                    grounding_summary=grounding_summary,
                    locked_target_state=locked_target_state,
                    step_index=0,
                    static_target=static_target_mode,
                )
                geometry_guidance = _apply_locked_target_geometry_guidance(
                    grounding_summary=grounding_summary,
                    locked_target_state=locked_target_state,
                    image_width=int(grounding_summary.get("image_width", 0) or 320),
                    image_height=int(grounding_summary.get("image_height", 0) or 240),
                    static_target=static_target_mode,
                )
                grounding_summary.update(geometry_guidance)
                _augment_grounding_summary_with_grasp_target_metrics(grounding_summary)
                grounding_summary["target_lock_timing"] = target_lock_timing
                grounding_summary["pre_primitive_target_lock_attempted"] = pre_primitive_target_lock_attempted
                grounding_summary["pre_primitive_target_lock_success"] = pre_primitive_target_lock_success
                grounding_summary["pre_primitive_locked_target_bbox_xyxy"] = (
                    (pre_primitive_target_lock_summary or {}).get("locked_target_bbox_xyxy")
                    or locked_target_state.get("locked_target_bbox_xyxy")
                    if pre_primitive_target_lock_success
                    else None
                )
                grounding_summary["pre_primitive_locked_target_center_xy"] = (
                    (pre_primitive_target_lock_summary or {}).get("locked_target_center_xy")
                    or locked_target_state.get("locked_target_center_xy")
                    if pre_primitive_target_lock_success
                    else None
                )
                _sync_locked_target_fields_to_scene_observer(
                    grounding_summary.get("scene_observer_path"),
                    grounding_summary,
                )
                _annotate_selected_geometry_debug_image(
                    debug_image_path=grounding_summary.get("detection_debug_image_path", ""),
                    selected_pen_center_xy=grounding_summary.get("selected_pen_center_xy"),
                    selected_pen_bbox_xyxy=grounding_summary.get("selected_pen_bbox_xyxy"),
                    selected_gripper_marker_center_xy=grounding_summary.get("selected_gripper_marker_center_xy"),
                    expanded_selected_pen_bbox_xyxy=grounding_summary.get("expanded_selected_pen_bbox_xyxy"),
                    expanded_locked_target_bbox_xyxy=grounding_summary.get("expanded_locked_target_bbox_xyxy"),
                    locked_target_center_xy=grounding_summary.get("locked_target_center_xy"),
                    locked_target_bbox_xyxy=grounding_summary.get("locked_target_bbox_xyxy"),
                    grasp_target_bbox_xyxy=grounding_summary.get("grasp_target_box"),
                    grasp_base_center_xy=grounding_summary.get("grasp_base_center"),
                    image_center_px=grounding_summary.get("image_center_px"),
                    grasp_target_center_xy=grounding_summary.get("grasp_target_center"),
                    radial_grasp_target_correction_direction=grounding_summary.get("radial_grasp_target_correction_direction", ""),
                    selected_geometry_action=grounding_summary.get("selected_geometry_action", ""),
                    pregrasp_dx_px=grounding_summary.get("pregrasp_dx_px"),
                    pregrasp_dy_px=grounding_summary.get("pregrasp_dy_px"),
                    stop_dx_threshold_px=grounding_summary.get("stop_dx_threshold_px"),
                    stop_dy_threshold_px=grounding_summary.get("stop_dy_threshold_px"),
                    stop_reason=grounding_summary.get("stop_reason", ""),
                    inside_expanded_bbox=bool(grounding_summary.get("inside_expanded_bbox", False)),
                    center_stop_condition_met=bool(grounding_summary.get("center_stop_condition_met", False)),
                    marker_passed_target_y=bool(grounding_summary.get("marker_passed_target_y", False)),
                )
                grounding_summary_path.write_text(json.dumps(grounding_summary, ensure_ascii=False, indent=2), encoding="utf-8")
            elif not fixed_approach_mode:
                grounding_summary, grounding_summary_path, grounding_markdown_path = _load_grounding_summary(
                    instruction=instruction,
                    target_name=target_name,
                    max_steps=max_steps,
                    confidence_threshold=confidence_threshold,
                    grounding_log_dir=run_dir / "grounding",
                )
            else:
                grounding_summary.update(
                    {
                        "phase": "fixed_approach",
                        "grounding_phase": "fixed_approach",
                        "grounding_dry_run": bool(dry_run),
                        "target_profile_name": str(target_profile.get("profile_name", DEFAULT_TARGET_PROFILE_NAME)),
                        "target_label": str(target_profile.get("target_label", target_name or "target object")),
                        "camera_profile": resolved_camera_profile,
                        "geometry_camera": resolved_geometry_camera,
                        "enabled_camera_roles": enabled_camera_roles,
                        "capture_path": "",
                        "original_image_path": "",
                        "detection_debug_image_path": "",
                        "vlm_candidate_image_path": "",
                        "target_visible": True,
                        "confidence": 1.0,
                        "confidence_threshold": confidence_threshold,
                    }
                )
        if grounding_summary.get("grounding_error"):
            execution_block_reason = str(grounding_summary.get("grounding_error"))

        safety_gate = _evaluate_safety_gate(grounding_summary)
        if fixed_approach_mode:
            safety_gate = {
                "passed": True,
                "reasons": [],
                "target_name": safety_gate.get("target_name", ""),
                "target_profile_name": safety_gate.get("target_profile_name", ""),
                "target_candidate_valid": safety_gate.get("target_candidate_valid", False),
                "locked_target_active": safety_gate.get("locked_target_active", False),
                "marker_available": safety_gate.get("marker_available", False),
                "unknown_target_bypassed_by_profile": safety_gate.get("unknown_target_bypassed_by_profile", False),
                "instruction_target_mismatch_bypassed_by_profile": safety_gate.get(
                    "instruction_target_mismatch_bypassed_by_profile", False
                ),
                "target_identity_source": safety_gate.get("target_identity_source", "unknown"),
            }
        if safety_gate.get("target_name") and grounding_summary.get("normalized_target_name") in {"", "unknown"}:
            grounding_summary["normalized_target_name"] = safety_gate["target_name"]
        grounding_summary["target_identity_source"] = safety_gate.get("target_identity_source", "unknown")
        if calibration_mode:
            safety_gate = {
                "passed": True,
                "reasons": [],
                "target_name": safety_gate.get("target_name", ""),
                "target_profile_name": safety_gate.get("target_profile_name", ""),
                "target_candidate_valid": safety_gate.get("target_candidate_valid", False),
                "locked_target_active": safety_gate.get("locked_target_active", False),
                "unknown_target_bypassed_by_profile": safety_gate.get("unknown_target_bypassed_by_profile", False),
                "instruction_target_mismatch_bypassed_by_profile": safety_gate.get(
                    "instruction_target_mismatch_bypassed_by_profile", False
                ),
                "target_identity_source": safety_gate.get("target_identity_source", "unknown"),
            }
        elif not safety_gate["passed"]:
            if "marker_missing" in safety_gate.get("reasons", []):
                execution_block_reason = "marker_missing"
            else:
                execution_block_reason = "safety_gate_blocked" if not execution_block_reason else execution_block_reason

        if calibration_mode:
            planned_sequence = list(calibration_sequence)
        elif fixed_approach_mode:
            planned_sequence = list(resolved_fixed_approach_primitives)
        elif selection_mode == "state_machine":
            state_machine_context = _select_state_machine_step(
                grounding_summary,
                executed_primitives,
                preset_payload,
                invert_horizontal_primitives=invert_horizontal_primitives,
            )
            planned_sequence = [state_machine_context["selected_primitive"]]
        elif selection_mode == "vector_policy":
            state_machine_context = _select_vector_policy_step(
                grounding_summary,
                preset_payload,
                primitive_vector_map=primitive_vector_map,
                min_improvement_px=vector_policy_min_improvement_px,
                stop_distance_px=vector_policy_stop_distance_px,
            )
            planned_sequence = [state_machine_context["selected_primitive"]]
        else:
            planned_sequence = list(grounding_summary.get("primitive_sequence") or [])
            if not planned_sequence:
                selected_primitive = grounding_summary.get("final_selected_primitive") or grounding_summary.get("selected_primitive")
                if isinstance(selected_primitive, str) and selected_primitive:
                    planned_sequence = [selected_primitive]
        planned_sequence = [primitive for primitive in planned_sequence if isinstance(primitive, str) and primitive]
        if not fixed_approach_mode:
            planned_sequence = planned_sequence[:max_steps]

        primitive_action_table = {}
        if selection_mode != "state_machine" or fixed_approach_mode:
            primitive_action_table = {
                primitive: {
                    "primitive_preset_path": str(primitive_preset_path),
                    "primitive_source": primitive_source,
                    "preset_enabled": bool((preset := get_primitive_motor_preset(preset_payload, primitive)) and preset.get("enabled", False)),
                    "repeat": preset["repeat"] if (preset := get_primitive_motor_preset(preset_payload, primitive)) else None,
                    "settle_s": preset["settle_s"] if (preset := get_primitive_motor_preset(preset_payload, primitive)) else None,
                    "deltas": preset["deltas"] if (preset := get_primitive_motor_preset(preset_payload, primitive)) else [],
                }
                for primitive in planned_sequence
            }
        resolved_locked_motors, lock_skipped_reason = _resolve_pre_primitive_lock_motors(
            pre_primitive=pre_primitive if pre_primitive_requested or calibration_mode else None,
            main_primitive=force_primitive if calibration_mode else (planned_sequence[-1] if planned_sequence else None),
            lock_pre_primitive_motors=lock_pre_primitive_motors,
        )
        if not lock_source_target_state and pre_primitive_preset is not None:
            lock_source_target_state = pre_primitive_preset.get("target_state")

        for step_index, primitive in enumerate(planned_sequence):
            preset = get_primitive_motor_preset(preset_payload, primitive)
            preset_enabled = bool(preset and preset.get("enabled", False))
            preset_found = preset is not None
            filtered_preset = None
            motor_filter = {
                "enabled": False,
                "filter_name": "",
                "allowed_motors": [],
                "excluded_motors": [],
                "deltas_before_filter": [],
                "deltas_after_filter": [],
            }
            if preset is not None:
                filtered_preset, motor_filter = _build_filtered_primitive_preset(primitive=primitive, preset=preset)
            execution_mode = _primitive_execution_mode(primitive)
            if primitive not in primitive_action_table:
                primitive_action_table[primitive] = {
                    "primitive_preset_path": str(primitive_preset_path),
                    "primitive_source": primitive_source,
                    "preset_enabled": preset_enabled,
                    "repeat": preset["repeat"] if preset else None,
                    "settle_s": preset["settle_s"] if preset else None,
                    "deltas": preset["deltas"] if preset else [],
                }
            primitive_role = "pre_primitive" if calibration_mode and pre_primitive and primitive == pre_primitive else "main_primitive"
            force_repeat_index = 0
            if calibration_mode and force_primitive and primitive == force_primitive and primitive_role == "main_primitive":
                force_repeat_index = force_repeat_counter + 1
            state_machine_context = None
            if adaptive_approach_mode:
                state_machine_context = _select_state_machine_step(
                    grounding_summary,
                    executed_primitives,
                    preset_payload,
                    invert_horizontal_primitives=invert_horizontal_primitives,
                )
                if selection_mode == "vector_policy":
                    state_machine_context = _select_vector_policy_step(
                        grounding_summary,
                        preset_payload,
                        primitive_vector_map=primitive_vector_map,
                        min_improvement_px=vector_policy_min_improvement_px,
                        stop_distance_px=vector_policy_stop_distance_px,
                    )
                last_state_machine_context = state_machine_context
            step_record: dict[str, Any] = {
                "step": step_index,
                "instruction": instruction,
                "calibration_mode": calibration_mode,
                "forced_primitive": force_primitive if calibration_mode else "",
                "force_primitive_repeat": int(force_primitive_repeat) if calibration_mode and force_primitive else 1,
                "force_primitive_repeat_index": force_repeat_index,
                "pre_primitive": pre_primitive or "",
                "primitive_role": primitive_role,
                "primitive_source": primitive_source,
                "raw_target_name": grounding_summary.get("raw_target_name"),
                "requested_target_name": grounding_summary.get("requested_target_name", target_name or ""),
                "normalized_target_name": grounding_summary.get("normalized_target_name"),
                "target_visible": bool(grounding_summary.get("target_visible", False)),
                "confidence": float(grounding_summary.get("confidence", 0.0) or 0.0),
                "instruction_target_match": grounding_summary.get("instruction_target_match"),
                "target_location": grounding_summary.get("target_location"),
                "target_grid": grounding_summary.get("target_grid"),
                "wrist_motor_block_visible": bool(grounding_summary.get("wrist_motor_block_visible", False)),
                "wrist_motor_block_confidence": float(grounding_summary.get("wrist_motor_block_confidence", 0.0) or 0.0),
                "wrist_motor_relative_position": grounding_summary.get("wrist_motor_relative_position", "unknown"),
                "wrist_motor_distance_band": grounding_summary.get("wrist_motor_distance_band", "unknown"),
                "pregrasp_ready": bool(grounding_summary.get("pregrasp_ready", False)),
                "stop_recommended": bool(grounding_summary.get("stop_recommended", False)),
                "reobserve_recommended": bool(grounding_summary.get("reobserve_recommended", False)),
                "risk": grounding_summary.get("risk", "unknown"),
                "wrist_motor_reason": grounding_summary.get("wrist_motor_reason", ""),
                "wrist_motor_over_target_band": bool(
                    grounding_summary.get("wrist_motor_over_target_band", False)
                ),
                "wrist_motor_centered_on_target_band": bool(
                    grounding_summary.get("wrist_motor_centered_on_target_band", False)
                ),
                "wrist_motor_before_target_band": bool(
                    grounding_summary.get("wrist_motor_before_target_band", False)
                ),
                "wrist_motor_past_target_band": bool(
                    grounding_summary.get("wrist_motor_past_target_band", False)
                ),
                "target_band_occluded_by_robot": grounding_summary.get(
                    "target_band_occluded_by_robot", "unknown"
                ),
                "gripper_tip_relation_to_target_band": grounding_summary.get(
                    "gripper_tip_relation_to_target_band", "unknown"
                ),
                "pregrasp_ready_rule_candidate": bool(
                    grounding_summary.get("pregrasp_ready_rule_candidate", False)
                ),
                "pregrasp_rule_reason": grounding_summary.get("pregrasp_rule_reason", ""),
                "grounding_phase": grounding_summary.get("grounding_phase", grounding_summary.get("phase", "")),
                "grounding_dry_run": grounding_summary.get("grounding_dry_run", grounding_summary.get("dry_run")),
                "scene_observer_image_mode": grounding_summary.get("scene_observer_image_mode", "original"),
                "original_image_path": grounding_summary.get("original_image_path", grounding_summary.get("capture_path", "")),
                "detection_debug_image_path": grounding_summary.get("detection_debug_image_path", ""),
                "annotated_image_path": grounding_summary.get("annotated_image_path", ""),
                "vlm_candidate_image_path": grounding_summary.get("vlm_candidate_image_path", ""),
                "relation_crop_path": grounding_summary.get("relation_crop_path", ""),
                "image_path": grounding_summary.get("image_path", ""),
                "capture_path": grounding_summary.get("capture_path", grounding_summary.get("image_path", "")),
                "camera_index": grounding_summary.get("camera_index"),
                "cv_pen_seed_candidates": grounding_summary.get(
                    "cv_pen_seed_candidates", grounding_summary.get("cv_pen_candidates", [])
                ),
                "cv_pen_candidates": grounding_summary.get("cv_pen_candidates", []),
                "cv_target_candidates": grounding_summary.get(
                    "cv_target_candidates", grounding_summary.get("cv_pen_candidates", [])
                ),
                "cv_gripper_marker_candidates": grounding_summary.get("cv_gripper_marker_candidates", []),
                "num_pen_blue_mask_pixels": grounding_summary.get("num_pen_blue_mask_pixels", 0),
                "num_pen_contours_raw": grounding_summary.get("num_pen_contours_raw", 0),
                "rejected_pen_candidates": grounding_summary.get("rejected_pen_candidates", []),
                "num_marker_mask_pixels": grounding_summary.get("num_marker_mask_pixels", 0),
                "num_marker_contours_raw": grounding_summary.get("num_marker_contours_raw", 0),
                "num_marker_candidates_before_size_filter": grounding_summary.get(
                    "num_marker_candidates_before_size_filter", 0
                ),
                "num_marker_candidates_before_roi": grounding_summary.get("num_marker_candidates_before_roi", 0),
                "num_marker_candidates_after_roi": grounding_summary.get("num_marker_candidates_after_roi", 0),
                "rejected_gripper_marker_candidates": grounding_summary.get(
                    "rejected_gripper_marker_candidates", []
                ),
                "num_pen_blue_mask_pixels": grounding_summary.get("num_pen_blue_mask_pixels", 0),
                "num_pen_contours_raw": grounding_summary.get("num_pen_contours_raw", 0),
                "rejected_pen_candidates": grounding_summary.get("rejected_pen_candidates", []),
                "num_marker_mask_pixels": grounding_summary.get("num_marker_mask_pixels", 0),
                "num_marker_contours_raw": grounding_summary.get("num_marker_contours_raw", 0),
                "num_marker_candidates_before_size_filter": grounding_summary.get(
                    "num_marker_candidates_before_size_filter", 0
                ),
                "num_marker_candidates_before_roi": grounding_summary.get("num_marker_candidates_before_roi", 0),
                "num_marker_candidates_after_roi": grounding_summary.get("num_marker_candidates_after_roi", 0),
                "rejected_gripper_marker_candidates": grounding_summary.get(
                    "rejected_gripper_marker_candidates", []
                ),
                "vlm_selected_pen_seed_candidate_id": grounding_summary.get("vlm_selected_pen_seed_candidate_id"),
                "vlm_selected_target_candidate_id": grounding_summary.get("vlm_selected_target_candidate_id"),
                "vlm_selected_pen_candidate_id": grounding_summary.get("vlm_selected_pen_candidate_id"),
                "vlm_selected_gripper_marker_candidate_id": grounding_summary.get("vlm_selected_gripper_marker_candidate_id"),
                "vlm_candidate_selection_confidence": grounding_summary.get("vlm_candidate_selection_confidence", 0.0),
                "vlm_candidate_selection_reason": grounding_summary.get("vlm_candidate_selection_reason", ""),
                "vlm_target_candidate_confidence": grounding_summary.get("vlm_target_candidate_confidence", 0.0),
                "vlm_target_candidate_reason": grounding_summary.get("vlm_target_candidate_reason", ""),
                "vlm_pen_candidate_confidence": grounding_summary.get("vlm_pen_candidate_confidence", 0.0),
                "vlm_pen_candidate_reason": grounding_summary.get("vlm_pen_candidate_reason", ""),
                "vlm_gripper_marker_candidate_confidence": grounding_summary.get(
                    "vlm_gripper_marker_candidate_confidence", 0.0
                ),
                "vlm_gripper_marker_candidate_reason": grounding_summary.get(
                    "vlm_gripper_marker_candidate_reason", ""
                ),
                "target_candidate_valid": grounding_summary.get("target_candidate_valid", False),
                "pen_candidate_valid": grounding_summary.get("pen_candidate_valid", False),
                "gripper_marker_candidate_valid": grounding_summary.get("gripper_marker_candidate_valid", False),
                "selected_target_center_xy": grounding_summary.get("selected_target_center_xy"),
                "selected_target_bbox_xyxy": grounding_summary.get("selected_target_bbox_xyxy"),
                "selected_pen_seed_center_xy": grounding_summary.get("selected_pen_seed_center_xy"),
                "selected_pen_center_xy": grounding_summary.get("selected_pen_center_xy"),
                "selected_pen_bbox_xyxy": grounding_summary.get("selected_pen_bbox_xyxy"),
                "selected_gripper_marker_center_xy": grounding_summary.get("selected_gripper_marker_center_xy"),
                "selected_gripper_marker_bbox_xyxy": grounding_summary.get("selected_gripper_marker_bbox_xyxy"),
                "selected_marker_distance_px": grounding_summary.get("selected_marker_distance_px"),
                "target_candidate_visible_cv": bool(grounding_summary.get("target_candidate_visible_cv", False)),
                "target_candidate_center_xy": grounding_summary.get("target_candidate_center_xy"),
                "target_candidate_bbox_xyxy": grounding_summary.get("target_candidate_bbox_xyxy"),
                "target_candidate_angle_deg": grounding_summary.get("target_candidate_angle_deg"),
                "target_candidate_detection_reason": grounding_summary.get("target_candidate_detection_reason", ""),
                "pen_visible_cv": bool(grounding_summary.get("pen_visible_cv", False)),
                "pen_center_xy": grounding_summary.get("pen_center_xy"),
                "pen_bbox_xyxy": grounding_summary.get("pen_bbox_xyxy"),
                "pen_angle_deg": grounding_summary.get("pen_angle_deg"),
                "estimated_pen_bbox_xyxy": grounding_summary.get("estimated_pen_bbox_xyxy"),
                "estimated_pen_center_xy": grounding_summary.get("estimated_pen_center_xy"),
                "estimated_pen_axis_angle_deg": grounding_summary.get("estimated_pen_axis_angle_deg"),
                "estimated_pen_length_px": grounding_summary.get("estimated_pen_length_px"),
                "pen_extent_estimation_reason": grounding_summary.get("pen_extent_estimation_reason", ""),
                "pen_detection_reason": grounding_summary.get("pen_detection_reason", ""),
                "gripper_marker_visible_cv": bool(grounding_summary.get("gripper_marker_visible_cv", False)),
                "gripper_marker_visible": bool(grounding_summary.get("gripper_marker_visible", False)),
                "gripper_marker_center_xy": grounding_summary.get("gripper_marker_center_xy"),
                "gripper_marker_bbox_xyxy": grounding_summary.get("gripper_marker_bbox_xyxy"),
                "gripper_marker_detection_reason": grounding_summary.get("gripper_marker_detection_reason", ""),
                "pen_gripper_distance_px": grounding_summary.get("pen_gripper_distance_px"),
                "gripper_marker_relative_to_pen": grounding_summary.get("gripper_marker_relative_to_pen", "unknown"),
                "pregrasp_geometry_candidate": bool(
                    grounding_summary.get("pregrasp_geometry_candidate", False)
                ),
                "pregrasp_geometry_reason": grounding_summary.get("pregrasp_geometry_reason", ""),
                "pregrasp_dx_px": grounding_summary.get("pregrasp_dx_px"),
                "pregrasp_dy_px": grounding_summary.get("pregrasp_dy_px"),
                "x_align_threshold_px": grounding_summary.get(
                    "x_align_threshold_px", DEFAULT_PREGRASP_X_ALIGN_THRESHOLD_PX
                ),
                "y_align_threshold_px": grounding_summary.get(
                    "y_align_threshold_px", DEFAULT_PREGRASP_Y_ALIGN_THRESHOLD_PX
                ),
                "pregrasp_overlap_margin_x_px": grounding_summary.get(
                    "pregrasp_overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX
                ),
                "pregrasp_overlap_margin_y_px": grounding_summary.get(
                    "pregrasp_overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX
                ),
                "stop_dx_threshold_px": grounding_summary.get("stop_dx_threshold_px", DEFAULT_STOP_DX_THRESHOLD_PX),
                "stop_dy_threshold_px": grounding_summary.get("stop_dy_threshold_px", DEFAULT_STOP_DY_THRESHOLD_PX),
                "selected_geometry_action": grounding_summary.get("selected_geometry_action", ""),
                "geometry_action": grounding_summary.get(
                    "geometry_action", grounding_summary.get("selected_geometry_action", "")
                ),
                "dx_before_action": grounding_summary.get("pregrasp_dx_px"),
                "dy_before_action": grounding_summary.get("pregrasp_dy_px"),
                "dx_after_action": None,
                "dy_after_action": None,
                "horizontal_error_reduced": None,
                "executed_primitive_name": primitive,
                "invert_horizontal_primitives": bool(invert_horizontal_primitives),
                "requested_geometry_action": (state_machine_context or {}).get("requested_geometry_action", ""),
                "effective_geometry_action": (state_machine_context or {}).get("effective_geometry_action", ""),
                "horizontal_primitive_expected_image_direction": _expected_horizontal_image_direction_for_primitive(
                    primitive,
                    invert_horizontal_primitives=invert_horizontal_primitives,
                ),
                "state_machine_stop_reason": grounding_summary.get("state_machine_stop_reason", ""),
                "stop_reason": grounding_summary.get(
                    "stop_reason", grounding_summary.get("state_machine_stop_reason", "")
                ),
                "expanded_selected_pen_bbox_xyxy": grounding_summary.get("expanded_selected_pen_bbox_xyxy"),
                "expanded_locked_target_bbox_xyxy": grounding_summary.get("expanded_locked_target_bbox_xyxy"),
                "gripper_marker_center_inside_expanded_pen_bbox": bool(
                    grounding_summary.get("gripper_marker_center_inside_expanded_pen_bbox", False)
                ),
                "inside_expanded_bbox": bool(grounding_summary.get("inside_expanded_bbox", False)),
                "center_stop_condition_met": bool(grounding_summary.get("center_stop_condition_met", False)),
                "marker_passed_target_y": bool(grounding_summary.get("marker_passed_target_y", False)),
                "target_profile_name": grounding_summary.get("target_profile_name", DEFAULT_TARGET_PROFILE_NAME),
                "target_label": grounding_summary.get("target_label", target_name or "target object"),
                "locked_target_bbox_xyxy": grounding_summary.get("locked_target_bbox_xyxy"),
                "locked_target_center_xy": grounding_summary.get("locked_target_center_xy"),
                "target_box": grounding_summary.get("target_box"),
                "locked_target_box": grounding_summary.get("locked_target_box"),
                "target_bbox_shrink_for_grasp": grounding_summary.get("target_bbox_shrink_for_grasp"),
                "grasp_target_box": grounding_summary.get("grasp_target_box"),
                "grasp_base_center": grounding_summary.get("grasp_base_center"),
                "locked_target_source_step": grounding_summary.get("locked_target_source_step"),
                "locked_target_confidence": grounding_summary.get("locked_target_confidence"),
                "locked_target_active": bool(grounding_summary.get("locked_target_active", False)),
                "image_center_px": grounding_summary.get("image_center_px"),
                "target_center": grounding_summary.get("target_center"),
                "target_image_radius_px": grounding_summary.get("target_image_radius_px"),
                "radial_grasp_target_correction_enabled": bool(
                    grounding_summary.get("radial_grasp_target_correction_enabled", False)
                ),
                "radial_grasp_target_correction_direction": grounding_summary.get(
                    "radial_grasp_target_correction_direction",
                    "toward_image_center",
                ),
                "radial_grasp_target_offset_px": grounding_summary.get("radial_grasp_target_offset_px"),
                "grasp_target_center": grounding_summary.get("grasp_target_center"),
                "distance_to_target_center_px": grounding_summary.get("distance_to_target_center_px"),
                "distance_to_grasp_target_px": grounding_summary.get("distance_to_grasp_target_px"),
                "geometry_uses_locked_target": bool(grounding_summary.get("geometry_uses_locked_target", False)),
                "current_pen_visible_but_locked_target_used": bool(
                    grounding_summary.get("current_pen_visible_but_locked_target_used", False)
                ),
                "target_temporarily_occluded": bool(grounding_summary.get("target_temporarily_occluded", False)),
                "vlm_selection_frequency": grounding_summary.get(
                    "vlm_selection_frequency", DEFAULT_VLM_SELECTION_FREQUENCY
                ),
                "vlm_called_this_step": bool(grounding_summary.get("vlm_called_this_step", False)),
                "vlm_call_reason": grounding_summary.get("vlm_call_reason", ""),
                "target_selection_source": grounding_summary.get("target_selection_source", ""),
                "marker_selection_source": grounding_summary.get("marker_selection_source", ""),
                "previous_marker_center_xy": grounding_summary.get("previous_marker_center_xy"),
                "marker_tracking_distance_px": grounding_summary.get("marker_tracking_distance_px"),
                "marker_tracking_confidence": grounding_summary.get("marker_tracking_confidence", 0.0),
                "marker_lost_count": grounding_summary.get("marker_lost_count", 0),
                "marker_reacquire_requested": bool(grounding_summary.get("marker_reacquire_requested", False)),
                "grounding_error": grounding_summary.get("grounding_error", ""),
                "selected_primitive": primitive,
                "primitive_preset_path": str(primitive_preset_path),
                "leader_primitive_path": str(leader_primitive_path),
                "primitive_source": primitive_source,
                "primitive_preset_version": str(preset_payload.get("version", "")),
                "execution_mode": execution_mode,
                "preset_enabled": preset_enabled,
                "primitive_enabled": preset_enabled,
                "preset_found": preset_found,
                "primitive_loaded": preset_found,
                "preset": preset or None,
                "motor_filter": motor_filter,
                "safety_gate": dict(safety_gate),
                "execution": {
                    "primitive": primitive,
                    "source": primitive_source,
                    "executed": False,
                    "dry_run": dry_run,
                    "live_confirmed": live_confirmed,
                    "status": "skipped",
                    "reason": execution_block_reason or "",
                    "repeat": preset["repeat"] if preset else None,
                    "settle_s": preset["settle_s"] if preset else None,
                    "absolute_pose_duration_s": float(absolute_pose_duration_s) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_hold_s": float(absolute_pose_hold_s) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_control_hz": float(absolute_pose_control_hz) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_tolerance": float(absolute_pose_tolerance) if absolute_pose_tolerance is not None and execution_mode == "absolute_pose" else None,
                    "absolute_pose_send_mode": str(absolute_pose_send_mode) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_wait_until_reached": bool(absolute_pose_wait_until_reached) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_reached": bool(absolute_pose_result.get("absolute_pose_reached")) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_reach_wait_s": float(absolute_pose_result.get("absolute_pose_reach_wait_s", 0.0)) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_reach_tolerance": float(absolute_pose_reach_tolerance) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_max_wait_s": float(absolute_pose_max_wait_s) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_abs_error_after_wait": absolute_pose_result.get("absolute_pose_abs_error_after_wait") if execution_mode == "absolute_pose" else None,
                    "absolute_pose_direct_sent": bool(absolute_pose_result.get("absolute_pose_direct_sent")) if execution_mode == "absolute_pose" else None,
                    "absolute_pose_duration_ignored": bool(absolute_pose_result.get("absolute_pose_duration_ignored")) if execution_mode == "absolute_pose" else None,
                    "relative_delta_duration_s": float(relative_delta_duration_s) if execution_mode == "relative_delta" else None,
                    "relative_delta_control_hz": float(relative_delta_control_hz) if execution_mode == "relative_delta" else None,
                },
                "motion_observation": {
                    "state_before": None,
                    "state_after": None,
                    "state_keys": [],
                    "state_delta_l2": None,
                    "state_delta_abs_max": None,
                    "motion_too_small": None,
                    "motion_observable_candidate": None,
                    "motion_observable_note": "",
                },
                "target_reached_candidate": primitive == "centered_candidate",
                "grasp_attempted": False,
                "selection_mode": selection_mode,
                "state_classification": (state_machine_context or {}).get("state_classification", {}),
                "state_machine_phase": (state_machine_context or {}).get("state_machine_phase", ""),
                "state_machine_selected_primitive": (state_machine_context or {}).get("selected_primitive", ""),
                "state_machine_reason": (state_machine_context or {}).get("state_machine_reason", ""),
                "vector_policy_current_error_xy": (state_machine_context or {}).get("vector_policy_current_error_xy"),
                "vector_policy_current_distance_px": (state_machine_context or {}).get("vector_policy_current_distance_px"),
                "vector_policy_candidates": (state_machine_context or {}).get("vector_policy_candidates", []),
                "vector_policy_selected_primitive": (state_machine_context or {}).get("vector_policy_selected_primitive", ""),
                "vector_policy_best_predicted_distance_px": (state_machine_context or {}).get("vector_policy_best_predicted_distance_px"),
                "vector_policy_improvement_px": (state_machine_context or {}).get("vector_policy_improvement_px"),
                "vector_policy_stop_reason": (state_machine_context or {}).get("vector_policy_stop_reason", ""),
                "vector_policy_target_center_xy": (state_machine_context or {}).get("vector_policy_target_center_xy"),
                "target_grounding_mode": target_grounding_mode,
                "target_profile_used": bool(target_grounding_mode == "profile_cv"),
                "target_profile_mode": (
                    "profile_cv"
                    if target_grounding_mode == "profile_cv"
                    else (
                        "candidate_anchor_only"
                        if target_grounding_mode == "vlm_candidate_anchor"
                        else ("grounding_dino_anchor_only" if target_grounding_mode == "grounding_dino_anchor" else "grid_anchor_only")
                    )
                ),
                "vlm_grid_anchor_valid": bool((vlm_grid_anchor_result or {}).get("vlm_grid_anchor_valid", False)),
                "vlm_grid_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_cell"),
                "vlm_grid_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_confidence"),
                "vlm_grid_anchor_reason": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_reason", ""),
                "vlm_grid_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_center_xy"),
                "vlm_grid_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_debug_image_path"),
                "vlm_grid_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_raw_response", ""),
                "vlm_grid_anchor_parse_error": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_parse_error", ""),
                "vlm_coarse_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_cell"),
                "vlm_coarse_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_confidence"),
                "vlm_coarse_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_center_xy"),
                "vlm_coarse_anchor_cell_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_cell_bbox_xyxy"),
                "vlm_coarse_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_debug_image_path"),
                "vlm_coarse_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_raw_response", ""),
                "vlm_fine_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_cell"),
                "vlm_fine_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_confidence"),
                "vlm_fine_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_center_xy"),
                "vlm_fine_anchor_crop_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_crop_bbox_xyxy"),
                "vlm_fine_anchor_context_crop_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_context_crop_bbox_xyxy"),
                "vlm_fine_anchor_grid_roi_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_grid_roi_bbox_xyxy"),
                "vlm_fine_anchor_inside_coarse_cell": bool((vlm_grid_anchor_result or {}).get("vlm_fine_anchor_inside_coarse_cell", False)),
                "vlm_fine_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_debug_image_path"),
                "vlm_fine_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_raw_response", ""),
                **_grounding_dino_summary_fields(grounding_dino_anchor_result),
                "target_grounding_failed": (
                    (vlm_candidate_anchor_result or {}).get("target_grounding_failed")
                    if target_grounding_mode == "vlm_candidate_anchor"
                    else (
                        (grounding_dino_anchor_result or {}).get("target_grounding_failed")
                        if target_grounding_mode == "grounding_dino_anchor"
                        else (vlm_grid_anchor_result or {}).get("target_grounding_failed")
                    )
                ),
                "target_search_roi": (
                    (grounding_dino_anchor_result or {}).get("target_search_roi")
                    or
                    (vlm_candidate_anchor_result or {}).get("target_search_roi")
                    or parsed_target_search_roi
                    or (list(DEFAULT_VLM_CANDIDATE_ANCHOR_TARGET_SEARCH_ROI) if target_grounding_mode == "vlm_candidate_anchor" else None)
                ),
                "excluded_regions": (vlm_candidate_anchor_result or {}).get("excluded_regions", parsed_excluded_regions),
                "candidate_anchor_debug_image_path": (vlm_candidate_anchor_result or {}).get("candidate_anchor_debug_image_path"),
                "full_scene_candidate_image_path": (vlm_candidate_anchor_result or {}).get("full_scene_candidate_image_path"),
                "candidate_crop_contact_sheet_path": (vlm_candidate_anchor_result or {}).get("candidate_crop_contact_sheet_path"),
                "candidate_ids": list((vlm_candidate_anchor_result or {}).get("candidate_ids", [])),
                "candidate_bboxes": list((vlm_candidate_anchor_result or {}).get("candidate_bboxes", [])),
                "candidate_centers": list((vlm_candidate_anchor_result or {}).get("candidate_centers", [])),
                "candidate_features": list((vlm_candidate_anchor_result or {}).get("candidate_features", [])),
                "candidate_color_candidates": list((vlm_candidate_anchor_result or {}).get("candidate_color_candidates", [])),
                "candidate_merge_info": list((vlm_candidate_anchor_result or {}).get("candidate_merge_info", [])),
                "candidate_count_total": int((vlm_candidate_anchor_result or {}).get("candidate_count_total", 0) or 0),
                "candidate_count_sent_to_vlm": int((vlm_candidate_anchor_result or {}).get("candidate_count_sent_to_vlm", 0) or 0),
                "candidate_ids_sent_to_vlm": list((vlm_candidate_anchor_result or {}).get("candidate_ids_sent_to_vlm", [])),
                "vlm_prompt_token_estimate": int((vlm_candidate_anchor_result or {}).get("vlm_prompt_token_estimate", 0) or 0),
                "vlm_candidate_anchor_raw_response": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_raw_response", ""),
                "vlm_candidate_anchor_parse_error": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_parse_error", ""),
                "vlm_candidate_anchor_image_paths_requested": list((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_paths_requested", [])),
                "vlm_candidate_anchor_image_paths_used": list((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_paths_used", [])),
                "vlm_candidate_anchor_image_file_sizes": dict((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_file_sizes", {})),
                "vlm_candidate_anchor_prompt_text_path": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_prompt_text_path"),
                "vlm_candidate_anchor_error": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_error", ""),
                "selected_candidate_id": (vlm_candidate_anchor_result or {}).get("selected_candidate_id"),
                "selected_candidate_confidence": (vlm_candidate_anchor_result or {}).get("selected_candidate_confidence"),
                "selected_candidate_target_match": (vlm_candidate_anchor_result or {}).get("selected_candidate_target_match"),
                "selected_candidate_center_xy": (vlm_candidate_anchor_result or {}).get("selected_candidate_center_xy"),
                "selected_candidate_bbox_xyxy": (vlm_candidate_anchor_result or {}).get("selected_candidate_bbox_xyxy"),
                "auto_target_profile_enabled": bool(auto_target_profile_enabled),
                "auto_target_profile_path": (auto_target_profile_result or {}).get("auto_target_profile_path"),
                "auto_target_bootstrap_mode": str((auto_target_profile_result or {}).get("auto_target_bootstrap_mode", auto_target_bootstrap_mode)),
                "auto_target_bootstrap_output": str((auto_target_profile_result or {}).get("auto_target_bootstrap_output", auto_target_bootstrap_output)),
                "auto_candidate_source": (auto_target_profile_result or {}).get("auto_candidate_source", auto_target_candidate_source),
                "auto_target_anchor_valid": bool((auto_target_profile_result or {}).get("auto_target_anchor_valid", False)),
                "auto_target_anchor_center_xy": (auto_target_profile_result or {}).get("auto_target_anchor_center_xy"),
                "auto_target_seed_bbox_xyxy": (auto_target_profile_result or {}).get("auto_target_seed_bbox_xyxy"),
                "auto_target_object_bbox_xyxy": (auto_target_profile_result or {}).get("auto_target_object_bbox_xyxy"),
                "auto_target_profile_usable_for_motion": bool((auto_target_profile_result or {}).get("auto_target_profile_usable_for_motion", False)),
                "auto_target_profile_usable_for_saving": bool((auto_target_profile_result or {}).get("auto_target_profile_usable_for_saving", False)),
                "vlm_bootstrap_selected_candidate_id": (auto_target_profile_result or {}).get("vlm_bootstrap_selected_candidate_id"),
                "vlm_bootstrap_bbox_xyxy": (auto_target_profile_result or {}).get("vlm_bootstrap_bbox_xyxy"),
                "auto_target_expanded_bbox_xyxy": (auto_target_profile_result or {}).get("auto_target_expanded_bbox_xyxy"),
                "vlm_bootstrap_attributes": (auto_target_profile_result or {}).get("vlm_bootstrap_attributes"),
                "vlm_bootstrap_raw_response": (auto_target_profile_result or {}).get("vlm_bootstrap_raw_response", ""),
                "vlm_bootstrap_parse_error": (auto_target_profile_result or {}).get("vlm_bootstrap_parse_error", ""),
                "vlm_bootstrap_candidate_ids_available": list((auto_target_profile_result or {}).get("vlm_bootstrap_candidate_ids_available", [])),
                "auto_candidate_ids": list((auto_target_profile_result or {}).get("auto_candidate_ids", [])),
                "auto_candidate_bboxes": list((auto_target_profile_result or {}).get("auto_candidate_bboxes", [])),
                "auto_candidate_scores": list((auto_target_profile_result or {}).get("auto_candidate_scores", [])),
                "selected_detector_mode": str((auto_target_profile_result or {}).get("selected_detector_mode", "")),
                "auto_hsv_ranges": (auto_target_profile_result or {}).get("auto_hsv_ranges"),
                "auto_area_range_px": (auto_target_profile_result or {}).get("auto_area_range_px"),
                "auto_aspect_ratio_range": (auto_target_profile_result or {}).get("auto_aspect_ratio_range"),
                "auto_profile_confidence": (auto_target_profile_result or {}).get("auto_profile_confidence"),
                "auto_profile_quality_checks": (auto_target_profile_result or {}).get("auto_profile_quality_checks"),
                "auto_profile_reject_reasons": list((auto_target_profile_result or {}).get("auto_profile_reject_reasons", [])),
                "auto_color_consistency": (auto_target_profile_result or {}).get("auto_color_consistency"),
                "auto_bbox_size_score": (auto_target_profile_result or {}).get("auto_bbox_size_score"),
                "auto_color_separation_score": (auto_target_profile_result or {}).get("auto_color_separation_score"),
                "auto_target_profile_generation_failed": (auto_target_profile_result or {}).get("auto_target_profile_generation_failed"),
                "auto_candidate_debug_image_path": (auto_target_profile_result or {}).get("auto_candidate_debug_image_path"),
                "auto_profile_debug_image_path": (auto_target_profile_result or {}).get("auto_profile_debug_image_path"),
            }

            if primitive == "centered_candidate" and selection_mode != "state_machine":
                step_record["execution"]["status"] = "centered_candidate"
                target_reached_candidate = True
                step_record["grasp_attempted"] = grasp_attempted
                steps.append(step_record)
                if grasp_phase_required:
                    next_grasp_primitive = _next_grasp_followup_primitive(executed_primitives)
                    if next_grasp_primitive and next_grasp_primitive not in planned_sequence[step_index + 1 :]:
                        planned_sequence.append(next_grasp_primitive)
                    continue
                break

            if adaptive_approach_mode and primitive in STOP_LIKE_PRIMITIVES:
                state_machine_completed = True

            if primitive in STOP_LIKE_PRIMITIVES:
                pending_terminal_stop_step = False
                target_reached_candidate = True
                execution_block_reason = "stopped"
                step_record["target_reached_candidate"] = True
                step_record["ready_for_grasp"] = True
                step_record["execution"]["status"] = "stopped"
                step_record["execution"]["reason"] = (state_machine_context or {}).get(
                    "vector_policy_stop_reason",
                    grounding_summary.get("stop_reason", ""),
                )
                steps.append(step_record)
                break

            if not preset_found:
                step_record["execution"]["status"] = "preset_missing"
                steps.append(step_record)
                break

            if not preset_enabled:
                step_record["execution"]["status"] = "preset_disabled"
                steps.append(step_record)
                break

            if _is_reach_primitive(primitive) and not motor_filter["deltas_after_filter"]:
                step_record["execution"]["status"] = "no_allowed_motors_after_filter"
                step_record["execution"]["reason"] = "no_allowed_motors_after_filter"
                step_record["execution"]["executed"] = False
                steps.append(step_record)
                break

            if not live_confirmed or dry_run:
                step_record["execution"]["status"] = "dry_run_not_executed"
                steps.append(step_record)
                if adaptive_approach_mode and not calibration_mode and step_index + 1 < max_steps:
                    per_step_grounding_kwargs = _build_live_grounding_kwargs(
                        instruction=instruction,
                        target_name=target_name,
                        max_steps=max_steps,
                        confidence_threshold=confidence_threshold,
                        grounding_log_dir=run_dir / "grounding",
                        capture_dir=run_dir / "captures",
                        step_index=step_index + 1,
                        camera_role=camera_role,
                        camera_config=camera_config,
                        camera_index=camera_index,
                        camera_profile=camera_profile,
                        camera_profiles_path=camera_profiles_path,
                        geometry_camera=geometry_camera,
                        vlm_selection_frequency=vlm_selection_frequency,
                        locked_target_state=locked_target_state,
                        marker_tracking_state=marker_tracking_state,
                        force_reobserve=force_reobserve,
                        marker_lost_reacquire_steps=marker_lost_reacquire_steps,
                        marker_jump_threshold_px=marker_jump_threshold_px,
                        tracking_confidence_threshold=tracking_confidence_threshold,
                        vlm_backend=vlm_backend,
                        vlm_config_path=vlm_config_path,
                        ollama_endpoint=ollama_endpoint,
                        vlm_model=vlm_model,
                        scene_observer_image_mode=scene_observer_image_mode,
                        target_profile_name=target_profile_name,
                        target_profiles_path=target_profiles_path,
                        pen_candidate_confidence_threshold=pen_candidate_confidence_threshold,
                        gripper_marker_candidate_confidence_threshold=gripper_marker_candidate_confidence_threshold,
                        locked_target_source_phase=str(locked_target_state.get("locked_target_source_phase", "") or ""),
                    )
                    grounding_summary, grounding_summary_path, grounding_markdown_path = _load_live_grounding_summary(
                        **per_step_grounding_kwargs
                    )
                    marker_tracking_state["previous_marker_center_xy"] = grounding_summary.get(
                        "selected_gripper_marker_center_xy"
                    )
                    marker_tracking_state["marker_lost_count"] = int(
                        grounding_summary.get("marker_lost_count", 0) or 0
                    )
                    locked_target_state = _update_locked_target_state(
                        grounding_summary=grounding_summary,
                        locked_target_state=locked_target_state,
                        step_index=step_index + 1,
                        static_target=static_target_mode,
                    )
                    geometry_guidance = _apply_locked_target_geometry_guidance(
                        grounding_summary=grounding_summary,
                        locked_target_state=locked_target_state,
                        image_width=int(grounding_summary.get("image_width", 0) or 320),
                        image_height=int(grounding_summary.get("image_height", 0) or 240),
                        static_target=static_target_mode,
                    )
                    grounding_summary.update(geometry_guidance)
                    _augment_grounding_summary_with_grasp_target_metrics(grounding_summary)
                    grounding_summary["target_lock_timing"] = target_lock_timing
                    grounding_summary["pre_primitive_target_lock_attempted"] = pre_primitive_target_lock_attempted
                    grounding_summary["pre_primitive_target_lock_success"] = pre_primitive_target_lock_success
                    grounding_summary["pre_primitive_locked_target_bbox_xyxy"] = (
                        (pre_primitive_target_lock_summary or {}).get("locked_target_bbox_xyxy")
                        or locked_target_state.get("locked_target_bbox_xyxy")
                        if pre_primitive_target_lock_success
                        else None
                    )
                    grounding_summary["pre_primitive_locked_target_center_xy"] = (
                        (pre_primitive_target_lock_summary or {}).get("locked_target_center_xy")
                        or locked_target_state.get("locked_target_center_xy")
                        if pre_primitive_target_lock_success
                        else None
                    )
                    _sync_locked_target_fields_to_scene_observer(
                        grounding_summary.get("scene_observer_path"),
                        grounding_summary,
                    )
                    _annotate_selected_geometry_debug_image(
                        debug_image_path=grounding_summary.get("detection_debug_image_path", ""),
                        selected_pen_center_xy=grounding_summary.get("selected_pen_center_xy"),
                        selected_pen_bbox_xyxy=grounding_summary.get("selected_pen_bbox_xyxy"),
                        selected_gripper_marker_center_xy=grounding_summary.get("selected_gripper_marker_center_xy"),
                        expanded_selected_pen_bbox_xyxy=grounding_summary.get("expanded_selected_pen_bbox_xyxy"),
                        expanded_locked_target_bbox_xyxy=grounding_summary.get("expanded_locked_target_bbox_xyxy"),
                        locked_target_center_xy=grounding_summary.get("locked_target_center_xy"),
                        locked_target_bbox_xyxy=grounding_summary.get("locked_target_bbox_xyxy"),
                        grasp_target_bbox_xyxy=grounding_summary.get("grasp_target_box"),
                        grasp_base_center_xy=grounding_summary.get("grasp_base_center"),
                        image_center_px=grounding_summary.get("image_center_px"),
                        grasp_target_center_xy=grounding_summary.get("grasp_target_center"),
                        radial_grasp_target_correction_direction=grounding_summary.get("radial_grasp_target_correction_direction", ""),
                        selected_geometry_action=grounding_summary.get("selected_geometry_action", ""),
                        pregrasp_dx_px=grounding_summary.get("pregrasp_dx_px"),
                        pregrasp_dy_px=grounding_summary.get("pregrasp_dy_px"),
                        stop_dx_threshold_px=grounding_summary.get("stop_dx_threshold_px"),
                        stop_dy_threshold_px=grounding_summary.get("stop_dy_threshold_px"),
                        stop_reason=grounding_summary.get("stop_reason", ""),
                        inside_expanded_bbox=bool(grounding_summary.get("inside_expanded_bbox", False)),
                        center_stop_condition_met=bool(grounding_summary.get("center_stop_condition_met", False)),
                        marker_passed_target_y=bool(grounding_summary.get("marker_passed_target_y", False)),
                    )
                    grounding_summary_path.write_text(json.dumps(grounding_summary, ensure_ascii=False, indent=2), encoding="utf-8")
                    step_record["dx_after_action"] = grounding_summary.get("pregrasp_dx_px")
                    step_record["dy_after_action"] = grounding_summary.get("pregrasp_dy_px")
                    dx_before = step_record.get("dx_before_action")
                    dx_after = step_record.get("dx_after_action")
                    if isinstance(dx_before, (int, float)) and isinstance(dx_after, (int, float)):
                        step_record["horizontal_error_reduced"] = abs(float(dx_after)) < abs(float(dx_before))
                    next_state_machine_context = (
                        _select_state_machine_step(
                            grounding_summary,
                            executed_primitives,
                            preset_payload,
                            invert_horizontal_primitives=invert_horizontal_primitives,
                        )
                        if selection_mode == "state_machine"
                        else _select_vector_policy_step(
                            grounding_summary,
                            preset_payload,
                            primitive_vector_map=primitive_vector_map,
                            min_improvement_px=vector_policy_min_improvement_px,
                            stop_distance_px=vector_policy_stop_distance_px,
                        )
                    )
                    last_state_machine_context = next_state_machine_context
                    state_machine_completed = bool(next_state_machine_context["completed"])
                    if (
                        next_state_machine_context["completed"]
                        and next_state_machine_context["selected_primitive"] in STOP_LIKE_PRIMITIVES
                    ):
                        pending_terminal_stop_step = True
                        if next_state_machine_context["selected_primitive"] not in planned_sequence[step_index + 1 :]:
                            planned_sequence.append(next_state_machine_context["selected_primitive"])
                    if (
                        not next_state_machine_context["completed"]
                        and len(planned_sequence) < max_steps
                        and next_state_machine_context["selected_primitive"]
                    ):
                        planned_sequence.append(next_state_machine_context["selected_primitive"])
                continue

            if not safety_gate["passed"]:
                step_record["execution"]["status"] = "safety_gate_blocked"
                steps.append(step_record)
                break

            if robot is None:
                raise RuntimeError("Robot is not connected")
            try:
                lock_source_target_state = (pre_motion_result or {}).get("target_state") if primitive_role == "main_primitive" else lock_source_target_state
                motion_result = execute_primitive_preset_motion(
                    robot,
                    primitive,
                    filtered_preset or preset,
                    absolute_pose_duration_s=absolute_pose_duration_s,
                    absolute_pose_hold_s=absolute_pose_hold_s,
                    absolute_pose_control_hz=absolute_pose_control_hz,
                    absolute_pose_tolerance=absolute_pose_tolerance,
                    absolute_pose_send_mode=absolute_pose_send_mode,
                    absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                    absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                    absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                    relative_delta_duration_s=relative_delta_duration_s,
                    relative_delta_control_hz=relative_delta_control_hz,
                    lock_source_target_state=lock_source_target_state if primitive_role == "main_primitive" else None,
                    locked_motors=resolved_locked_motors if primitive_role == "main_primitive" else None,
                    lock_skipped_reason=lock_skipped_reason if primitive_role == "main_primitive" else "",
                )
                step_record["execution"]["executed"] = True
                step_record["execution"]["status"] = "ok"
                step_record["execution"]["repeat"] = motion_result["repeat"]
                step_record["execution"]["settle_s"] = motion_result["settle_s"]
                step_record["execution"]["absolute_pose_duration_s"] = motion_result.get("absolute_pose_duration_s")
                step_record["execution"]["absolute_pose_hold_s"] = motion_result.get("absolute_pose_hold_s")
                step_record["execution"]["absolute_pose_control_hz"] = motion_result.get("absolute_pose_control_hz")
                step_record["execution"]["absolute_pose_tolerance"] = motion_result.get("absolute_pose_tolerance")
                step_record["execution"]["absolute_pose_send_mode"] = motion_result.get("absolute_pose_send_mode")
                step_record["execution"]["absolute_pose_wait_until_reached"] = motion_result.get("absolute_pose_wait_until_reached")
                step_record["execution"]["absolute_pose_reached"] = motion_result.get("absolute_pose_reached")
                step_record["execution"]["absolute_pose_reach_wait_s"] = motion_result.get("absolute_pose_reach_wait_s")
                step_record["execution"]["absolute_pose_reach_tolerance"] = motion_result.get("absolute_pose_reach_tolerance")
                step_record["execution"]["absolute_pose_max_wait_s"] = motion_result.get("absolute_pose_max_wait_s")
                step_record["execution"]["absolute_pose_abs_error_after_wait"] = motion_result.get("absolute_pose_abs_error_after_wait")
                step_record["execution"]["absolute_pose_direct_sent"] = motion_result.get("absolute_pose_direct_sent")
                step_record["execution"]["absolute_pose_duration_ignored"] = motion_result.get("absolute_pose_duration_ignored")
                step_record["execution"]["relative_delta_duration_s"] = motion_result.get("relative_delta_duration_s")
                step_record["execution"]["relative_delta_control_hz"] = motion_result.get("relative_delta_control_hz")
                step_record["execution"]["command_delta"] = motion_result["command_delta"]
                step_record["execution"]["command_sequence"] = motion_result["command_sequence"]
                step_record["execution"]["target_state"] = motion_result["target_state"]
                step_record["execution"]["action_to_send"] = motion_result["action_to_send"]
                step_record["execution"]["current_state_before"] = motion_result["current_state_before"]
                step_record["execution"]["current_state_after"] = motion_result["current_state_after"]
                step_record["execution"]["abs_error_before"] = motion_result["abs_error_before"]
                step_record["execution"]["abs_error_after_move"] = motion_result.get("abs_error_after_move")
                step_record["execution"]["abs_error_after_hold"] = motion_result.get("abs_error_after_hold") or motion_result.get("abs_error_after")
                step_record["execution"]["abs_error_after"] = motion_result["abs_error_after"]
                step_record["execution"]["motor_filter_applied"] = motion_result["motor_filter_applied"]
                step_record["execution"]["send_action_count"] = motion_result.get("send_action_count")
                step_record["execution"]["move_send_action_count"] = motion_result.get("move_send_action_count")
                step_record["execution"]["hold_send_action_count"] = motion_result.get("hold_send_action_count")
                step_record["execution"]["relative_delta_send_action_count"] = motion_result.get("relative_delta_send_action_count")
                step_record["execution"]["relative_delta_first_action_sent_at"] = motion_result.get("relative_delta_first_action_sent_at")
                step_record["execution"]["relative_delta_last_action_sent_at"] = motion_result.get("relative_delta_last_action_sent_at")
                step_record["execution"]["current_state_before_relative"] = motion_result.get("current_state_before_relative")
                step_record["execution"]["current_state_after_relative"] = motion_result.get("current_state_after_relative")
                step_record["execution"]["abs_error_after_relative"] = motion_result.get("abs_error_after_relative")
                step_record["execution"]["main_primitive_action_before_lock"] = motion_result.get("action_before_lock")
                step_record["execution"]["main_primitive_action_after_lock"] = motion_result.get("action_after_lock")
                step_record["execution"]["lock_applied"] = motion_result.get("lock_applied")
                step_record["execution"]["lock_skipped_reason"] = motion_result.get("lock_skipped_reason")
                step_record["execution"]["first_action_sent_at"] = motion_result.get("first_action_sent_at")
                step_record["execution"]["last_action_sent_at"] = motion_result.get("last_action_sent_at")
                step_record["execution"]["observed_state_samples"] = motion_result.get("observed_state_samples")
                step_record["execution"]["max_abs_error_joint_before"] = motion_result.get("max_abs_error_joint_before")
                step_record["execution"]["max_abs_error_joint_after"] = motion_result.get("max_abs_error_joint_after")
                step_record["execution"]["per_joint_error_before"] = motion_result.get("per_joint_error_before")
                step_record["execution"]["per_joint_error_after"] = motion_result.get("per_joint_error_after")
                step_record["motion_observation"] = motion_result["motion_observation"]
                step_record["execution_mode"] = motion_result["execution_mode"]
                if primitive in {"close_gripper", "grasp_close"}:
                    grasp_attempted = True
                if primitive == "lift_after_grasp_small":
                    grasp_phase_completed = True
                    state_machine_completed = True
                step_record["grasp_attempted"] = grasp_attempted
                last_motion_result = motion_result
                if primitive_role == "pre_primitive":
                    pre_motion_result = motion_result
                else:
                    main_motion_result = motion_result
                if calibration_mode and force_primitive and primitive == force_primitive and primitive_role == "main_primitive":
                    force_repeat_counter += 1
                    repeated_primitive_sequence.append(primitive)
                    repeated_primitive_states_before.append(motion_result.get("current_state_before"))
                    repeated_primitive_states_after.append(motion_result.get("current_state_after"))
                steps_executed += 1
                executed_primitives.append(primitive)
                if (selection_mode == "primitive_direct" or fixed_approach_mode) and grasp_phase_required and primitive != "lift_after_grasp_small":
                    next_grasp_primitive = _next_grasp_followup_primitive(executed_primitives)
                    if next_grasp_primitive and next_grasp_primitive not in planned_sequence[step_index + 1 :]:
                        planned_sequence.append(next_grasp_primitive)
                if adaptive_approach_mode:
                    if not calibration_mode:
                        per_step_grounding_kwargs = {
                            "instruction": instruction,
                            "target_name": target_name,
                            "max_steps": max_steps,
                            "confidence_threshold": confidence_threshold,
                            "grounding_log_dir": run_dir / "grounding",
                            "capture_dir": run_dir / "captures",
                            "step_index": step_index + 1,
                            "camera_role": camera_role,
                            "camera_config": camera_config,
                            "camera_index": camera_index,
                            "camera_profile": camera_profile,
                            "camera_profiles_path": camera_profiles_path,
                            "geometry_camera": geometry_camera,
                            "vlm_selection_frequency": vlm_selection_frequency,
                            "locked_target_state": locked_target_state,
                            "marker_tracking_state": marker_tracking_state,
                            "force_reobserve": force_reobserve,
                            "marker_lost_reacquire_steps": marker_lost_reacquire_steps,
                            "marker_jump_threshold_px": marker_jump_threshold_px,
                            "tracking_confidence_threshold": tracking_confidence_threshold,
                            "vlm_backend": vlm_backend,
                            "vlm_config_path": vlm_config_path,
                            "ollama_endpoint": ollama_endpoint,
                        "vlm_model": vlm_model,
                        "scene_observer_image_mode": scene_observer_image_mode,
                        "target_profile_name": target_profile_name,
                        "target_profiles_path": target_profiles_path,
                        "target_profile_override": target_profile_override,
                    }
                        per_step_grounding_signature = inspect.signature(_load_live_grounding_summary)
                        if "pen_candidate_confidence_threshold" in per_step_grounding_signature.parameters:
                            per_step_grounding_kwargs["pen_candidate_confidence_threshold"] = (
                                pen_candidate_confidence_threshold
                            )
                        if "gripper_marker_candidate_confidence_threshold" in per_step_grounding_signature.parameters:
                            per_step_grounding_kwargs["gripper_marker_candidate_confidence_threshold"] = (
                                gripper_marker_candidate_confidence_threshold
                            )
                        if "target_profile_name" not in per_step_grounding_signature.parameters:
                            per_step_grounding_kwargs.pop("target_profile_name", None)
                        if "target_profiles_path" not in per_step_grounding_signature.parameters:
                            per_step_grounding_kwargs.pop("target_profiles_path", None)
                        if "camera_profile" not in per_step_grounding_signature.parameters:
                            per_step_grounding_kwargs.pop("camera_profile", None)
                        if "camera_profiles_path" not in per_step_grounding_signature.parameters:
                            per_step_grounding_kwargs.pop("camera_profiles_path", None)
                        if "geometry_camera" not in per_step_grounding_signature.parameters:
                            per_step_grounding_kwargs.pop("geometry_camera", None)
                        grounding_summary, grounding_summary_path, grounding_markdown_path = _load_live_grounding_summary(
                            **per_step_grounding_kwargs
                        )
                        marker_tracking_state["previous_marker_center_xy"] = grounding_summary.get(
                            "selected_gripper_marker_center_xy"
                        )
                        marker_tracking_state["marker_lost_count"] = int(
                            grounding_summary.get("marker_lost_count", 0) or 0
                        )
                        locked_target_state = _update_locked_target_state(
                            grounding_summary=grounding_summary,
                            locked_target_state=locked_target_state,
                            step_index=step_index + 1,
                            static_target=static_target_mode,
                        )
                        geometry_guidance = _apply_locked_target_geometry_guidance(
                            grounding_summary=grounding_summary,
                            locked_target_state=locked_target_state,
                            image_width=int(grounding_summary.get("image_width", 0) or 320),
                            image_height=int(grounding_summary.get("image_height", 0) or 240),
                            static_target=static_target_mode,
                        )
                        grounding_summary.update(geometry_guidance)
                        _augment_grounding_summary_with_grasp_target_metrics(grounding_summary)
                        _sync_locked_target_fields_to_scene_observer(
                            grounding_summary.get("scene_observer_path"),
                            grounding_summary,
                        )
                        _annotate_selected_geometry_debug_image(
                            debug_image_path=grounding_summary.get("detection_debug_image_path", ""),
                            selected_pen_center_xy=grounding_summary.get("selected_pen_center_xy"),
                            selected_pen_bbox_xyxy=grounding_summary.get("selected_pen_bbox_xyxy"),
                            selected_gripper_marker_center_xy=grounding_summary.get("selected_gripper_marker_center_xy"),
                            expanded_selected_pen_bbox_xyxy=grounding_summary.get("expanded_selected_pen_bbox_xyxy"),
                            expanded_locked_target_bbox_xyxy=grounding_summary.get("expanded_locked_target_bbox_xyxy"),
                            locked_target_center_xy=grounding_summary.get("locked_target_center_xy"),
                            locked_target_bbox_xyxy=grounding_summary.get("locked_target_bbox_xyxy"),
                            grasp_target_bbox_xyxy=grounding_summary.get("grasp_target_box"),
                            grasp_base_center_xy=grounding_summary.get("grasp_base_center"),
                            image_center_px=grounding_summary.get("image_center_px"),
                            grasp_target_center_xy=grounding_summary.get("grasp_target_center"),
                            radial_grasp_target_correction_direction=grounding_summary.get("radial_grasp_target_correction_direction", ""),
                            selected_geometry_action=grounding_summary.get("selected_geometry_action", ""),
                            pregrasp_dx_px=grounding_summary.get("pregrasp_dx_px"),
                            pregrasp_dy_px=grounding_summary.get("pregrasp_dy_px"),
                            stop_dx_threshold_px=grounding_summary.get("stop_dx_threshold_px"),
                            stop_dy_threshold_px=grounding_summary.get("stop_dy_threshold_px"),
                            stop_reason=grounding_summary.get("stop_reason", ""),
                            inside_expanded_bbox=bool(grounding_summary.get("inside_expanded_bbox", False)),
                            center_stop_condition_met=bool(grounding_summary.get("center_stop_condition_met", False)),
                            marker_passed_target_y=bool(grounding_summary.get("marker_passed_target_y", False)),
                        )
                        grounding_summary_path.write_text(json.dumps(grounding_summary, ensure_ascii=False, indent=2), encoding="utf-8")
                        step_record["dx_after_action"] = grounding_summary.get("pregrasp_dx_px")
                        step_record["dy_after_action"] = grounding_summary.get("pregrasp_dy_px")
                        dx_before = step_record.get("dx_before_action")
                        dx_after = step_record.get("dx_after_action")
                        if isinstance(dx_before, (int, float)) and isinstance(dx_after, (int, float)):
                            step_record["horizontal_error_reduced"] = abs(float(dx_after)) < abs(float(dx_before))
                        if grounding_summary.get("grounding_error"):
                            execution_block_reason = str(grounding_summary.get("grounding_error"))
                            state_machine_completed = True
                            continue
                    next_state_machine_context = (
                        _select_state_machine_step(
                            grounding_summary,
                            executed_primitives,
                            preset_payload,
                            invert_horizontal_primitives=invert_horizontal_primitives,
                        )
                        if selection_mode == "state_machine"
                        else _select_vector_policy_step(
                            grounding_summary,
                            preset_payload,
                            primitive_vector_map=primitive_vector_map,
                            min_improvement_px=vector_policy_min_improvement_px,
                            stop_distance_px=vector_policy_stop_distance_px,
                        )
                    )
                    last_state_machine_context = next_state_machine_context
                    state_machine_completed = state_machine_completed or bool(next_state_machine_context["completed"])
                    if selection_mode == "state_machine" and next_state_machine_context["selected_primitive"] == "lift_after_grasp_small":
                        grasp_phase_completed = True
                        step_record["grasp_attempted"] = True if "close_gripper" in executed_primitives or "grasp_close" in executed_primitives else grasp_attempted
                    if next_state_machine_context["completed"]:
                        target_reached_candidate = target_reached_candidate or next_state_machine_context["selected_primitive"] == "stop"
                        if next_state_machine_context["selected_primitive"] in STOP_LIKE_PRIMITIVES:
                            pending_terminal_stop_step = True
                            if next_state_machine_context["selected_primitive"] not in planned_sequence[step_index + 1 :]:
                                planned_sequence.append(next_state_machine_context["selected_primitive"])
                    elif not state_machine_completed and len(planned_sequence) < max_steps and next_state_machine_context["selected_primitive"] not in STOP_LIKE_PRIMITIVES:
                        next_primitive = next_state_machine_context["selected_primitive"]
                        if next_primitive and next_primitive not in planned_sequence[step_index + 1 :]:
                            planned_sequence.append(next_primitive)
                motion_obs = motion_result["motion_observation"]
                if bool(motion_obs.get("motion_too_small")):
                    motion_too_small_count += 1
                if motion_obs.get("motion_observable_candidate") is False:
                    motion_warning = motion_obs.get("motion_observable_note") or "motion could not be observed"
                steps.append(step_record)
                if steps_executed >= max_steps and not pending_terminal_stop_step:
                    break
            except Exception as exc:  # noqa: BLE001
                execution_error_type = type(exc).__name__
                execution_error_message = str(exc)
                step_record["execution"]["status"] = "error"
                step_record["execution"]["error_type"] = execution_error_type
                step_record["execution"]["error_message"] = execution_error_message
                steps.append(step_record)
                break
        fixed_approach_results = [
            step
            for step in steps
            if step.get("selected_primitive") in resolved_fixed_approach_primitives
        ]
        fixed_approach_success = bool(
            fixed_approach_mode
            and resolved_fixed_approach_primitives
            and len(fixed_approach_results) == len(resolved_fixed_approach_primitives)
            and all(step.get("execution", {}).get("status") == "ok" for step in fixed_approach_results)
        )
        if fixed_approach_mode and fixed_approach_assume_ready and fixed_approach_success and not (
            steps and steps[-1].get("selected_primitive") in STOP_LIKE_PRIMITIVES
        ):
            synthetic_stop_step = {
                "step": len(steps),
                "instruction": instruction,
                "selected_primitive": "stop",
                "selection_mode": selection_mode,
                "approach_mode": approach_mode,
                "state_machine_selected_primitive": "stop",
                "vector_policy_selected_primitive": "stop",
                "vector_policy_stop_reason": "fixed_approach_completed",
                "stop_reason": "fixed_approach_completed",
                "target_reached_candidate": True,
                "ready_for_grasp": True,
                "selected_gripper_marker_center_xy": grounding_summary.get("selected_gripper_marker_center_xy"),
                "locked_target_center_xy": grounding_summary.get("locked_target_center_xy"),
                "capture_path": grounding_summary.get("capture_path", ""),
                "detection_debug_image_path": grounding_summary.get("detection_debug_image_path", ""),
                "execution": {
                    "primitive": "stop",
                    "source": primitive_source,
                    "executed": False,
                    "dry_run": dry_run,
                    "live_confirmed": live_confirmed,
                    "status": "stopped",
                    "reason": "fixed_approach_completed",
                },
            }
            steps.append(synthetic_stop_step)
            target_reached_candidate = True
            execution_block_reason = "stopped"
        final_step_is_stop = bool(steps and steps[-1].get("selected_primitive") in STOP_LIKE_PRIMITIVES)
        ready_for_grasp = final_step_is_stop
        if ready_for_grasp and resolved_hold_after_stop and robot is not None and live_confirmed:
            try:
                final_hold_result = hold_robot_current_pose(
                    robot,
                    hold_s=float(stop_hold_s),
                    control_hz=float(absolute_pose_control_hz),
                )
            except Exception as exc:  # noqa: BLE001
                final_hold_result = {
                    "hold_executed": False,
                    "hold_state": None,
                    "hold_action": {},
                    "hold_send_action_count": 0,
                    "hold_error": str(exc),
                }
        if ready_for_grasp and record_post_stop_grasp_primitive:
            if not live_confirmed or dry_run:
                post_stop_grasp_recording_summary = {
                    "recording": False,
                    "primitive_name": record_post_stop_grasp_primitive,
                    "status": "skipped_not_live",
                    "error": "post-stop grasp primitive recording requires live execution",
                }
            elif robot is None:
                post_stop_grasp_recording_summary = {
                    "recording": False,
                    "primitive_name": record_post_stop_grasp_primitive,
                    "status": "skipped_robot_unavailable",
                    "error": "robot unavailable",
                }
            elif not leader_port:
                post_stop_grasp_recording_summary = {
                    "recording": False,
                    "primitive_name": record_post_stop_grasp_primitive,
                    "status": "skipped_missing_leader_port",
                    "error": "leader_port is required for post-stop grasp primitive recording",
                }
            else:
                try:
                    post_stop_grasp_recording_summary, _, _ = record_post_stop_grasp_primitive_from_stop_pose(
                        primitive_name=record_post_stop_grasp_primitive,
                        robot=robot,
                        leader_port=leader_port,
                        output_path=post_stop_grasp_output_path,
                        leader_id=leader_id,
                        record_mode=post_stop_grasp_record_mode,
                        prefix_primitives=post_stop_grasp_record_prefix_primitives,
                        preset_payload=preset_payload,
                        record_delay_s=post_stop_grasp_record_delay_s,
                        record_seconds=post_stop_grasp_record_seconds,
                        sample_hz=post_stop_grasp_sample_hz,
                        settle_s=post_stop_grasp_settle_s,
                        enabled=True,
                        record_run_dir=run_dir / "post_stop_grasp_recording",
                        max_relative_delta=max_relative_target,
                        absolute_pose_duration_s=absolute_pose_duration_s,
                        absolute_pose_hold_s=absolute_pose_hold_s,
                        absolute_pose_control_hz=absolute_pose_control_hz,
                        absolute_pose_tolerance=absolute_pose_tolerance,
                        absolute_pose_send_mode=absolute_pose_send_mode,
                        absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                        absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                        absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                        relative_delta_duration_s=relative_delta_duration_s,
                        relative_delta_control_hz=relative_delta_control_hz,
                    )
                except Exception as exc:  # noqa: BLE001
                    post_stop_grasp_recording_summary = {
                        "recording": False,
                        "primitive_name": record_post_stop_grasp_primitive,
                        "status": "error",
                        "error": str(exc),
                    }
        if ready_for_grasp and post_stop_grasp_sequence and robot is not None and live_confirmed:
            if post_stop_grasp_lowering_policy == "side_gap":
                # Frozen experimental path: preserved for explicit opt-in only.
                side_gap_policy_summary = _run_side_gap_post_stop_grasp_sequence(
                    robot=robot,
                    instruction=instruction,
                    capture_dir=run_dir / "captures",
                    camera_role=camera_role,
                    camera_config=camera_config,
                    camera_index=camera_index,
                    camera_profile=camera_profile,
                    camera_profiles_path=camera_profiles_path,
                    geometry_camera=geometry_camera,
                    side_gap_camera_role=side_gap_camera_role,
                    lower_primitives=resolved_side_gap_lower_primitives,
                    target_gap_px=side_gap_target_gap_px,
                    max_lower_steps=side_gap_max_lower_steps,
                    min_detection_confidence=side_gap_min_detection_confidence,
                    debug=bool(side_gap_debug),
                    close_on_success=bool(side_gap_close_on_success),
                    side_gap_target_detection=side_gap_target_detection,
                    side_gap_target_roi=parsed_side_gap_target_roi,
                    side_gap_horizontal_margin_px=side_gap_horizontal_margin_px,
                    side_gap_blue_min_area=side_gap_blue_min_area,
                    side_gap_blue_max_area=side_gap_blue_max_area,
                    gripper_tip_detection=side_gap_gripper_tip_detection,
                    debug_white_tip_shape=bool(side_gap_debug_white_tip_shape),
                    red_marker_min_area=side_gap_red_marker_min_area,
                    red_marker_max_area=side_gap_red_marker_max_area,
                    red_marker_max_above_target_px=side_gap_red_marker_max_above_target_px,
                    red_marker_max_below_target_px=side_gap_red_marker_max_below_target_px,
                    target_profile=target_profile,
                    preset_payload=preset_payload,
                    primitive_source=primitive_source,
                    absolute_pose_duration_s=absolute_pose_duration_s,
                    absolute_pose_hold_s=absolute_pose_hold_s,
                    absolute_pose_control_hz=absolute_pose_control_hz,
                    absolute_pose_tolerance=absolute_pose_tolerance,
                    absolute_pose_send_mode=absolute_pose_send_mode,
                    absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                    absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                    absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                    relative_delta_duration_s=relative_delta_duration_s,
                    relative_delta_control_hz=relative_delta_control_hz,
                )
                post_stop_grasp_results = list(side_gap_policy_summary.get("post_stop_grasp_results", []))
            else:
                post_stop_grasp_results = _run_post_stop_grasp_sequence(
                    robot=robot,
                    primitives=resolved_post_stop_grasp_primitives,
                    preset_payload=preset_payload,
                    primitive_source=primitive_source,
                    absolute_pose_duration_s=absolute_pose_duration_s,
                    absolute_pose_hold_s=absolute_pose_hold_s,
                    absolute_pose_control_hz=absolute_pose_control_hz,
                    absolute_pose_tolerance=absolute_pose_tolerance,
                    absolute_pose_send_mode=absolute_pose_send_mode,
                    absolute_pose_wait_until_reached=absolute_pose_wait_until_reached,
                    absolute_pose_reach_tolerance=absolute_pose_reach_tolerance,
                    absolute_pose_max_wait_s=absolute_pose_max_wait_s,
                    relative_delta_duration_s=relative_delta_duration_s,
                    relative_delta_control_hz=relative_delta_control_hz,
                )
            post_stop_grasp_executed = any(bool(item.get("executed")) for item in post_stop_grasp_results)
        if robot is not None and live_confirmed and (safety_gate["passed"] or pre_motion_result is not None) and not ready_for_grasp:
            try:
                stop_motion(robot)
            except Exception:  # noqa: BLE001
                pass
    finally:
        if executor is not None and hasattr(executor, "disconnect"):
            try:
                executor.disconnect()
            except Exception:  # noqa: BLE001
                pass

    if motion_warning is None and motion_too_small_count > 0:
        motion_warning = (
            "executed primitives produced near-zero state delta; motion may be too small or command may not be reaching robot"
        )

    final_step = steps[-1] if steps else {}
    ready_for_grasp = bool(final_step.get("selected_primitive") in STOP_LIKE_PRIMITIVES)
    final_state_after_grasp_sequence = (
        post_stop_grasp_results[-1].get("state_after")
        if post_stop_grasp_results and isinstance(post_stop_grasp_results[-1], dict)
        else None
    )
    final_robot_state = final_state_after_grasp_sequence or final_hold_result.get("hold_state") or snapshot_robot_state(robot)
    if steps:
        steps[-1]["final_marker_center_xy"] = final_step.get("selected_gripper_marker_center_xy")
        steps[-1]["final_locked_target_center_xy"] = final_step.get("locked_target_center_xy")
        steps[-1]["final_robot_state"] = final_robot_state
        steps[-1]["ready_for_grasp"] = ready_for_grasp
        steps[-1]["approach_mode"] = approach_mode
        steps[-1]["fixed_approach_primitives"] = list(resolved_fixed_approach_primitives)
        steps[-1]["fixed_approach_results"] = fixed_approach_results
        steps[-1]["fixed_approach_assume_ready"] = bool(fixed_approach_assume_ready)
        steps[-1]["post_stop_grasp_sequence_enabled"] = bool(post_stop_grasp_sequence)
        steps[-1]["post_stop_grasp_primitives"] = list(resolved_post_stop_grasp_primitives)
        steps[-1]["preferred_post_stop_grasp_strategy"] = preferred_post_stop_grasp_strategy
        steps[-1]["future_mainline_grasp_policies"] = list(FUTURE_MAINLINE_GRASP_POLICIES)
        steps[-1]["post_stop_grasp_executed"] = bool(post_stop_grasp_executed)
        steps[-1]["post_stop_grasp_results"] = post_stop_grasp_results
        steps[-1]["side_gap_policy_enabled"] = bool(side_gap_policy_summary.get("side_gap_policy_enabled", False))
        steps[-1]["side_gap_frozen_experimental"] = bool(side_gap_policy_summary.get("side_gap_frozen_experimental", True))
        steps[-1]["side_gap_frozen_note"] = side_gap_policy_summary.get("side_gap_frozen_note", SIDE_GAP_FROZEN_NOTE)
        steps[-1]["side_gap_camera_role"] = side_gap_policy_summary.get("side_gap_camera_role", side_gap_camera_role)
        steps[-1]["side_gap_target_gap_px"] = side_gap_policy_summary.get("side_gap_target_gap_px", side_gap_target_gap_px)
        steps[-1]["side_gap_max_lower_steps"] = side_gap_policy_summary.get("side_gap_max_lower_steps", side_gap_max_lower_steps)
        steps[-1]["side_gap_steps"] = list(side_gap_policy_summary.get("side_gap_steps", []))
        steps[-1]["side_gap_before_px"] = side_gap_policy_summary.get("side_gap_before_px")
        steps[-1]["side_gap_after_px"] = side_gap_policy_summary.get("side_gap_after_px")
        steps[-1]["side_gap_selected_lower_primitive"] = side_gap_policy_summary.get("side_gap_selected_lower_primitive", "")
        steps[-1]["side_gap_stop_reason"] = side_gap_policy_summary.get("side_gap_stop_reason", "")
        steps[-1]["side_gap_close_executed"] = bool(side_gap_policy_summary.get("side_gap_close_executed", False))
        steps[-1]["side_gap_close_on_success"] = bool(side_gap_policy_summary.get("side_gap_close_on_success", side_gap_close_on_success))
        steps[-1]["side_target_detection"] = side_gap_policy_summary.get("side_target_detection", side_gap_target_detection)
        steps[-1]["side_gap_target_roi"] = side_gap_policy_summary.get("side_gap_target_roi", parsed_side_gap_target_roi)
        steps[-1]["side_gap_horizontal_margin_px"] = side_gap_policy_summary.get("side_gap_horizontal_margin_px", side_gap_horizontal_margin_px)
        steps[-1]["side_gap_blue_min_area"] = side_gap_policy_summary.get("side_gap_blue_min_area", side_gap_blue_min_area)
        steps[-1]["side_gap_blue_max_area"] = side_gap_policy_summary.get("side_gap_blue_max_area", side_gap_blue_max_area)
        steps[-1]["side_target_box"] = side_gap_policy_summary.get("side_target_box")
        steps[-1]["side_target_center"] = side_gap_policy_summary.get("side_target_center")
        steps[-1]["side_target_top"] = side_gap_policy_summary.get("side_target_top")
        steps[-1]["side_target_bottom"] = side_gap_policy_summary.get("side_target_bottom")
        steps[-1]["side_grasp_x_range"] = side_gap_policy_summary.get("side_grasp_x_range")
        steps[-1]["side_horizontal_aligned"] = side_gap_policy_summary.get("side_horizontal_aligned")
        steps[-1]["side_gap_gripper_tip_detection"] = side_gap_policy_summary.get("side_gap_gripper_tip_detection", side_gap_gripper_tip_detection)
        steps[-1]["side_gap_debug_white_tip_shape"] = bool(side_gap_policy_summary.get("side_gap_debug_white_tip_shape", side_gap_debug_white_tip_shape))
        steps[-1]["side_white_tip_box"] = side_gap_policy_summary.get("side_white_tip_box")
        steps[-1]["side_white_tip_center"] = side_gap_policy_summary.get("side_white_tip_center")
        steps[-1]["side_white_tip_candidates"] = list(side_gap_policy_summary.get("side_white_tip_candidates", []))
        steps[-1]["side_white_tip_reject_reasons"] = list(side_gap_policy_summary.get("side_white_tip_reject_reasons", []))
        steps[-1]["side_gap_red_marker_min_area"] = side_gap_policy_summary.get("side_gap_red_marker_min_area", side_gap_red_marker_min_area)
        steps[-1]["side_gap_red_marker_max_area"] = side_gap_policy_summary.get("side_gap_red_marker_max_area", side_gap_red_marker_max_area)
        steps[-1]["side_gap_red_marker_max_above_target_px"] = side_gap_policy_summary.get("side_gap_red_marker_max_above_target_px", side_gap_red_marker_max_above_target_px)
        steps[-1]["side_gap_red_marker_max_below_target_px"] = side_gap_policy_summary.get("side_gap_red_marker_max_below_target_px", side_gap_red_marker_max_below_target_px)
        steps[-1]["side_gripper_tip_box"] = side_gap_policy_summary.get("side_gripper_tip_box")
        steps[-1]["side_gripper_tip_center"] = side_gap_policy_summary.get("side_gripper_tip_center")
        steps[-1]["side_horizontal_gap_px"] = side_gap_policy_summary.get("side_horizontal_gap_px")
        steps[-1]["side_vertical_gap_px"] = side_gap_policy_summary.get("side_vertical_gap_px")
        steps[-1]["side_gap_reject_reasons"] = list(side_gap_policy_summary.get("side_gap_reject_reasons", []))
        steps[-1]["side_gap_debug_image_paths"] = list(side_gap_policy_summary.get("side_gap_debug_image_paths", []))
        steps[-1]["post_stop_grasp_recording_enabled"] = bool(record_post_stop_grasp_primitive)
        steps[-1]["recorded_post_stop_grasp_primitive"] = record_post_stop_grasp_primitive or ""
        steps[-1]["post_stop_grasp_recording"] = post_stop_grasp_recording_summary
        steps[-1]["post_stop_grasp_record_mode"] = post_stop_grasp_record_mode
        steps[-1]["post_stop_grasp_recording_success"] = bool((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_recording_success", False))
        steps[-1]["post_stop_grasp_recording_max_abs_delta"] = (post_stop_grasp_recording_summary or {}).get("post_stop_grasp_recording_max_abs_delta")
        steps[-1]["post_stop_grasp_recording_skipped_reason"] = str((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_recording_skipped_reason", ""))
        steps[-1]["post_stop_grasp_record_delay_s"] = float(post_stop_grasp_record_delay_s)
        steps[-1]["post_stop_grasp_record_seconds"] = float(post_stop_grasp_record_seconds)
        steps[-1]["post_stop_grasp_record_prefix_primitives"] = list((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_prefix_primitives", []))
        steps[-1]["post_stop_grasp_record_prefix_results"] = list((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_prefix_results", []))
        steps[-1]["post_stop_grasp_record_prefix_success"] = bool((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_prefix_success", False))
        steps[-1]["post_stop_grasp_record_start_after_prefix_state"] = (post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_start_after_prefix_state")
        steps[-1]["teleop_mirror_enabled"] = bool((post_stop_grasp_recording_summary or {}).get("teleop_mirror_enabled", False))
        steps[-1]["teleop_mirror_allowed_motors"] = list((post_stop_grasp_recording_summary or {}).get("teleop_mirror_allowed_motors", []))
        steps[-1]["teleop_mirror_follower_start_state"] = (post_stop_grasp_recording_summary or {}).get("teleop_mirror_follower_start_state")
        steps[-1]["teleop_mirror_follower_end_state"] = (post_stop_grasp_recording_summary or {}).get("teleop_mirror_follower_end_state")
        steps[-1]["teleop_mirror_follower_deltas"] = list((post_stop_grasp_recording_summary or {}).get("teleop_mirror_follower_deltas", []))
        steps[-1]["state_before_each_grasp_primitive"] = [item.get("state_before") for item in post_stop_grasp_results]
        steps[-1]["state_after_each_grasp_primitive"] = [item.get("state_after") for item in post_stop_grasp_results]

    summary_path = run_dir / "summary.json"
    markdown_path = run_dir / "summary.md"
    metadata_path = run_dir / "metadata.json"
    steps_path = run_dir / "steps.jsonl"
    summary = {
        "phase": "vlm_primitive_reach",
        "instruction": instruction,
        "target_name_requested": target_name or "",
        "requested_target_name": grounding_summary.get("requested_target_name", target_name or ""),
        "calibration_mode": calibration_mode,
        "forced_primitive": force_primitive or "",
        "force_primitive_repeat": int(force_primitive_repeat) if calibration_mode and force_primitive else 1,
        "pre_primitive": pre_primitive or "",
        "primitive_source": primitive_source,
        "approach_mode": approach_mode,
        "fixed_approach_primitives": list(resolved_fixed_approach_primitives),
        "fixed_approach_results": fixed_approach_results,
        "fixed_approach_assume_ready": bool(fixed_approach_assume_ready),
        "selection_mode": selection_mode,
        "dry_run": dry_run,
        "live_confirmed": live_confirmed,
        "primitive_preset_path": str(primitive_preset_path),
        "leader_primitive_path": str(leader_primitive_path),
        "primitive_preset_version": str(preset_payload.get("version", "")),
        "execution_mode": (main_motion_result or last_motion_result or {}).get("execution_mode") or _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None),
        "primitive_loaded": True,
        "preset_enabled": any(bool(get_primitive_motor_preset(preset_payload, primitive or "") and get_primitive_motor_preset(preset_payload, primitive or "").get("enabled", False)) for primitive in planned_sequence),
        "primitive_enabled": any(bool(get_primitive_motor_preset(preset_payload, primitive or "") and get_primitive_motor_preset(preset_payload, primitive or "").get("enabled", False)) for primitive in planned_sequence),
        "max_steps": max_steps,
        "steps_evaluated": len(steps),
        "steps_executed": steps_executed,
        "primitive_sequence": [step["selected_primitive"] for step in steps],
        "selected_primitive_per_step": [step["selected_primitive"] for step in steps],
        "repeated_primitive_sequence": repeated_primitive_sequence,
        "repeated_primitive_states_before": repeated_primitive_states_before,
        "repeated_primitive_states_after": repeated_primitive_states_after,
        "target_reached_candidate": target_reached_candidate,
        "final_step_index": final_step.get("step"),
        "final_distance_px": final_step.get("vector_policy_current_distance_px"),
        "final_stop_reason": final_step.get("vector_policy_stop_reason", final_step.get("stop_reason", "")),
        "final_hold_after_stop": bool(resolved_hold_after_stop and ready_for_grasp and not dry_run),
        "final_hold_s": float(stop_hold_s) if ready_for_grasp else 0.0,
        "final_hold_state": final_hold_result.get("hold_state") or (final_robot_state if ready_for_grasp else None),
        "final_marker_center_xy": final_step.get("selected_gripper_marker_center_xy"),
        "final_locked_target_center_xy": final_step.get("locked_target_center_xy"),
        "image_center_px": final_step.get("image_center_px", grounding_summary.get("image_center_px")),
        "target_center": final_step.get("target_center", grounding_summary.get("target_center")),
        "target_box": final_step.get("target_box", grounding_summary.get("target_box")),
        "locked_target_box": final_step.get("locked_target_box", grounding_summary.get("locked_target_box")),
        "target_bbox_shrink_for_grasp": final_step.get(
            "target_bbox_shrink_for_grasp",
            grounding_summary.get("target_bbox_shrink_for_grasp"),
        ),
        "grasp_target_box": final_step.get("grasp_target_box", grounding_summary.get("grasp_target_box")),
        "grasp_base_center": final_step.get("grasp_base_center", grounding_summary.get("grasp_base_center")),
        "target_image_radius_px": final_step.get("target_image_radius_px", grounding_summary.get("target_image_radius_px")),
        "radial_grasp_target_correction_enabled": bool(
            final_step.get(
                "radial_grasp_target_correction_enabled",
                grounding_summary.get("radial_grasp_target_correction_enabled", False),
            )
        ),
        "radial_grasp_target_correction_direction": final_step.get(
            "radial_grasp_target_correction_direction",
            grounding_summary.get("radial_grasp_target_correction_direction", "toward_image_center"),
        ),
        "radial_grasp_target_offset_px": final_step.get(
            "radial_grasp_target_offset_px",
            grounding_summary.get("radial_grasp_target_offset_px"),
        ),
        "grasp_target_center": final_step.get("grasp_target_center", grounding_summary.get("grasp_target_center")),
        "distance_to_target_center_px": final_step.get(
            "distance_to_target_center_px",
            grounding_summary.get("distance_to_target_center_px"),
        ),
        "distance_to_grasp_target_px": final_step.get(
            "distance_to_grasp_target_px",
            grounding_summary.get("distance_to_grasp_target_px"),
        ),
        "final_robot_state": final_robot_state,
        "ready_for_grasp": ready_for_grasp,
        "post_stop_grasp_sequence_enabled": bool(post_stop_grasp_sequence),
        "post_stop_grasp_primitives": list(resolved_post_stop_grasp_primitives),
        "preferred_post_stop_grasp_strategy": preferred_post_stop_grasp_strategy,
        "future_mainline_grasp_policies": list(FUTURE_MAINLINE_GRASP_POLICIES),
        "post_stop_grasp_executed": bool(post_stop_grasp_executed),
        "post_stop_grasp_results": post_stop_grasp_results,
        "post_stop_grasp_lowering_policy": post_stop_grasp_lowering_policy,
        "side_gap_policy_enabled": bool(side_gap_policy_summary.get("side_gap_policy_enabled", False)),
        "side_gap_frozen_experimental": bool(side_gap_policy_summary.get("side_gap_frozen_experimental", True)),
        "side_gap_frozen_note": side_gap_policy_summary.get("side_gap_frozen_note", SIDE_GAP_FROZEN_NOTE),
        "side_gap_camera_role": side_gap_policy_summary.get("side_gap_camera_role", side_gap_camera_role),
        "side_gap_target_gap_px": side_gap_policy_summary.get("side_gap_target_gap_px", side_gap_target_gap_px),
        "side_gap_max_lower_steps": side_gap_policy_summary.get("side_gap_max_lower_steps", side_gap_max_lower_steps),
        "side_gap_steps": list(side_gap_policy_summary.get("side_gap_steps", [])),
        "side_gap_before_px": side_gap_policy_summary.get("side_gap_before_px"),
        "side_gap_after_px": side_gap_policy_summary.get("side_gap_after_px"),
        "side_gap_selected_lower_primitive": side_gap_policy_summary.get("side_gap_selected_lower_primitive", ""),
        "side_gap_stop_reason": side_gap_policy_summary.get("side_gap_stop_reason", ""),
        "side_gap_close_executed": bool(side_gap_policy_summary.get("side_gap_close_executed", False)),
        "side_gap_close_on_success": bool(side_gap_policy_summary.get("side_gap_close_on_success", side_gap_close_on_success)),
        "side_target_detection": side_gap_policy_summary.get("side_target_detection", side_gap_target_detection),
        "side_gap_target_roi": side_gap_policy_summary.get("side_gap_target_roi", parsed_side_gap_target_roi),
        "side_gap_horizontal_margin_px": side_gap_policy_summary.get("side_gap_horizontal_margin_px", side_gap_horizontal_margin_px),
        "side_gap_blue_min_area": side_gap_policy_summary.get("side_gap_blue_min_area", side_gap_blue_min_area),
        "side_gap_blue_max_area": side_gap_policy_summary.get("side_gap_blue_max_area", side_gap_blue_max_area),
        "side_target_box": side_gap_policy_summary.get("side_target_box"),
        "side_target_center": side_gap_policy_summary.get("side_target_center"),
        "side_target_top": side_gap_policy_summary.get("side_target_top"),
        "side_target_bottom": side_gap_policy_summary.get("side_target_bottom"),
        "side_grasp_x_range": side_gap_policy_summary.get("side_grasp_x_range"),
        "side_horizontal_aligned": side_gap_policy_summary.get("side_horizontal_aligned"),
        "side_gap_gripper_tip_detection": side_gap_policy_summary.get("side_gap_gripper_tip_detection", side_gap_gripper_tip_detection),
        "side_gap_debug_white_tip_shape": bool(side_gap_policy_summary.get("side_gap_debug_white_tip_shape", side_gap_debug_white_tip_shape)),
        "side_white_tip_box": side_gap_policy_summary.get("side_white_tip_box"),
        "side_white_tip_center": side_gap_policy_summary.get("side_white_tip_center"),
        "side_white_tip_candidates": list(side_gap_policy_summary.get("side_white_tip_candidates", [])),
        "side_white_tip_reject_reasons": list(side_gap_policy_summary.get("side_white_tip_reject_reasons", [])),
        "side_gap_red_marker_min_area": side_gap_policy_summary.get("side_gap_red_marker_min_area", side_gap_red_marker_min_area),
        "side_gap_red_marker_max_area": side_gap_policy_summary.get("side_gap_red_marker_max_area", side_gap_red_marker_max_area),
        "side_gap_red_marker_max_above_target_px": side_gap_policy_summary.get("side_gap_red_marker_max_above_target_px", side_gap_red_marker_max_above_target_px),
        "side_gap_red_marker_max_below_target_px": side_gap_policy_summary.get("side_gap_red_marker_max_below_target_px", side_gap_red_marker_max_below_target_px),
        "side_gripper_tip_box": side_gap_policy_summary.get("side_gripper_tip_box"),
        "side_gripper_tip_center": side_gap_policy_summary.get("side_gripper_tip_center"),
        "side_horizontal_gap_px": side_gap_policy_summary.get("side_horizontal_gap_px"),
        "side_vertical_gap_px": side_gap_policy_summary.get("side_vertical_gap_px"),
        "side_gap_reject_reasons": list(side_gap_policy_summary.get("side_gap_reject_reasons", [])),
        "side_gap_debug_image_paths": list(side_gap_policy_summary.get("side_gap_debug_image_paths", [])),
        "final_state_after_grasp_sequence": final_state_after_grasp_sequence,
        "post_stop_grasp_recording_enabled": bool(record_post_stop_grasp_primitive),
        "recorded_post_stop_grasp_primitive": record_post_stop_grasp_primitive or "",
        "post_stop_grasp_recording": post_stop_grasp_recording_summary,
        "post_stop_grasp_record_mode": post_stop_grasp_record_mode,
        "post_stop_grasp_recording_success": bool((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_recording_success", False)),
        "post_stop_grasp_recording_max_abs_delta": (post_stop_grasp_recording_summary or {}).get("post_stop_grasp_recording_max_abs_delta"),
        "post_stop_grasp_recording_skipped_reason": str((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_recording_skipped_reason", "")),
        "post_stop_grasp_record_delay_s": float(post_stop_grasp_record_delay_s),
        "post_stop_grasp_record_seconds": float(post_stop_grasp_record_seconds),
        "post_stop_grasp_record_prefix_primitives": list((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_prefix_primitives", [])),
        "post_stop_grasp_record_prefix_results": list((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_prefix_results", [])),
        "post_stop_grasp_record_prefix_success": bool((post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_prefix_success", False)),
        "post_stop_grasp_record_start_after_prefix_state": (post_stop_grasp_recording_summary or {}).get("post_stop_grasp_record_start_after_prefix_state"),
        "teleop_mirror_enabled": bool((post_stop_grasp_recording_summary or {}).get("teleop_mirror_enabled", False)),
        "teleop_mirror_allowed_motors": list((post_stop_grasp_recording_summary or {}).get("teleop_mirror_allowed_motors", [])),
        "teleop_mirror_follower_start_state": (post_stop_grasp_recording_summary or {}).get("teleop_mirror_follower_start_state"),
        "teleop_mirror_follower_end_state": (post_stop_grasp_recording_summary or {}).get("teleop_mirror_follower_end_state"),
        "teleop_mirror_follower_deltas": list((post_stop_grasp_recording_summary or {}).get("teleop_mirror_follower_deltas", [])),
        "state_before_each_grasp_primitive": [item.get("state_before") for item in post_stop_grasp_results],
        "state_after_each_grasp_primitive": [item.get("state_after") for item in post_stop_grasp_results],
        "grasp_attempted": grasp_attempted,
        "motion_too_small_count": motion_too_small_count,
        "motion_warning": motion_warning,
        "completed": execution_error_type == "" and (
            state_machine_completed
            if selection_mode in {"state_machine", "vector_policy"}
            else (not grasp_phase_required or grasp_phase_completed or steps_executed >= max_steps)
        ),
        "execution_block_reason": execution_block_reason,
        "loop_break_reason": execution_block_reason,
        "execution_error_type": execution_error_type,
        "execution_error_message": execution_error_message,
        "action_to_send": (last_motion_result or {}).get("action_to_send"),
        "current_state_before": (last_motion_result or {}).get("current_state_before"),
        "current_state_after": (last_motion_result or {}).get("current_state_after"),
        "pre_primitive": pre_primitive or "",
        "pre_primitive_name": pre_primitive or "",
        "pre_primitive_source": resolved_pre_primitive_source,
        "auto_pre_primitive": bool(auto_pre_primitive),
        "resolved_pre_primitive": resolved_pre_primitive or "",
        "resolved_pre_primitive_source": resolved_pre_primitive_source,
        "calibration_return_to_pre_primitive": bool(calibration_return_to_pre_primitive),
        "calibration_config_valid": bool(calibration_config.get("calibration_config_valid", False)),
        "calibration_config_errors": list(calibration_config.get("calibration_config_errors", [])),
        "calibration_config_warnings": list(calibration_config.get("calibration_config_warnings", [])),
        "pre_primitive_execution_mode": (pre_motion_result or pre_primitive_preset or {}).get("execution_mode") or "",
        "pre_primitive_target_state": (pre_motion_result or pre_primitive_preset or {}).get("target_state"),
        "pre_primitive_state_before": (pre_motion_result or {}).get("current_state_before"),
        "pre_primitive_state_after": (pre_motion_result or {}).get("current_state_after"),
        "pre_primitive_abs_error_after": (pre_motion_result or {}).get("abs_error_after"),
        "target_lock_timing": target_lock_timing,
        "pre_primitive_target_lock_attempted": pre_primitive_target_lock_attempted,
        "pre_primitive_target_lock_success": pre_primitive_target_lock_success,
        "pre_primitive_locked_target_bbox_xyxy": (
            (pre_primitive_target_lock_summary or {}).get("locked_target_bbox_xyxy")
            or locked_target_state.get("locked_target_bbox_xyxy")
            if pre_primitive_target_lock_success
            else None
        ),
        "pre_primitive_locked_target_center_xy": (
            (pre_primitive_target_lock_summary or {}).get("locked_target_center_xy")
            or locked_target_state.get("locked_target_center_xy")
            if pre_primitive_target_lock_success
            else None
        ),
        "main_primitive": force_primitive or "",
        "main_primitive_execution_mode": (main_motion_result or last_motion_result or {}).get("execution_mode") or "",
        "main_primitive_action_to_send": (main_motion_result or last_motion_result or {}).get("action_to_send"),
        "main_primitive_action_before_lock": (main_motion_result or last_motion_result or {}).get("action_before_lock"),
        "main_primitive_action_after_lock": (main_motion_result or last_motion_result or {}).get("action_after_lock"),
        "main_primitive_state_before": (main_motion_result or last_motion_result or {}).get("current_state_before"),
        "main_primitive_state_after": (main_motion_result or last_motion_result or {}).get("current_state_after"),
        "main_primitive_abs_error_after": (main_motion_result or last_motion_result or {}).get("abs_error_after"),
        "abs_error_before": (main_motion_result or last_motion_result or {}).get("abs_error_before"),
        "abs_error_after_move": (main_motion_result or last_motion_result or {}).get("abs_error_after_move"),
        "abs_error_after_hold": (main_motion_result or last_motion_result or {}).get("abs_error_after_hold") or (main_motion_result or last_motion_result or {}).get("abs_error_after"),
        "abs_error_after": (main_motion_result or last_motion_result or {}).get("abs_error_after"),
        "motor_filter_applied": (main_motion_result or last_motion_result or {}).get("motor_filter_applied"),
        "absolute_pose_duration_s": (main_motion_result or last_motion_result or {}).get("absolute_pose_duration_s")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_duration_s") is not None
        else (absolute_pose_duration_s if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "absolute_pose" else None),
        "absolute_pose_hold_s": (main_motion_result or last_motion_result or {}).get("absolute_pose_hold_s")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_hold_s") is not None
        else (absolute_pose_hold_s if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "absolute_pose" else None),
        "absolute_pose_control_hz": (main_motion_result or last_motion_result or {}).get("absolute_pose_control_hz")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_control_hz") is not None
        else (absolute_pose_control_hz if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "absolute_pose" else None),
        "absolute_pose_tolerance": (main_motion_result or last_motion_result or {}).get("absolute_pose_tolerance")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_tolerance") is not None
        else absolute_pose_tolerance,
        "absolute_pose_send_mode": (main_motion_result or last_motion_result or {}).get("absolute_pose_send_mode")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_send_mode") is not None
        else (absolute_pose_send_mode if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "absolute_pose" else None),
        "absolute_pose_wait_until_reached": (main_motion_result or last_motion_result or {}).get("absolute_pose_wait_until_reached")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_wait_until_reached") is not None
        else (absolute_pose_wait_until_reached if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "absolute_pose" else None),
        "absolute_pose_reached": (main_motion_result or last_motion_result or {}).get("absolute_pose_reached")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_reached") is not None
        else None,
        "absolute_pose_reach_wait_s": (main_motion_result or last_motion_result or {}).get("absolute_pose_reach_wait_s")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_reach_wait_s") is not None
        else None,
        "absolute_pose_reach_tolerance": (main_motion_result or last_motion_result or {}).get("absolute_pose_reach_tolerance")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_reach_tolerance") is not None
        else (absolute_pose_reach_tolerance if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "absolute_pose" else None),
        "absolute_pose_max_wait_s": (main_motion_result or last_motion_result or {}).get("absolute_pose_max_wait_s")
        if (main_motion_result or last_motion_result or {}).get("absolute_pose_max_wait_s") is not None
        else (absolute_pose_max_wait_s if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "absolute_pose" else None),
        "absolute_pose_abs_error_after_wait": (main_motion_result or last_motion_result or {}).get("absolute_pose_abs_error_after_wait"),
        "absolute_pose_direct_sent": (main_motion_result or last_motion_result or {}).get("absolute_pose_direct_sent"),
        "absolute_pose_duration_ignored": (main_motion_result or last_motion_result or {}).get("absolute_pose_duration_ignored"),
        "relative_delta_duration_s": (main_motion_result or last_motion_result or {}).get("relative_delta_duration_s")
        if (main_motion_result or last_motion_result or {}).get("relative_delta_duration_s") is not None
        else (relative_delta_duration_s if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "relative_delta" else None),
        "relative_delta_control_hz": (main_motion_result or last_motion_result or {}).get("relative_delta_control_hz")
        if (main_motion_result or last_motion_result or {}).get("relative_delta_control_hz") is not None
        else (relative_delta_control_hz if _primitive_execution_mode(planned_sequence[-1] if planned_sequence else None) == "relative_delta" else None),
        "send_action_count": (main_motion_result or last_motion_result or {}).get("send_action_count"),
        "move_send_action_count": (main_motion_result or last_motion_result or {}).get("move_send_action_count"),
        "hold_send_action_count": (main_motion_result or last_motion_result or {}).get("hold_send_action_count"),
        "relative_delta_send_action_count": (main_motion_result or last_motion_result or {}).get("relative_delta_send_action_count"),
        "relative_delta_first_action_sent_at": (main_motion_result or last_motion_result or {}).get("relative_delta_first_action_sent_at"),
        "relative_delta_last_action_sent_at": (main_motion_result or last_motion_result or {}).get("relative_delta_last_action_sent_at"),
        "current_state_before_relative": (main_motion_result or last_motion_result or {}).get("current_state_before_relative"),
        "current_state_after_relative": (main_motion_result or last_motion_result or {}).get("current_state_after_relative"),
        "abs_error_after_relative": (main_motion_result or last_motion_result or {}).get("abs_error_after_relative"),
        "locked_motors": resolved_locked_motors,
        "lock_source_primitive": lock_source_primitive,
        "lock_source_target_state": lock_source_target_state if lock_source_target_state is not None else (pre_motion_result or pre_primitive_preset or {}).get("target_state"),
        "lock_applied": bool(resolved_locked_motors and (main_motion_result or last_motion_result or {}).get("lock_applied")),
        "lock_skipped_reason": (main_motion_result or last_motion_result or {}).get("lock_skipped_reason") or lock_skipped_reason,
        "first_action_sent_at": (main_motion_result or last_motion_result or {}).get("first_action_sent_at"),
        "last_action_sent_at": (main_motion_result or last_motion_result or {}).get("last_action_sent_at"),
        "observed_state_samples": (main_motion_result or last_motion_result or {}).get("observed_state_samples"),
        "max_abs_error_joint_before": (main_motion_result or last_motion_result or {}).get("max_abs_error_joint_before"),
        "max_abs_error_joint_after": (main_motion_result or last_motion_result or {}).get("max_abs_error_joint_after"),
        "per_joint_error_before": (main_motion_result or last_motion_result or {}).get("per_joint_error_before"),
        "per_joint_error_after": (main_motion_result or last_motion_result or {}).get("per_joint_error_after"),
        "state_classification": (last_state_machine_context or {}).get("state_classification", {}),
        "state_machine_phase": (last_state_machine_context or {}).get("state_machine_phase", ""),
        "state_machine_selected_primitive": (last_state_machine_context or {}).get("selected_primitive", ""),
        "state_machine_reason": (last_state_machine_context or {}).get("state_machine_reason", ""),
        "primitive_vector_map_path": str(primitive_vector_map_path or ""),
        "vector_policy_min_improvement_px": float(vector_policy_min_improvement_px),
        "vector_policy_stop_distance_px": float(vector_policy_stop_distance_px),
        "vector_policy_current_error_xy": (last_state_machine_context or {}).get("vector_policy_current_error_xy"),
        "vector_policy_current_distance_px": (last_state_machine_context or {}).get("vector_policy_current_distance_px"),
        "vector_policy_candidates": (last_state_machine_context or {}).get("vector_policy_candidates", []),
        "vector_policy_selected_primitive": (last_state_machine_context or {}).get("vector_policy_selected_primitive", ""),
        "vector_policy_best_predicted_distance_px": (last_state_machine_context or {}).get("vector_policy_best_predicted_distance_px"),
        "vector_policy_improvement_px": (last_state_machine_context or {}).get("vector_policy_improvement_px"),
        "vector_policy_stop_reason": (last_state_machine_context or {}).get("vector_policy_stop_reason", ""),
        "vector_policy_target_center_xy": (last_state_machine_context or {}).get("vector_policy_target_center_xy"),
        "invert_horizontal_primitives": bool(invert_horizontal_primitives),
        "horizontal_primitive_expected_image_direction": _expected_horizontal_image_direction_for_primitive(
            (last_state_machine_context or {}).get("selected_primitive", ""),
            invert_horizontal_primitives=invert_horizontal_primitives,
        ),
        "grounding_phase": grounding_summary.get("grounding_phase", grounding_summary.get("phase", "")),
        "grounding_dry_run": grounding_summary.get("grounding_dry_run", grounding_summary.get("dry_run")),
        "scene_observer_image_mode": grounding_summary.get("scene_observer_image_mode", "original"),
        "original_image_path": grounding_summary.get("original_image_path", grounding_summary.get("capture_path", "")),
        "detection_debug_image_path": grounding_summary.get("detection_debug_image_path", ""),
        "annotated_image_path": grounding_summary.get("annotated_image_path", ""),
        "vlm_candidate_image_path": grounding_summary.get("vlm_candidate_image_path", ""),
        "relation_crop_path": grounding_summary.get("relation_crop_path", ""),
        "image_path": grounding_summary.get("image_path", ""),
        "capture_path": grounding_summary.get("capture_path", grounding_summary.get("image_path", "")),
        "camera_index": grounding_summary.get("camera_index"),
        "camera_profile": grounding_summary.get("camera_profile", resolved_camera_profile),
        "camera_profiles_path": str(camera_profiles_path or DEFAULT_CAMERA_PROFILES_PATH),
        "geometry_camera": grounding_summary.get("geometry_camera", resolved_geometry_camera),
        "enabled_camera_roles": grounding_summary.get("enabled_camera_roles", enabled_camera_roles),
        "resolved_camera_profile": grounding_summary.get("resolved_camera_profile", resolved_config_debug["resolved_camera_profile"]),
        "resolved_geometry_camera": grounding_summary.get("resolved_geometry_camera", resolved_config_debug["resolved_geometry_camera"]),
        "resolved_enabled_camera_roles": grounding_summary.get(
            "resolved_enabled_camera_roles", resolved_config_debug["resolved_enabled_camera_roles"]
        ),
        "resolved_top_internal_role": grounding_summary.get(
            "resolved_top_internal_role", resolved_config_debug["resolved_top_internal_role"]
        ),
        "resolved_top_remote_role": grounding_summary.get(
            "resolved_top_remote_role", resolved_config_debug["resolved_top_remote_role"]
        ),
        "resolved_top_server_address": grounding_summary.get(
            "resolved_top_server_address", resolved_config_debug["resolved_top_server_address"]
        ),
        "resolved_top_port": grounding_summary.get("resolved_top_port", resolved_config_debug["resolved_top_port"]),
        "resolved_target_profile_name": grounding_summary.get(
            "resolved_target_profile_name", resolved_config_debug["resolved_target_profile_name"]
        ),
        "vlm_selection_frequency": grounding_summary.get(
            "vlm_selection_frequency", DEFAULT_VLM_SELECTION_FREQUENCY
        ),
        "vlm_called_this_step": bool(grounding_summary.get("vlm_called_this_step", False)),
        "vlm_call_reason": grounding_summary.get("vlm_call_reason", ""),
        "target_selection_source": grounding_summary.get("target_selection_source", ""),
        "marker_selection_source": grounding_summary.get("marker_selection_source", ""),
        "previous_marker_center_xy": grounding_summary.get("previous_marker_center_xy"),
        "marker_tracking_distance_px": grounding_summary.get("marker_tracking_distance_px"),
        "marker_tracking_confidence": grounding_summary.get("marker_tracking_confidence", 0.0),
        "marker_lost_count": grounding_summary.get("marker_lost_count", 0),
        "marker_reacquire_requested": bool(grounding_summary.get("marker_reacquire_requested", False)),
        "camera_results": grounding_summary.get("camera_results", {}),
        "camera_preflight": grounding_summary.get(
            "camera_preflight",
            [
                {
                    "camera_role": result.get("role"),
                    "source_type": result.get("source_type"),
                    "camera_index": result.get("camera_index"),
                    "stream_url": result.get("stream_url"),
                    "frame_width": result.get("frame_width", 0),
                    "frame_height": result.get("frame_height", 0),
                    "mean_brightness": result.get("mean_brightness"),
                    "preflight_image_path": result.get("image_path", ""),
                    "available": bool(result.get("available", False)),
                }
                for result in preflight_capture_results.get("camera_results", {}).values()
            ],
        ),
        "camera_warnings": grounding_summary.get("camera_warnings", preflight_camera_warnings),
        "top_frame_path": grounding_summary.get("top_frame_path", ""),
        "hand_frame_path": grounding_summary.get("hand_frame_path", ""),
        "side_frame_path": grounding_summary.get("side_frame_path", ""),
        "top_source_type": grounding_summary.get("top_source_type", ""),
        "hand_source_type": grounding_summary.get("hand_source_type", ""),
        "side_source_type": grounding_summary.get("side_source_type", ""),
        "top_frame_available": grounding_summary.get("top_frame_available", False),
        "hand_frame_available": grounding_summary.get("hand_frame_available", False),
        "side_frame_available": grounding_summary.get("side_frame_available", False),
        "top_frame_width": grounding_summary.get("top_frame_width", 0),
        "top_frame_height": grounding_summary.get("top_frame_height", 0),
        "hand_frame_width": grounding_summary.get("hand_frame_width", 0),
        "hand_frame_height": grounding_summary.get("hand_frame_height", 0),
        "side_frame_width": grounding_summary.get("side_frame_width", 0),
        "side_frame_height": grounding_summary.get("side_frame_height", 0),
        "top_mean_brightness": grounding_summary.get("top_mean_brightness"),
        "hand_mean_brightness": grounding_summary.get("hand_mean_brightness"),
        "side_mean_brightness": grounding_summary.get("side_mean_brightness"),
        "top_camera_available": grounding_summary.get("top_camera_available", False),
        "hand_camera_available": grounding_summary.get("hand_camera_available", False),
        "side_camera_available": grounding_summary.get("side_camera_available", False),
        "cv_pen_seed_candidates": grounding_summary.get(
            "cv_pen_seed_candidates", grounding_summary.get("cv_pen_candidates", [])
        ),
        "cv_pen_candidates": grounding_summary.get("cv_pen_candidates", []),
        "cv_target_candidates": grounding_summary.get(
            "cv_target_candidates", grounding_summary.get("cv_pen_candidates", [])
        ),
        "cv_gripper_marker_candidates": grounding_summary.get("cv_gripper_marker_candidates", []),
        "num_pen_blue_mask_pixels": grounding_summary.get("num_pen_blue_mask_pixels", 0),
        "num_pen_contours_raw": grounding_summary.get("num_pen_contours_raw", 0),
        "rejected_pen_candidates": grounding_summary.get("rejected_pen_candidates", []),
        "num_marker_mask_pixels": grounding_summary.get("num_marker_mask_pixels", 0),
        "num_marker_contours_raw": grounding_summary.get("num_marker_contours_raw", 0),
        "num_marker_candidates_before_size_filter": grounding_summary.get("num_marker_candidates_before_size_filter", 0),
        "num_marker_candidates_before_roi": grounding_summary.get("num_marker_candidates_before_roi", 0),
        "num_marker_candidates_after_roi": grounding_summary.get("num_marker_candidates_after_roi", 0),
        "rejected_gripper_marker_candidates": grounding_summary.get("rejected_gripper_marker_candidates", []),
        "num_pen_blue_mask_pixels": grounding_summary.get("num_pen_blue_mask_pixels", 0),
        "num_pen_contours_raw": grounding_summary.get("num_pen_contours_raw", 0),
        "rejected_pen_candidates": grounding_summary.get("rejected_pen_candidates", []),
        "num_marker_mask_pixels": grounding_summary.get("num_marker_mask_pixels", 0),
        "num_marker_contours_raw": grounding_summary.get("num_marker_contours_raw", 0),
        "num_marker_candidates_before_size_filter": grounding_summary.get("num_marker_candidates_before_size_filter", 0),
        "num_marker_candidates_before_roi": grounding_summary.get("num_marker_candidates_before_roi", 0),
        "num_marker_candidates_after_roi": grounding_summary.get("num_marker_candidates_after_roi", 0),
        "rejected_gripper_marker_candidates": grounding_summary.get("rejected_gripper_marker_candidates", []),
        "vlm_selected_pen_seed_candidate_id": grounding_summary.get("vlm_selected_pen_seed_candidate_id"),
        "vlm_selected_target_candidate_id": grounding_summary.get("vlm_selected_target_candidate_id"),
        "vlm_selected_pen_candidate_id": grounding_summary.get("vlm_selected_pen_candidate_id"),
        "vlm_selected_gripper_marker_candidate_id": grounding_summary.get("vlm_selected_gripper_marker_candidate_id"),
        "vlm_candidate_selection_confidence": grounding_summary.get("vlm_candidate_selection_confidence", 0.0),
        "vlm_candidate_selection_reason": grounding_summary.get("vlm_candidate_selection_reason", ""),
        "vlm_target_candidate_confidence": grounding_summary.get("vlm_target_candidate_confidence", 0.0),
        "vlm_target_candidate_reason": grounding_summary.get("vlm_target_candidate_reason", ""),
        "vlm_pen_candidate_confidence": grounding_summary.get("vlm_pen_candidate_confidence", 0.0),
        "vlm_pen_candidate_reason": grounding_summary.get("vlm_pen_candidate_reason", ""),
        "vlm_gripper_marker_candidate_confidence": grounding_summary.get(
            "vlm_gripper_marker_candidate_confidence", 0.0
        ),
        "vlm_gripper_marker_candidate_reason": grounding_summary.get(
            "vlm_gripper_marker_candidate_reason", ""
        ),
        "target_candidate_valid": grounding_summary.get("target_candidate_valid", False),
        "pen_candidate_valid": grounding_summary.get("pen_candidate_valid", False),
        "gripper_marker_candidate_valid": grounding_summary.get("gripper_marker_candidate_valid", False),
        "selected_target_center_xy": grounding_summary.get("selected_target_center_xy"),
        "selected_target_bbox_xyxy": grounding_summary.get("selected_target_bbox_xyxy"),
        "selected_pen_seed_center_xy": grounding_summary.get("selected_pen_seed_center_xy"),
        "selected_pen_center_xy": grounding_summary.get("selected_pen_center_xy"),
        "selected_pen_bbox_xyxy": grounding_summary.get("selected_pen_bbox_xyxy"),
        "selected_gripper_marker_center_xy": grounding_summary.get("selected_gripper_marker_center_xy"),
        "selected_gripper_marker_bbox_xyxy": grounding_summary.get("selected_gripper_marker_bbox_xyxy"),
        "selected_marker_distance_px": grounding_summary.get("selected_marker_distance_px"),
        "target_candidate_visible_cv": grounding_summary.get("target_candidate_visible_cv", False),
        "target_candidate_center_xy": grounding_summary.get("target_candidate_center_xy"),
        "target_candidate_bbox_xyxy": grounding_summary.get("target_candidate_bbox_xyxy"),
        "target_candidate_angle_deg": grounding_summary.get("target_candidate_angle_deg"),
        "target_candidate_detection_reason": grounding_summary.get("target_candidate_detection_reason", ""),
        "pen_visible_cv": grounding_summary.get("pen_visible_cv", False),
        "pen_center_xy": grounding_summary.get("pen_center_xy"),
        "pen_bbox_xyxy": grounding_summary.get("pen_bbox_xyxy"),
        "pen_angle_deg": grounding_summary.get("pen_angle_deg"),
        "estimated_pen_bbox_xyxy": grounding_summary.get("estimated_pen_bbox_xyxy"),
        "estimated_pen_center_xy": grounding_summary.get("estimated_pen_center_xy"),
        "estimated_pen_axis_angle_deg": grounding_summary.get("estimated_pen_axis_angle_deg"),
        "estimated_pen_length_px": grounding_summary.get("estimated_pen_length_px"),
        "pen_extent_estimation_reason": grounding_summary.get("pen_extent_estimation_reason", ""),
        "pen_detection_reason": grounding_summary.get("pen_detection_reason", ""),
        "gripper_marker_visible_cv": grounding_summary.get("gripper_marker_visible_cv", False),
        "gripper_marker_visible": grounding_summary.get("gripper_marker_visible", False),
        "gripper_marker_center_xy": grounding_summary.get("gripper_marker_center_xy"),
        "gripper_marker_bbox_xyxy": grounding_summary.get("gripper_marker_bbox_xyxy"),
        "gripper_marker_detection_reason": grounding_summary.get("gripper_marker_detection_reason", ""),
        "pen_gripper_distance_px": grounding_summary.get("pen_gripper_distance_px"),
        "gripper_marker_relative_to_pen": grounding_summary.get("gripper_marker_relative_to_pen", "unknown"),
        "pregrasp_geometry_candidate": grounding_summary.get("pregrasp_geometry_candidate", False),
        "pregrasp_geometry_reason": grounding_summary.get("pregrasp_geometry_reason", ""),
        "pregrasp_dx_px": grounding_summary.get("pregrasp_dx_px"),
        "pregrasp_dy_px": grounding_summary.get("pregrasp_dy_px"),
        "x_align_threshold_px": grounding_summary.get(
            "x_align_threshold_px", DEFAULT_PREGRASP_X_ALIGN_THRESHOLD_PX
        ),
        "y_align_threshold_px": grounding_summary.get(
            "y_align_threshold_px", DEFAULT_PREGRASP_Y_ALIGN_THRESHOLD_PX
        ),
        "pregrasp_overlap_margin_x_px": grounding_summary.get(
            "pregrasp_overlap_margin_x_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_X_PX
        ),
        "pregrasp_overlap_margin_y_px": grounding_summary.get(
            "pregrasp_overlap_margin_y_px", DEFAULT_PREGRASP_OVERLAP_MARGIN_Y_PX
        ),
        "stop_dx_threshold_px": grounding_summary.get("stop_dx_threshold_px", DEFAULT_STOP_DX_THRESHOLD_PX),
        "stop_dy_threshold_px": grounding_summary.get("stop_dy_threshold_px", DEFAULT_STOP_DY_THRESHOLD_PX),
        "selected_geometry_action": grounding_summary.get("selected_geometry_action", ""),
        "dx_before_action": (steps[-1].get("dx_before_action") if steps else grounding_summary.get("pregrasp_dx_px")),
        "dy_before_action": (steps[-1].get("dy_before_action") if steps else grounding_summary.get("pregrasp_dy_px")),
        "dx_after_action": steps[-1].get("dx_after_action") if steps else None,
        "dy_after_action": steps[-1].get("dy_after_action") if steps else None,
        "horizontal_error_reduced": steps[-1].get("horizontal_error_reduced") if steps else None,
        "executed_primitive_name": steps[-1].get("executed_primitive_name") if steps else "",
        "action_would_execute": grounding_summary.get(
            "selected_geometry_action", grounding_summary.get("geometry_action", "")
        ),
        "dry_run_motion_executed": False if dry_run else steps_executed > 0,
        "geometry_action": grounding_summary.get(
            "geometry_action", grounding_summary.get("selected_geometry_action", "")
        ),
        "state_machine_stop_reason": grounding_summary.get("state_machine_stop_reason", ""),
        "stop_reason": grounding_summary.get(
            "stop_reason", grounding_summary.get("state_machine_stop_reason", "")
        ),
        "expanded_selected_pen_bbox_xyxy": grounding_summary.get("expanded_selected_pen_bbox_xyxy"),
        "expanded_locked_target_bbox_xyxy": grounding_summary.get("expanded_locked_target_bbox_xyxy"),
        "gripper_marker_center_inside_expanded_pen_bbox": grounding_summary.get(
            "gripper_marker_center_inside_expanded_pen_bbox", False
        ),
        "inside_expanded_bbox": grounding_summary.get("inside_expanded_bbox", False),
        "center_stop_condition_met": grounding_summary.get("center_stop_condition_met", False),
        "marker_passed_target_y": grounding_summary.get("marker_passed_target_y", False),
                "target_profile_name": grounding_summary.get("target_profile_name", DEFAULT_TARGET_PROFILE_NAME),
                "target_grounding_mode": target_grounding_mode,
                "grounding_target_profile_used": bool(grounding_target_profile_used),
                "grounding_target_profile_name": (
                    grounding_summary.get("target_profile_name", DEFAULT_TARGET_PROFILE_NAME)
                    if grounding_target_profile_used
                    else ""
                ),
                "motion_target_profile_name": str(motion_stack_target_profile.get("profile_name", "")),
                "motion_target_profile_used": bool(motion_stack_target_profile.get("profile_name")),
                "target_profile_used": bool(grounding_target_profile_used),
                "target_profile_mode": (
                    "profile_cv"
                    if target_grounding_mode == "profile_cv"
                    else (
                        "candidate_anchor_only"
                        if target_grounding_mode == "vlm_candidate_anchor"
                        else ("grounding_dino_anchor_only" if target_grounding_mode == "grounding_dino_anchor" else "grid_anchor_only")
                    )
                ),
        "vlm_grid_anchor_valid": bool((vlm_grid_anchor_result or {}).get("vlm_grid_anchor_valid", False)),
        "vlm_grid_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_cell"),
        "vlm_grid_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_confidence"),
        "vlm_grid_anchor_reason": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_reason", ""),
        "vlm_grid_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_center_xy"),
        "vlm_grid_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_debug_image_path"),
        "vlm_grid_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_raw_response", ""),
        "vlm_grid_anchor_parse_error": (vlm_grid_anchor_result or {}).get("vlm_grid_anchor_parse_error", ""),
        "vlm_coarse_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_cell"),
        "vlm_coarse_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_confidence"),
        "vlm_coarse_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_center_xy"),
        "vlm_coarse_anchor_cell_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_cell_bbox_xyxy"),
        "vlm_coarse_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_debug_image_path"),
        "vlm_coarse_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_coarse_anchor_raw_response", ""),
        "vlm_fine_anchor_cell": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_cell"),
        "vlm_fine_anchor_confidence": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_confidence"),
        "vlm_fine_anchor_center_xy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_center_xy"),
        "vlm_fine_anchor_crop_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_crop_bbox_xyxy"),
        "vlm_fine_anchor_context_crop_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_context_crop_bbox_xyxy"),
        "vlm_fine_anchor_grid_roi_bbox_xyxy": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_grid_roi_bbox_xyxy"),
        "vlm_fine_anchor_inside_coarse_cell": bool((vlm_grid_anchor_result or {}).get("vlm_fine_anchor_inside_coarse_cell", False)),
        "vlm_fine_anchor_debug_image_path": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_debug_image_path"),
        "vlm_fine_anchor_raw_response": (vlm_grid_anchor_result or {}).get("vlm_fine_anchor_raw_response", ""),
        **_grounding_dino_summary_fields(grounding_dino_anchor_result),
        "target_grounding_failed": (
            (vlm_candidate_anchor_result or {}).get("target_grounding_failed")
            if target_grounding_mode == "vlm_candidate_anchor"
            else (
                (grounding_dino_anchor_result or {}).get("target_grounding_failed")
                if target_grounding_mode == "grounding_dino_anchor"
                else (vlm_grid_anchor_result or {}).get("target_grounding_failed")
            )
        ),
        "target_search_roi": (
            (grounding_dino_anchor_result or {}).get("target_search_roi")
            or
            (vlm_candidate_anchor_result or {}).get("target_search_roi")
            or parsed_target_search_roi
            or (list(DEFAULT_VLM_CANDIDATE_ANCHOR_TARGET_SEARCH_ROI) if target_grounding_mode == "vlm_candidate_anchor" else None)
        ),
        "excluded_regions": (vlm_candidate_anchor_result or {}).get("excluded_regions", parsed_excluded_regions),
        "candidate_anchor_debug_image_path": (vlm_candidate_anchor_result or {}).get("candidate_anchor_debug_image_path"),
        "full_scene_candidate_image_path": (vlm_candidate_anchor_result or {}).get("full_scene_candidate_image_path"),
        "candidate_crop_contact_sheet_path": (vlm_candidate_anchor_result or {}).get("candidate_crop_contact_sheet_path"),
        "candidate_ids": list((vlm_candidate_anchor_result or {}).get("candidate_ids", [])),
        "candidate_bboxes": list((vlm_candidate_anchor_result or {}).get("candidate_bboxes", [])),
        "candidate_centers": list((vlm_candidate_anchor_result or {}).get("candidate_centers", [])),
        "candidate_features": list((vlm_candidate_anchor_result or {}).get("candidate_features", [])),
        "candidate_color_candidates": list((vlm_candidate_anchor_result or {}).get("candidate_color_candidates", [])),
        "candidate_merge_info": list((vlm_candidate_anchor_result or {}).get("candidate_merge_info", [])),
        "candidate_count_total": int((vlm_candidate_anchor_result or {}).get("candidate_count_total", 0) or 0),
        "candidate_count_sent_to_vlm": int((vlm_candidate_anchor_result or {}).get("candidate_count_sent_to_vlm", 0) or 0),
        "candidate_ids_sent_to_vlm": list((vlm_candidate_anchor_result or {}).get("candidate_ids_sent_to_vlm", [])),
        "vlm_prompt_token_estimate": int((vlm_candidate_anchor_result or {}).get("vlm_prompt_token_estimate", 0) or 0),
        "vlm_candidate_anchor_raw_response": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_raw_response", ""),
        "vlm_candidate_anchor_parse_error": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_parse_error", ""),
        "vlm_candidate_anchor_image_paths_requested": list((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_paths_requested", [])),
        "vlm_candidate_anchor_image_paths_used": list((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_paths_used", [])),
        "vlm_candidate_anchor_image_file_sizes": dict((vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_image_file_sizes", {})),
        "vlm_candidate_anchor_prompt_text_path": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_prompt_text_path"),
        "vlm_candidate_anchor_error": (vlm_candidate_anchor_result or {}).get("vlm_candidate_anchor_error", ""),
        "selected_candidate_id": (vlm_candidate_anchor_result or {}).get("selected_candidate_id"),
        "selected_candidate_confidence": (vlm_candidate_anchor_result or {}).get("selected_candidate_confidence"),
        "selected_candidate_target_match": (vlm_candidate_anchor_result or {}).get("selected_candidate_target_match"),
        "selected_candidate_center_xy": (vlm_candidate_anchor_result or {}).get("selected_candidate_center_xy"),
        "selected_candidate_bbox_xyxy": (vlm_candidate_anchor_result or {}).get("selected_candidate_bbox_xyxy"),
        "auto_target_profile_enabled": bool(auto_target_profile_enabled),
        "auto_target_profile_path": (auto_target_profile_result or {}).get("auto_target_profile_path"),
        "auto_target_profile_save": bool(auto_target_profile_save),
        "auto_target_profile_output": str(auto_target_profile_output_path or ""),
        "auto_target_bootstrap_mode": str((auto_target_profile_result or {}).get("auto_target_bootstrap_mode", auto_target_bootstrap_mode)),
        "auto_target_bootstrap_output": str((auto_target_profile_result or {}).get("auto_target_bootstrap_output", auto_target_bootstrap_output)),
        "auto_candidate_source": (auto_target_profile_result or {}).get("auto_candidate_source", auto_target_candidate_source),
        "auto_target_anchor_valid": bool((auto_target_profile_result or {}).get("auto_target_anchor_valid", False)),
        "auto_target_anchor_center_xy": (auto_target_profile_result or {}).get("auto_target_anchor_center_xy"),
        "auto_target_seed_bbox_xyxy": (auto_target_profile_result or {}).get("auto_target_seed_bbox_xyxy"),
        "auto_target_object_bbox_xyxy": (auto_target_profile_result or {}).get("auto_target_object_bbox_xyxy"),
        "auto_target_profile_usable_for_motion": bool((auto_target_profile_result or {}).get("auto_target_profile_usable_for_motion", False)),
        "auto_target_profile_usable_for_saving": bool((auto_target_profile_result or {}).get("auto_target_profile_usable_for_saving", False)),
        "auto_target_vlm_bootstrap": bool(auto_target_vlm_bootstrap),
        "vlm_bootstrap_selected_candidate_id": (auto_target_profile_result or {}).get("vlm_bootstrap_selected_candidate_id"),
        "vlm_bootstrap_bbox_xyxy": (auto_target_profile_result or {}).get("vlm_bootstrap_bbox_xyxy"),
        "auto_target_expanded_bbox_xyxy": (auto_target_profile_result or {}).get("auto_target_expanded_bbox_xyxy"),
        "vlm_bootstrap_attributes": (auto_target_profile_result or {}).get("vlm_bootstrap_attributes"),
        "vlm_bootstrap_raw_response": (auto_target_profile_result or {}).get("vlm_bootstrap_raw_response", ""),
        "vlm_bootstrap_parse_error": (auto_target_profile_result or {}).get("vlm_bootstrap_parse_error", ""),
        "vlm_bootstrap_candidate_ids_available": list((auto_target_profile_result or {}).get("vlm_bootstrap_candidate_ids_available", [])),
        "auto_candidate_ids": list((auto_target_profile_result or {}).get("auto_candidate_ids", [])),
        "auto_candidate_bboxes": list((auto_target_profile_result or {}).get("auto_candidate_bboxes", [])),
        "auto_candidate_scores": list((auto_target_profile_result or {}).get("auto_candidate_scores", [])),
        "selected_detector_mode": str((auto_target_profile_result or {}).get("selected_detector_mode", "")),
        "auto_hsv_ranges": (auto_target_profile_result or {}).get("auto_hsv_ranges"),
        "auto_area_range_px": (auto_target_profile_result or {}).get("auto_area_range_px"),
        "auto_aspect_ratio_range": (auto_target_profile_result or {}).get("auto_aspect_ratio_range"),
        "auto_profile_confidence": (auto_target_profile_result or {}).get("auto_profile_confidence"),
        "auto_profile_quality_checks": (auto_target_profile_result or {}).get("auto_profile_quality_checks"),
        "auto_profile_reject_reasons": list((auto_target_profile_result or {}).get("auto_profile_reject_reasons", [])),
        "auto_color_consistency": (auto_target_profile_result or {}).get("auto_color_consistency"),
        "auto_bbox_size_score": (auto_target_profile_result or {}).get("auto_bbox_size_score"),
        "auto_color_separation_score": (auto_target_profile_result or {}).get("auto_color_separation_score"),
        "auto_target_profile_generation_failed": (auto_target_profile_result or {}).get("auto_target_profile_generation_failed"),
        "auto_target_crop_image_path": str((auto_target_profile_result or {}).get("auto_target_crop_image_path", "")),
        "auto_target_mask_image_path": str((auto_target_profile_result or {}).get("auto_target_mask_image_path", "")),
        "auto_candidate_debug_image_path": (auto_target_profile_result or {}).get("auto_candidate_debug_image_path"),
        "auto_profile_debug_image_path": (auto_target_profile_result or {}).get("auto_profile_debug_image_path"),
        "target_label": grounding_summary.get("target_label", target_name or "target object"),
        "locked_target_bbox_xyxy": grounding_summary.get("locked_target_bbox_xyxy"),
        "locked_target_center_xy": grounding_summary.get("locked_target_center_xy"),
        "locked_target_source": (
            (grounding_dino_anchor_result or {}).get("locked_target_source")
            if target_grounding_mode == "grounding_dino_anchor"
            else (
            (vlm_candidate_anchor_result or {}).get("locked_target_source")
            if target_grounding_mode == "vlm_candidate_anchor"
            else (vlm_grid_anchor_result or {}).get("locked_target_source")
            )
        ) or grounding_summary.get("locked_target_source_phase", ""),
        "locked_target_source_step": grounding_summary.get("locked_target_source_step"),
        "locked_target_source_phase": grounding_summary.get("locked_target_source_phase", ""),
        "locked_target_confidence": grounding_summary.get("locked_target_confidence"),
        "locked_target_active": grounding_summary.get("locked_target_active", False),
        "geometry_uses_locked_target": grounding_summary.get("geometry_uses_locked_target", False),
        "geometry_uses_pre_primitive_locked_target": grounding_summary.get(
            "geometry_uses_pre_primitive_locked_target", False
        ),
        "post_pre_primitive_target_visible_cv": grounding_summary.get("post_pre_primitive_target_visible_cv", False),
        "current_pen_visible_but_locked_target_used": grounding_summary.get(
            "current_pen_visible_but_locked_target_used", False
        ),
        "target_temporarily_occluded": grounding_summary.get("target_temporarily_occluded", False),
        "wrist_motor_block_visible": grounding_summary.get("wrist_motor_block_visible", False),
        "wrist_motor_block_confidence": grounding_summary.get("wrist_motor_block_confidence", 0.0),
        "wrist_motor_relative_position": grounding_summary.get("wrist_motor_relative_position", "unknown"),
        "wrist_motor_distance_band": grounding_summary.get("wrist_motor_distance_band", "unknown"),
        "pregrasp_ready": grounding_summary.get("pregrasp_ready", False),
        "stop_recommended": grounding_summary.get("stop_recommended", False),
        "reobserve_recommended": grounding_summary.get("reobserve_recommended", False),
        "risk": grounding_summary.get("risk", "unknown"),
        "wrist_motor_reason": grounding_summary.get("wrist_motor_reason", ""),
        "wrist_motor_over_target_band": grounding_summary.get("wrist_motor_over_target_band", False),
        "wrist_motor_centered_on_target_band": grounding_summary.get(
            "wrist_motor_centered_on_target_band", False
        ),
        "wrist_motor_before_target_band": grounding_summary.get("wrist_motor_before_target_band", False),
        "wrist_motor_past_target_band": grounding_summary.get("wrist_motor_past_target_band", False),
        "target_band_occluded_by_robot": grounding_summary.get("target_band_occluded_by_robot", "unknown"),
        "gripper_tip_relation_to_target_band": grounding_summary.get(
            "gripper_tip_relation_to_target_band", "unknown"
        ),
        "pregrasp_ready_rule_candidate": grounding_summary.get("pregrasp_ready_rule_candidate", False),
        "pregrasp_rule_reason": grounding_summary.get("pregrasp_rule_reason", ""),
        "grounding_error": grounding_summary.get("grounding_error", ""),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "grounding_summary_path": str(grounding_summary_path),
        "grounding_markdown_path": str(grounding_markdown_path),
        "summary_path": str(summary_path),
        "markdown_path": str(markdown_path),
        "metadata_path": str(metadata_path),
        "steps_path": str(steps_path),
        "primitive_action_table_json": primitive_action_table,
        "preset_catalog_json": preset_payload,
        "primitive_catalog_json": preset_payload,
        "motor_filter_policy": "reach_allowed_motors_v1",
        "preset_enabled": any(bool(step.get("preset_enabled", False)) for step in steps),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(_build_primitive_reach_markdown(summary), encoding="utf-8")
    metadata = {
        **summary,
        "vlm_grounding": {
            "raw_target_name": grounding_summary.get("raw_target_name"),
            "requested_target_name": grounding_summary.get("requested_target_name", target_name or ""),
            "normalized_target_name": grounding_summary.get("normalized_target_name"),
            "target_profile_name": grounding_summary.get("target_profile_name", DEFAULT_TARGET_PROFILE_NAME),
            "target_label": grounding_summary.get("target_label", target_name or "target object"),
            "target_visible": grounding_summary.get("target_visible"),
            "confidence": grounding_summary.get("confidence"),
            "target_location": grounding_summary.get("target_location"),
            "target_grid": grounding_summary.get("target_grid"),
            "scene_observer_image_mode": grounding_summary.get("scene_observer_image_mode", "original"),
            "original_image_path": grounding_summary.get("original_image_path", grounding_summary.get("capture_path", "")),
            "detection_debug_image_path": grounding_summary.get("detection_debug_image_path", ""),
            "annotated_image_path": grounding_summary.get("annotated_image_path", ""),
            "vlm_candidate_image_path": grounding_summary.get("vlm_candidate_image_path", ""),
            "relation_crop_path": grounding_summary.get("relation_crop_path", ""),
            "instruction_target_match": grounding_summary.get("instruction_target_match"),
            "instruction_target_expected": grounding_summary.get("instruction_target_expected"),
            "selected_primitive": grounding_summary.get("selected_primitive") or grounding_summary.get("final_selected_primitive"),
            "primitive_sequence": [step["selected_primitive"] for step in steps],
            "cv_pen_seed_candidates": grounding_summary.get(
                "cv_pen_seed_candidates", grounding_summary.get("cv_pen_candidates", [])
            ),
            "cv_target_candidates": grounding_summary.get(
                "cv_target_candidates", grounding_summary.get("cv_pen_candidates", [])
            ),
            "cv_pen_candidates": grounding_summary.get("cv_pen_candidates", []),
            "cv_gripper_marker_candidates": grounding_summary.get("cv_gripper_marker_candidates", []),
            "num_pen_blue_mask_pixels": grounding_summary.get("num_pen_blue_mask_pixels", 0),
            "num_pen_contours_raw": grounding_summary.get("num_pen_contours_raw", 0),
            "rejected_pen_candidates": grounding_summary.get("rejected_pen_candidates", []),
            "num_marker_mask_pixels": grounding_summary.get("num_marker_mask_pixels", 0),
            "num_marker_contours_raw": grounding_summary.get("num_marker_contours_raw", 0),
            "num_marker_candidates_before_size_filter": grounding_summary.get(
                "num_marker_candidates_before_size_filter", 0
            ),
            "num_marker_candidates_before_roi": grounding_summary.get("num_marker_candidates_before_roi", 0),
            "num_marker_candidates_after_roi": grounding_summary.get("num_marker_candidates_after_roi", 0),
            "rejected_gripper_marker_candidates": grounding_summary.get(
                "rejected_gripper_marker_candidates", []
            ),
            "num_pen_blue_mask_pixels": grounding_summary.get("num_pen_blue_mask_pixels", 0),
            "num_pen_contours_raw": grounding_summary.get("num_pen_contours_raw", 0),
            "rejected_pen_candidates": grounding_summary.get("rejected_pen_candidates", []),
            "num_marker_mask_pixels": grounding_summary.get("num_marker_mask_pixels", 0),
            "num_marker_contours_raw": grounding_summary.get("num_marker_contours_raw", 0),
            "num_marker_candidates_before_size_filter": grounding_summary.get(
                "num_marker_candidates_before_size_filter", 0
            ),
            "num_marker_candidates_before_roi": grounding_summary.get("num_marker_candidates_before_roi", 0),
            "num_marker_candidates_after_roi": grounding_summary.get("num_marker_candidates_after_roi", 0),
            "rejected_gripper_marker_candidates": grounding_summary.get(
                "rejected_gripper_marker_candidates", []
            ),
            "vlm_selected_pen_seed_candidate_id": grounding_summary.get("vlm_selected_pen_seed_candidate_id"),
            "vlm_selected_target_candidate_id": grounding_summary.get("vlm_selected_target_candidate_id"),
            "vlm_selected_pen_candidate_id": grounding_summary.get("vlm_selected_pen_candidate_id"),
            "vlm_selected_gripper_marker_candidate_id": grounding_summary.get("vlm_selected_gripper_marker_candidate_id"),
            "vlm_candidate_selection_confidence": grounding_summary.get("vlm_candidate_selection_confidence", 0.0),
            "vlm_candidate_selection_reason": grounding_summary.get("vlm_candidate_selection_reason", ""),
            "vlm_target_candidate_confidence": grounding_summary.get("vlm_target_candidate_confidence", 0.0),
            "vlm_target_candidate_reason": grounding_summary.get("vlm_target_candidate_reason", ""),
            "vlm_pen_candidate_confidence": grounding_summary.get("vlm_pen_candidate_confidence", 0.0),
            "vlm_pen_candidate_reason": grounding_summary.get("vlm_pen_candidate_reason", ""),
            "vlm_gripper_marker_candidate_confidence": grounding_summary.get(
                "vlm_gripper_marker_candidate_confidence", 0.0
            ),
            "vlm_gripper_marker_candidate_reason": grounding_summary.get(
                "vlm_gripper_marker_candidate_reason", ""
            ),
            "target_candidate_valid": grounding_summary.get("target_candidate_valid", False),
            "pen_candidate_valid": grounding_summary.get("pen_candidate_valid", False),
            "gripper_marker_candidate_valid": grounding_summary.get("gripper_marker_candidate_valid", False),
            "selected_target_center_xy": grounding_summary.get("selected_target_center_xy"),
            "selected_target_bbox_xyxy": grounding_summary.get("selected_target_bbox_xyxy"),
            "selected_pen_seed_center_xy": grounding_summary.get("selected_pen_seed_center_xy"),
            "selected_pen_center_xy": grounding_summary.get("selected_pen_center_xy"),
            "selected_pen_bbox_xyxy": grounding_summary.get("selected_pen_bbox_xyxy"),
            "selected_gripper_marker_center_xy": grounding_summary.get("selected_gripper_marker_center_xy"),
            "selected_gripper_marker_bbox_xyxy": grounding_summary.get("selected_gripper_marker_bbox_xyxy"),
            "selected_marker_distance_px": grounding_summary.get("selected_marker_distance_px"),
            "target_candidate_visible_cv": grounding_summary.get("target_candidate_visible_cv", False),
            "target_candidate_center_xy": grounding_summary.get("target_candidate_center_xy"),
            "target_candidate_bbox_xyxy": grounding_summary.get("target_candidate_bbox_xyxy"),
            "target_candidate_angle_deg": grounding_summary.get("target_candidate_angle_deg"),
            "target_candidate_detection_reason": grounding_summary.get("target_candidate_detection_reason", ""),
            "pen_visible_cv": grounding_summary.get("pen_visible_cv", False),
            "pen_center_xy": grounding_summary.get("pen_center_xy"),
            "pen_bbox_xyxy": grounding_summary.get("pen_bbox_xyxy"),
            "pen_angle_deg": grounding_summary.get("pen_angle_deg"),
            "estimated_pen_bbox_xyxy": grounding_summary.get("estimated_pen_bbox_xyxy"),
            "estimated_pen_center_xy": grounding_summary.get("estimated_pen_center_xy"),
            "estimated_pen_axis_angle_deg": grounding_summary.get("estimated_pen_axis_angle_deg"),
            "estimated_pen_length_px": grounding_summary.get("estimated_pen_length_px"),
            "pen_extent_estimation_reason": grounding_summary.get("pen_extent_estimation_reason", ""),
            "pen_detection_reason": grounding_summary.get("pen_detection_reason", ""),
            "gripper_marker_visible_cv": grounding_summary.get("gripper_marker_visible_cv", False),
            "gripper_marker_visible": grounding_summary.get("gripper_marker_visible", False),
            "gripper_marker_center_xy": grounding_summary.get("gripper_marker_center_xy"),
            "gripper_marker_bbox_xyxy": grounding_summary.get("gripper_marker_bbox_xyxy"),
            "gripper_marker_detection_reason": grounding_summary.get("gripper_marker_detection_reason", ""),
            "pen_gripper_distance_px": grounding_summary.get("pen_gripper_distance_px"),
            "gripper_marker_relative_to_pen": grounding_summary.get("gripper_marker_relative_to_pen", "unknown"),
            "pregrasp_geometry_candidate": grounding_summary.get("pregrasp_geometry_candidate", False),
            "pregrasp_geometry_reason": grounding_summary.get("pregrasp_geometry_reason", ""),
        },
        "target_name_normalized": grounding_summary.get("normalized_target_name"),
        "wrist_motor_block_visible": grounding_summary.get("wrist_motor_block_visible", False),
        "wrist_motor_block_confidence": grounding_summary.get("wrist_motor_block_confidence", 0.0),
        "wrist_motor_relative_position": grounding_summary.get("wrist_motor_relative_position", "unknown"),
        "wrist_motor_distance_band": grounding_summary.get("wrist_motor_distance_band", "unknown"),
        "pregrasp_ready": grounding_summary.get("pregrasp_ready", False),
        "stop_recommended": grounding_summary.get("stop_recommended", False),
        "reobserve_recommended": grounding_summary.get("reobserve_recommended", False),
        "risk": grounding_summary.get("risk", "unknown"),
        "wrist_motor_reason": grounding_summary.get("wrist_motor_reason", ""),
        "wrist_motor_over_target_band": grounding_summary.get("wrist_motor_over_target_band", False),
        "wrist_motor_centered_on_target_band": grounding_summary.get(
            "wrist_motor_centered_on_target_band", False
        ),
        "wrist_motor_before_target_band": grounding_summary.get("wrist_motor_before_target_band", False),
        "wrist_motor_past_target_band": grounding_summary.get("wrist_motor_past_target_band", False),
        "target_band_occluded_by_robot": grounding_summary.get("target_band_occluded_by_robot", "unknown"),
        "gripper_tip_relation_to_target_band": grounding_summary.get(
            "gripper_tip_relation_to_target_band", "unknown"
        ),
        "pregrasp_ready_rule_candidate": grounding_summary.get("pregrasp_ready_rule_candidate", False),
        "pregrasp_rule_reason": grounding_summary.get("pregrasp_rule_reason", ""),
        "safety_gate": safety_gate,
        "safety_gate_target_name": safety_gate.get("target_name", ""),
        "safety_gate_target_profile_name": safety_gate.get("target_profile_name", ""),
        "safety_gate_target_candidate_valid": bool(safety_gate.get("target_candidate_valid", False)),
        "safety_gate_locked_target_active": bool(safety_gate.get("locked_target_active", False)),
        "safety_gate_marker_available": bool(safety_gate.get("marker_available", False)),
        "safety_gate_unknown_target_bypassed_by_profile": bool(
            safety_gate.get("unknown_target_bypassed_by_profile", False)
        ),
        "safety_gate_instruction_target_mismatch_bypassed_by_profile": bool(
            safety_gate.get("instruction_target_mismatch_bypassed_by_profile", False)
        ),
        "target_identity_source": safety_gate.get("target_identity_source", grounding_summary.get("target_identity_source", "unknown")),
        "grounding_summary": grounding_summary,
        "primitive_preset": preset_payload,
        "primitive_catalog": preset_payload,
        "primitive_action_table": primitive_action_table,
        "steps": steps,
        "note": "VLM grounding is used to choose a primitive sequence; primitive motion content comes from a human-edited JSON preset.",
        "created_at": datetime.now().isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    steps_path.write_text(
        "\n".join(json.dumps(step, ensure_ascii=False) for step in steps) + ("\n" if steps else ""),
        encoding="utf-8",
    )
    return summary, summary_path, markdown_path


def _expected_visual_direction(primitive: str) -> str:
    if primitive == "move_left_small":
        return "image-left or robot-left depending on the camera frame"
    if primitive == "move_right_small":
        return "image-right or robot-right depending on the camera frame"
    if primitive == "move_forward_small":
        return "toward the camera-front / workspace front"
    if primitive == "move_back_small":
        return "away from the camera-front / workspace back"
    return "stop or no motion"


def _expected_horizontal_image_direction_for_primitive(
    primitive: str | None,
    *,
    invert_horizontal_primitives: bool,
) -> str:
    raw = str(primitive or "").strip()
    if "move_left" in raw:
        return "image-right" if invert_horizontal_primitives else "image-left"
    if "move_right" in raw:
        return "image-left" if invert_horizontal_primitives else "image-right"
    return ""


def _load_primitive_vector_map(path: str | Path | None) -> dict[str, Any]:
    payload = _read_json_file(path)
    vectors = payload.get("vectors")
    if not isinstance(vectors, dict):
        payload["vectors"] = {}
    return payload


def _list_absolute_pose_primitives(preset_payload: dict[str, Any]) -> list[str]:
    presets = dict(preset_payload.get("presets") or {})
    result: list[str] = []
    for primitive_name, preset in presets.items():
        if not isinstance(preset, dict):
            continue
        if _normalize_execution_mode(preset.get("execution_mode"), primitive_name) == "absolute_pose":
            result.append(str(primitive_name))
    return sorted(result)


def _resolve_auto_pre_primitive(
    *,
    explicit_pre_primitive: str | None,
    auto_pre_primitive: bool,
    target_profile: dict[str, Any],
    primitive_vector_map: dict[str, Any],
    purpose: str,
) -> tuple[str | None, str]:
    explicit = str(explicit_pre_primitive or "").strip()
    if explicit:
        return explicit, "cli"
    if not auto_pre_primitive:
        return None, ""
    profile_key = "calibration_pre_primitive" if purpose == "calibration" else "approach_pre_primitive"
    profile_pre_primitive = str(target_profile.get(profile_key) or "").strip()
    if profile_pre_primitive:
        return profile_pre_primitive, f"target_profile.{profile_key}"
    if purpose != "calibration":
        fallback_profile_pre_primitive = str(target_profile.get("calibration_pre_primitive") or "").strip()
        if fallback_profile_pre_primitive:
            return fallback_profile_pre_primitive, "target_profile.calibration_pre_primitive"
    vector_map_pre_primitive = str(primitive_vector_map.get("pre_primitive") or "").strip()
    if vector_map_pre_primitive:
        return vector_map_pre_primitive, "primitive_vector_map"
    return None, ""


def _validate_vector_policy_calibration_config(
    *,
    resolved_pre_primitive: str | None,
    resolved_pre_primitive_source: str,
    target_profile_name: str,
    calibration_primitives: list[str],
    preset_payload: dict[str, Any],
    camera_profile: str | None,
    geometry_camera: str | None,
    target_lock_timing: str,
    vector_map_output_path: str | Path | None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    presets = dict(preset_payload.get("presets") or {})
    pre_preset = dict(presets.get(str(resolved_pre_primitive or ""), {}) or {})
    pre_found = bool(resolved_pre_primitive) and bool(pre_preset)
    pre_enabled = bool(pre_preset.get("enabled", False)) if pre_found else False
    pre_execution_mode = _normalize_execution_mode(pre_preset.get("execution_mode"), resolved_pre_primitive) if pre_found else ""
    if not resolved_pre_primitive:
        errors.append("resolved_pre_primitive is required")
    elif not pre_found:
        errors.append(f"resolved_pre_primitive '{resolved_pre_primitive}' was not found")
    elif not pre_enabled:
        errors.append(f"resolved_pre_primitive '{resolved_pre_primitive}' is disabled")
    elif pre_execution_mode != "absolute_pose":
        errors.append(f"resolved_pre_primitive '{resolved_pre_primitive}' must be absolute_pose")

    primitive_checks: list[dict[str, Any]] = []
    filtered_primitives: list[str] = []
    for primitive in calibration_primitives:
        preset = dict(presets.get(primitive, {}) or {})
        found = bool(preset)
        enabled = bool(preset.get("enabled", False)) if found else False
        execution_mode = _normalize_execution_mode(preset.get("execution_mode"), primitive) if found else ""
        forbidden = _is_grasp_like_primitive(primitive)
        if forbidden:
            errors.append(f"calibration primitive '{primitive}' is forbidden for safety")
        if not found:
            errors.append(f"calibration primitive '{primitive}' was not found")
        elif not enabled:
            errors.append(f"calibration primitive '{primitive}' is disabled")
        elif execution_mode != "relative_delta":
            errors.append(f"calibration primitive '{primitive}' must be relative_delta")
        if found and enabled and execution_mode == "relative_delta" and not forbidden:
            filtered_primitives.append(primitive)
        primitive_checks.append(
            {
                "primitive": primitive,
                "found": found,
                "enabled": enabled,
                "execution_mode": execution_mode,
                "forbidden": forbidden,
            }
        )
    if not filtered_primitives:
        errors.append("no valid calibration primitives remain after validation")
    if target_lock_timing != "before_pre_primitive":
        warnings.append("target_lock_timing should be before_pre_primitive for vector calibration")

    return {
        "target_profile_name": target_profile_name,
        "resolved_pre_primitive": resolved_pre_primitive or "",
        "resolved_pre_primitive_source": resolved_pre_primitive_source,
        "pre_primitive_found": pre_found,
        "pre_primitive_enabled": pre_enabled,
        "pre_primitive_execution_mode": pre_execution_mode,
        "calibration_primitives": calibration_primitives,
        "calibration_primitives_filtered": filtered_primitives,
        "calibration_primitive_checks": primitive_checks,
        "camera_profile": str(camera_profile or ""),
        "geometry_camera": str(geometry_camera or ""),
        "target_lock_timing": target_lock_timing,
        "vector_map_output_path": str(vector_map_output_path or ""),
        "calibration_config_valid": not errors,
        "calibration_config_errors": errors,
        "calibration_config_warnings": warnings,
    }


def _select_vector_policy_step(
    grounding_summary: dict[str, Any],
    preset_payload: dict[str, Any],
    *,
    primitive_vector_map: dict[str, Any],
    min_improvement_px: float,
    stop_distance_px: float,
) -> dict[str, Any]:
    vector_policy_target_center_xy = grounding_summary.get("grasp_target_center") or grounding_summary.get("locked_target_center_xy")
    marker_center_xy = grounding_summary.get("selected_gripper_marker_center_xy")
    result = {
        "selected_primitive": "stop",
        "state_machine_phase": "vector_policy_stop",
        "state_machine_reason": "",
        "state_classification": _build_state_classification_from_grounding_summary(grounding_summary, []),
        "completed": True,
        "vector_policy_current_error_xy": None,
        "vector_policy_current_distance_px": None,
        "vector_policy_candidates": [],
        "vector_policy_selected_primitive": "stop",
        "vector_policy_best_predicted_distance_px": None,
        "vector_policy_improvement_px": None,
        "vector_policy_stop_reason": "",
        "vector_policy_target_center_xy": vector_policy_target_center_xy,
    }
    if not vector_policy_target_center_xy or not marker_center_xy:
        result["state_machine_reason"] = "Vector policy unavailable: locked target or marker center is missing."
        result["vector_policy_stop_reason"] = "geometry_unavailable"
        return result

    current_dx = float(vector_policy_target_center_xy[0]) - float(marker_center_xy[0])
    current_dy = float(vector_policy_target_center_xy[1]) - float(marker_center_xy[1])
    current_distance = float(math.hypot(current_dx, current_dy))
    result["vector_policy_current_error_xy"] = [current_dx, current_dy]
    result["vector_policy_current_distance_px"] = current_distance
    if current_distance <= float(stop_distance_px):
        result["state_machine_reason"] = "Vector policy stop: current marker distance is within stop threshold."
        result["vector_policy_stop_reason"] = "within_stop_distance"
        return result

    best_candidate: dict[str, Any] | None = None
    for primitive_name, vector_payload in dict(primitive_vector_map.get("vectors") or {}).items():
        if not isinstance(vector_payload, dict):
            continue
        preset = get_primitive_motor_preset(preset_payload, primitive_name)
        if not preset or not bool(preset.get("enabled", False)):
            continue
        marker_dx_px = float(vector_payload.get("marker_dx_px", 0.0) or 0.0)
        marker_dy_px = float(vector_payload.get("marker_dy_px", 0.0) or 0.0)
        predicted_marker_x = float(marker_center_xy[0]) + marker_dx_px
        predicted_marker_y = float(marker_center_xy[1]) + marker_dy_px
        predicted_distance = float(
            math.hypot(
                float(vector_policy_target_center_xy[0]) - predicted_marker_x,
                float(vector_policy_target_center_xy[1]) - predicted_marker_y,
            )
        )
        improvement_px = current_distance - predicted_distance
        candidate = {
            "primitive": primitive_name,
            "marker_dx_px": marker_dx_px,
            "marker_dy_px": marker_dy_px,
            "predicted_marker_center_xy": [predicted_marker_x, predicted_marker_y],
            "predicted_distance_px": predicted_distance,
            "improvement_px": improvement_px,
        }
        result["vector_policy_candidates"].append(candidate)
        if best_candidate is None or predicted_distance < float(best_candidate["predicted_distance_px"]):
            best_candidate = candidate

    if best_candidate is None:
        result["state_machine_reason"] = "Vector policy stop: no enabled primitive vectors are available."
        result["vector_policy_stop_reason"] = "no_enabled_vectors"
        return result

    result["vector_policy_best_predicted_distance_px"] = float(best_candidate["predicted_distance_px"])
    result["vector_policy_improvement_px"] = float(best_candidate["improvement_px"])
    if float(best_candidate["improvement_px"]) < float(min_improvement_px):
        result["state_machine_reason"] = "Vector policy stop: best primitive does not improve enough."
        result["vector_policy_stop_reason"] = "improvement_too_small"
        return result

    result["selected_primitive"] = str(best_candidate["primitive"])
    result["vector_policy_selected_primitive"] = str(best_candidate["primitive"])
    result["state_machine_phase"] = f"vector_policy_{best_candidate['primitive']}"
    result["state_machine_reason"] = (
        f"Vector policy selected {best_candidate['primitive']} because it minimizes predicted marker-target distance."
    )
    result["completed"] = False
    return result


def run_so101_vlm_primitive_reach_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a SO101 VLM-grounded primitive reach demo.")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--target-name", default=None)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    parser.add_argument("--pen-candidate-confidence-threshold", type=float, default=0.65)
    parser.add_argument("--gripper-marker-candidate-confidence-threshold", type=float, default=0.65)
    parser.add_argument("--primitive-preset-path", type=Path, default=DEFAULT_PRIMITIVE_PRESET_PATH)
    parser.add_argument("--leader-primitive-path", type=Path, default=DEFAULT_LEADER_PRIMITIVE_PATH)
    parser.add_argument("--primitive-source", default="human_delta_json")
    parser.add_argument("--selection-mode", default="primitive_direct")
    parser.add_argument("--dry-run", default="true")
    parser.add_argument("--i-understand-this-will-move-robot", action="store_true")
    parser.add_argument("--calibration-mode", default="false")
    parser.add_argument("--pre-primitive", default=None)
    parser.add_argument("--force-primitive", default=None)
    parser.add_argument("--force-primitive-repeat", type=int, default=1)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--robot-port", default=None)
    parser.add_argument("--robot-id", default="so101_follower")
    parser.add_argument("--robot-type", default="so101_follower")
    parser.add_argument("--skip-motor-check", default="true")
    parser.add_argument("--max-relative-target", type=float, default=4.0)
    parser.add_argument("--calibrate-on-connect", default="false")
    parser.add_argument("--calibration-dir", default=None)
    parser.add_argument("--settle-time-s", type=float, default=None)
    parser.add_argument("--absolute-pose-duration-s", type=float, default=3.0)
    parser.add_argument("--absolute-pose-hold-s", type=float, default=1.0)
    parser.add_argument("--absolute-pose-control-hz", type=float, default=20.0)
    parser.add_argument("--absolute-pose-tolerance", type=float, default=None)
    parser.add_argument("--absolute-pose-send-mode", default="interpolate")
    parser.add_argument("--absolute-pose-wait-until-reached", default="false")
    parser.add_argument("--absolute-pose-reach-tolerance", type=float, default=3.0)
    parser.add_argument("--absolute-pose-max-wait-s", type=float, default=2.0)
    parser.add_argument("--relative-delta-duration-s", type=float, default=0.0)
    parser.add_argument("--relative-delta-control-hz", type=float, default=20.0)
    parser.add_argument("--lock-pre-primitive-motors", default=None)
    parser.add_argument("--camera-role", default="overhead")
    parser.add_argument("--camera-config", default=str(REPO_ROOT / "results" / "camera_config.json"))
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--camera-profile", default=None)
    parser.add_argument("--camera-profiles-path", default=str(DEFAULT_CAMERA_PROFILES_PATH))
    parser.add_argument("--geometry-camera", default=None)
    parser.add_argument("--vlm-selection-frequency", default=DEFAULT_VLM_SELECTION_FREQUENCY)
    parser.add_argument("--marker-lost-reacquire-steps", type=int, default=DEFAULT_MARKER_LOST_REACQUIRE_STEPS)
    parser.add_argument("--marker-jump-threshold-px", type=float, default=DEFAULT_MARKER_JUMP_THRESHOLD_PX)
    parser.add_argument("--tracking-confidence-threshold", type=float, default=DEFAULT_TRACKING_CONFIDENCE_THRESHOLD)
    parser.add_argument("--force-reobserve", default="false")
    parser.add_argument("--vlm-backend", default="mock")
    parser.add_argument("--vlm-config-path", default=str(REPO_ROOT / "configs" / "so101_lab" / "vlm" / "scene_observer_v1.json"))
    parser.add_argument("--ollama-endpoint", default=None)
    parser.add_argument("--vlm-model", default=None)
    parser.add_argument("--scene-observer-image-mode", default="original")
    parser.add_argument("--target-grounding-mode", default=DEFAULT_TARGET_GROUNDING_MODE)
    parser.add_argument("--target-search-roi", default="")
    parser.add_argument("--excluded-regions", default="")
    parser.add_argument("--target-profile", default=DEFAULT_TARGET_PROFILE_NAME)
    parser.add_argument("--vlm-candidate-anchor-min-confidence", type=float, default=DEFAULT_VLM_CANDIDATE_ANCHOR_MIN_CONFIDENCE)
    parser.add_argument("--vlm-candidate-anchor-image-mode", default=DEFAULT_VLM_CANDIDATE_ANCHOR_IMAGE_MODE)
    parser.add_argument("--vlm-candidate-anchor-max-candidates", type=int, default=DEFAULT_VLM_CANDIDATE_ANCHOR_MAX_CANDIDATES)
    parser.add_argument("--grounding-dino-model-id", default=DEFAULT_GROUNDING_DINO_MODEL_ID)
    parser.add_argument("--grounding-dino-box-threshold", type=float, default=DEFAULT_GROUNDING_DINO_BOX_THRESHOLD)
    parser.add_argument("--grounding-dino-text-threshold", type=float, default=DEFAULT_GROUNDING_DINO_TEXT_THRESHOLD)
    parser.add_argument("--grounding-dino-device", default=DEFAULT_GROUNDING_DINO_DEVICE)
    parser.add_argument("--grounding-dino-max-area-ratio", type=float, default=DEFAULT_GROUNDING_DINO_MAX_AREA_RATIO)
    parser.add_argument("--grounding-dino-min-area-ratio", type=float, default=DEFAULT_GROUNDING_DINO_MIN_AREA_RATIO)
    parser.add_argument("--grounding-dino-edge-margin-px", type=int, default=DEFAULT_GROUNDING_DINO_EDGE_MARGIN_PX)
    parser.add_argument("--grounding-dino-max-detections", type=int, default=DEFAULT_GROUNDING_DINO_MAX_DETECTIONS)
    parser.add_argument("--grounding-dino-labels", default="")
    parser.add_argument("--vlm-grid-anchor-rows", type=int, default=DEFAULT_VLM_GRID_ANCHOR_ROWS)
    parser.add_argument("--vlm-grid-anchor-cols", type=int, default=DEFAULT_VLM_GRID_ANCHOR_COLS)
    parser.add_argument("--vlm-grid-anchor-min-confidence", type=float, default=DEFAULT_VLM_GRID_ANCHOR_MIN_CONFIDENCE)
    parser.add_argument("--vlm-coarse-grid-rows", type=int, default=DEFAULT_VLM_GRID_ANCHOR_ROWS)
    parser.add_argument("--vlm-coarse-grid-cols", type=int, default=DEFAULT_VLM_GRID_ANCHOR_COLS)
    parser.add_argument("--vlm-fine-grid-rows", type=int, default=DEFAULT_VLM_FINE_GRID_ROWS)
    parser.add_argument("--vlm-fine-grid-cols", type=int, default=DEFAULT_VLM_FINE_GRID_COLS)
    parser.add_argument("--vlm-fine-grid-expand-scale", type=float, default=DEFAULT_VLM_FINE_GRID_EXPAND_SCALE)
    parser.add_argument("--vlm-coarse-anchor-min-confidence", type=float, default=DEFAULT_VLM_GRID_ANCHOR_MIN_CONFIDENCE)
    parser.add_argument("--vlm-fine-anchor-min-confidence", type=float, default=DEFAULT_VLM_FINE_ANCHOR_MIN_CONFIDENCE)
    parser.add_argument("--vlm-grid-label-style", default=DEFAULT_VLM_GRID_LABEL_STYLE)
    parser.add_argument("--target-profiles-path", default=str(DEFAULT_TARGET_PROFILES_PATH))
    parser.add_argument("--auto-target-profile-output", default="")
    parser.add_argument("--auto-target-profile-save", default="true")
    parser.add_argument("--auto-target-bootstrap-mode", default="candidate_grid")
    parser.add_argument("--auto-target-bootstrap-output", default="object_profile")
    parser.add_argument("--auto-target-candidate-source", default="both")
    parser.add_argument("--auto-target-detector-mode", default="auto")
    parser.add_argument("--auto-target-vlm-bootstrap", default="true")
    parser.add_argument("--auto-target-refine-seed-bbox", default="true")
    parser.add_argument("--auto-target-seed-expand-scale", type=float, default=4.0)
    parser.add_argument("--auto-target-seed-expand-min-px", type=int, default=100)
    parser.add_argument("--auto-target-object-refine-mode", default="auto")
    parser.add_argument("--auto-target-crop-expand-scale", type=float, default=1.8)
    parser.add_argument("--auto-target-min-width-px", type=float, default=40.0)
    parser.add_argument("--auto-target-min-height-px", type=float, default=30.0)
    parser.add_argument("--auto-target-min-area-px", type=float, default=1800.0)
    parser.add_argument("--auto-target-max-area-ratio", type=float, default=0.35)
    parser.add_argument("--auto-target-min-profile-confidence", type=float, default=0.55)
    parser.add_argument("--target-lock-timing", default="after_pre_primitive")
    parser.add_argument("--invert-horizontal-primitives", default="false")
    parser.add_argument("--primitive-vector-map-path", default="configs/so101_lab/vlm_primitive/primitive_image_vectors_blue_marked_sponge.json")
    parser.add_argument("--vector-policy-min-improvement-px", type=float, default=5.0)
    parser.add_argument("--vector-policy-stop-distance-px", type=float, default=35.0)
    parser.add_argument("--calibrate-primitive-image-vectors", default="false")
    parser.add_argument("--calibration-primitives", default="move_forward_tiny,move_left_small,move_right_small")
    parser.add_argument("--primitive-vector-map-output", default="configs/so101_lab/vlm_primitive/primitive_image_vectors_blue_marked_sponge.json")
    parser.add_argument("--auto-pre-primitive", default="true")
    parser.add_argument("--list-pre-primitives", action="store_true")
    parser.add_argument("--validate-calibration-config", default="false")
    parser.add_argument("--calibration-return-to-pre-primitive", default="true")
    parser.add_argument("--hold-after-stop", default="auto")
    parser.add_argument("--stop-hold-s", type=float, default=10.0)
    parser.add_argument("--post-stop-grasp-sequence", default="false")
    parser.add_argument("--post-stop-grasp-primitives", default=DEFAULT_POST_STOP_GRASP_PRIMITIVES)
    parser.add_argument("--record-post-stop-grasp-primitive", default=None)
    parser.add_argument("--approach-mode", default="vector_policy")
    parser.add_argument("--fixed-approach-primitives", default="")
    parser.add_argument("--fixed-approach-assume-ready", default="false")
    parser.add_argument("--post-stop-grasp-output-path", default=str(DEFAULT_LEADER_PRIMITIVE_PATH))
    parser.add_argument("--leader-port", default=None)
    parser.add_argument("--leader-id", default="so101_leader")
    parser.add_argument("--post-stop-grasp-record-mode", default="leader_delta_only")
    parser.add_argument("--post-stop-grasp-record-prefix-primitives", default="")
    parser.add_argument("--post-stop-grasp-record-delay-s", type=float, default=0.0)
    parser.add_argument("--post-stop-grasp-record-seconds", type=float, default=3.0)
    parser.add_argument("--post-stop-grasp-sample-hz", type=float, default=10.0)
    parser.add_argument("--post-stop-grasp-settle-s", type=float, default=0.25)
    parser.add_argument(
        "--post-stop-grasp-lowering-policy",
        default="",
        help="Optional lowering policy. Leave empty for the mainline fixed mechanical grasp sequence. side_gap is frozen experimental.",
    )
    parser.add_argument("--side-gap-camera-role", default="side", help="Frozen experimental side_gap option; do not use in normal experiments.")
    parser.add_argument("--side-gap-lower-primitives", default="grasp_lower_stage1_v1,grasp_lower_stage2_v1,grasp_lower_stage3_v1")
    parser.add_argument("--side-gap-target-gap-px", type=float, default=15.0)
    parser.add_argument("--side-gap-max-lower-steps", type=int, default=3)
    parser.add_argument("--side-gap-min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--side-gap-debug", default="false", help="Frozen experimental side_gap debug option.")
    parser.add_argument("--side-gap-close-on-success", default="true")
    parser.add_argument("--side-gap-target-detection", default="", help="Frozen experimental side_gap option.")
    parser.add_argument("--side-gap-target-roi", default="", help="Frozen experimental side_gap option.")
    parser.add_argument("--side-gap-horizontal-margin-px", type=float, default=40.0)
    parser.add_argument("--side-gap-blue-min-area", type=float, default=50.0)
    parser.add_argument("--side-gap-blue-max-area", type=float, default=20000.0)
    parser.add_argument("--side-gap-gripper-tip-detection", default="", help="Frozen experimental side_gap option.")
    parser.add_argument("--side-gap-debug-white-tip-shape", default="false", help="Frozen experimental side_gap option.")
    parser.add_argument("--side-gap-red-marker-min-area", type=float, default=20.0)
    parser.add_argument("--side-gap-red-marker-max-area", type=float, default=3000.0)
    parser.add_argument("--side-gap-red-marker-max-above-target-px", type=float, default=220.0)
    parser.add_argument("--side-gap-red-marker-max-below-target-px", type=float, default=80.0)
    args = parser.parse_args(argv)

    dry_run = str(args.dry_run).strip().lower() in {"1", "true", "yes", "y", "on"}
    calibration_mode = str(args.calibration_mode).strip().lower() in {"1", "true", "yes", "y", "on"}
    if args.list_pre_primitives:
        preset_payload = load_primitive_motor_presets(
            Path(args.leader_primitive_path if args.primitive_source == "leader_recorded" else args.primitive_preset_path)
        )
        print(json.dumps({"pre_primitives": _list_absolute_pose_primitives(preset_payload)}, ensure_ascii=False, indent=2))
        return 0
    hold_after_stop_arg = str(args.hold_after_stop).strip().lower()
    hold_after_stop = None if hold_after_stop_arg == "auto" else hold_after_stop_arg in {"1", "true", "yes", "y", "on"}
    summary, summary_path, markdown_path = run_so101_vlm_primitive_reach(
        instruction=args.instruction,
        target_name=args.target_name,
        max_steps=args.max_steps,
        confidence_threshold=args.confidence_threshold,
        pen_candidate_confidence_threshold=args.pen_candidate_confidence_threshold,
        gripper_marker_candidate_confidence_threshold=args.gripper_marker_candidate_confidence_threshold,
        dry_run=dry_run,
        i_understand_this_will_move_robot=bool(args.i_understand_this_will_move_robot),
        log_dir=args.log_dir,
        primitive_preset_path=args.primitive_preset_path,
        leader_primitive_path=args.leader_primitive_path,
        primitive_source=args.primitive_source,
        selection_mode=args.selection_mode,
        calibration_mode=calibration_mode,
        pre_primitive=args.pre_primitive,
        force_primitive=args.force_primitive,
        force_primitive_repeat=args.force_primitive_repeat,
        robot_port=args.robot_port,
        robot_id=args.robot_id,
        robot_type=args.robot_type,
        skip_motor_check=str(args.skip_motor_check).strip().lower() in {"1", "true", "yes", "y", "on"},
        max_relative_target=args.max_relative_target,
        calibrate_on_connect=str(args.calibrate_on_connect).strip().lower() in {"1", "true", "yes", "y", "on"},
        calibration_dir=args.calibration_dir,
        absolute_pose_duration_s=args.absolute_pose_duration_s,
        absolute_pose_hold_s=args.absolute_pose_hold_s,
        absolute_pose_control_hz=args.absolute_pose_control_hz,
        absolute_pose_tolerance=args.absolute_pose_tolerance,
        absolute_pose_send_mode=args.absolute_pose_send_mode,
        absolute_pose_wait_until_reached=str(args.absolute_pose_wait_until_reached).strip().lower() in {"1", "true", "yes", "y", "on"},
        absolute_pose_reach_tolerance=args.absolute_pose_reach_tolerance,
        absolute_pose_max_wait_s=args.absolute_pose_max_wait_s,
        relative_delta_duration_s=args.relative_delta_duration_s,
        relative_delta_control_hz=args.relative_delta_control_hz,
        lock_pre_primitive_motors=args.lock_pre_primitive_motors,
        camera_role=args.camera_role,
        camera_config=args.camera_config,
        camera_index=args.camera_index,
        camera_profile=args.camera_profile,
        camera_profiles_path=args.camera_profiles_path,
        geometry_camera=args.geometry_camera,
        vlm_selection_frequency=args.vlm_selection_frequency,
        marker_lost_reacquire_steps=args.marker_lost_reacquire_steps,
        marker_jump_threshold_px=args.marker_jump_threshold_px,
        tracking_confidence_threshold=args.tracking_confidence_threshold,
        force_reobserve=str(args.force_reobserve).strip().lower() in {"1", "true", "yes", "y", "on"},
        vlm_backend=args.vlm_backend,
        vlm_config_path=args.vlm_config_path,
        ollama_endpoint=args.ollama_endpoint,
        vlm_model=args.vlm_model,
        scene_observer_image_mode=args.scene_observer_image_mode,
        target_grounding_mode=args.target_grounding_mode,
        target_search_roi=args.target_search_roi or None,
        excluded_regions=args.excluded_regions or None,
        target_profile_name=args.target_profile,
        vlm_candidate_anchor_min_confidence=args.vlm_candidate_anchor_min_confidence,
        vlm_candidate_anchor_image_mode=args.vlm_candidate_anchor_image_mode,
        vlm_candidate_anchor_max_candidates=args.vlm_candidate_anchor_max_candidates,
        grounding_dino_model_id=args.grounding_dino_model_id,
        grounding_dino_box_threshold=args.grounding_dino_box_threshold,
        grounding_dino_text_threshold=args.grounding_dino_text_threshold,
        grounding_dino_device=args.grounding_dino_device,
        grounding_dino_max_area_ratio=args.grounding_dino_max_area_ratio,
        grounding_dino_min_area_ratio=args.grounding_dino_min_area_ratio,
        grounding_dino_edge_margin_px=args.grounding_dino_edge_margin_px,
        grounding_dino_max_detections=args.grounding_dino_max_detections,
        grounding_dino_labels=args.grounding_dino_labels or None,
        vlm_grid_anchor_rows=args.vlm_grid_anchor_rows,
        vlm_grid_anchor_cols=args.vlm_grid_anchor_cols,
        vlm_grid_anchor_min_confidence=args.vlm_grid_anchor_min_confidence,
        vlm_coarse_grid_rows=args.vlm_coarse_grid_rows,
        vlm_coarse_grid_cols=args.vlm_coarse_grid_cols,
        vlm_fine_grid_rows=args.vlm_fine_grid_rows,
        vlm_fine_grid_cols=args.vlm_fine_grid_cols,
        vlm_fine_grid_expand_scale=args.vlm_fine_grid_expand_scale,
        vlm_coarse_anchor_min_confidence=args.vlm_coarse_anchor_min_confidence,
        vlm_fine_anchor_min_confidence=args.vlm_fine_anchor_min_confidence,
        vlm_grid_label_style=args.vlm_grid_label_style,
        target_profiles_path=args.target_profiles_path,
        auto_target_profile_output=args.auto_target_profile_output or None,
        auto_target_profile_save=str(args.auto_target_profile_save).strip().lower() in {"1", "true", "yes", "y", "on"},
        auto_target_bootstrap_mode=args.auto_target_bootstrap_mode,
        auto_target_bootstrap_output=args.auto_target_bootstrap_output,
        auto_target_candidate_source=args.auto_target_candidate_source,
        auto_target_detector_mode=args.auto_target_detector_mode,
        auto_target_vlm_bootstrap=str(args.auto_target_vlm_bootstrap).strip().lower() in {"1", "true", "yes", "y", "on"},
        auto_target_refine_seed_bbox=str(args.auto_target_refine_seed_bbox).strip().lower() in {"1", "true", "yes", "y", "on"},
        auto_target_seed_expand_scale=args.auto_target_seed_expand_scale,
        auto_target_seed_expand_min_px=args.auto_target_seed_expand_min_px,
        auto_target_object_refine_mode=args.auto_target_object_refine_mode,
        auto_target_crop_expand_scale=args.auto_target_crop_expand_scale,
        auto_target_min_width_px=args.auto_target_min_width_px,
        auto_target_min_height_px=args.auto_target_min_height_px,
        auto_target_min_area_px=args.auto_target_min_area_px,
        auto_target_max_area_ratio=args.auto_target_max_area_ratio,
        auto_target_min_profile_confidence=args.auto_target_min_profile_confidence,
        target_lock_timing=args.target_lock_timing,
        invert_horizontal_primitives=str(args.invert_horizontal_primitives).strip().lower() in {"1", "true", "yes", "y", "on"},
        primitive_vector_map_path=args.primitive_vector_map_path,
        vector_policy_min_improvement_px=args.vector_policy_min_improvement_px,
        vector_policy_stop_distance_px=args.vector_policy_stop_distance_px,
        calibrate_primitive_image_vectors=str(args.calibrate_primitive_image_vectors).strip().lower() in {"1", "true", "yes", "y", "on"},
        calibration_primitives=args.calibration_primitives,
        primitive_vector_map_output=args.primitive_vector_map_output,
        auto_pre_primitive=str(args.auto_pre_primitive).strip().lower() in {"1", "true", "yes", "y", "on"},
        validate_calibration_config=str(args.validate_calibration_config).strip().lower() in {"1", "true", "yes", "y", "on"},
        calibration_return_to_pre_primitive=str(args.calibration_return_to_pre_primitive).strip().lower() in {"1", "true", "yes", "y", "on"},
        hold_after_stop=hold_after_stop,
        stop_hold_s=args.stop_hold_s,
        post_stop_grasp_sequence=str(args.post_stop_grasp_sequence).strip().lower() in {"1", "true", "yes", "y", "on"},
        post_stop_grasp_primitives=args.post_stop_grasp_primitives,
        record_post_stop_grasp_primitive=args.record_post_stop_grasp_primitive,
        approach_mode=args.approach_mode,
        fixed_approach_primitives=args.fixed_approach_primitives,
        fixed_approach_assume_ready=str(args.fixed_approach_assume_ready).strip().lower() in {"1", "true", "yes", "y", "on"},
        post_stop_grasp_output_path=args.post_stop_grasp_output_path,
        leader_port=args.leader_port,
        leader_id=args.leader_id,
        post_stop_grasp_record_mode=args.post_stop_grasp_record_mode,
        post_stop_grasp_record_prefix_primitives=args.post_stop_grasp_record_prefix_primitives,
        post_stop_grasp_record_delay_s=args.post_stop_grasp_record_delay_s,
        post_stop_grasp_record_seconds=args.post_stop_grasp_record_seconds,
        post_stop_grasp_sample_hz=args.post_stop_grasp_sample_hz,
        post_stop_grasp_settle_s=args.post_stop_grasp_settle_s,
        post_stop_grasp_lowering_policy=args.post_stop_grasp_lowering_policy,
        side_gap_camera_role=args.side_gap_camera_role,
        side_gap_lower_primitives=args.side_gap_lower_primitives,
        side_gap_target_gap_px=args.side_gap_target_gap_px,
        side_gap_max_lower_steps=args.side_gap_max_lower_steps,
        side_gap_min_detection_confidence=args.side_gap_min_detection_confidence,
        side_gap_debug=str(args.side_gap_debug).strip().lower() in {"1", "true", "yes", "y", "on"},
        side_gap_close_on_success=str(args.side_gap_close_on_success).strip().lower() in {"1", "true", "yes", "y", "on"},
        side_gap_target_detection=args.side_gap_target_detection,
        side_gap_target_roi=args.side_gap_target_roi,
        side_gap_horizontal_margin_px=args.side_gap_horizontal_margin_px,
        side_gap_blue_min_area=args.side_gap_blue_min_area,
        side_gap_blue_max_area=args.side_gap_blue_max_area,
        side_gap_gripper_tip_detection=args.side_gap_gripper_tip_detection,
        side_gap_debug_white_tip_shape=str(args.side_gap_debug_white_tip_shape).strip().lower() in {"1", "true", "yes", "y", "on"},
        side_gap_red_marker_min_area=args.side_gap_red_marker_min_area,
        side_gap_red_marker_max_area=args.side_gap_red_marker_max_area,
        side_gap_red_marker_max_above_target_px=args.side_gap_red_marker_max_above_target_px,
        side_gap_red_marker_max_below_target_px=args.side_gap_red_marker_max_below_target_px,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary_path)
    print(markdown_path)
    return 0


def record_so101_leader_primitive_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record a leader-arm SO101 primitive preset.")
    parser.add_argument("--primitive-name", required=True)
    parser.add_argument("--execution-mode", default="")
    parser.add_argument("--absolute-pose-source", default="follower")
    parser.add_argument("--leader-port", required=True)
    parser.add_argument("--follower-port", required=True)
    parser.add_argument("--record-seconds", type=float, default=3.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_LEADER_PRIMITIVE_PATH)
    parser.add_argument("--leader-id", default="so101_leader")
    parser.add_argument("--follower-id", default="so101_follower")
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--settle-s", type=float, default=0.25)
    parser.add_argument("--human-note", default="")
    parser.add_argument("--enabled", default="true")
    args = parser.parse_args(argv)

    enabled = str(args.enabled).strip().lower() in {"1", "true", "yes", "y", "on"}
    summary, summary_path, markdown_path = record_leader_recorded_primitive(
        primitive_name=args.primitive_name,
        execution_mode=args.execution_mode or None,
        absolute_pose_source=args.absolute_pose_source,
        leader_port=args.leader_port,
        follower_port=args.follower_port,
        record_seconds=args.record_seconds,
        output_path=args.output,
        leader_id=args.leader_id,
        follower_id=args.follower_id,
        sample_hz=args.sample_hz,
        settle_s=args.settle_s,
        human_note=args.human_note or None,
        enabled=enabled,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary_path)
    print(markdown_path)
    return 0


def record_so101_follower_pose_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record a follower-only SO101 absolute pose preset.")
    parser.add_argument("--primitive-name", required=True)
    parser.add_argument("--follower-port", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_LEADER_PRIMITIVE_PATH)
    parser.add_argument("--follower-id", default="so101_follower")
    parser.add_argument("--sample-hz", type=float, default=1.0)
    parser.add_argument("--enabled", default="true")
    parser.add_argument("--print-only", default="false")
    args = parser.parse_args(argv)

    enabled = str(args.enabled).strip().lower() in {"1", "true", "yes", "y", "on"}
    print_only = str(args.print_only).strip().lower() in {"1", "true", "yes", "y", "on"}
    summary, summary_path, markdown_path = record_follower_current_pose(
        primitive_name=args.primitive_name,
        follower_port=args.follower_port,
        output_path=args.output,
        follower_id=args.follower_id,
        sample_hz=args.sample_hz,
        enabled=enabled,
        print_only=print_only,
    )
    if not print_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary_path is not None:
            print(summary_path)
        if markdown_path is not None:
            print(markdown_path)
    return 0


def record_leader_teleop_follower_pose_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record a leader-teleop follower pose preset.")
    parser.add_argument("--primitive-name", required=True)
    parser.add_argument("--leader-port", required=True)
    parser.add_argument("--follower-port", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_LEADER_PRIMITIVE_PATH)
    parser.add_argument("--leader-id", default="so101_leader")
    parser.add_argument("--follower-id", default="so101_follower")
    parser.add_argument("--record-seconds", type=float, default=3.0)
    parser.add_argument("--sample-hz", type=float, default=5.0)
    parser.add_argument("--dry-run", default="true")
    parser.add_argument("--i-understand-this-will-move-robot", action="store_true")
    parser.add_argument("--enabled", default="true")
    args = parser.parse_args(argv)

    dry_run = str(args.dry_run).strip().lower() in {"1", "true", "yes", "y", "on"}
    enabled = str(args.enabled).strip().lower() in {"1", "true", "yes", "y", "on"}
    summary, summary_path, markdown_path = record_leader_teleop_follower_pose(
        primitive_name=args.primitive_name,
        leader_port=args.leader_port,
        follower_port=args.follower_port,
        output_path=args.output,
        leader_id=args.leader_id,
        follower_id=args.follower_id,
        record_seconds=args.record_seconds,
        sample_hz=args.sample_hz,
        dry_run=dry_run,
        i_understand_this_will_move_robot=bool(args.i_understand_this_will_move_robot),
        enabled=enabled,
    )
    if not dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary_path is not None:
            print(summary_path)
        if markdown_path is not None:
            print(markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_so101_vlm_primitive_reach_cli())
