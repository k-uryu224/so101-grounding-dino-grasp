from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from lerobot.research.local_llm_grid import OllamaVLMActionPolicy
from lerobot.research.vlm_client import OllamaVLMClient

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "so101_lab" / "vlm" / "scene_observer_v1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "vlm" / "scene_observer_runs"
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_VLM_ENDPOINT = "http://localhost:11434/api/chat"
DEFAULT_VLM_MODEL = "llava"
DEFAULT_VLM_ENDPOINT_ENV = "SO101_VLM_ENDPOINT"
DEFAULT_VLM_MODEL_ENV = "SO101_VLM_MODEL"

SCENE_SCHEMA_KEYS = [
    "target_name",
    "target_visible",
    "target_location",
    "distractors",
    "confidence",
    "recommended_action",
    "risk_notes",
    "wrist_motor_block_visible",
    "wrist_motor_block_confidence",
    "wrist_motor_relative_position",
    "wrist_motor_distance_band",
    "pregrasp_ready",
    "stop_recommended",
    "reobserve_recommended",
    "risk",
    "wrist_motor_reason",
    "wrist_motor_over_target_band",
    "wrist_motor_centered_on_target_band",
    "wrist_motor_before_target_band",
    "wrist_motor_past_target_band",
    "target_band_occluded_by_robot",
    "gripper_tip_relation_to_target_band",
    "pregrasp_ready_rule_candidate",
    "pregrasp_rule_reason",
]

WRIST_MOTOR_RELATIVE_POSITION_VALUES = {
    "left_of_target",
    "aligned_horizontally",
    "right_of_target",
    "past_target",
    "unknown",
}
WRIST_MOTOR_DISTANCE_BAND_VALUES = {
    "far",
    "approaching",
    "near_target_frontier",
    "pregrasp_band",
    "too_close",
    "unknown",
}
WRIST_MOTOR_RISK_VALUES = {
    "low",
    "medium",
    "high",
    "unknown",
}
TARGET_BAND_OCCLUSION_VALUES = {
    "none",
    "partial",
    "heavy",
    "unknown",
}
GRIPPER_TIP_RELATION_VALUES = {
    "before",
    "at_band",
    "past",
    "unknown",
}

CANDIDATE_SELECTION_SCHEMA_KEYS = [
    "target_candidate_id",
    "target_confidence",
    "target_reason",
    "gripper_marker_candidate_id",
    "gripper_marker_confidence",
    "gripper_marker_reason",
]


def build_vlm_scene_prompt(task_instruction: str, target_name: str | None = None) -> str:
    prompt = (
        "You are a SO101 scene observer.\n"
        "Read the camera image and describe the scene for downstream rollout metadata.\n"
        "Return JSON only with these keys:\n"
        f"{json.dumps(SCENE_SCHEMA_KEYS, ensure_ascii=False)}\n"
        f"Task instruction: {task_instruction}\n"
    )
    prompt += (
        "\nYou must always output all required fields above.\n"
        "The wrist_motor_block fields are required log-only observation fields.\n"
        "The wrist_motor_block is the black rectangular motor housing directly behind the gripper fingers, attached to the white robot wrist structure.\n"
        "Do not confuse it with cables, shadows, phones, keyboards, camera mounts, or the gripper fingertips.\n"
        "These wrist_motor_block fields are for logging only and should not replace the main target fields.\n"
        "The target band is the white box / white strip target region on the table.\n"
        "You must also report direct observation facts about whether the wrist motor block overlaps the target band, is centered on it, is still before it, or has already passed it.\n"
        "For wrist_motor_over_target_band, do not require a strict full overlap. Mark it true when the wrist motor block is sufficiently close to the front edge through the upper area of the target band and appears to be in a plausible final forward-stop region before grasp preparation.\n"
        "For wrist_motor_before_target_band, only mark true when the wrist motor block is clearly still far enough away that additional forward motion is still needed.\n"
        "For gripper_tip_relation_to_target_band, use at_band when the gripper tip is near the front edge of the target band or already on the band; do not keep labeling that situation as before.\n"
        "If the wrist motor block or gripper has not passed the target, the target is not being pushed, and the target is not heavily occluded, prefer these direct observation fields over a conservative still-approaching guess.\n"
        "In this setup, the best pre-grasp state is when the wrist motor block has moved sufficiently over the white target band, not merely when it first touches the band.\n"
        "Do not mark early overlap as pregrasp_band if the gripper still needs to move forward.\n"
        "Use near_target_frontier for early approach near the target.\n"
        "Use pregrasp_band for the final forward-stop point before grasp preparation.\n"
        "Judge each image independently and do not copy example values.\n"
        "If the wrist motor block is not visible or cannot be judged, output exactly:\n"
        '- "wrist_motor_block_visible": false\n'
        '- "wrist_motor_block_confidence": 0.0\n'
        '- "wrist_motor_relative_position": "unknown"\n'
        '- "wrist_motor_distance_band": "unknown"\n'
        '- "pregrasp_ready": false\n'
        '- "stop_recommended": false\n'
        '- "reobserve_recommended": true\n'
        '- "risk": "unknown"\n'
        '- "wrist_motor_reason": ""\n'
        '- "wrist_motor_over_target_band": false\n'
        '- "wrist_motor_centered_on_target_band": false\n'
        '- "wrist_motor_before_target_band": false\n'
        '- "wrist_motor_past_target_band": false\n'
        '- "target_band_occluded_by_robot": "unknown"\n'
        '- "gripper_tip_relation_to_target_band": "unknown"\n'
        '- "pregrasp_ready_rule_candidate": false\n'
        '- "pregrasp_rule_reason": ""\n'
        "Allowed values:\n"
        'wrist_motor_relative_position: ["left_of_target", "aligned_horizontally", "right_of_target", "past_target", "unknown"]\n'
        'wrist_motor_distance_band: ["far", "approaching", "near_target_frontier", "pregrasp_band", "too_close", "unknown"]\n'
        'risk: ["low", "medium", "high", "unknown"]\n'
        'target_band_occluded_by_robot: ["none", "partial", "heavy", "unknown"]\n'
        'gripper_tip_relation_to_target_band: ["before", "at_band", "past", "unknown"]\n'
        "Interpretation guidance for this setup:\n"
        "- step0 is typically far or approaching\n"
        "- step1 is typically approaching\n"
        "- step2 is typically approaching or near_target_frontier\n"
        "- step3 is typically near_target_frontier\n"
        "- step4 is the positive example of pregrasp_band\n"
        "- step4 is not too_close in this setup\n"
    )
    if target_name:
        prompt += f"Target name: {target_name}\n"
        prompt += (
            "Important:\n"
            'The JSON field "target_name" is not a free-form visual label.\n'
            "It must exactly equal the requested Target name.\n"
            f'For this request, output exactly: "target_name": "{target_name}"\n'
            "Do not replace it with a visible person, hand, shirt, box, cube, container, or any other object.\n"
            "Use target_visible, target_location, distractors, confidence, recommended_action, and risk_notes to describe what you see.\n"
        )
        if target_name == "white_box":
            prompt += (
                'The requested target object is named "white_box" in this dataset.\n'
                "It may visually appear as a white box, white cube, white rectangular object, or small container.\n"
                "Even if a person or hand is visible, do not set target_name to the person.\n"
                'Always output exactly: "target_name": "white_box"\n'
                'If a person is visible, include it in "distractors" or "risk_notes", not in "target_name".\n'
            )
        elif target_name == "pen":
            prompt += 'Always output exactly: "target_name": "pen"\n'
    prompt += (
        "Use concise scene language.\n"
        "Do not output motor commands, joint angles, or low-level control.\n"
        "Example JSON:\n"
        '{"target_name":"pen","target_visible":true,"target_location":"front center","distractors":["white_box"],"confidence":0.82,"recommended_action":"approach target from above","risk_notes":["target is close to distractor"],"wrist_motor_block_visible":true,"wrist_motor_block_confidence":0.76,"wrist_motor_relative_position":"aligned_horizontally","wrist_motor_distance_band":"approaching","pregrasp_ready":false,"stop_recommended":false,"reobserve_recommended":false,"risk":"low","wrist_motor_reason":"The wrist motor block is visible and still approaching the target.","wrist_motor_over_target_band":false,"wrist_motor_centered_on_target_band":false,"wrist_motor_before_target_band":true,"wrist_motor_past_target_band":false,"target_band_occluded_by_robot":"partial","gripper_tip_relation_to_target_band":"before","pregrasp_ready_rule_candidate":false,"pregrasp_rule_reason":"The wrist motor block has not yet moved sufficiently over the target band."}'
    )
    return prompt


def build_vlm_candidate_selection_prompt(
    *,
    task_instruction: str,
    target_name: str | None,
    target_label: str | None,
    cv_pen_candidates: list[dict[str, Any]],
    cv_gripper_marker_candidates: list[dict[str, Any]],
) -> str:
    return (
        "You are selecting the best SO101 OpenCV candidates from an annotated camera image.\n"
        "Do not estimate distance, stopping, or control.\n"
        "Only choose which candidate ID most likely matches the real target object and which candidate ID most likely matches the real gripper marker.\n"
        "Return JSON only with these keys:\n"
        f"{json.dumps(CANDIDATE_SELECTION_SCHEMA_KEYS, ensure_ascii=False)}\n"
        f"Task instruction: {task_instruction}\n"
        f"Requested target name: {target_name or ''}\n"
        f"Target object label: {target_label or target_name or 'target object'}\n"
        "If no reliable candidate exists for a field, return null for that candidate ID and low confidence for that field.\n"
        "Use only the candidate IDs shown in the candidate list.\n"
        "Do not invent new IDs.\n"
        "Do not judge whether the robot should stop.\n"
        "Choose the candidate that best corresponds to the target object.\n"
        "Do not choose robot parts, cables, table texture, feet, chair, or background objects.\n"
        "The gripper marker candidate must be on the real robot gripper / wrist area. Do not choose a colored mark on the target object as the gripper marker.\n"
        f"Target candidates: {json.dumps(cv_pen_candidates, ensure_ascii=False)}\n"
        f"Gripper marker candidates: {json.dumps(cv_gripper_marker_candidates, ensure_ascii=False)}\n"
        "target_confidence and gripper_marker_confidence must each be between 0.0 and 1.0.\n"
        'Example JSON: {"target_candidate_id":"target_candidate_01","target_confidence":0.72,"target_reason":"This candidate matches the requested target object.","gripper_marker_candidate_id":"gripper_marker_candidate_01","gripper_marker_confidence":0.91,"gripper_marker_reason":"This compact candidate is on the robot gripper area and not on the target object."}'
    )


def _clean_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return str(value).strip() or None


def _resolve_vlm_setting(
    cli_value: str | None,
    config_payload: dict[str, Any] | None,
    *,
    config_key: str,
    env_key_name_key: str,
    default_value: str,
    default_env_key: str,
) -> tuple[str, str]:
    cli_resolved = _clean_optional_string(cli_value)
    if cli_resolved:
        return cli_resolved, "cli"

    config_value = _clean_optional_string((config_payload or {}).get(config_key))
    if config_value:
        return config_value, "config"

    env_key = _clean_optional_string((config_payload or {}).get(env_key_name_key)) or default_env_key
    env_value = _clean_optional_string(os.environ.get(env_key))
    if env_value:
        return env_value, f"env:{env_key}"

    return default_value, "default"


def resolve_vlm_endpoint(cli_endpoint: str | None, config_payload: dict[str, Any] | None = None) -> tuple[str, str]:
    return _resolve_vlm_setting(
        cli_endpoint,
        config_payload,
        config_key="ollama_endpoint",
        env_key_name_key="ollama_endpoint_env",
        default_value=DEFAULT_VLM_ENDPOINT,
        default_env_key=DEFAULT_VLM_ENDPOINT_ENV,
    )


def resolve_vlm_model(cli_model: str | None, config_payload: dict[str, Any] | None = None) -> tuple[str, str]:
    return _resolve_vlm_setting(
        cli_model,
        config_payload,
        config_key="vlm_model",
        env_key_name_key="vlm_model_env",
        default_value=DEFAULT_VLM_MODEL,
        default_env_key=DEFAULT_VLM_MODEL_ENV,
    )


def parse_vlm_scene_response(text: str) -> dict[str, Any]:
    payload = text.strip()
    if payload.startswith("```"):
        lines = payload.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        payload = "\n".join(lines).strip()
    if not payload:
        raise ValueError("Empty VLM scene response")

    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        start = payload.find("{")
        end = payload.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(payload[start : end + 1])
        else:
            raise ValueError("VLM scene response is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError("VLM scene response must be a JSON object")
    return parsed


def validate_vlm_scene_observation(obs: dict[str, Any]) -> dict[str, Any]:
    required_keys = list(SCENE_SCHEMA_KEYS)
    observation_keys = sorted(obs.keys()) if isinstance(obs, dict) else []
    missing_keys = [key for key in required_keys if key not in obs]
    type_errors: list[str] = []

    target_visible_is_bool = isinstance(obs.get("target_visible"), bool)
    if "target_visible" in obs and not target_visible_is_bool:
        type_errors.append("target_visible must be a bool")

    confidence = obs.get("confidence")
    confidence_in_range = isinstance(confidence, (int, float)) and 0.0 <= float(confidence) <= 1.0
    if "confidence" in obs and not confidence_in_range:
        type_errors.append("confidence must be within 0..1")

    distractors = obs.get("distractors")
    if "distractors" in obs and not isinstance(distractors, list):
        type_errors.append("distractors must be a list")

    risk_notes = obs.get("risk_notes")
    if "risk_notes" in obs and not isinstance(risk_notes, list):
        type_errors.append("risk_notes must be a list")

    wrist_motor_block_visible_is_bool = isinstance(obs.get("wrist_motor_block_visible"), bool)
    if "wrist_motor_block_visible" in obs and not wrist_motor_block_visible_is_bool:
        type_errors.append("wrist_motor_block_visible must be a bool")

    wrist_motor_block_confidence = obs.get("wrist_motor_block_confidence")
    wrist_motor_block_confidence_in_range = isinstance(wrist_motor_block_confidence, (int, float)) and 0.0 <= float(
        wrist_motor_block_confidence
    ) <= 1.0
    if "wrist_motor_block_confidence" in obs and not wrist_motor_block_confidence_in_range:
        type_errors.append("wrist_motor_block_confidence must be within 0..1")

    for boolean_key in ("pregrasp_ready", "stop_recommended", "reobserve_recommended"):
        if boolean_key in obs and not isinstance(obs.get(boolean_key), bool):
            type_errors.append(f"{boolean_key} must be a bool")

    relative_position = obs.get("wrist_motor_relative_position")
    if "wrist_motor_relative_position" in obs and relative_position not in WRIST_MOTOR_RELATIVE_POSITION_VALUES:
        type_errors.append("wrist_motor_relative_position must be one of the allowed enum values")

    distance_band = obs.get("wrist_motor_distance_band")
    if "wrist_motor_distance_band" in obs and distance_band not in WRIST_MOTOR_DISTANCE_BAND_VALUES:
        type_errors.append("wrist_motor_distance_band must be one of the allowed enum values")

    risk_value = obs.get("risk")
    if "risk" in obs and risk_value not in WRIST_MOTOR_RISK_VALUES:
        type_errors.append("risk must be one of the allowed enum values")

    if "wrist_motor_reason" in obs and not isinstance(obs.get("wrist_motor_reason"), str):
        type_errors.append("wrist_motor_reason must be a string")

    for boolean_key in (
        "wrist_motor_over_target_band",
        "wrist_motor_centered_on_target_band",
        "wrist_motor_before_target_band",
        "wrist_motor_past_target_band",
        "pregrasp_ready_rule_candidate",
    ):
        if boolean_key in obs and not isinstance(obs.get(boolean_key), bool):
            type_errors.append(f"{boolean_key} must be a bool")

    occlusion_value = obs.get("target_band_occluded_by_robot")
    if "target_band_occluded_by_robot" in obs and occlusion_value not in TARGET_BAND_OCCLUSION_VALUES:
        type_errors.append("target_band_occluded_by_robot must be one of the allowed enum values")

    tip_relation = obs.get("gripper_tip_relation_to_target_band")
    if "gripper_tip_relation_to_target_band" in obs and tip_relation not in GRIPPER_TIP_RELATION_VALUES:
        type_errors.append("gripper_tip_relation_to_target_band must be one of the allowed enum values")

    if "pregrasp_rule_reason" in obs and not isinstance(obs.get("pregrasp_rule_reason"), str):
        type_errors.append("pregrasp_rule_reason must be a string")

    valid = not missing_keys and not type_errors and target_visible_is_bool and confidence_in_range
    return {
        "valid": valid,
        "required_keys": required_keys,
        "missing_keys": missing_keys,
        "type_errors": type_errors,
        "confidence_in_range": confidence_in_range,
        "target_visible_is_bool": target_visible_is_bool,
        "wrist_motor_block_visible_is_bool": wrist_motor_block_visible_is_bool,
        "wrist_motor_block_confidence_in_range": wrist_motor_block_confidence_in_range,
        "observation_keys": observation_keys,
    }


def parse_vlm_candidate_selection_response(text: str) -> dict[str, Any]:
    parsed = parse_vlm_scene_response(text)
    if not isinstance(parsed, dict):
        raise ValueError("VLM candidate selection response must be a JSON object")
    return parsed


def validate_vlm_candidate_selection(
    payload: dict[str, Any],
    *,
    allowed_pen_candidate_ids: set[str],
    allowed_gripper_marker_candidate_ids: set[str],
) -> dict[str, Any]:
    normalized_allowed_pen_candidate_ids = set(allowed_pen_candidate_ids)
    normalized_allowed_pen_candidate_ids.update(
        candidate_id.replace("target_candidate_", "pen_candidate_")
        for candidate_id in allowed_pen_candidate_ids
        if isinstance(candidate_id, str) and candidate_id.startswith("target_candidate_")
    )
    missing_keys: list[str] = []
    if "target_candidate_id" not in payload and "pen_candidate_id" not in payload and "pen_seed_candidate_id" not in payload:
        missing_keys.append("target_candidate_id")
    if "target_confidence" not in payload and "pen_confidence" not in payload:
        missing_keys.append("target_confidence")
    if "target_reason" not in payload and "pen_reason" not in payload:
        missing_keys.append("target_reason")
    for key in ("gripper_marker_candidate_id", "gripper_marker_confidence", "gripper_marker_reason"):
        if key not in payload:
            missing_keys.append(key)
    type_errors: list[str] = []
    pen_candidate_id = payload.get("target_candidate_id")
    if pen_candidate_id is None:
        pen_candidate_id = payload.get("pen_candidate_id")
    if pen_candidate_id is None:
        pen_candidate_id = payload.get("pen_seed_candidate_id")
    gripper_marker_candidate_id = payload.get("gripper_marker_candidate_id")
    pen_confidence = payload.get("target_confidence", payload.get("pen_confidence"))
    pen_reason = payload.get("target_reason", payload.get("pen_reason"))
    gripper_marker_confidence = payload.get("gripper_marker_confidence")
    gripper_marker_reason = payload.get("gripper_marker_reason")

    if pen_candidate_id is not None and not isinstance(pen_candidate_id, str):
        type_errors.append("pen_candidate_id must be a string or null")
    if isinstance(pen_candidate_id, str) and pen_candidate_id not in normalized_allowed_pen_candidate_ids:
        type_errors.append("pen_candidate_id must match one of the allowed pen candidate IDs")

    if gripper_marker_candidate_id is not None and not isinstance(gripper_marker_candidate_id, str):
        type_errors.append("gripper_marker_candidate_id must be a string or null")
    if isinstance(gripper_marker_candidate_id, str) and gripper_marker_candidate_id not in allowed_gripper_marker_candidate_ids:
        type_errors.append("gripper_marker_candidate_id must match one of the allowed gripper marker candidate IDs")

    pen_confidence_in_range = isinstance(pen_confidence, (int, float)) and 0.0 <= float(pen_confidence) <= 1.0
    if not pen_confidence_in_range:
        type_errors.append("pen_confidence must be within 0..1")

    gripper_marker_confidence_in_range = isinstance(gripper_marker_confidence, (int, float)) and 0.0 <= float(
        gripper_marker_confidence
    ) <= 1.0
    if not gripper_marker_confidence_in_range:
        type_errors.append("gripper_marker_confidence must be within 0..1")

    if not isinstance(pen_reason, str):
        type_errors.append("pen_reason must be a string")
    if not isinstance(gripper_marker_reason, str):
        type_errors.append("gripper_marker_reason must be a string")

    return {
        "valid": not missing_keys and not type_errors,
        "missing_keys": missing_keys,
        "type_errors": type_errors,
        "confidence_in_range": pen_confidence_in_range and gripper_marker_confidence_in_range,
        "pen_confidence_in_range": pen_confidence_in_range,
        "gripper_marker_confidence_in_range": gripper_marker_confidence_in_range,
        "candidate_keys": sorted(payload.keys()) if isinstance(payload, dict) else [],
    }


def build_mock_vlm_scene_response(task_instruction: str, target_name: str | None = None) -> dict[str, Any]:
    target = target_name or "pen"
    return {
        "target_name": target,
        "target_visible": True,
        "target_location": "front center",
        "distractors": ["white_box"],
        "confidence": 0.82,
        "recommended_action": f"approach {target} from above",
        "risk_notes": ["target is close to distractor"],
        "wrist_motor_block_visible": True,
        "wrist_motor_block_confidence": 0.76,
        "wrist_motor_relative_position": "unknown",
        "wrist_motor_distance_band": "approaching",
        "pregrasp_ready": False,
        "stop_recommended": False,
        "reobserve_recommended": False,
        "risk": "low",
        "wrist_motor_reason": "Mock observer reports the wrist motor block as visible but not yet in a pre-grasp band.",
        "wrist_motor_over_target_band": False,
        "wrist_motor_centered_on_target_band": False,
        "wrist_motor_before_target_band": True,
        "wrist_motor_past_target_band": False,
        "target_band_occluded_by_robot": "partial",
        "gripper_tip_relation_to_target_band": "before",
        "pregrasp_ready_rule_candidate": False,
        "pregrasp_rule_reason": "The wrist motor block is still before the final pre-grasp band.",
        "task_instruction": task_instruction,
    }


def _normalize_boolean(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    return default


def _normalize_probability(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    return default


def _normalize_enum(value: Any, *, allowed: set[str], default: str) -> str:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in allowed:
            return normalized
    return default


def ensure_wrist_motor_block_observation_fields(obs: dict[str, Any] | None) -> dict[str, Any]:
    normalized = dict(obs or {})
    normalized["wrist_motor_block_visible"] = _normalize_boolean(
        normalized.get("wrist_motor_block_visible"), default=False
    )
    normalized["wrist_motor_block_confidence"] = _normalize_probability(
        normalized.get("wrist_motor_block_confidence"), default=0.0
    )
    normalized["wrist_motor_relative_position"] = _normalize_enum(
        normalized.get("wrist_motor_relative_position"),
        allowed=WRIST_MOTOR_RELATIVE_POSITION_VALUES,
        default="unknown",
    )
    normalized["wrist_motor_distance_band"] = _normalize_enum(
        normalized.get("wrist_motor_distance_band"),
        allowed=WRIST_MOTOR_DISTANCE_BAND_VALUES,
        default="unknown",
    )
    normalized["pregrasp_ready"] = _normalize_boolean(normalized.get("pregrasp_ready"), default=False)
    normalized["stop_recommended"] = _normalize_boolean(normalized.get("stop_recommended"), default=False)
    normalized["reobserve_recommended"] = _normalize_boolean(
        normalized.get("reobserve_recommended"), default=False
    )
    normalized["risk"] = _normalize_enum(
        normalized.get("risk"), allowed=WRIST_MOTOR_RISK_VALUES, default="unknown"
    )
    wrist_motor_reason = normalized.get("wrist_motor_reason")
    normalized["wrist_motor_reason"] = wrist_motor_reason if isinstance(wrist_motor_reason, str) else ""
    normalized["wrist_motor_over_target_band"] = _normalize_boolean(
        normalized.get("wrist_motor_over_target_band"), default=False
    )
    normalized["wrist_motor_centered_on_target_band"] = _normalize_boolean(
        normalized.get("wrist_motor_centered_on_target_band"), default=False
    )
    normalized["wrist_motor_before_target_band"] = _normalize_boolean(
        normalized.get("wrist_motor_before_target_band"), default=False
    )
    normalized["wrist_motor_past_target_band"] = _normalize_boolean(
        normalized.get("wrist_motor_past_target_band"), default=False
    )
    normalized["target_band_occluded_by_robot"] = _normalize_enum(
        normalized.get("target_band_occluded_by_robot"),
        allowed=TARGET_BAND_OCCLUSION_VALUES,
        default="unknown",
    )
    normalized["gripper_tip_relation_to_target_band"] = _normalize_enum(
        normalized.get("gripper_tip_relation_to_target_band"),
        allowed=GRIPPER_TIP_RELATION_VALUES,
        default="unknown",
    )
    pregrasp_rule_candidate = (
        normalized["wrist_motor_over_target_band"]
        and normalized["wrist_motor_centered_on_target_band"]
        and not normalized["wrist_motor_past_target_band"]
        and normalized["target_band_occluded_by_robot"] != "heavy"
        and normalized["gripper_tip_relation_to_target_band"] != "past"
    )
    normalized["pregrasp_ready_rule_candidate"] = bool(pregrasp_rule_candidate)
    pregrasp_rule_reason = normalized.get("pregrasp_rule_reason")
    normalized["pregrasp_rule_reason"] = (
        pregrasp_rule_reason
        if isinstance(pregrasp_rule_reason, str)
        else (
            "Rule candidate is true because the wrist motor block is over and centered on the target band without a past-target condition."
            if pregrasp_rule_candidate
            else ""
        )
    )
    return normalized


def enforce_requested_target_name(obs: dict[str, Any], requested_target_name: str | None) -> dict[str, Any]:
    enforced = dict(obs)
    original_target_name = enforced.get("target_name")
    requested = _clean_optional_string(requested_target_name)
    raw = _clean_optional_string(original_target_name)
    target_name_enforced = bool(requested) and raw != requested
    enforced["target_name_before_enforcement"] = original_target_name
    enforced["original_target_name"] = original_target_name
    if requested:
        enforced["target_name_expected"] = requested
        if target_name_enforced:
            enforced["target_name"] = requested
    enforced["target_name_enforced"] = target_name_enforced
    enforced["target_name_match"] = bool(requested) and enforced.get("target_name") == requested
    enforced["target_name_predicted_raw"] = original_target_name
    enforced["target_name_predicted"] = enforced.get("target_name")
    return enforced


def run_vlm_scene_observer_with_ollama(
    *,
    task_instruction: str,
    target_name: str | None,
    image_path: str,
    ollama_endpoint: str,
    model: str,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Run the SO101 scene observer against an Ollama-compatible endpoint."""
    prompt = build_vlm_scene_prompt(task_instruction, target_name)
    image_validation = validate_scene_image_path(image_path)
    start_time = time.perf_counter()
    result: dict[str, Any] = {
        "status": "error",
        "vlm_backend": "ollama",
        "ollama_endpoint": ollama_endpoint,
        "vlm_model": model,
        "task_instruction": task_instruction,
        "target_name": target_name,
        "image": image_validation,
        "prompt": prompt,
        "raw_response": "",
        "vlm_scene_observation": {},
        "validation": {
            "valid": False,
            "missing_keys": list(SCENE_SCHEMA_KEYS),
            "type_errors": ["observer did not run"],
            "confidence_in_range": False,
            "target_visible_is_bool": False,
            "observation_keys": [],
        },
        "latency_sec": 0.0,
        "error_message": "",
        "created_at": datetime.now().isoformat(),
    }

    if not image_validation["image_valid"]:
        result["error_message"] = image_validation.get("image_reason", "invalid image path")
        result["latency_sec"] = round(time.perf_counter() - start_time, 6)
        return result

    client = OllamaVLMClient(model=model, endpoint=ollama_endpoint, timeout_sec=timeout_sec, json_mode=True)
    ok, message = client.preflight_check()
    result["requested_vlm_model"] = client.requested_model
    result["resolved_vlm_model"] = client.resolved_model
    result["vlm_model_normalized"] = client.model_normalized
    if not ok:
        result["error_message"] = message
        result["latency_sec"] = round(time.perf_counter() - start_time, 6)
        return result

    try:
        payload = client.chat(prompt, [image_path])
        raw_response = client.extract_text(payload)
        parsed_response = parse_vlm_scene_response(raw_response)
        parsed_response = ensure_wrist_motor_block_observation_fields(parsed_response)
        enforced_response = ensure_wrist_motor_block_observation_fields(
            enforce_requested_target_name(parsed_response, target_name)
        )
        validation = validate_vlm_scene_observation(parsed_response)
        result.update(
            {
                "status": "success" if validation["valid"] else "error",
                "raw_response": raw_response,
                "vlm_scene_observation": enforced_response,
                "vlm_scene_observation_raw": parsed_response,
                "target_name_before_enforcement": parsed_response.get("target_name"),
                "original_target_name": parsed_response.get("target_name"),
                "target_name_predicted_raw": parsed_response.get("target_name"),
                "target_name_predicted": enforced_response.get("target_name"),
                "target_name_enforced": enforced_response.get("target_name_enforced", False),
                "target_name_expected": target_name,
                "target_name_match": enforced_response.get("target_name_match", False),
                "validation": validation,
                "latency_sec": round(time.perf_counter() - start_time, 6),
                "error_message": "" if validation["valid"] else "scene observation validation failed",
            }
        )
        result["requested_vlm_model"] = client.requested_model
        result["resolved_vlm_model"] = client.resolved_model
        result["vlm_model_normalized"] = client.model_normalized
        return result
    except (ValueError, Exception) as exc:  # noqa: BLE001
        result["raw_response"] = locals().get("raw_response", "")
        result["error_message"] = str(exc)
        result["latency_sec"] = round(time.perf_counter() - start_time, 6)
        result["requested_vlm_model"] = client.requested_model
        result["resolved_vlm_model"] = client.resolved_model
        result["vlm_model_normalized"] = client.model_normalized
        return result


def run_vlm_candidate_selector_with_ollama(
    *,
    task_instruction: str,
    target_name: str | None,
    target_label: str | None,
    image_path: str,
    cv_pen_candidates: list[dict[str, Any]],
    cv_gripper_marker_candidates: list[dict[str, Any]],
    ollama_endpoint: str,
    model: str,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    prompt = build_vlm_candidate_selection_prompt(
        task_instruction=task_instruction,
        target_name=target_name,
        target_label=target_label,
        cv_pen_candidates=cv_pen_candidates,
        cv_gripper_marker_candidates=cv_gripper_marker_candidates,
    )
    image_validation = validate_scene_image_path(image_path)
    start_time = time.perf_counter()
    result: dict[str, Any] = {
        "status": "error",
        "vlm_backend": "ollama",
        "task_instruction": task_instruction,
        "target_name": target_name,
        "image": image_validation,
        "prompt": prompt,
        "raw_response": "",
        "selection": {},
        "validation": {
            "valid": False,
            "missing_keys": list(CANDIDATE_SELECTION_SCHEMA_KEYS),
            "type_errors": ["candidate selector did not run"],
            "confidence_in_range": False,
            "candidate_keys": [],
        },
        "latency_sec": 0.0,
        "error_message": "",
        "created_at": datetime.now().isoformat(),
    }
    if not image_validation["image_valid"]:
        result["error_message"] = image_validation.get("image_reason", "invalid image path")
        result["latency_sec"] = round(time.perf_counter() - start_time, 6)
        return result

    client = OllamaVLMClient(model=model, endpoint=ollama_endpoint, timeout_sec=timeout_sec, json_mode=True)
    ok, message = client.preflight_check()
    result["requested_vlm_model"] = client.requested_model
    result["resolved_vlm_model"] = client.resolved_model
    result["vlm_model_normalized"] = client.model_normalized
    if not ok:
        result["error_message"] = message
        result["latency_sec"] = round(time.perf_counter() - start_time, 6)
        return result

    try:
        payload = client.chat(prompt, [image_path])
        raw_response = client.extract_text(payload)
        parsed_response = parse_vlm_candidate_selection_response(raw_response)
        validation = validate_vlm_candidate_selection(
            parsed_response,
            allowed_pen_candidate_ids={str(item.get("candidate_id")) for item in cv_pen_candidates},
            allowed_gripper_marker_candidate_ids={str(item.get("candidate_id")) for item in cv_gripper_marker_candidates},
        )
        result.update(
            {
                "status": "success" if validation["valid"] else "error",
                "raw_response": raw_response,
                "selection": parsed_response,
                "validation": validation,
                "latency_sec": round(time.perf_counter() - start_time, 6),
                "error_message": "" if validation["valid"] else "candidate selection validation failed",
            }
        )
        return result
    except (ValueError, Exception) as exc:  # noqa: BLE001
        result["raw_response"] = locals().get("raw_response", "")
        result["error_message"] = str(exc)
        result["latency_sec"] = round(time.perf_counter() - start_time, 6)
        return result


def run_vlm_scene_observer_with_mock(
    *,
    task_instruction: str,
    target_name: str | None,
    image_path: str | None,
    requested_vlm_model: str | None = None,
    resolved_vlm_model: str | None = None,
) -> dict[str, Any]:
    prompt = build_vlm_scene_prompt(task_instruction, target_name)
    mock_response = build_mock_vlm_scene_response(task_instruction, target_name)
    parsed_response = parse_vlm_scene_response(json.dumps(mock_response, ensure_ascii=False))
    parsed_response = ensure_wrist_motor_block_observation_fields(parsed_response)
    enforced_response = ensure_wrist_motor_block_observation_fields(
        enforce_requested_target_name(parsed_response, target_name)
    )
    validation = validate_vlm_scene_observation(parsed_response)
    image_validation = validate_scene_image_path(image_path)
    requested_model = _clean_optional_string(requested_vlm_model) or DEFAULT_VLM_MODEL
    resolved_model = _clean_optional_string(resolved_vlm_model) or requested_model
    return {
        "status": "success" if validation["valid"] else "error",
        "vlm_backend": "mock",
        "requested_vlm_model": requested_model,
        "resolved_vlm_model": resolved_model,
        "vlm_model_normalized": resolved_model != requested_model,
        "task_instruction": task_instruction,
        "target_name": target_name,
        "image": image_validation,
        "prompt": prompt,
        "raw_response": json.dumps(mock_response, ensure_ascii=False),
        "mock_response": mock_response,
        "vlm_scene_observation": enforced_response,
        "vlm_scene_observation_raw": parsed_response,
        "target_name_before_enforcement": parsed_response.get("target_name"),
        "original_target_name": parsed_response.get("target_name"),
        "target_name_predicted_raw": parsed_response.get("target_name"),
        "target_name_predicted": enforced_response.get("target_name"),
        "target_name_enforced": enforced_response.get("target_name_enforced", False),
        "target_name_expected": target_name,
        "target_name_match": enforced_response.get("target_name_match", False),
        "validation": validation,
        "latency_sec": 0.0,
        "error_message": "" if validation["valid"] else "mock validation failed",
        "created_at": datetime.now().isoformat(),
    }


def run_vlm_candidate_selector_with_mock(
    *,
    task_instruction: str,
    target_name: str | None,
    target_label: str | None,
    image_path: str | None,
    cv_pen_candidates: list[dict[str, Any]],
    cv_gripper_marker_candidates: list[dict[str, Any]],
    requested_vlm_model: str | None = None,
    resolved_vlm_model: str | None = None,
) -> dict[str, Any]:
    prompt = build_vlm_candidate_selection_prompt(
        task_instruction=task_instruction,
        target_name=target_name,
        target_label=target_label,
        cv_pen_candidates=cv_pen_candidates,
        cv_gripper_marker_candidates=cv_gripper_marker_candidates,
    )
    mock_selection = {
        "target_candidate_id": cv_pen_candidates[0]["candidate_id"] if cv_pen_candidates else None,
        "target_confidence": 0.9 if cv_pen_candidates else 0.0,
        "target_reason": "Mock selector chose the first available target candidate.",
        "pen_candidate_id": cv_pen_candidates[0]["candidate_id"] if cv_pen_candidates else None,
        "pen_confidence": 0.9 if cv_pen_candidates else 0.0,
        "pen_reason": "Mock selector chose the first available pen candidate.",
        "gripper_marker_candidate_id": cv_gripper_marker_candidates[0]["candidate_id"] if cv_gripper_marker_candidates else None,
        "gripper_marker_confidence": 0.9 if cv_gripper_marker_candidates else 0.0,
        "gripper_marker_reason": "Mock selector chose the first available gripper marker candidate.",
    }
    parsed_response = parse_vlm_candidate_selection_response(json.dumps(mock_selection, ensure_ascii=False))
    validation = validate_vlm_candidate_selection(
        parsed_response,
        allowed_pen_candidate_ids={str(item.get("candidate_id")) for item in cv_pen_candidates},
        allowed_gripper_marker_candidate_ids={str(item.get("candidate_id")) for item in cv_gripper_marker_candidates},
    )
    requested_model = _clean_optional_string(requested_vlm_model) or DEFAULT_VLM_MODEL
    resolved_model = _clean_optional_string(resolved_vlm_model) or requested_model
    return {
        "status": "success" if validation["valid"] else "error",
        "vlm_backend": "mock",
        "requested_vlm_model": requested_model,
        "resolved_vlm_model": resolved_model,
        "vlm_model_normalized": resolved_model != requested_model,
        "task_instruction": task_instruction,
        "target_name": target_name,
        "image": validate_scene_image_path(image_path),
        "prompt": prompt,
        "raw_response": json.dumps(mock_selection, ensure_ascii=False),
        "selection": parsed_response,
        "validation": validation,
        "latency_sec": 0.0,
        "error_message": "" if validation["valid"] else "mock candidate validation failed",
        "created_at": datetime.now().isoformat(),
    }


def validate_scene_image_path(image_path: str | Path | None) -> dict[str, Any]:
    """Validate an optional image path for mock VLM scene observer inputs."""
    if image_path is None:
        return {
            "image_path": None,
            "image_provided": False,
            "image_exists": False,
            "image_suffix": "",
            "image_size_bytes": 0,
            "image_valid": False,
            "image_reason": "image path not provided",
        }

    path = Path(image_path)
    suffix = path.suffix.lower()
    exists = path.exists()
    size_bytes = path.stat().st_size if exists and path.is_file() else 0
    suffix_supported = suffix in SUPPORTED_IMAGE_SUFFIXES
    image_valid = exists and path.is_file() and suffix_supported
    reason = ""
    if not exists:
        reason = "image path does not exist"
    elif not path.is_file():
        reason = "image path is not a file"
    elif not suffix_supported:
        reason = "unsupported image suffix"

    return {
        "image_path": str(path),
        "image_provided": True,
        "image_exists": exists and path.is_file(),
        "image_suffix": suffix,
        "image_size_bytes": size_bytes,
        "image_valid": image_valid,
        "image_reason": reason,
    }


def run_capture_so101_vlm_scene_observation(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture a mock SO101 VLM scene observation.")
    parser.add_argument("--task_instruction", required=True)
    parser.add_argument("--target_name", default=None)
    parser.add_argument("--image_path", default=None)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config_path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--vlm_backend", choices=("mock", "ollama", "pasaana"), default="mock")
    parser.add_argument("--ollama_endpoint", default=None)
    parser.add_argument("--vlm_model", default=None)
    parser.add_argument("--mock", action="store_true", default=False)
    args = parser.parse_args(argv)

    config_payload = _read_json(args.config_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / f"scene_observation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    vlm_backend = "mock" if args.mock else args.vlm_backend
    resolved_endpoint, endpoint_source = resolve_vlm_endpoint(args.ollama_endpoint, config_payload)
    resolved_model, model_source = resolve_vlm_model(args.vlm_model, config_payload)

    if vlm_backend in {"ollama", "pasaana"}:
        payload = run_vlm_scene_observer_with_ollama(
            task_instruction=args.task_instruction,
            target_name=args.target_name,
            image_path=str(args.image_path) if args.image_path is not None else "",
            ollama_endpoint=resolved_endpoint,
            model=resolved_model,
        )
        payload["vlm_backend"] = vlm_backend
        payload["ollama_endpoint"] = resolved_endpoint
        payload["vlm_model"] = resolved_model
        payload["resolved_ollama_endpoint"] = resolved_endpoint
        payload["resolved_ollama_endpoint_source"] = endpoint_source
        payload["requested_vlm_model"] = payload.get("requested_vlm_model", resolved_model)
        payload["requested_vlm_model_source"] = model_source
        payload["resolved_vlm_model"] = payload.get("resolved_vlm_model", resolved_model)
        payload["resolved_vlm_model_source"] = (
            f"normalized_from:{payload['requested_vlm_model']}"
            if payload.get("vlm_model_normalized")
            else model_source
        )
    else:
        payload = run_vlm_scene_observer_with_mock(
            task_instruction=args.task_instruction,
            target_name=args.target_name,
            image_path=args.image_path,
        )
        payload["resolved_ollama_endpoint"] = resolved_endpoint
        payload["resolved_ollama_endpoint_source"] = endpoint_source
        payload["resolved_vlm_model"] = resolved_model
        payload["resolved_vlm_model_source"] = model_source
        payload["requested_vlm_model"] = resolved_model
        payload["requested_vlm_model_source"] = model_source
        payload["vlm_model_normalized"] = False

    payload.update({
        "config_path": str(args.config_path),
        "config_name": config_payload.get("config_name", ""),
        "status": "success" if payload.get("validation", {}).get("valid") else "error",
    })

    output_path = run_dir / "scene_observation.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(output_path)
    return 0 if payload.get("validation", {}).get("valid") else 1


def run_check_so101_vlm_scene_observer(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the SO101 mock VLM scene observer.")
    parser.add_argument("--config_path", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)

    config_payload = _read_json(args.config_path)
    task_instruction = config_payload.get("task_instruction", "Grasp the pen.")
    target_name = config_payload.get("target_name", "pen")
    prompt = build_vlm_scene_prompt(task_instruction, target_name)
    sample_response = build_mock_vlm_scene_response(task_instruction, target_name)
    parsed_response = parse_vlm_scene_response(json.dumps(sample_response, ensure_ascii=False))
    validation = validate_vlm_scene_observation(parsed_response)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
        temp_image_path = Path(handle.name)
        handle.write(b"\xff\xd8\xff\xd9")
    try:
        valid_image_validation = validate_scene_image_path(temp_image_path)
        missing_image_validation = validate_scene_image_path(temp_image_path.parent / "missing_scene.jpg")
        unsupported_image_path = temp_image_path.with_suffix(".txt")
        unsupported_image_path.write_text("not an image", encoding="utf-8")
        try:
            unsupported_validation = validate_scene_image_path(unsupported_image_path)
        finally:
            unsupported_image_path.unlink(missing_ok=True)
        capture_output_dir = Path(tempfile.mkdtemp(prefix="so101_vlm_scene_observer_"))
        capture_exit_code = run_capture_so101_vlm_scene_observation(
            [
                "--task_instruction",
                task_instruction,
                "--target_name",
                target_name,
                "--image_path",
                str(valid_image_validation["image_path"]),
                "--output_dir",
                str(capture_output_dir),
            ]
        )
        capture_output_files = list(capture_output_dir.glob("scene_observation_*/scene_observation.json"))
        missing_validation = validate_vlm_scene_observation(
            {
                "target_name": target_name,
                "target_visible": True,
                "confidence": 0.5,
            }
        )
    finally:
        temp_image_path.unlink(missing_ok=True)

    report = {
        "config_path": str(args.config_path),
        "prompt_contains_task_instruction": task_instruction in prompt,
        "prompt_contains_target_name": target_name in prompt,
        "parsed_json": parsed_response,
        "missing_field_detected": bool(missing_validation["missing_keys"]),
        "confidence_in_range": validation["confidence_in_range"],
        "target_visible_is_bool": validation["target_visible_is_bool"],
        "image_none_allowed": validate_scene_image_path(None)["image_provided"] is False,
        "image_temp_jpg_valid": valid_image_validation["image_valid"] is True,
        "image_missing_invalid": missing_image_validation["image_valid"] is False,
        "image_unsupported_invalid": unsupported_validation["image_valid"] is False,
        "capture_with_image_path_saved_json": bool(capture_output_files) and capture_exit_code == 0,
        "status": "success" if validation["valid"] and bool(missing_validation["missing_keys"]) else "blocked",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "success" else 1


def run_check_so101_vlm_pasaana_connection(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the SO101 VLM pasaana/Ollama-compatible connection.")
    parser.add_argument("--dry_run", default="true")
    parser.add_argument("--ollama_endpoint", default=None)
    parser.add_argument("--vlm_model", default=None)
    parser.add_argument("--config_path", type=Path, default=REPO_ROOT / "configs" / "so101_lab" / "vlm" / "pasaana_scene_observer_v1.json")
    args = parser.parse_args(argv)

    dry_run = str(args.dry_run).strip().lower() in {"1", "true", "yes", "y", "on"}
    config_payload = _read_json(args.config_path)
    resolved_endpoint, endpoint_source = resolve_vlm_endpoint(args.ollama_endpoint, config_payload)
    resolved_model, model_source = resolve_vlm_model(args.vlm_model, config_payload)
    prompt = build_vlm_scene_prompt(config_payload.get("task_instruction", "Grasp the pen."), config_payload.get("target_name", "pen"))
    fake_response = build_mock_vlm_scene_response(config_payload.get("task_instruction", "Grasp the pen."), config_payload.get("target_name", "pen"))
    parsed_response = parse_vlm_scene_response(json.dumps(fake_response, ensure_ascii=False))
    validation = validate_vlm_scene_observation(parsed_response)

    report: dict[str, Any] = {
        "config_path": str(args.config_path),
        "dry_run": dry_run,
        "adapter_importable": True,
        "action_policy_importable": OllamaVLMActionPolicy.__name__ == "OllamaVLMActionPolicy",
        "resolved_ollama_endpoint": resolved_endpoint,
        "resolved_ollama_endpoint_source": endpoint_source,
        "resolved_vlm_model": resolved_model,
        "resolved_vlm_model_source": model_source,
        "requested_vlm_model": resolved_model,
        "requested_vlm_model_source": model_source,
        "vlm_model_normalized": False,
        "prompt_contains_task_instruction": config_payload.get("task_instruction", "Grasp the pen.") in prompt,
        "prompt_contains_target_name": config_payload.get("target_name", "pen") in prompt,
        "fake_response_valid": validation["valid"],
        "fake_response_parsed": parsed_response,
        "status": "success",
    }

    if not dry_run:
        client = OllamaVLMClient(model=resolved_model, endpoint=resolved_endpoint, json_mode=True)
        ok, message = client.preflight_check()
        report["preflight_ok"] = ok
        report["preflight_message"] = message
        report["status"] = "success" if ok else "blocked"
        report["requested_vlm_model"] = client.requested_model
        report["requested_vlm_model_source"] = model_source
        report["resolved_vlm_model"] = client.resolved_model
        report["resolved_vlm_model_source"] = (
            f"normalized_from:{client.requested_model}" if client.model_normalized else model_source
        )
        report["vlm_model_normalized"] = client.model_normalized

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "success" else 1


def run_vlm_scene_observer_batch(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the SO101 VLM scene observer in batch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--dry_run", default="false")
    parser.add_argument("--vlm_backend", choices=("mock", "ollama", "pasaana"), default=None)
    parser.add_argument("--ollama_endpoint", default=None)
    parser.add_argument("--vlm_model", default=None)
    args = parser.parse_args(argv)

    dry_run = str(args.dry_run).strip().lower() in {"1", "true", "yes", "y", "on"}
    config_payload = _read_json(args.config)
    samples = config_payload.get("samples", [])
    if not isinstance(samples, list):
        samples = []

    run_id = f"{config_payload.get('config_name', 'scene_observer_batch_eval_v1')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_root = Path(args.output_dir)
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    resolver_payload = dict(config_payload)
    if not _clean_optional_string(resolver_payload.get("ollama_endpoint")):
        resolver_payload["ollama_endpoint"] = _clean_optional_string(resolver_payload.get("default_ollama_endpoint"))
    if not _clean_optional_string(resolver_payload.get("vlm_model")):
        resolver_payload["vlm_model"] = _clean_optional_string(resolver_payload.get("default_vlm_model"))

    resolved_endpoint, endpoint_source = resolve_vlm_endpoint(args.ollama_endpoint, resolver_payload)
    resolved_model, model_source = resolve_vlm_model(args.vlm_model, resolver_payload)
    vlm_backend = "mock" if dry_run else (_clean_optional_string(args.vlm_backend) or config_payload.get("vlm_backend") or "pasaana")

    batch_results: list[dict[str, Any]] = []
    target_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "samples": 0,
            "valid": 0,
            "target_name_match": 0,
            "raw_target_name_match": 0,
            "target_name_enforced_count": 0,
            "confidences": [],
        }
    )
    confidences: list[float] = []
    validation_valid_count = 0
    target_name_match_count = 0
    raw_target_name_match_count = 0
    target_name_enforced_count = 0
    success_count = 0
    error_count = 0

    for sample in samples:
        if not isinstance(sample, dict):
            continue
        sample_id = _clean_optional_string(sample.get("sample_id")) or f"sample_{len(batch_results) + 1:03d}"
        task_instruction = _clean_optional_string(sample.get("task_instruction")) or "Grasp the pen."
        target_name = _clean_optional_string(sample.get("target_name"))
        image_path = _clean_optional_string(sample.get("image_path"))

        if vlm_backend in {"ollama", "pasaana"}:
            sample_result = run_vlm_scene_observer_with_ollama(
                task_instruction=task_instruction,
                target_name=target_name,
                image_path=image_path or "",
                ollama_endpoint=resolved_endpoint,
                model=resolved_model,
            )
            sample_result["vlm_backend"] = vlm_backend
            sample_result["ollama_endpoint"] = resolved_endpoint
            sample_result["vlm_model"] = resolved_model
        else:
            sample_result = run_vlm_scene_observer_with_mock(
                task_instruction=task_instruction,
                target_name=target_name,
                image_path=image_path,
            )
            sample_result["requested_vlm_model"] = resolved_model
            sample_result["requested_vlm_model_source"] = model_source
            sample_result["resolved_vlm_model"] = resolved_model
            sample_result["resolved_vlm_model_source"] = model_source
            sample_result["vlm_model_normalized"] = False

        validation = sample_result.get("validation", {})
        observation = sample_result.get("vlm_scene_observation", {})
        observation_raw = sample_result.get("vlm_scene_observation_raw", {})
        validation_valid = bool(validation.get("valid"))
        target_name_expected = sample_result.get("target_name_expected", target_name)
        enforced_observation = enforce_requested_target_name(observation_raw or observation, target_name_expected)
        predicted_target_name_raw = enforced_observation.get("target_name_predicted_raw", observation_raw.get("target_name", observation.get("target_name", "")))
        predicted_target_name = enforced_observation.get("target_name_predicted", enforced_observation.get("target_name", observation.get("target_name", "")))
        raw_target_name_match = bool(target_name_expected) and predicted_target_name_raw == target_name_expected
        target_name_match = bool(target_name_expected) and predicted_target_name == target_name_expected
        target_name_enforced = bool(enforced_observation.get("target_name_enforced", False))
        confidence = observation.get("confidence")
        confidence_value = float(confidence) if isinstance(confidence, (int, float)) else None

        result_row = {
            "sample_id": sample_id,
            "task_instruction": task_instruction,
            "target_name_expected": target_name_expected,
            "target_name": predicted_target_name,
            "target_name_predicted_raw": predicted_target_name_raw,
            "target_name_enforced": target_name_enforced,
            "target_name_match": target_name_match,
            "raw_target_name_match": raw_target_name_match,
            "target_name_predicted": predicted_target_name,
            "image_path": image_path,
            "status": sample_result.get("status", "error"),
            "validation_valid": validation_valid,
            "target_visible": observation.get("target_visible"),
            "target_location": observation.get("target_location", ""),
            "confidence": confidence_value,
            "raw_response": sample_result.get("raw_response", ""),
            "error_message": sample_result.get("error_message", ""),
        }
        batch_results.append(result_row)

        if result_row["status"] == "success":
            success_count += 1
        else:
            error_count += 1
        if validation_valid:
            validation_valid_count += 1
        if target_name_match:
            target_name_match_count += 1
        if raw_target_name_match:
            raw_target_name_match_count += 1
        if target_name_enforced:
            target_name_enforced_count += 1
        if confidence_value is not None:
            confidences.append(confidence_value)

        if target_name_expected:
            bucket = target_buckets[target_name_expected]
            bucket["samples"] += 1
            if validation_valid:
                bucket["valid"] += 1
            if target_name_match:
                bucket["target_name_match"] += 1
            if raw_target_name_match:
                bucket["raw_target_name_match"] += 1
            if target_name_enforced:
                bucket["target_name_enforced_count"] += 1
            if confidence_value is not None and validation_valid:
                bucket["confidences"].append(confidence_value)

    targets_summary: dict[str, Any] = {}
    for target_name in sorted(target_buckets):
        bucket = target_buckets[target_name]
        target_confidences = bucket["confidences"]
        targets_summary[target_name] = {
            "samples": bucket["samples"],
            "valid": bucket["valid"],
            "target_name_match": bucket["target_name_match"],
            "target_name_match_rate": round(bucket["target_name_match"] / bucket["samples"], 6) if bucket["samples"] else 0.0,
            "raw_target_name_match": bucket["raw_target_name_match"],
            "raw_target_name_match_rate": round(bucket["raw_target_name_match"] / bucket["samples"], 6) if bucket["samples"] else 0.0,
            "target_name_enforced_count": bucket["target_name_enforced_count"],
            "validation_valid_rate": round(bucket["valid"] / bucket["samples"], 6) if bucket["samples"] else 0.0,
            "mean_confidence": round(mean(target_confidences), 6) if target_confidences else 0.0,
        }

    total_samples = len(batch_results)
    summary = {
        "config_path": str(args.config),
        "config_name": config_payload.get("config_name", ""),
        "run_id": run_id,
        "output_dir": str(run_dir),
        "dry_run": dry_run,
        "vlm_backend": vlm_backend,
        "resolved_ollama_endpoint": resolved_endpoint,
        "resolved_ollama_endpoint_source": endpoint_source,
        "resolved_vlm_model": resolved_model,
        "resolved_vlm_model_source": model_source,
        "total_samples": total_samples,
        "success_count": success_count,
        "error_count": error_count,
        "validation_valid_count": validation_valid_count,
        "validation_valid_rate": round(validation_valid_count / total_samples, 6) if total_samples else 0.0,
        "target_name_match_count": target_name_match_count,
        "target_name_match_rate": round(target_name_match_count / total_samples, 6) if total_samples else 0.0,
        "raw_target_name_match_count": raw_target_name_match_count,
        "raw_target_name_match_rate": round(raw_target_name_match_count / total_samples, 6) if total_samples else 0.0,
        "target_name_enforced_count": target_name_enforced_count,
        "mean_confidence": round(mean(confidences), 6) if confidences else 0.0,
        "targets": targets_summary,
    }

    batch_results_path = run_dir / "batch_results.json"
    batch_summary_path = run_dir / "batch_summary.json"
    readme_path = run_dir / "README.md"
    batch_results_path.write_text(json.dumps(batch_results, ensure_ascii=False, indent=2), encoding="utf-8")
    batch_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    readme_path.write_text(
        "\n".join(
            [
                "# SO101 VLM scene observer batch eval",
                "",
                "## Phase 4",
                "",
                "- `pen` / `white_box` の複数 overhead image で VLM scene observer の安定性を評価します",
                "- まだ ACT 制御には使いません",
                "",
                f"- config: `{args.config}`",
                f"- run_id: `{run_id}`",
                f"- dry_run: `{dry_run}`",
                f"- output_dir: `{run_dir}`",
                "",
                "## Summary",
                "",
                f"- total_samples: `{total_samples}`",
                f"- success_count: `{success_count}`",
                f"- error_count: `{error_count}`",
                f"- validation_valid_rate: `{summary['validation_valid_rate']}`",
                f"- target_name_match_rate: `{summary['target_name_match_rate']}`",
                f"- mean_confidence: `{summary['mean_confidence']}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(batch_results_path)
    print(batch_summary_path)
    return 0 if total_samples > 0 else 1


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}
