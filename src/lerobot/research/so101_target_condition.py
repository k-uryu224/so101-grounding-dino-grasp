from __future__ import annotations

from typing import Any

TARGET_NAMES = ["pen", "white_box"]
TARGET_NAME_TO_INDEX = {name: index for index, name in enumerate(TARGET_NAMES)}


def normalize_target_name(target_name: str | None) -> str:
    if target_name is None:
        raise ValueError("target_name is required")
    normalized = str(target_name).strip()
    if not normalized:
        raise ValueError("target_name is required")
    return normalized


def target_name_to_one_hot(target_name: str) -> list[float]:
    normalized = normalize_target_name(target_name)
    if normalized not in TARGET_NAME_TO_INDEX:
        raise ValueError(f"Unknown target_name: {normalized}")
    one_hot = [0.0] * len(TARGET_NAMES)
    one_hot[TARGET_NAME_TO_INDEX[normalized]] = 1.0
    return one_hot


def target_name_to_condition_metadata(target_name: str | None) -> dict[str, Any]:
    normalized = target_name.strip() if isinstance(target_name, str) else None
    if not normalized:
        return {
            "target_condition": None,
            "target_condition_names": list(TARGET_NAMES),
            "target_condition_source": "vlm_scene_observation.target_name",
            "target_condition_resolved": False,
            "target_condition_error": "target_name is missing",
        }
    try:
        target_condition = target_name_to_one_hot(normalized)
    except ValueError as exc:
        return {
            "target_condition": None,
            "target_condition_names": list(TARGET_NAMES),
            "target_condition_source": "vlm_scene_observation.target_name",
            "target_condition_resolved": False,
            "target_condition_error": str(exc),
        }
    return {
        "target_condition": target_condition,
        "target_condition_names": list(TARGET_NAMES),
        "target_condition_source": "vlm_scene_observation.target_name",
        "target_condition_resolved": True,
        "target_condition_error": "",
    }
