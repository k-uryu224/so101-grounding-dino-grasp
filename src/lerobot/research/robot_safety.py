#!/usr/bin/env python

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


VALID_ACTIONS = {"left", "right", "forward", "stop"}
VALID_HIDDEN_TARGET_IDS = {"T", "M", "unknown"}
VALID_HIDDEN_ACTION_TYPES = {
    "approach_visible_target",
    "approach_memory_target",
    "search_memory_region",
    "remove_occluder",
    "ask_for_observation",
}


def validate_robot_action(action: str) -> bool:
    return action in VALID_ACTIONS


def validate_robot_command(
    *,
    action: str,
    confidence: float | None,
    min_confidence: float,
) -> tuple[bool, str]:
    if not validate_robot_action(action):
        return False, "action is outside the allowed fixed-motion set"
    if confidence is not None and confidence < min_confidence:
        return False, f"confidence {confidence:.3f} is below min-confidence {min_confidence:.3f}"
    return True, ""


def validate_route_action_sequence(actions: list[str], max_route_actions: int) -> tuple[bool, str]:
    if not actions:
        return False, "route action sequence is empty"
    invalid_actions = [action for action in actions if action not in VALID_ACTIONS]
    if invalid_actions:
        return False, f"route contains invalid actions: {', '.join(sorted(set(invalid_actions)))}"
    if len(actions) > max_route_actions:
        return False, f"route action count {len(actions)} exceeds max-route-actions {max_route_actions}"
    return True, ""


def load_calibration_rows(csv_path: str | Path) -> list[dict[str, str]]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Calibration CSV was not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_calibration_for_actions(actions: list[str], csv_path: str | Path) -> tuple[bool, str]:
    valid, message, _ = validate_calibration_for_actions_with_count(actions, csv_path)
    return valid, message


def find_safe_motion_calibration_row(
    action: str,
    csv_path: str | Path,
    *,
    speed: str | None = None,
    repeat_count: int | None = None,
) -> dict[str, str] | None:
    try:
        rows = load_calibration_rows(csv_path)
    except FileNotFoundError:
        return None
    normalized_action = str(action).strip().lower()
    for row in rows:
        row_action = str(row.get("action", "")).strip().lower()
        if row_action != normalized_action:
            continue
        if speed is not None and str(row.get("speed", "")).strip().lower() != str(speed).strip().lower():
            continue
        if repeat_count is not None:
            try:
                row_repeat_count = int(str(row.get("repeat_count", "1")).strip() or "1")
            except ValueError:
                continue
            if row_repeat_count != repeat_count:
                continue
        if _row_is_safe_for_action(row, normalized_action):
            return row
    return None


def count_safe_motion_calibration_rows(
    action: str,
    csv_path: str | Path,
    *,
    speed: str | None = None,
    repeat_count: int | None = None,
) -> int:
    try:
        rows = load_calibration_rows(csv_path)
    except FileNotFoundError:
        return 0
    count = 0
    normalized_action = str(action).strip().lower()
    for row in rows:
        row_action = str(row.get("action", "")).strip().lower()
        if row_action != normalized_action:
            continue
        if speed is not None and str(row.get("speed", "")).strip().lower() != str(speed).strip().lower():
            continue
        if repeat_count is not None:
            try:
                row_repeat_count = int(str(row.get("repeat_count", "1")).strip() or "1")
            except ValueError:
                continue
            if row_repeat_count != repeat_count:
                continue
        if _row_is_safe_for_action(row, normalized_action):
            count += 1
    return count


def validate_calibration_for_actions_with_count(actions: list[str], csv_path: str | Path) -> tuple[bool, str, int]:
    try:
        rows = load_calibration_rows(csv_path)
    except FileNotFoundError as exc:
        return False, str(exc), 0

    action_rows: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        action = str(row.get("action", "")).strip().lower()
        if action:
            action_rows.setdefault(action, []).append(row)

    missing = [action for action in sorted(set(actions)) if action not in action_rows]
    if missing:
        return False, f"calibration is missing actions: {', '.join(missing)}", 0

    safe_row_count = 0
    for action in sorted(set(actions)):
        safe_rows = [row for row in action_rows[action] if _row_is_safe_for_action(row, action)]
        safe_row_count += len(safe_rows)
        if not safe_rows:
            return False, f"no safe calibration row was found for action: {action}", safe_row_count
    return True, "", safe_row_count


def map_hidden_action_to_primitives(selected_action_type: str) -> list[str]:
    if selected_action_type == "ask_for_observation":
        return ["stop"]
    if selected_action_type in {"approach_visible_target", "approach_memory_target"}:
        return ["forward"]
    if selected_action_type == "search_memory_region":
        return ["left", "right", "stop"]
    if selected_action_type == "remove_occluder":
        return ["manual_remove_occluder"]
    return []


def validate_hidden_action_execution(
    *,
    selected_target_id: str,
    selected_action_type: str,
    execute_hidden_action: bool,
    allow_remove_occluder: bool,
    allow_search_motion: bool,
    robot_calibration_loaded: bool,
    require_calibration: bool,
    calibration_csv: str | Path,
    max_primitive_count: int,
) -> tuple[list[str], list[str], bool, str, int]:
    if selected_target_id not in VALID_HIDDEN_TARGET_IDS:
        return [], [], False, f"target_id is outside the allowed set: {selected_target_id}", 0
    if selected_action_type not in VALID_HIDDEN_ACTION_TYPES:
        return [], [], False, f"action_type is outside the allowed set: {selected_action_type}", 0

    intended_primitives = map_hidden_action_to_primitives(selected_action_type)
    if not execute_hidden_action:
        return intended_primitives, [], True, "execute_hidden_action=false", 0

    if selected_action_type == "remove_occluder" and not allow_remove_occluder:
        return intended_primitives, [], False, "remove_occluder is disabled by default", 0
    if selected_action_type == "search_memory_region" and not allow_search_motion:
        return intended_primitives, [], False, "search motion is disabled by default", 0

    executable_primitives = [action for action in intended_primitives if action in VALID_ACTIONS]
    if not executable_primitives:
        return intended_primitives, [], False, "no executable primitive is available for the selected hidden action", 0
    if len(executable_primitives) > max_primitive_count:
        return intended_primitives, executable_primitives, False, (
            f"primitive action count {len(executable_primitives)} exceeds max-primitive-actions {max_primitive_count}"
        ), 0
    non_stop_primitives = [action for action in executable_primitives if action != "stop"]
    if non_stop_primitives and not robot_calibration_loaded:
        return intended_primitives, executable_primitives, False, (
            "Robot connected, but motor calibration is not loaded. Only stop/no-op actions are allowed until "
            "calibration is available. Try: --calibrate-on-connect true or set --robot-calibration-dir or set "
            "--robot-id"
        ), 0
    if require_calibration:
        valid, message, safe_rows = validate_calibration_for_actions_with_count(executable_primitives, calibration_csv)
        if not valid:
            return intended_primitives, executable_primitives, False, message, safe_rows
        return intended_primitives, executable_primitives, True, "", safe_rows
    return intended_primitives, executable_primitives, True, "", 0


def summarize_selected_route(actions: list[str]) -> str:
    counter = Counter(actions)
    fragments = [f"{action}x{counter[action]}" for action in sorted(counter)]
    return ", ".join(fragments)


def _row_is_safe_for_action(row: dict[str, str], action: str) -> bool:
    safe = _parse_boolish(row.get("operator_safe"))
    visible = _parse_boolish(row.get("operator_visible")) or _parse_boolish(row.get("operator_visible_change"))
    intended_direction = _parse_boolish(row.get("operator_intended_direction")) or _parse_boolish(row.get("operator_direction_correct"))
    if action == "stop":
        return safe
    return safe and visible and intended_direction


def _parse_boolish(value: str | None) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}
