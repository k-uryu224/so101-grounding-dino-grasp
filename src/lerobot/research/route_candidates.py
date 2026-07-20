#!/usr/bin/env python

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from lerobot.research.episodic_memory import EpisodicMemoryRecord, TrialMemoryRecord
from lerobot.research.grid_renderer import GridRenderState
from lerobot.research.visual_prompt import VisualAnnotation


Position = tuple[int, int]
ROUTE_COLOR_MAP = {"A": "gray", "B": "blue", "C": "green"}
ROUTE_NAME_MAP = {"A": "straight", "B": "detour_right", "C": "detour_left"}
ROUTE_LABEL_OFFSETS = {"A": (-18, -22), "B": (14, -22), "C": (14, 14)}
ROUTE_SYMBOL_OFFSETS = {"A": (-22, -44), "B": (18, -44), "C": (18, 34)}
VALID_HIDDEN_TARGET_IDS = {"T", "M", "unknown"}
VALID_HIDDEN_ACTION_TYPES = {
    "approach_visible_target",
    "approach_memory_target",
    "search_memory_region",
    "remove_occluder",
    "ask_for_observation",
}


@dataclass(frozen=True)
class RouteCandidate:
    route_id: str
    name: str
    actions: list[str]
    cells: list[Position]
    description: str | None = None


@dataclass
class RouteMemoryScore:
    route_id: str
    failure_count: int = 0
    success_count: int = 0
    collision_risk_count: int = 0
    timeout_count: int = 0
    loop_count: int = 0
    score: float = 0.0
    source_memory_ids: list[str] = field(default_factory=list)


class RouteCandidateGenerator:
    def generate(self, grid_state: GridRenderState) -> list[RouteCandidate]:
        route_specs = [
            ("A", ROUTE_NAME_MAP["A"], self._build_horizontal_then_vertical_actions(grid_state.current_position, grid_state.target_position)),
            ("B", ROUTE_NAME_MAP["B"], self._build_vertical_then_horizontal_actions(grid_state.current_position, grid_state.target_position)),
            ("C", ROUTE_NAME_MAP["C"], self._build_detour_actions(grid_state.current_position, grid_state.target_position)),
        ]
        candidates: list[RouteCandidate] = []
        for route_id, name, actions in route_specs:
            cells = self._trace_cells(grid_state, actions)
            candidates.append(
                RouteCandidate(
                    route_id=route_id,
                    name=name,
                    actions=actions,
                    cells=cells,
                    description=f"Route {route_id}: {name}",
                )
            )
        return candidates

    def _build_horizontal_then_vertical_actions(self, start: Position, target: Position) -> list[str]:
        actions: list[str] = []
        dx = target[0] - start[0]
        dy = target[1] - start[1]
        if dx > 0:
            actions.extend(["right"] * dx)
        elif dx < 0:
            actions.extend(["left"] * abs(dx))
        if dy > 0:
            actions.extend(["forward"] * dy)
        return actions

    def _build_vertical_then_horizontal_actions(self, start: Position, target: Position) -> list[str]:
        actions: list[str] = []
        dx = target[0] - start[0]
        dy = target[1] - start[1]
        if dy > 0:
            actions.extend(["forward"] * dy)
        if dx > 0:
            actions.extend(["right"] * dx)
        elif dx < 0:
            actions.extend(["left"] * abs(dx))
        return actions

    def _build_detour_actions(self, start: Position, target: Position) -> list[str]:
        actions: list[str] = []
        dx = target[0] - start[0]
        dy = target[1] - start[1]
        if dy > 1:
            actions.extend(["forward"] * (dy - 1))
        turn_count = max(1, abs(dx) // 2) if dx != 0 else 0
        turn_action = "right" if dx >= 0 else "left"
        actions.extend([turn_action] * turn_count)
        if dy > 0:
            actions.append("forward")
        remaining_turns = max(0, abs(dx) - turn_count)
        actions.extend([turn_action] * remaining_turns)
        if dy <= 1 and dy > 0:
            actions.extend(["forward"] * (dy - 1))
        return actions

    def _trace_cells(self, grid_state: GridRenderState, actions: list[str]) -> list[Position]:
        x, y = grid_state.current_position
        cells = [grid_state.current_position]
        for action in actions:
            candidate = self._apply_action((x, y), action)
            nx = min(max(candidate[0], 0), grid_state.width - 1)
            ny = min(max(candidate[1], 0), grid_state.height - 1)
            if not (0 <= candidate[0] < grid_state.width and 0 <= candidate[1] < grid_state.height):
                cells.append((x, y))
                break
            cells.append((nx, ny))
            if (nx, ny) in grid_state.obstacle_positions:
                break
            x, y = nx, ny
        return cells

    def _apply_action(self, position: Position, action: str) -> Position:
        if action == "left":
            return (position[0] - 1, position[1])
        if action == "right":
            return (position[0] + 1, position[1])
        if action == "forward":
            return (position[0], position[1] + 1)
        return position


def parse_route_output(text: str, valid_route_ids: set[str]) -> tuple[str, bool, dict[str, Any]]:
    candidate = text.strip()
    if not candidate:
        return "", False, {}
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            return "", False, {}
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return "", False, {}
    if not isinstance(payload, dict):
        return "", False, {}
    route_id = str(payload.get("route_id", payload.get("choice", ""))).strip().upper()
    return route_id, route_id in valid_route_ids, payload


def parse_hidden_object_action_output(
    text: str,
    *,
    valid_target_ids: set[str] | None = None,
    valid_action_types: set[str] | None = None,
) -> tuple[str, str, bool, dict[str, Any], str]:
    target_ids = valid_target_ids or VALID_HIDDEN_TARGET_IDS
    action_types = valid_action_types or VALID_HIDDEN_ACTION_TYPES
    candidate = text.strip()
    if not candidate:
        return "", "", False, {}, "response was empty"
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            return "", "", False, {}, "response did not contain JSON"
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return "", "", False, {}, "response contained invalid JSON"
    if not isinstance(payload, dict):
        return "", "", False, {}, "response JSON must be an object"

    raw_target_id = str(payload.get("target_id", payload.get("target", ""))).strip()
    normalized_target_id = raw_target_id.upper() if raw_target_id.upper() in {"T", "M"} else raw_target_id.lower()
    action_type = str(payload.get("action_type", payload.get("action", ""))).strip()

    if normalized_target_id not in target_ids:
        return "", "", False, payload, f"target_id must be one of: {', '.join(sorted(target_ids))}"
    if action_type not in action_types:
        return "", "", False, payload, f"action_type must be one of: {', '.join(sorted(action_types))}"
    return normalized_target_id, action_type, True, payload, ""


def route_candidates_to_json(candidates: list[RouteCandidate]) -> str:
    payload = [
        {
            "route_id": candidate.route_id,
            "name": candidate.name,
            "actions": candidate.actions,
            "cells": [list(cell) for cell in candidate.cells],
            "description": candidate.description,
        }
        for candidate in candidates
    ]
    return json.dumps(payload, ensure_ascii=False)


def route_id_to_action_sequence(route_id: str, candidates: list[RouteCandidate]) -> list[str]:
    normalized = route_id.strip().upper()
    for candidate in candidates:
        if candidate.route_id == normalized:
            return list(candidate.actions)
    raise ValueError(f"Unknown route_id: {route_id}")


def compute_route_memory_scores(
    candidates: list[RouteCandidate],
    memories: list[TrialMemoryRecord] | list[EpisodicMemoryRecord],
) -> dict[str, RouteMemoryScore]:
    scores = {candidate.route_id: RouteMemoryScore(route_id=candidate.route_id) for candidate in candidates}
    for candidate in candidates:
        route_cells = set(candidate.cells)
        for memory in memories:
            _apply_memory_to_route_score(candidate, route_cells, memory, scores[candidate.route_id])
        score = scores[candidate.route_id]
        score.score = float(
            score.success_count
            - score.failure_count
            - score.collision_risk_count
            - score.timeout_count
            - score.loop_count
        )
    return scores


def build_route_annotations(
    candidates: list[RouteCandidate],
    route_scores: dict[str, RouteMemoryScore],
    *,
    memory_guided: bool,
    memories: list[TrialMemoryRecord] | None = None,
    include_legend: bool = True,
) -> list[VisualAnnotation]:
    return RouteCandidateRenderer().build_annotations(
        candidates,
        route_scores,
        memories=memories or [],
        memory_guided=memory_guided,
        include_legend=include_legend,
    )


class RouteCandidateRenderer:
    def build_annotations(
        self,
        candidates: list[RouteCandidate],
        route_scores: dict[str, RouteMemoryScore],
        *,
        memories: list[TrialMemoryRecord],
        memory_guided: bool,
        include_legend: bool,
    ) -> list[VisualAnnotation]:
        annotations: list[VisualAnnotation] = []
        point_keys: set[tuple[str, Position, str | None]] = set()

        for candidate in candidates:
            color = ROUTE_COLOR_MAP.get(candidate.route_id, "blue")
            label_position = candidate.cells[0] if candidate.cells else None
            annotations.append(
                VisualAnnotation(
                    type="route_polyline",
                    cells=candidate.cells,
                    route_id=candidate.route_id,
                    color=color,
                )
            )
            if label_position is not None:
                annotations.append(
                    VisualAnnotation(
                        type="route_label",
                        position=label_position,
                        label=candidate.route_id,
                        route_id=candidate.route_id,
                        color=color,
                        offset=ROUTE_LABEL_OFFSETS.get(candidate.route_id),
                    )
                )

            if not memory_guided or label_position is None:
                continue

            score = route_scores.get(candidate.route_id, RouteMemoryScore(route_id=candidate.route_id))
            route_icon = _icon_for_route_score(score)
            if route_icon is not None:
                annotations.append(
                    VisualAnnotation(
                        type="route_symbol",
                        position=label_position,
                        route_id=candidate.route_id,
                        icon=route_icon,
                        color=_color_for_icon(route_icon),
                        offset=ROUTE_SYMBOL_OFFSETS.get(candidate.route_id),
                        source_memory_id=score.source_memory_ids[0] if score.source_memory_ids else None,
                    )
                )

        if memory_guided:
            for memory in memories:
                for annotation in _build_point_annotations(memory):
                    key = (annotation.icon or annotation.type, annotation.position or (-1, -1), annotation.source_memory_id)
                    if key in point_keys:
                        continue
                    point_keys.add(key)
                    annotations.append(annotation)

        if include_legend:
            annotations.append(VisualAnnotation(type="legend"))
        return annotations


def _apply_memory_to_route_score(
    candidate: RouteCandidate,
    route_cells: set[Position],
    memory: TrialMemoryRecord | EpisodicMemoryRecord,
    score: RouteMemoryScore,
) -> None:
    memory_id = getattr(memory, "memory_id", "")
    if isinstance(memory, EpisodicMemoryRecord):
        if memory.current_position in route_cells:
            if memory.result == "collision":
                score.failure_count += 1
                score.collision_risk_count += 1
            elif memory.result == "timeout":
                score.failure_count += 1
                score.timeout_count += 1
            elif memory.effect in {"success", "closer_to_target"}:
                score.success_count += 1
            if memory_id:
                score.source_memory_ids.append(memory_id)
        return

    added_source = False
    collision_position = memory.collision_position
    if collision_position is not None and collision_position in route_cells:
        score.failure_count += 1
        score.collision_risk_count += 1
        added_source = True

    final_position = memory.final_position
    if memory.timeout and final_position in route_cells:
        score.failure_count += 1
        score.timeout_count += 1
        added_source = True

    if memory.success and any(position in route_cells for position in memory.position_sequence):
        score.success_count += 1
        added_source = True

    if memory.repeated_action_pattern and memory.first_failure_action:
        if candidate.actions and candidate.actions[0] == memory.first_failure_action:
            score.failure_count += 1
            score.loop_count += 1
            added_source = True

    for hint in _parse_visual_prompt_hints(memory.visual_prompt_hints):
        hint_type = str(hint.get("hint_type", "")).strip().lower()
        hint_action = str(hint.get("action", "")).strip().lower()
        position_raw = hint.get("position")
        hint_position = None
        if isinstance(position_raw, (list, tuple)) and len(position_raw) == 2:
            hint_position = (int(position_raw[0]), int(position_raw[1]))
        action_match = bool(candidate.actions and hint_action and candidate.actions[0] == hint_action)
        position_match = hint_position is not None and hint_position in route_cells
        if hint_type == "avoid_action" and (action_match or position_match):
            score.failure_count += 1
            score.collision_risk_count += 1
            added_source = True
        if hint_type == "prefer_action" and (action_match or position_match):
            score.success_count += 1
            added_source = True

    if added_source and memory_id:
        score.source_memory_ids.append(memory_id)


def _parse_visual_prompt_hints(raw_hints: str | list[dict]) -> list[dict]:
    if isinstance(raw_hints, list):
        return [hint for hint in raw_hints if isinstance(hint, dict)]
    if not raw_hints:
        return []
    try:
        payload = json.loads(raw_hints)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    return [hint for hint in payload if isinstance(hint, dict)]


def _build_point_annotations(memory: TrialMemoryRecord) -> list[VisualAnnotation]:
    annotations: list[VisualAnnotation] = []
    if memory.collision_position is not None:
        annotations.append(
            VisualAnnotation(
                type="point_symbol",
                position=memory.collision_position,
                icon="fail",
                color="red",
                source_memory_id=memory.memory_id,
            )
        )
    elif memory.timeout:
        annotations.append(
            VisualAnnotation(
                type="point_symbol",
                position=memory.final_position,
                icon="timeout",
                color="yellow",
                source_memory_id=memory.memory_id,
            )
        )
    elif memory.success:
        annotations.append(
            VisualAnnotation(
                type="point_symbol",
                position=memory.final_position,
                icon="success",
                color="green",
                source_memory_id=memory.memory_id,
            )
        )
    if memory.repeated_action_pattern and memory.position_sequence:
        annotations.append(
            VisualAnnotation(
                type="point_symbol",
                position=memory.position_sequence[-1],
                icon="loop",
                color="yellow",
                source_memory_id=memory.memory_id,
            )
        )
    return annotations


def _icon_for_route_score(score: RouteMemoryScore) -> str | None:
    if score.failure_count > 0 or score.collision_risk_count > 0:
        return "fail"
    if score.loop_count > 0:
        return "loop"
    if score.timeout_count > 0:
        return "timeout"
    if score.success_count > 0 or score.score > 0:
        return "success"
    if score.score < 0:
        return "risk"
    return None


def _color_for_icon(icon: str) -> str:
    return {
        "fail": "red",
        "success": "green",
        "risk": "yellow",
        "loop": "yellow",
        "timeout": "yellow",
    }.get(icon, "blue")
