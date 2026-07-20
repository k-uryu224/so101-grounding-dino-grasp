#!/usr/bin/env python

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


Position = tuple[int, int]


@dataclass(frozen=True)
class EpisodicMemoryRecord:
    memory_id: str
    map_id: str
    current_position: Position
    target_position: Position
    obstacle_positions: tuple[Position, ...]
    action: str
    result: str
    effect: str
    distance_before: int
    distance_after: int
    relative_target_direction: str
    relative_obstacle_direction: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["current_position"] = list(self.current_position)
        payload["target_position"] = list(self.target_position)
        payload["obstacle_positions"] = [list(position) for position in self.obstacle_positions]
        return payload




@dataclass(frozen=True)
class TrialMemoryRecord:
    memory_id: str
    trial_id: str
    map_id: str
    scenario: str
    task_instruction: str
    start_position: Position
    final_position: Position
    target_position: Position
    obstacle_positions: list[Position]
    action_sequence: list[str]
    position_sequence: list[Position]
    result: str
    success: bool
    collision: bool
    timeout: bool
    invalid_output: bool
    collision_step: int | None
    collision_position: Position | None
    collision_object: str | None
    first_failure_action: str | None
    repeated_action_pattern: str | None
    shortest_oracle_actions: list[str]
    action_correct_rate: float
    failure_type: str | None
    failure_summary: str
    visual_prompt_hints: list[dict]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["start_position"] = list(self.start_position)
        payload["final_position"] = list(self.final_position)
        payload["target_position"] = list(self.target_position)
        payload["obstacle_positions"] = [list(position) for position in self.obstacle_positions]
        payload["position_sequence"] = [list(position) for position in self.position_sequence]
        if self.collision_position is not None:
            payload["collision_position"] = list(self.collision_position)
        return payload


class HeuristicEpisodicMemoryStore:
    def __init__(self) -> None:
        self.records: list[EpisodicMemoryRecord] = []

    def append(self, record: EpisodicMemoryRecord) -> None:
        self.records.append(record)

    def retrieve(
        self,
        *,
        map_id: str,
        current_position: Position,
        target_position: Position,
        obstacle_positions: tuple[Position, ...],
        limit: int = 5,
    ) -> list[EpisodicMemoryRecord]:
        if not self.records:
            return []

        current_target_direction = relative_direction_name(current_position, target_position)
        current_obstacle_direction = nearest_obstacle_direction_name(current_position, obstacle_positions)
        scored: list[tuple[int, EpisodicMemoryRecord]] = []
        for record in self.records:
            score = 0
            if record.map_id == map_id:
                score += 4
            if record.current_position == current_position:
                score += 4
            if record.relative_target_direction == current_target_direction:
                score += 3
            if record.relative_obstacle_direction == current_obstacle_direction:
                score += 3
            if record.result == "collision" and current_obstacle_direction != "none":
                score += 2
            if record.effect in {"closer_to_target", "success"} and current_target_direction != "same":
                score += 2
            if score > 0:
                scored.append((score, record))

        scored.sort(key=lambda item: (item[0], item[1].created_at, item[1].memory_id), reverse=True)
        return [record for _, record in scored[:limit]]


def build_retrieved_memory_text(records: list[EpisodicMemoryRecord], max_items: int = 3) -> str:
    if not records:
        return ""
    fragments: list[str] = []
    for record in records[:max_items]:
        fragments.append(
            f"{record.memory_id}: action={record.action}, result={record.result}, "
            f"effect={record.effect}, obstacle_dir={record.relative_obstacle_direction}, "
            f"target_dir={record.relative_target_direction}"
        )
    return "\n".join(fragments)


def relative_direction_name(current: Position, target: Position) -> str:
    dx = target[0] - current[0]
    dy = target[1] - current[1]
    horizontal = "same" if dx == 0 else ("right" if dx > 0 else "left")
    vertical = "same" if dy == 0 else ("front" if dy > 0 else "back")
    if horizontal == "same" and vertical == "same":
        return "same"
    if horizontal == "same":
        return vertical
    if vertical == "same":
        return horizontal
    return f"{vertical}_{horizontal}"


def nearest_obstacle_direction_name(current: Position, obstacles: tuple[Position, ...]) -> str:
    if not obstacles:
        return "none"
    nearest = min(obstacles, key=lambda obstacle: manhattan_distance(current, obstacle))
    return relative_direction_name(current, nearest)


def manhattan_distance(first: Position, second: Position) -> int:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def build_episodic_memory_record(
    *,
    memory_id: str,
    map_id: str,
    current_position: Position,
    target_position: Position,
    obstacle_positions: tuple[Position, ...],
    action: str,
    result: str,
    effect: str,
    distance_before: int,
    distance_after: int,
) -> EpisodicMemoryRecord:
    return EpisodicMemoryRecord(
        memory_id=memory_id,
        map_id=map_id,
        current_position=current_position,
        target_position=target_position,
        obstacle_positions=obstacle_positions,
        action=action,
        result=result,
        effect=effect,
        distance_before=distance_before,
        distance_after=distance_after,
        relative_target_direction=relative_direction_name(current_position, target_position),
        relative_obstacle_direction=nearest_obstacle_direction_name(current_position, obstacle_positions),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
