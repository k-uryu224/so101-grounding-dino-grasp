#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass

from lerobot.research.episodic_memory import EpisodicMemoryRecord
from lerobot.research.grid_renderer import GridRenderState


@dataclass(frozen=True)
class VisualAnnotation:
    type: str
    position: tuple[int, int] | None = None
    anchor_position: tuple[int, int] | None = None
    direction: str | None = None
    label: str | None = None
    color: str | None = None
    icon: str | None = None
    route_id: str | None = None
    offset: tuple[int, int] | None = None
    failure_type: str | None = None
    action: str | None = None
    outcome: str | None = None
    cells: list[tuple[int, int]] | None = None
    source_memory_id: str | None = None


class StaticVisualPromptGenerator:
    def generate(self, grid_state: GridRenderState) -> list[VisualAnnotation]:
        annotations = [
            VisualAnnotation(type="target_box", position=grid_state.target_position, color="green"),
            VisualAnnotation(type="attention_circle", position=grid_state.current_position, color="gray"),
        ]
        annotations.extend(
            VisualAnnotation(type="obstacle_box", position=obstacle, color="red")
            for obstacle in grid_state.obstacle_positions
        )
        return annotations


class MemoryGuidedVisualPromptGenerator:
    def generate(
        self,
        grid_state: GridRenderState,
        retrieved_memories: list[EpisodicMemoryRecord],
    ) -> list[VisualAnnotation]:
        annotations = StaticVisualPromptGenerator().generate(grid_state)
        seen_keys: set[tuple[str, str | None, tuple[int, int] | None]] = set()

        for memory in retrieved_memories:
            if memory.action not in {"left", "right", "forward"}:
                continue

            if memory.result == "collision":
                annotation = VisualAnnotation(
                    type="risk_cross",
                    direction=memory.action,
                    color="red",
                    icon="fail",
                    failure_type="collision_obstacle",
                    action=memory.action,
                    outcome=memory.result,
                    source_memory_id=memory.memory_id,
                )
                key = (annotation.type, annotation.direction, annotation.position)
                if key not in seen_keys:
                    annotations.append(annotation)
                    seen_keys.add(key)

            if memory.effect in {"closer_to_target", "success"}:
                annotation = VisualAnnotation(
                    type="promising_arrow",
                    direction=memory.action,
                    color="blue",
                    icon="success",
                    action=memory.action,
                    outcome=memory.effect,
                    source_memory_id=memory.memory_id,
                )
                key = (annotation.type, annotation.direction, annotation.position)
                if key not in seen_keys:
                    annotations.append(annotation)
                    seen_keys.add(key)

        return annotations


def annotations_from_visual_prompt_hints(
    hints: list[dict],
    *,
    source_memory_id: str | None = None,
) -> list[VisualAnnotation]:
    annotations: list[VisualAnnotation] = []
    for hint in hints:
        hint_type = str(hint.get("hint_type", "")).strip().lower()
        action = str(hint.get("action", "")).strip().lower() or None
        direction = str(hint.get("direction", "")).strip().lower() or action
        failure_type = str(hint.get("reason", "")).strip() or None
        position_raw = hint.get("position")
        position = None
        if isinstance(position_raw, (list, tuple)) and len(position_raw) == 2:
            position = (int(position_raw[0]), int(position_raw[1]))

        if hint_type == "avoid_action":
            annotations.append(
                VisualAnnotation(
                    type="risk_cross",
                    position=position,
                    direction=direction,
                    color="red",
                    icon="fail",
                    failure_type=failure_type,
                    action=action,
                    outcome="failure",
                    source_memory_id=source_memory_id,
                )
            )
        elif hint_type == "prefer_action":
            annotations.append(
                VisualAnnotation(
                    type="promising_arrow",
                    position=position,
                    direction=direction,
                    color="blue",
                    icon="success",
                    failure_type=failure_type,
                    action=action,
                    outcome="success",
                    source_memory_id=source_memory_id,
                )
            )
    return annotations
